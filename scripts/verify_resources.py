#!/usr/bin/env python3
"""Verify curated originals, archives and their extracted snapshots; report student edits separately."""
from pathlib import Path
import hashlib
import json
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = json.loads((ROOT / 'sources/metadata/downloads.json').read_text())
    statuses = json.loads((ROOT / 'sources/metadata/download_status.json').read_text())
    records = {x['id']: x for x in statuses}
    problems, snapshots = [], []
    ids = [x['id'] for x in manifest]
    if len(set(ids)) != len(ids) or len(records) != len(statuses):
        problems.append(('manifest', 'duplicate IDs'))
    if set(records) != set(ids):
        problems.append(('manifest', 'manifest/status ID sets differ'))
    assignments, assignment_changes, assignment_missing = 0, [], []
    for entry in manifest:
        path = ROOT / entry['path']
        recorded = records.get(entry['id'], {})
        try:
            if recorded.get('status') != 'ok':
                raise ValueError('recorded unavailable')
            if any(recorded.get(k) != entry.get(k) for k in ('path', 'kind', 'sha256')):
                raise ValueError('manifest/status metadata differs')
            if sha256(path) != entry['sha256'] or path.stat().st_size != recorded['bytes']:
                raise ValueError('missing or changed original')
            if entry['kind'] == 'pdf':
                with path.open('rb') as f:
                    if f.read(5) != b'%PDF-':
                        raise ValueError('invalid PDF header')
            if entry['kind'] != 'zip':
                continue
            directory = path.with_suffix('')
            compared, changed = 0, []
            with zipfile.ZipFile(path) as archive:
                if archive.testzip():
                    raise ValueError('corrupt ZIP')
                if archive.comment.decode() != entry['archive_commit']:
                    raise ValueError('ZIP commit comment differs')
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    relative = Path(*Path(member.filename).parts[1:])
                    content = archive.read(member)
                    expected = hashlib.sha256(content).hexdigest()
                    extracted = directory / relative
                    compared += 1
                    if not extracted.is_file() or sha256(extracted) != expected:
                        changed.append(str(relative))
                    if entry['id'] == 'homework-2023' and relative.parts[0] in {f'hw{i}' for i in range(1, 6)}:
                        assignments += 1
                        target = ROOT / 'assignments' / relative
                        if not target.is_file():
                            assignment_missing.append(str(relative))
                        elif sha256(target) != expected:
                            assignment_changes.append(str(relative))
            snapshots.append(dict(path=str(directory.relative_to(ROOT)), files_compared=compared, changed_or_missing=changed,
                                  commit=entry['archive_commit']))
            if changed:
                problems.append((entry['id'], f'{len(changed)} extracted files differ from ZIP'))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            problems.append((entry['id'], str(exc)))
    official = next(x for x in manifest if x['id'] == 'homework-2023')
    commit = json.loads((ROOT / 'sources/github/homework_commit.json').read_text())['sha']
    if commit != official['archive_commit']:
        problems.append(('homework-commit', 'API metadata and ZIP commit differ'))
    result = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), resource_count=len(manifest),
                  resource_bytes=sum(x.get('bytes', 0) for x in statuses), homework_commit=commit,
                  snapshots=snapshots, assignment_files_compared=assignments,
                  assignment_files_changed=assignment_changes, assignment_files_missing=assignment_missing,
                  source_pdf_sha256=sha256(ROOT / 'sources/course_overview.pdf'), issues=problems,
                  scope='Archived originals and extracted snapshots are immutable; assignment edits are reported, not treated as resource corruption.')
    (ROOT / 'sources/metadata/workspace_checks.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    for item in problems:
        print('ISSUE', *item)
    print(f'{len(manifest)} resources checked; {len(problems)} issues; {sum(x["files_compared"] for x in snapshots)} extracted files compared to ZIPs')
    print(f'{assignments} assignment files compared; {len(assignment_changes)} student edits, {len(assignment_missing)} missing (informational)')
    return bool(problems)


if __name__ == '__main__':
    raise SystemExit(main())
