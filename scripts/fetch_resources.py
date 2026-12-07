#!/usr/bin/env python3
"""Download the curated manifest; stdlib + curl, atomic files and PDF validation."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(item):
    result = dict(item)
    path = ROOT / item['path']
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not path.exists():
            if item.get('origin') in {'manual', 'user'}:
                raise FileNotFoundError('User-provided original missing; restore this file manually: ' + item['path'])
            temp = path.with_suffix(path.suffix + '.part')
            proc = subprocess.run(
                ['curl', '-fLsS', '--retry', '2', '--connect-timeout', '15',
                 '--max-time', '150', item['url'], '-o', str(temp)],
                capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(proc.stderr.strip()[-700:])
            if item.get('kind') == 'pdf' and not temp.read_bytes().startswith(b'%PDF-'):
                raise ValueError('Response is not a PDF')
            if item.get('sha256') and digest(temp) != item['sha256']:
                raise ValueError('Downloaded SHA-256 differs from the curated original; partial file retained for diagnosis')
            temp.replace(path)
        if item.get('kind') == 'pdf':
            with path.open('rb') as f:
                if f.read(5) != b'%PDF-':
                    raise ValueError('Local file is not a PDF')
        actual = digest(path)
        if item.get('sha256') and actual != item['sha256']:
            raise ValueError('SHA-256 differs from the curated original; do not silently replace it with a newer version')
        result.update(status='ok', bytes=path.stat().st_size, sha256=actual)
    except Exception as exc:
        result.update(status='failed', error=str(exc))
    result['checked_at_utc'] = datetime.now(timezone.utc).isoformat()
    print(result['status'], item['id'], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--only', help='Substring of manifest ID')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'sources/metadata/downloads.json').read_text())
    items = manifest
    if args.only:
        items = [x for x in items if args.only in x['id']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(fetch, items))
    output = ROOT / 'sources/metadata/download_status.json'
    old = {x['id']: x for x in json.loads(output.read_text())} if output.exists() else {}
    old.update({x['id']: x for x in results})
    output.write_text(json.dumps([old[x['id']] for x in manifest if x['id'] in old], ensure_ascii=False, indent=2) + '\n')
    failed = [x['id'] for x in results if x['status'] != 'ok']
    print(f'{len(results) - len(failed)}/{len(results)} OK; failed: {failed}')
    return bool(failed)


if __name__ == '__main__':
    raise SystemExit(main())
