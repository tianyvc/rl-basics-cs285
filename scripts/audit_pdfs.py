#!/usr/bin/env python3
"""Parse archived PDFs and decode every page content stream (requires pypdf)."""
from pathlib import Path
import io
import json
import logging
from datetime import datetime, timezone

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def main():
    items = json.loads((ROOT / 'sources/metadata/downloads.json').read_text())
    paths = [ROOT / x['path'] for x in items if x['kind'] == 'pdf']
    paths += [ROOT / 'sources/course_overview.pdf', ROOT / 'sources/github/homework_fall2023/hw1/cs285_fall2023_hw1.pdf']
    rows = []
    logger = logging.getLogger('pypdf')
    logger.propagate = False
    for path in sorted(set(paths)):
        warnings = io.StringIO()
        handler = logging.StreamHandler(warnings)
        logger.addHandler(handler)
        row = dict(path=str(path.relative_to(ROOT)), checked_at_utc=datetime.now(timezone.utc).isoformat())
        try:
            reader = PdfReader(path)
            assert len(reader.pages) > 0
            for page in reader.pages:
                content = page.get_contents()
                if content is not None:
                    content.get_data()
            row.update(pages=len(reader.pages), page_streams_decoded=True,
                       metadata_title=str(reader.metadata.title or '') if reader.metadata else '',
                       first_page=(reader.pages[0].extract_text() or '').strip())
        except Exception as exc:
            row['error'] = str(exc)
        finally:
            logger.removeHandler(handler)
        if warnings.getvalue():
            row['parser_warnings'] = warnings.getvalue().splitlines()
        rows.append(row)
    (ROOT / 'sources/metadata/pdf_inventory.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    failed = [x['path'] for x in rows if 'error' in x]
    print(f'{len(rows)} PDFs parsed, {sum(x.get("pages", 0) for x in rows)} pages; errors: {failed}')
    for row in rows:
        if row.get('parser_warnings'):
            print(f'Parser warnings retained: {row["path"]} ({len(row["parser_warnings"])})')
    return bool(failed)


if __name__ == '__main__':
    raise SystemExit(main())
