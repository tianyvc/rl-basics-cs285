#!/usr/bin/env python3
"""Check maintained Markdown links and statically check documented CLI examples."""
import ast
import json
from pathlib import Path
import re
import shlex
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def anchors(doc):
    """Explicit IDs plus common GitHub heading slugs, outside fenced blocks."""
    source = re.sub(r'```.*?```', '', doc.read_text(), flags=re.S)
    found = set(re.findall(r'<a\s+id="([^"]+)"', source))
    counts = {}
    for heading in re.findall(r'^#{1,6}\s+(.+)$', source, re.M):
        heading = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', heading)
        slug = re.sub(r'[^\w\-\s]', '', heading.lower()).replace(' ', '-')
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        found.add(slug if count == 0 else f'{slug}-{count}')
    return found


def main():
    docs = [ROOT / name for name in ['README.md', 'LEARNING_GUIDE.md', 'RESOURCES.md']]
    docs += sorted((ROOT / 'study').rglob('*.md'))
    issues, links, command_count = [], 0, 0
    for doc in docs:
        # Python indexing/calls inside examples can resemble Markdown links.
        prose = re.sub(r'```.*?```', '', doc.read_text(), flags=re.S)
        for _, url in re.findall(r'\[([^\]]*)\]\(([^\s)]+)\)', prose):
            if url.startswith(('https:', 'http:', 'mailto:')):
                continue
            links += 1
            target, _, fragment = unquote(url).partition('#')
            destination = (doc.parent / target) if target else doc
            if not destination.exists():
                issues.append([str(doc.relative_to(ROOT)), 'missing link', url])
            elif fragment and destination.suffix == '.md' and fragment not in anchors(destination):
                issues.append([str(doc.relative_to(ROOT)), 'missing anchor', url])
    for name in ['LEARNING_GUIDE.md', 'README.md', 'RESOURCES.md']:
        cwd = ROOT
        for block in re.findall(r'```bash\n(.*?)```', (ROOT / name).read_text(), re.S):
            for line in block.replace('\\\n', ' ').splitlines():
                parts = shlex.split(line)
                if not parts:
                    continue
                if parts[0] == 'cd':
                    cwd = (cwd / parts[1]).resolve()
                    continue
                if parts[0] != 'python' or len(parts) < 2 or not parts[1].endswith('.py'):
                    continue
                script = cwd / parts[1]
                input_cwd = cwd
                arguments = parts[2:]
                if script.name == 'run_homework.py':
                    # Resolve the launcher's selected homework without importing NumPy/Gym.
                    definitions = {}
                    for node in ast.parse(script.read_text()).body:
                        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                            if node.targets[0].id in {'RUNNERS', 'HOMEWORK'}:
                                definitions[node.targets[0].id] = ast.literal_eval(node.value)
                    if not arguments or arguments[0] not in definitions['RUNNERS']:
                        issues.append([name, 'unknown homework runner', arguments])
                        continue
                    runner = arguments[0]
                    input_cwd = ROOT / 'assignments' / f"hw{definitions['HOMEWORK'][runner]}"
                    script = input_cwd / 'cs285/scripts' / definitions['RUNNERS'][runner]
                    arguments = arguments[1:]
                    if arguments[:1] == ['--']:
                        arguments = arguments[1:]
                command_count += 1
                if not script.is_file():
                    issues.append([name, 'missing script', str(script)])
                    continue
                options = {'--help', '-h'}
                for node in ast.walk(ast.parse(script.read_text())):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
                        options.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith('-'))
                bad = [v for v in arguments if v.startswith('-') and not re.match(r'^-\d', v) and v.split('=')[0] not in options]
                if bad:
                    issues.append([name, 'unknown options', bad])
                for n, v in enumerate(arguments):
                    if v in ['-cfg', '--config_file', '--sac_config_file', '--expert_policy_file', '--expert_data']:
                        if n + 1 == len(arguments) or not (input_cwd / arguments[n + 1]).exists():
                            issues.append([name, 'missing command input', str(input_cwd / arguments[n + 1]) if n + 1 < len(arguments) else v])
    result = dict(markdown_files=len(docs), local_links=links, commands_checked=command_count, issues=issues,
                  scope='Local file targets and Markdown anchors; explicit argparse flags and config/expert paths. No remote URL, dependency or training execution check.')
    (ROOT / 'sources/metadata/document_checks.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False))
    return bool(issues)


if __name__ == '__main__':
    raise SystemExit(main())
