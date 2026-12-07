#!/usr/bin/env python3
"""Create an editable homework copy without overwriting the student's work."""
from pathlib import Path
import argparse
import shutil

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('homework', choices=['all', 'hw1', 'hw2', 'hw3', 'hw4', 'hw5'], nargs='?', default='all')
args = parser.parse_args()
names = [f'hw{i}' for i in range(1, 6)] if args.homework == 'all' else [args.homework]
for name in names:
    src = ROOT / 'sources/github/homework_fall2023' / name
    dst = ROOT / 'assignments' / name
    if dst.exists():
        print(f'KEEP {dst.relative_to(ROOT)} (already exists)')
    else:
        shutil.copytree(src, dst)
        print(f'CREATED {dst.relative_to(ROOT)}')
