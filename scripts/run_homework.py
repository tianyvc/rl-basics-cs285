#!/usr/bin/env python3
"""Run exactly one homework package in the existing environment, without editable installs."""
import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNNERS = {
    'hw1': 'run_hw1.py', 'hw2': 'run_hw2.py',
    'dqn': 'run_hw3_dqn.py', 'sac': 'run_hw3_sac.py', 'hw4': 'run_hw4.py',
    'explore': 'run_hw5_explore.py', 'offline': 'run_hw5_offline.py',
    'finetune': 'run_hw5_finetune.py',
}
HOMEWORK = {'hw1': 1, 'hw2': 2, 'dqn': 3, 'sac': 3, 'hw4': 4, 'explore': 5, 'offline': 5, 'finetune': 5}


def activate_homework(number):
    """Select one namespace package and apply a process-local NumPy compatibility alias."""
    import numpy as np
    # Gym 0.25's passive checker references the removed alias. Preserve the checker.
    if 'bool8' not in np.__dict__:
        np.bool8 = np.bool_
    directory = ROOT / 'assignments' / f'hw{number}'
    sys.path[:0] = [str(directory), str(directory / 'cs285/scripts')]
    os.chdir(directory)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runner', choices=RUNNERS)
    parser.add_argument('runner_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    activate_homework(HOMEWORK[args.runner])
    script = Path('cs285/scripts') / RUNNERS[args.runner]
    remainder = args.runner_args
    if remainder[:1] == ['--']:
        remainder = remainder[1:]
    sys.argv = [str(script), *remainder]
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
