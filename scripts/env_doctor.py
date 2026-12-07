#!/usr/bin/env python3
"""Run with the intended homework interpreter; no training or rendering required."""
import importlib.metadata
import sys
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mujoco', action='store_true')
args = parser.parse_args()
print('Interpreter:', sys.executable, sys.version)
for package in ['numpy', 'torch', 'gym', 'mujoco', 'tensorboard', 'protobuf']:
    try:
        print(package, importlib.metadata.version(package))
    except importlib.metadata.PackageNotFoundError:
        print(package, 'MISSING')
import numpy as np
import torch
import gym

assert np.__version__.startswith('1.'), 'Original homework uses NumPy 1.x'
x = torch.ones(4, requires_grad=True)
(x.square().sum()).backward()
assert torch.allclose(x.grad, torch.full((4,), 2.))
print('Autograd: OK; CUDA available:', torch.cuda.is_available())
for name in ['CartPole-v1'] + (['Ant-v4'] if args.mujoco else []):
    env = gym.make(name)
    try:
        env.action_space.seed(0)
        observation = env.reset(seed=0)
        result = env.step(env.action_space.sample())
        print(name, 'reset:', type(observation).__name__, 'step tuple length:', len(result))
        assert len(result) == 4, 'Original code expects Gym 0.25 legacy four-item step'
    finally:
        env.close()
print('Environment smoke check: OK')
