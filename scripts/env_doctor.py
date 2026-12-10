#!/usr/bin/env python3
"""Check the existing environment and homework-specific paths without filling any assignment TODO."""
import argparse
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--homework', type=int, choices=range(1, 6))
    parser.add_argument('--mujoco', action='store_true')
    parser.add_argument('--box2d', action='store_true')
    parser.add_argument('--all', action='store_true', help='Check all stages in separate processes and aggregate one report')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.all:
        runs = {}
        cases = [('mujoco', ['--mujoco']), ('box2d', ['--box2d'])]
        cases += [(f'hw{n}', ['--homework', str(n)]) for n in range(1, 6)]
        with tempfile.TemporaryDirectory(prefix='cs285-doctor-') as temporary:
            for name, flags in cases:
                output = Path(temporary) / f'{name}.json'
                command = [sys.executable, str(Path(__file__).resolve()), *flags, '--output', str(output)]
                process = subprocess.run(command, capture_output=True, text=True)
                if output.exists():
                    runs[name] = json.loads(output.read_text())
                    runs[name]['diagnostics'] = process.stderr.strip()
                else:
                    runs[name] = dict(passed=False, error=process.stderr[-4000:])
                print(name, 'OK' if process.returncode == 0 and runs[name].get('passed') else 'FAILED')
        report = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), interpreter=sys.executable,
                      packages=runs['box2d'].get('packages', {}), runs=runs,
                      passed=all(x.get('passed', False) for x in runs.values()),
                      scope='All-stage dependency, tensor and environment smoke checks; not official TODO or training verification.')
        if args.output:
            output = args.output if args.output.is_absolute() else ROOT / args.output
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        return not report['passed']
    report = dict(checked_at_utc=datetime.now(timezone.utc).isoformat(), interpreter=sys.executable,
                  python=sys.version, checks=[], packages={}, scope='Dependencies, tensors, env steps, logger, expert and supplied networks only; no student TODO implementation or learning-performance claim.')
    for name in ['numpy', 'torch', 'torchvision', 'gym', 'mujoco', 'tensorboardX', 'tensorboard',
                 'matplotlib', 'protobuf', 'opencv-python-headless', 'pygame', 'Box2D', 'PyYAML']:
        try:
            report['packages'][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            report['packages'][name] = None

    def check(name, operation):
        try:
            detail = operation()
            report['checks'].append(dict(name=name, status='ok', detail=detail))
            print('OK', name, detail)
        except Exception as exc:
            report['checks'].append(dict(name=name, status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()))
            print('FAILED', name, type(exc).__name__, str(exc))

    def tensor_check():
        import numpy as np
        import torch
        # Match run_homework's process-local Gym compatibility adapter.
        if 'bool8' not in np.__dict__:
            np.bool8 = np.bool_
        x = torch.ones(4, requires_grad=True)
        x.square().sum().backward()
        assert torch.equal(x.grad, torch.full((4,), 2.))
        a = np.ones((2, 3), dtype=np.float32)
        assert np.array_equal(torch.from_numpy(a).numpy(), a)
        dist = torch.distributions.Independent(torch.distributions.Normal(torch.zeros(2, 3), torch.ones(2, 3)), 1)
        assert dist.log_prob(dist.rsample()).shape == (2,)
        return dict(numpy=np.__version__, torch=torch.__version__, cuda=torch.cuda.is_available())

    def env_check(name):
        import gym
        import numpy as np
        env = gym.make(name)
        try:
            # Pointmass legacy reset accepts seed but no options; use its own seed hook.
            if name.startswith('Pointmass'):
                np.random.seed(0)
                obs = env.reset()
            else:
                obs = env.reset(seed=0)
            env.action_space.seed(0)
            assert not isinstance(obs, tuple), 'Expected legacy reset observation'
            for _ in range(5):
                result = env.step(env.action_space.sample())
                assert len(result) == 4, 'Expected legacy four-item step'
                obs, reward, done, info = result
                assert np.isfinite(obs).all() and np.isfinite(reward)
                if done:
                    obs = env.reset()
            return dict(observation_shape=list(np.asarray(obs).shape), action_space=str(env.action_space), steps=5)
        finally:
            env.close()

    def logger_check():
        from tensorboardX import SummaryWriter
        with tempfile.TemporaryDirectory(prefix='cs285-log-') as directory:
            writer = SummaryWriter(directory)
            writer.add_scalar('doctor/value', 1.0, 0)
            writer.close()
            files = list(Path(directory).glob('events*'))
            assert files and files[0].stat().st_size > 0
            return 'TensorBoard event written; temporary output removed'

    check('tensor_and_numpy_bridge', tensor_check)
    check('CartPole-v0', lambda: env_check('CartPole-v0'))
    check('Pendulum-v1', lambda: env_check('Pendulum-v1'))
    check('tensorboardX_event_writer', logger_check)
    if args.mujoco:
        for name in ['Ant-v4', 'HalfCheetah-v4', 'Hopper-v4', 'Walker2d-v4', 'InvertedPendulum-v4', 'Humanoid-v4']:
            check(name, lambda name=name: env_check(name))
    if args.box2d:
        check('LunarLander-v2', lambda: env_check('LunarLander-v2'))
    if args.homework:
        from run_homework import activate_homework
        directory = activate_homework(args.homework)

        def import_check():
            import cs285
            from cs285.infrastructure import pytorch_util as ptu
            from cs285.infrastructure import utils
            ptu.init_gpu(use_gpu=False)
            assert Path(list(cs285.__path__)[0]).resolve() == directory / 'cs285'
            return str(list(cs285.__path__)[0])
        check('homework_import_path', import_check)
        if args.homework == 1:
            def expert_check():
                import gym
                import numpy as np
                import pickle
                from cs285.policies.loaded_gaussian_policy import LoadedGaussianPolicy
                expert = LoadedGaussianPolicy('cs285/policies/experts/Ant.pkl')
                with open('cs285/expert_data/expert_data_Ant-v4.pkl', 'rb') as handle:
                    paths = pickle.load(handle)
                obs = paths[0]['observation'][:4]
                actions = expert.get_action(obs)
                assert actions.shape == paths[0]['action'][:4].shape and np.isfinite(actions).all()
                return dict(trajectories=len(paths), batch_action_shape=list(actions.shape))
            check('HW1_expert_and_demonstrations', expert_check)
        elif args.homework == 3:
            def sac_network_check():
                import torch
                from cs285.networks.mlp_policy import MLPPolicy
                from cs285.networks.state_action_value_critic import StateActionCritic
                actor = MLPPolicy(2, 3, False, 2, 16, use_tanh=True, state_dependent_std=True)
                critic = StateActionCritic(3, 2, 2, 16)
                obs = torch.ones(4, 3)
                dist = actor(obs)
                action = dist.rsample()
                assert action.shape == (4, 2) and dist.log_prob(action).shape == (4,)
                loss = -critic(obs, action).mean()
                loss.backward()
                assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters())
                return 'Supplied tanh distribution, log_prob, critic and action-path autograd passed'
            check('HW3_supplied_networks', sac_network_check)
        elif args.homework == 4:
            def import_model():
                from cs285.agents.model_based_agent import ModelBasedAgent
                from cs285.envs import register_envs
                register_envs()
                return 'Model module imports; CEM TODO still unimplemented'
            check('HW4_model_module', import_model)
            for name in ['obstacles-cs285-v0', 'reacher-cs285-v0', 'cheetah-cs285-v0']:
                check(name, lambda name=name: env_check(name))
        elif args.homework == 5:
            def register():
                import cs285.envs
                return 'Pointmass registration imported'
            check('HW5_registration', register)
            for name in ['PointmassEasy-v0', 'PointmassMedium-v0', 'PointmassHard-v0']:
                check(name, lambda name=name: env_check(name))
    process = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True)
    report['checks'].append(dict(name='pip_check', status='ok' if process.returncode == 0 else 'failed', detail=(process.stdout + process.stderr).strip()))
    report['passed'] = all(x['status'] == 'ok' for x in report['checks'])
    if args.output:
        output = args.output if args.output.is_absolute() else ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print('PASSED' if report['passed'] else 'FAILED', len(report['checks']), 'checks')
    return not report['passed']


if __name__ == '__main__':
    raise SystemExit(main())
