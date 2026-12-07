#!/usr/bin/env python3
"""A dependency-free bridge from tabular RL mathematics to experiment records."""
import argparse
import json
import random
from pathlib import Path


def step(state, action):
    nxt = min(4, state + 1) if action else max(0, state - 1)
    return nxt, float(nxt == 4), nxt == 4


def run(seed, episodes):
    rng = random.Random(seed)
    q = [[0.0, 0.0] for _ in range(5)]
    gamma, alpha, envsteps = .95, .2, 0
    for episode in range(episodes):
        state = 0
        epsilon = max(.05, 1 - episode / max(1, episodes * .7))
        for t in range(20):
            greedy = max(range(2), key=lambda a: (q[state][a], a))
            action = rng.randrange(2) if rng.random() < epsilon else greedy
            nxt, reward, terminated = step(state, action)
            # The time limit ends collection, but is not an MDP terminal state.
            target = reward + gamma * (not terminated) * max(q[nxt])
            q[state][action] += alpha * (target - q[state][action])
            state = nxt
            envsteps += 1
            if terminated:
                break
    state, result, actions = 0, 0, []
    for _ in range(20):
        action = max(range(2), key=lambda a: (q[state][a], a))
        state, reward, terminated = step(state, action)
        result += reward
        actions.append(action)
        if terminated:
            break
    exact = gamma ** 3
    return dict(seed=seed, train_envsteps=envsteps, eval_return=result,
                eval_actions=actions, q_start=q[0], optimal_start_value=exact,
                absolute_error=abs(max(q[0]) - exact))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=400)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--output', type=Path, default=Path('study/experiments/bootcamp.json'))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    results = [run(seed, args.episodes) for seed in args.seeds]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + '\n')
    for result in results:
        print(json.dumps(result))
    return 0 if all(r['eval_return'] == 1 and r['absolute_error'] < .02 for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
