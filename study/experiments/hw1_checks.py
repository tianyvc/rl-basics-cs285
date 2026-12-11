import numpy as np
import torch
from cs285.policies.MLP_policy import MLPPolicySL
from cs285.infrastructure.utils import sample_trajectory
np.random.seed(0)
torch.manual_seed(0)
policy = MLPPolicySL(ac_dim=2, ob_dim=3, n_layers=1, size=32,
                     learning_rate=1e-2)
x = np.random.uniform(-1, 1, (32, 3)).astype(np.float32)
y = np.stack([x[:, 0] + .3*x[:, 1], -x[:, 2]], axis=1)
assert policy.get_action(x[0]).shape == (1, 2)
assert policy.get_action(x).shape == (32, 2)
with torch.no_grad():
    before = ((policy(ptu.from_numpy(x)) - ptu.from_numpy(y))**2).mean().item()
for _ in range(300):
    info = policy.update(x, y)
with torch.no_grad():
    after = ((policy(ptu.from_numpy(x)) - ptu.from_numpy(y))**2).mean().item()
assert np.isfinite(after) and after < before * .2, (before, after)
assert all(p.grad is None or torch.isfinite(p.grad).all()
           for p in policy.parameters())
print('固定批 MSE:', before, '->', after)


class ThreeStepEnv:
    def reset(self):
        self.t = 0
        return np.array([0.], dtype=np.float32)
    def step(self, action):
        self.t += 1
        return np.array([self.t], dtype=np.float32), 1., self.t == 3, {}
class ZeroPolicy:
    def get_action(self, obs):
        return np.zeros((1, 1), dtype=np.float32)
for limit, expected in [(10, 3), (2, 2)]:
    path = sample_trajectory(ThreeStepEnv(), ZeroPolicy(), limit)
    assert len(path['reward']) == expected
    np.testing.assert_array_equal(path['terminal'], [0.]*(expected-1)+[1.])
    np.testing.assert_array_equal(path['observation'][1:],
                                  path['next_observation'][:-1])
print('采样边界通过')