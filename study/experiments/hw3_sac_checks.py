import torch
from cs285.networks.mlp_policy import MLPPolicy
from cs285.networks.state_action_value_critic import StateActionCritic
actor = MLPPolicy(2, 3, False, 2, 32, use_tanh=True, state_dependent_std=True)
critic = StateActionCritic(3, 2, 2, 32)
obs = torch.zeros(4, 3)
dist = actor(obs)
action = dist.rsample()
assert action.shape == (4, 2)
assert dist.log_prob(action).shape == (4,)
loss = -critic(obs, action).mean()
loss.backward()
assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters())