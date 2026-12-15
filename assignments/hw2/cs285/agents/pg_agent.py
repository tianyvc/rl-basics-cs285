from typing import Optional, Sequence
import numpy as np
import torch

from cs285.networks.policies import MLPPolicyPG
from cs285.networks.critics import ValueCritic
from cs285.infrastructure import pytorch_util as ptu
from torch import nn


class PGAgent(nn.Module):
    def __init__(
        self,
        ob_dim: int,
        ac_dim: int,
        discrete: bool,
        n_layers: int,
        layer_size: int,
        gamma: float,
        learning_rate: float,
        use_baseline: bool,
        use_reward_to_go: bool,
        baseline_learning_rate: Optional[float],
        baseline_gradient_steps: Optional[int],
        gae_lambda: Optional[float],
        normalize_advantages: bool,
    ):
        super().__init__()

        # create the actor (policy) network
        self.actor = MLPPolicyPG(
            ac_dim, ob_dim, discrete, n_layers, layer_size, learning_rate
        )

        # create the critic (baseline) network, if needed
        if use_baseline:
            self.critic = ValueCritic(
                ob_dim, n_layers, layer_size, baseline_learning_rate
            )
            self.baseline_gradient_steps = baseline_gradient_steps
        else:
            self.critic = None

        # other agent parameters
        self.gamma = gamma
        self.use_reward_to_go = use_reward_to_go
        self.gae_lambda = gae_lambda
        self.normalize_advantages = normalize_advantages

    def update(
        self,
        obs: Sequence[np.ndarray],
        actions: Sequence[np.ndarray],
        rewards: Sequence[np.ndarray],
        terminals: Sequence[np.ndarray],
    ) -> dict:
        """The train step for PG involves updating its actor using the given observations/actions and the calculated
        qvals/advantages that come from the seen rewards.

        Each input is a list of NumPy arrays, where each array corresponds to a single trajectory. The batch size is the
        total number of samples across all trajectories (i.e. the sum of the lengths of all the arrays).
        """

        q_values = self._calculate_q_vals(rewards)
        obs = np.concatenate(obs).astype(np.float32)
        actions = np.concatenate(actions)
        rewards = np.concatenate(rewards).astype(np.float32)
        terminals = np.concatenate(terminals).astype(np.float32)
        q_values = np.concatenate(q_values).astype(np.float32)
        assert len(obs) == len(actions) == len(rewards) == len(terminals) == len(q_values)
        advantages = self._estimate_advantage(obs, rewards, q_values, terminals)
        info = self.actor.update(obs, actions, advantages)
        if self.critic is not None:
            for _ in range(self.baseline_gradient_steps):
                critic_info = self.critic.update(obs, q_values)
                info.update(critic_info)
        return info

    def _calculate_q_vals(self, rewards: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        """Monte Carlo estimation of the Q function."""

        fn = (self._discounted_reward_to_go if self.use_reward_to_go else self._discounted_return)
        return [fn(r) for r in rewards]

    def _estimate_advantage(
        self,
        obs: np.ndarray,
        rewards: np.ndarray,
        q_values: np.ndarray,
        terminals: np.ndarray,
    ) -> np.ndarray:
        """Computes advantages by (possibly) subtracting a value baseline from the estimated Q-values.

        Operates on flat 1D NumPy arrays.
        """
        if self.critic is None:
            advantages = np.asarray(q_values, dtype=np.float32).copy()
        else:
            with torch.no_grad():
                values = ptu.to_numpy(self.critic(ptu.from_numpy(obs)))
            assert values.shape == q_values.shape
            if self.gae_lambda is None:
                advantages = q_values - values
            else:
                advantages = np.zeros_like(q_values, dtype=np.float32)
                carry = 0.0
                for i in reversed(range(len(rewards))):
                    continuation = 1.0 - float(terminals[i])
                    next_value = values[i+1] if i+1 < len(values) else 0.0
                    delta = rewards[i] + self.gamma*continuation*next_value - values[i]
                    carry = delta + self.gamma*self.gae_lambda*continuation*carry
                    advantages[i] = carry
        if self.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages

    def _discounted_return(self, rewards: Sequence[float]) -> Sequence[float]:
        """
        Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns
        a list where each index t contains sum_{t'=0}^T gamma^t' r_{t'}

        Note that all entries of the output list should be the exact same because each sum is from 0 to T (and doesn't
        involve t)!
        """
        rtg = self._discounted_reward_to_go(rewards)
        discounted_return = np.full(len(rtg), rtg[0], dtype=np.float32)
        return discounted_return


    def _discounted_reward_to_go(self, rewards: Sequence[float]) -> Sequence[float]:
        """
        Helper function which takes a list of rewards {r_0, r_1, ..., r_t', ... r_T} and returns a list where the entry
        in each index t' is sum_{t'=t}^T gamma^(t'-t) * r_{t'}.
        """
        rewards = np.asarray(rewards, dtype=np.float32)
        out = np.zeros_like(rewards)
        running = 0.0
        for t in reversed(range(len(rewards))):
            running = float(rewards[t]) + self.gamma * running
            out[t] = running
        return out
