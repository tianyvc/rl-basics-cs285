from typing import Sequence, Callable, Tuple, Optional

import torch
from torch import nn

import numpy as np

import cs285.infrastructure.pytorch_util as ptu


class DQNAgent(nn.Module):
    def __init__(
        self,
        observation_shape: Sequence[int],
        num_actions: int,
        make_critic: Callable[[Tuple[int, ...], int], nn.Module],
        make_optimizer: Callable[[torch.nn.ParameterList], torch.optim.Optimizer],
        make_lr_schedule: Callable[
            [torch.optim.Optimizer], torch.optim.lr_scheduler._LRScheduler
        ],
        discount: float,
        target_update_period: int,
        use_double_q: bool = False,
        clip_grad_norm: Optional[float] = None,
    ):
        super().__init__()

        self.critic = make_critic(observation_shape, num_actions)
        self.target_critic = make_critic(observation_shape, num_actions)
        self.critic_optimizer = make_optimizer(self.critic.parameters())
        self.lr_scheduler = make_lr_schedule(self.critic_optimizer)

        self.observation_shape = observation_shape
        self.num_actions = num_actions
        self.discount = discount
        self.target_update_period = target_update_period
        self.clip_grad_norm = clip_grad_norm
        self.use_double_q = use_double_q

        self.critic_loss = nn.MSELoss()

        self.update_target_critic()

    @torch.no_grad()
    def get_action(self, observation: np.ndarray, epsilon: float = 0.02) -> int:
        """
        Used for evaluation.
        """
        if np.random.random() < epsilon:
            return int(np.random.randint(self.num_actions))
        obs = ptu.from_numpy(np.asarray(observation))[None]
        return int(self.critic(obs).argmax(dim=-1).item())

    def update_critic(self, obs, action, reward, next_obs, done):
        with torch.no_grad():
            next_qa = self.target_critic(next_obs)
            selecting_qa = self.critic(next_obs) if self.use_double_q else next_qa
            next_action = selecting_qa.argmax(dim=-1)
            next_q = next_qa.gather(1, next_action[:, None]).squeeze(1)
            target = reward + self.discount*(1.0-done.float())*next_q
        qa = self.critic(obs)
        q = qa.gather(1, action.long()[:, None]).squeeze(1)
        assert q.shape == target.shape == reward.shape
        loss = self.critic_loss(q, target)
        self.critic_optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.clip_grad_norm or float('inf'))
        self.critic_optimizer.step()
        self.lr_scheduler.step()
        return dict(critic_loss=loss.item(), q_values=q.mean().item(),
                    target_values=target.mean().item(), grad_norm=grad_norm.item())

    def update_target_critic(self):
        self.target_critic.load_state_dict(self.critic.state_dict())

    def update(self, obs, action, reward, next_obs, done, step):
        stats = self.update_critic(obs, action, reward, next_obs, done)
        if step % self.target_update_period == 0:
            self.update_target_critic()
        return stats
