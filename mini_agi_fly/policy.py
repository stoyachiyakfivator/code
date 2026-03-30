"""
Модуль 5: Контроллер / Политика (Actor-Critic Policy)
=====================================================
Actor-Critic, обучается в воображении через world model rollouts.
Это "мышцы" мухи — принимает решения о действиях.

Actor: выбирает действие из latent state
- Выход: mean + std для каждого действия (Gaussian policy)
- Действия: углы суставов (12) + поворот тела (1) = 13 outputs

Critic: оценивает ценность latent state
- Использует lambda-returns через воображаемые rollouts

Обучение в воображении:
- Генерирует траектории через world model
- Actor максимизирует предсказанную ценность
- Critic минимизирует ошибку предсказания value
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Dict, Optional

from .config import PolicyConfig, cfg


class Actor(nn.Module):
    """
    Actor — выбирает действия из latent состояния.
    Gaussian policy: предсказывает mean и std для каждого действия.
    """

    def __init__(self, latent_dim: int, config: PolicyConfig = None):
        super().__init__()
        self.config = config or cfg.policy
        c = self.config

        self.net = nn.Sequential(
            nn.Linear(latent_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
        )

        # Выходы: mean и log_std для каждого действия
        self.mean_head = nn.Linear(c.hidden_dim, c.action_dim)
        self.log_std_head = nn.Linear(c.hidden_dim, c.action_dim)

    def forward(self, latent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Аргументы:
            latent: [B, latent_dim]

        Возвращает:
            mean: [B, action_dim]
            std: [B, action_dim]
        """
        c = self.config
        features = self.net(latent)

        mean = self.mean_head(features)
        log_std = self.log_std_head(features)
        log_std = torch.clamp(log_std, c.log_std_min, c.log_std_max)
        std = torch.exp(log_std)

        return mean, std

    def get_action(
        self,
        latent: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Сэмплирует действие.

        Возвращает:
            action: [B, action_dim] — действие в [-1, 1] через tanh
            log_prob: [B] — логарифм вероятности
        """
        mean, std = self.forward(latent)
        dist = Normal(mean, std)

        if deterministic:
            raw_action = mean
        else:
            raw_action = dist.rsample()  # reparameterization trick

        # Через tanh нормализуем в [-1, 1]
        action = torch.tanh(raw_action)

        # Вычисляем log_prob с учётом tanh squashing
        log_prob = dist.log_prob(raw_action)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1)

        return action, log_prob

    def entropy(self, latent: torch.Tensor) -> torch.Tensor:
        """Вычисляет энтропию политики для регуляризации."""
        _, std = self.forward(latent)
        dist = Normal(torch.zeros_like(std), std)
        return dist.entropy().sum(dim=-1).mean()


class Critic(nn.Module):
    """
    Critic — оценивает ценность latent состояния.
    Использует два независимых Q-network для стабильности (Double Q-learning).
    """

    def __init__(self, latent_dim: int, config: PolicyConfig = None):
        super().__init__()
        self.config = config or cfg.policy
        c = self.config

        # Создаём num_critics независимых критиков
        self.critics = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, c.hidden_dim),
                nn.LayerNorm(c.hidden_dim),
                nn.GELU(),
                nn.Linear(c.hidden_dim, c.hidden_dim),
                nn.LayerNorm(c.hidden_dim),
                nn.GELU(),
                nn.Linear(c.hidden_dim, 1),
            )
            for _ in range(c.num_critics)
        ])

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Возвращает минимальное значение по всем критикам (pessimistic estimate).

        Аргументы:
            latent: [B, latent_dim]

        Возвращает:
            value: [B] — оценка ценности состояния
        """
        values = [critic(latent).squeeze(-1) for critic in self.critics]
        return torch.stack(values, dim=0).min(dim=0).values

    def all_values(self, latent: torch.Tensor) -> torch.Tensor:
        """Возвращает значения всех критиков [num_critics, B]."""
        values = [critic(latent).squeeze(-1) for critic in self.critics]
        return torch.stack(values, dim=0)


class ActorCriticPolicy(nn.Module):
    """
    Полная Actor-Critic политика.
    Обучается в воображении через world model rollouts.
    """

    def __init__(self, latent_dim: int, config: PolicyConfig = None):
        super().__init__()
        self.config = config or cfg.policy
        self.latent_dim = latent_dim

        self.actor = Actor(latent_dim, config)
        self.critic = Critic(latent_dim, config)

        # Целевой критик для стабильного обучения (target network)
        self.target_critic = Critic(latent_dim, config)
        self._update_target(tau=1.0)  # начальная полная синхронизация

    def _update_target(self, tau: float = 0.02):
        """Мягкое обновление целевого критика."""
        for param, target_param in zip(
            self.critic.parameters(), self.target_critic.parameters()
        ):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    def get_action(
        self,
        latent: torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Выбирает действие из latent состояния."""
        action, _ = self.actor.get_action(latent, deterministic)
        return action

    def compute_lambda_returns(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        continues: torch.Tensor,
    ) -> torch.Tensor:
        """
        Вычисляет lambda-returns для обучения critic.
        Балансирует между TD и MC оценками через lambda.

        Аргументы:
            rewards: [H, B] — предсказанные награды
            values: [H+1, B] — предсказанные ценности
            continues: [H, B] — вероятности продолжения

        Возвращает:
            lambda_returns: [H, B]
        """
        c = self.config
        H = rewards.shape[0]

        lambda_returns = torch.zeros_like(rewards)
        last_return = values[-1]  # bootstrap с последнего состояния

        for t in reversed(range(H)):
            td_target = rewards[t] + c.discount * continues[t] * values[t + 1]
            last_return = td_target + c.discount * continues[t] * c.lambda_return * (
                last_return - values[t + 1]
            )
            lambda_returns[t] = last_return

        return lambda_returns

    def compute_actor_loss(
        self,
        latents: torch.Tensor,
        lambda_returns: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Вычисляет loss для actor.
        Максимизирует предсказанную ценность + энтропийная регуляризация.
        """
        c = self.config

        # Actor loss: минимизируем отрицательную предсказанную ценность
        # (т.е. максимизируем ценность)
        actions, log_probs = self.actor.get_action(latents.detach())
        values = self.critic(latents.detach())

        # Policy gradient через lambda-returns (нормализованные)
        returns_normalized = (lambda_returns - lambda_returns.mean()) / (
            lambda_returns.std() + 1e-8
        )

        actor_loss = -returns_normalized.detach().mean()
        entropy_loss = -c.entropy_coef * log_probs.mean()

        total = actor_loss + entropy_loss

        return {
            'total': total,
            'actor': actor_loss,
            'entropy': entropy_loss,
        }

    def compute_critic_loss(
        self,
        latents: torch.Tensor,
        lambda_returns: torch.Tensor,
    ) -> torch.Tensor:
        """
        Вычисляет loss для critic (регрессия на lambda-returns).
        """
        # Предсказания всех критиков
        all_values = self.critic.all_values(latents.detach())  # [num_critics, H*B]
        target = lambda_returns.detach()

        critic_loss = sum(
            F.mse_loss(all_values[i], target)
            for i in range(all_values.shape[0])
        )
        return critic_loss
