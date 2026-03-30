"""
Модуль 4: Планирование (Planning / Imagination)
===============================================
Model Predictive Control (MPC) через выученную модель мира.
Муха буквально "думает наперёд" — прокручивает варианты в голове.

Алгоритм:
1. Берёт текущее latent state
2. Пробует N разных последовательностей действий (horizon = 15 шагов)
3. Для каждой — прогоняет через world model (без реального мира!)
4. Считает суммарную предсказанную награду
5. Выбирает лучший план

Количество траекторий: 64-256
Горизонт планирования: 15 шагов
"""

import torch
import torch.nn as nn
from typing import Tuple, List, Optional

from .config import PlanningConfig, cfg
from .world_model import WorldModel, RSSMState


class PlanningModule(nn.Module):
    """
    Планировщик через воображаемые rollout'ы в world model.
    Реализует CEM (Cross-Entropy Method) для оптимизации плана.
    """

    def __init__(self, world_model: WorldModel, config: PlanningConfig = None):
        super().__init__()
        self.world_model = world_model
        self.config = config or cfg.planning

        action_dim = cfg.world_model.action_dim

        # Мягкая политика для начального сэмплирования действий
        self._action_dim = action_dim

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @torch.no_grad()
    def plan(
        self,
        initial_state: RSSMState,
        device: torch.device,
    ) -> Tuple[torch.Tensor, List[float]]:
        """
        Планирует последовательность действий из текущего состояния.

        Аргументы:
            initial_state: текущее latent состояние мухи
            device: устройство для вычислений

        Возвращает:
            best_action: [action_dim] — лучшее первое действие
            trajectory_rewards: список наград для N лучших траекторий
        """
        c = self.config
        N = c.num_trajectories
        H = c.horizon
        temperature = c.temperature
        action_dim = self.action_dim

        # Сэмплируем случайные траектории действий [N, H, action_dim]
        actions = torch.randn(N, H, action_dim, device=device) * temperature
        actions = torch.tanh(actions)  # нормализуем в [-1, 1]

        # Раскатываем начальное состояние на N траекторий
        state = RSSMState(
            deter=initial_state.deter.expand(N, -1).contiguous(),
            stoch=initial_state.stoch.expand(N, -1).contiguous(),
        )

        # Считаем суммарные награды для каждой траектории
        total_rewards = torch.zeros(N, device=device)
        discount = 1.0

        for t in range(H):
            action_t = actions[:, t, :]  # [N, action_dim]
            state, latent = self.world_model.imagine(state, action_t)

            # Предсказываем награду
            predicted_reward = self.world_model.predict_reward(latent)  # [N]
            predicted_continue = self.world_model.predict_continue(latent)  # [N]

            total_rewards += discount * predicted_reward
            discount *= c.discount * predicted_continue.mean().item()

        # Выбираем top-k траекторий
        top_k = min(c.top_k, N)
        top_indices = total_rewards.topk(top_k).indices

        # Лучшее первое действие — среднее по top-k траекториям
        best_action = actions[top_indices, 0, :].mean(dim=0)  # [action_dim]

        top_rewards = total_rewards[top_indices].cpu().tolist()

        return best_action, top_rewards

    @torch.no_grad()
    def imagine_rollout(
        self,
        initial_state: RSSMState,
        actor_fn,
        horizon: int,
        device: torch.device,
    ) -> dict:
        """
        Воображаемый rollout для обучения Actor-Critic.

        Аргументы:
            initial_state: начальное состояние [B, ...]
            actor_fn: функция actor(latent) -> action
            horizon: горизонт rollout
            device: устройство

        Возвращает словарь с:
            latents: [H, B, latent_dim]
            actions: [H, B, action_dim]
            rewards: [H, B]
            continues: [H, B]
        """
        latents = []
        actions = []
        rewards = []
        continues = []

        state = initial_state

        for t in range(horizon):
            latent = self.world_model.get_latent(state)
            action = actor_fn(latent)

            # Воображаемый шаг
            state, new_latent = self.world_model.imagine(state, action)

            pred_reward = self.world_model.predict_reward(new_latent)
            pred_continue = self.world_model.predict_continue(new_latent)

            latents.append(new_latent)
            actions.append(action)
            rewards.append(pred_reward)
            continues.append(pred_continue)

        return {
            'latents': torch.stack(latents, dim=0),    # [H, B, latent_dim]
            'actions': torch.stack(actions, dim=0),    # [H, B, action_dim]
            'rewards': torch.stack(rewards, dim=0),    # [H, B]
            'continues': torch.stack(continues, dim=0), # [H, B]
        }
