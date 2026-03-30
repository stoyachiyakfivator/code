"""
Модуль 1: Восприятие (Perception / Encoder)
==========================================
Превращает сырые сенсорные данные мухи в компактный latent embedding.
Это "глаза и чувства" мухи — сжимает мир в понятное представление.

Входы:
- Лучи raycasting (расстояние + тип объекта)
- Проприоцепция (углы суставов, скорости)
- Внутреннее состояние (энергия, голод, безопасность)

Выход: latent embedding размерностью embed_dim
"""

import torch
import torch.nn as nn
from typing import Tuple

from .config import PerceptionConfig, cfg


class PerceptionEncoder(nn.Module):
    """
    CNN-подобный энкодер, сжимающий сенсорные данные в embedding.
    Использует несколько Linear слоёв + LayerNorm + GELU активацию.
    """

    def __init__(self, config: PerceptionConfig = None):
        super().__init__()
        self.config = config or cfg.perception

        input_dim = self.config.input_dim
        hidden_dims = self.config.hidden_dims
        embed_dim = self.config.embed_dim

        # Строим encoder как последовательность Linear + LayerNorm + GELU
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            ])
            prev_dim = hidden_dim

        # Финальный слой проекции в embedding
        layers.append(nn.Linear(prev_dim, embed_dim))
        layers.append(nn.LayerNorm(embed_dim))

        self.encoder = nn.Sequential(*layers)

    def forward(
        self,
        rays: torch.Tensor,
        proprioception: torch.Tensor,
        internal_state: torch.Tensor,
    ) -> torch.Tensor:
        """
        Кодирует сенсорные данные в embedding.

        Аргументы:
            rays: [B, ray_count, ray_features] или [B, ray_count * ray_features]
            proprioception: [B, proprio_dim]
            internal_state: [B, internal_dim]

        Возвращает:
            embedding: [B, embed_dim]
        """
        # Плющим лучи если они двумерные
        if rays.dim() == 3:
            rays = rays.flatten(start_dim=1)

        # Конкатенируем все входы
        x = torch.cat([rays, proprioception, internal_state], dim=-1)

        return self.encoder(x)

    def encode_observation(self, obs_dict: dict) -> torch.Tensor:
        """
        Удобный метод для кодирования словаря наблюдений.

        obs_dict должен содержать ключи: 'rays', 'proprioception', 'internal_state'
        """
        rays = obs_dict['rays']
        proprio = obs_dict['proprioception']
        internal = obs_dict['internal_state']

        # Добавляем batch dimension если нужно
        if rays.dim() == 1 or (rays.dim() == 2 and rays.shape[0] == self.config.ray_count):
            rays = rays.unsqueeze(0)
        if proprio.dim() == 1:
            proprio = proprio.unsqueeze(0)
        if internal.dim() == 1:
            internal = internal.unsqueeze(0)

        return self.forward(rays, proprio, internal)
