"""
Модуль 3: Мотивация (Intrinsic Motivation)
==========================================
Система внутренних состояний и мотивации мухи.
НЕ просто reward = еда! Муха имеет собственные внутренние цели.

Внутренние состояния-драйвы:
- hunger (голод) — растёт со временем, уменьшается при еде
- safety (безопасность) — снижается при вреде
- curiosity (любопытство) — мотивация исследовать новое

Система наград:
- Extrinsic: еда (+), яд (-)
- Novelty: prediction error из world model
- Homeostatic: поддержание внутренних норм
"""

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple

from .config import MotivationConfig, cfg


@dataclass
class InternalState:
    """Внутреннее состояние мухи."""
    hunger: float = 0.0       # голод [0, 10] — выше = голоднее
    safety: float = 1.0       # безопасность [0, 1] — ниже = опаснее
    curiosity: float = 0.5    # уровень любопытства [0, 1]
    energy: float = 50.0      # текущая энергия

    def to_tensor(self, device: torch.device = None) -> torch.Tensor:
        """Конвертирует в tensor для нейросети."""
        t = torch.tensor(
            [self.energy / 100.0, self.hunger / 10.0, self.safety],
            dtype=torch.float32
        )
        if device:
            t = t.to(device)
        return t


class MotivationSystem:
    """
    Система мотивации мухи.
    Управляет внутренними состояниями и вычисляет составные награды.
    """

    def __init__(self, config: MotivationConfig = None):
        self.config = config or cfg.motivation
        self.state = InternalState()

        # История prediction error для вычисления новизны
        self._pred_error_baseline = 0.0
        self._pred_error_ema = 0.99  # exponential moving average

        # Накопленное любопытство (уменьшается при повторных посещениях)
        self._curiosity_reward_history = []

    def reset(self):
        """Сброс внутренних состояний в начале эпизода."""
        self.state = InternalState()
        self._pred_error_baseline = 0.0

    def step(self, events: Dict) -> Tuple[float, Dict[str, float]]:
        """
        Обновляет внутренние состояния и вычисляет награду за шаг.

        Аргументы:
            events: словарь событий с ключами:
                'ate_food': bool — съела еду
                'ate_poison': bool — съела яд
                'extrinsic_reward': float — внешняя награда
                'prediction_error': float — ошибка world model
                'alive': bool

        Возвращает:
            total_reward: суммарная награда
            reward_components: компоненты наград для дебага
        """
        c = self.config
        events.setdefault('ate_food', False)
        events.setdefault('ate_poison', False)
        events.setdefault('extrinsic_reward', 0.0)
        events.setdefault('prediction_error', 0.0)
        events.setdefault('alive', True)

        # 1. Обновляем внутренние состояния
        self._update_internal_state(events)

        # 2. Вычисляем компоненты наград
        extrinsic = events['extrinsic_reward']

        novelty = self._compute_novelty_reward(events['prediction_error'])

        homeostatic = self._compute_homeostatic_reward()

        # 3. Адаптируем веса в зависимости от состояния
        weights = self._adaptive_weights()

        # 4. Суммарная награда
        total = (
            weights['extrinsic'] * extrinsic
            + weights['novelty'] * novelty
            + weights['homeostatic'] * homeostatic
        )

        components = {
            'extrinsic': extrinsic,
            'novelty': novelty,
            'homeostatic': homeostatic,
            'total': total,
            'hunger': self.state.hunger,
            'safety': self.state.safety,
            'curiosity': self.state.curiosity,
        }

        return total, components

    def _update_internal_state(self, events: Dict):
        """Обновляет внутренние состояния на основе событий."""
        c = self.config

        # Голод растёт с каждым шагом
        self.state.hunger = min(10.0, self.state.hunger + c.hunger_rate)

        if events['ate_food']:
            # Еда уменьшает голод
            self.state.hunger = max(0.0, self.state.hunger - c.hunger_food_reduction)
            self.state.energy = min(100.0, self.state.energy + 20.0)

        if events['ate_poison']:
            # Яд снижает безопасность и энергию
            self.state.safety = max(0.0, self.state.safety - c.safety_poison_penalty)
            self.state.energy = max(0.0, self.state.energy - 20.0)

        # Безопасность медленно восстанавливается
        self.state.safety = min(1.0, self.state.safety + c.safety_recovery_rate)

        # Любопытство: обновляем на основе prediction error
        pred_error = events['prediction_error']
        target_curiosity = min(1.0, pred_error / (self._pred_error_baseline + 0.1))
        self.state.curiosity = (
            c.curiosity_decay * self.state.curiosity
            + (1 - c.curiosity_decay) * target_curiosity
        )

        # Энергия тратится с каждым шагом
        self.state.energy = max(0.0, self.state.energy - 0.05)

    def _compute_novelty_reward(self, prediction_error: float) -> float:
        """
        Вычисляет награду за новизну на основе ошибки предсказания world model.
        Чем хуже предсказала модель мира — тем интереснее ситуация.
        """
        # Обновляем baseline через EMA
        self._pred_error_baseline = (
            self._pred_error_ema * self._pred_error_baseline
            + (1 - self._pred_error_ema) * prediction_error
        )

        # Нормализованная новизна
        novelty = prediction_error / (self._pred_error_baseline + 1e-8)
        return float(min(novelty, 5.0))  # ограничиваем сверху

    def _compute_homeostatic_reward(self) -> float:
        """
        Вычисляет гомеостатическую награду.
        Поощряет поддержание внутренних состояний в норме:
        - Не быть слишком голодным
        - Быть в безопасности
        - Иметь достаточно энергии
        """
        # Штраф за голод (чем голоднее — тем хуже)
        hunger_penalty = -self.state.hunger / 10.0

        # Награда за безопасность
        safety_reward = self.state.safety - 0.5  # нейтрально при 0.5

        # Награда за достаточную энергию
        energy_reward = (self.state.energy - 50.0) / 100.0

        return hunger_penalty + 0.5 * safety_reward + 0.3 * energy_reward

    def _adaptive_weights(self) -> Dict[str, float]:
        """
        Адаптивные веса компонентов награды в зависимости от состояния.
        Голодная муха фокусируется на еде, сытая — на исследовании.
        """
        c = self.config

        # Базовые веса
        extrinsic_w = c.extrinsic_weight
        novelty_w = c.novelty_weight
        homeostatic_w = c.homeostatic_weight

        # Если голодная — увеличиваем вес внешней награды
        if self.state.hunger > c.hunger_threshold:
            hunger_factor = (self.state.hunger - c.hunger_threshold) / (10.0 - c.hunger_threshold)
            extrinsic_w *= (1.0 + hunger_factor * 2.0)
            novelty_w *= (1.0 - hunger_factor * 0.5)

        # Если в опасности — снижаем любопытство
        if self.state.safety < 0.3:
            novelty_w *= self.state.safety / 0.3

        return {
            'extrinsic': extrinsic_w,
            'novelty': novelty_w,
            'homeostatic': homeostatic_w,
        }

    def get_state_tensor(self, device: torch.device = None) -> torch.Tensor:
        """Возвращает внутреннее состояние как tensor для нейросети."""
        return self.state.to_tensor(device)

    @property
    def is_hungry(self) -> bool:
        return self.state.hunger > self.config.hunger_threshold

    @property
    def is_curious(self) -> bool:
        return self.state.curiosity > 0.5

    @property
    def color(self) -> Tuple[float, float, float]:
        """
        Цвет мухи в зависимости от состояния:
        - Красный = голодная
        - Жёлтый = любопытная
        - Зелёный = спокойная/сытая
        """
        if self.is_hungry:
            # Красный
            return (1.0, 0.0, 0.0)
        elif self.is_curious:
            # Жёлтый
            return (1.0, 1.0, 0.0)
        else:
            # Зелёный
            return (0.0, 1.0, 0.0)
