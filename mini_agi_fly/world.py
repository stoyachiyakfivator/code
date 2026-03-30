"""
🌍 Мир (World)
===============
3D симулируемый мир с едой, ядом и препятствиями.
Муха живёт и учится выживать в этом мире.

Объекты:
- Еда: даёт +reward и восстанавливает энергию
- Яд: штраф и снижает безопасность
- Препятствия: стены, которые нельзя пройти
- Границы мира: квадратная арена
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

from .config import WorldConfig, cfg


class World:
    """
    Симулируемый 3D мир для мухи.
    Содержит еду, яд и препятствия. Управляет респавном объектов.
    """

    def __init__(self, config: WorldConfig = None, seed: int = 42):
        self.config = config or cfg.world
        self.rng = np.random.default_rng(seed)

        # Размер мира
        self.size = self.config.size
        half = self.size / 2

        # Объекты мира
        self.food_items: List[Dict] = []
        self.poison_items: List[Dict] = []
        self.obstacles: List[np.ndarray] = []  # [x, y, radius]

        # Счётчики
        self.step_count = 0
        self.total_food_eaten = 0
        self.total_poison_eaten = 0

        self._init_world()

    def _init_world(self):
        """Инициализирует объекты мира."""
        c = self.config
        half = self.size / 2

        # Создаём препятствия
        self.obstacles = []
        for _ in range(c.num_obstacles):
            x = self.rng.uniform(-half * 0.8, half * 0.8)
            y = self.rng.uniform(-half * 0.8, half * 0.8)
            r = self.rng.uniform(0.5, 1.5)
            self.obstacles.append(np.array([x, y, r]))

        # Создаём еду
        self.food_items = []
        for _ in range(c.num_food):
            self.food_items.append(self._spawn_item())

        # Создаём яд
        self.poison_items = []
        for _ in range(c.num_poison):
            self.poison_items.append(self._spawn_item())

    def _spawn_item(self) -> Dict:
        """Создаёт случайный объект в безопасной позиции."""
        half = self.size / 2

        for _ in range(100):  # пробуем 100 раз найти свободное место
            x = self.rng.uniform(-half * 0.9, half * 0.9)
            y = self.rng.uniform(-half * 0.9, half * 0.9)
            pos = np.array([x, y, 0.0], dtype=np.float32)

            # Проверяем что не слишком близко к препятствию
            too_close = False
            for obs in self.obstacles:
                if np.linalg.norm(pos[:2] - obs[:2]) < obs[2] + 1.0:
                    too_close = True
                    break

            if not too_close:
                return {'pos': pos, 'eaten': False}

        # Если не нашли — ставим в центр
        return {'pos': np.array([0.0, 0.0, 0.0], dtype=np.float32), 'eaten': False}

    def reset(self):
        """Сбрасывает мир."""
        self._init_world()
        self.step_count = 0

    def step(self, fly_position: np.ndarray) -> Tuple[float, Dict]:
        """
        Обновляет мир и проверяет коллизии с мухой.

        Аргументы:
            fly_position: текущая позиция мухи [3]

        Возвращает:
            reward: внешняя награда
            events: словарь событий
        """
        self.step_count += 1
        c = self.config
        reward = 0.0
        events = {
            'ate_food': False,
            'ate_poison': False,
            'hit_wall': False,
        }

        # Проверяем коллизию с едой
        for food in self.food_items:
            if not food['eaten']:
                dist = np.linalg.norm(fly_position[:2] - food['pos'][:2])
                if dist < c.food_radius:
                    food['eaten'] = True
                    reward += c.food_reward
                    events['ate_food'] = True
                    self.total_food_eaten += 1

        # Проверяем коллизию с ядом
        for poison in self.poison_items:
            if not poison['eaten']:
                dist = np.linalg.norm(fly_position[:2] - poison['pos'][:2])
                if dist < c.food_radius:
                    poison['eaten'] = True
                    reward -= c.poison_penalty
                    events['ate_poison'] = True
                    self.total_poison_eaten += 1

        # Проверяем выход за границы
        half = self.size / 2
        if abs(fly_position[0]) > half or abs(fly_position[1]) > half:
            reward -= 1.0
            events['hit_wall'] = True

        # Респавн съеденных объектов
        for food in self.food_items:
            if food['eaten']:
                new_item = self._spawn_item()
                food['pos'] = new_item['pos']
                food['eaten'] = False

        for poison in self.poison_items:
            if poison['eaten']:
                new_item = self._spawn_item()
                poison['pos'] = new_item['pos']
                poison['eaten'] = False

        return reward, events

    def clamp_position(self, position: np.ndarray) -> np.ndarray:
        """Ограничивает позицию в пределах мира."""
        half = self.size / 2 - 0.5
        pos = position.copy()
        pos[0] = np.clip(pos[0], -half, half)
        pos[1] = np.clip(pos[1], -half, half)
        return pos

    def is_valid_position(self, position: np.ndarray) -> bool:
        """Проверяет допустимость позиции."""
        half = self.size / 2
        if abs(position[0]) >= half or abs(position[1]) >= half:
            return False
        for obs in self.obstacles:
            if np.linalg.norm(position[:2] - obs[:2]) < obs[2]:
                return False
        return True

    def find_safe_spawn(self) -> np.ndarray:
        """Находит безопасную позицию для спавна мухи."""
        half = self.size / 2
        for _ in range(100):
            x = self.rng.uniform(-half * 0.5, half * 0.5)
            y = self.rng.uniform(-half * 0.5, half * 0.5)
            pos = np.array([x, y, 0.5], dtype=np.float32)
            if self.is_valid_position(pos):
                return pos
        return np.array([0.0, 0.0, 0.5], dtype=np.float32)
