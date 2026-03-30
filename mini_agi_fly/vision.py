"""
👁️ Зрение мухи — Raycasting
============================
Симулирует зрение мухи через raycast-лучи.
Каждый луч возвращает расстояние до объекта + тип объекта.

Типы объектов:
0 = пусто (ничего)
1 = стена
2 = еда
3 = яд
4 = другая муха (зарезервировано)
"""

import numpy as np
from typing import List, Tuple, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .world import World

# Типы объектов в мире
OBJ_EMPTY = 0
OBJ_WALL = 1
OBJ_FOOD = 2
OBJ_POISON = 3
OBJ_FLY = 4


class RaycastVision:
    """
    Зрение мухи через raycasting.
    Пускает N лучей вокруг мухи и измеряет расстояние до объектов.
    """

    def __init__(self, num_rays: int = 16, max_distance: float = 10.0):
        self.num_rays = num_rays
        self.max_distance = max_distance

        # Углы лучей: равномерно по окружности
        self.ray_angles = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)

    def cast(
        self,
        fly_position: np.ndarray,
        fly_rotation: float,
        world: 'World',
    ) -> np.ndarray:
        """
        Пускает лучи и возвращает результаты.

        Аргументы:
            fly_position: [3] позиция мухи
            fly_rotation: угол поворота мухи (рад)
            world: объект мира

        Возвращает:
            rays: [num_rays, 2] — (расстояние/max, тип/4) для каждого луча
        """
        rays = np.zeros((self.num_rays, 2), dtype=np.float32)

        for i, angle in enumerate(self.ray_angles):
            # Абсолютный угол луча = поворот мухи + локальный угол
            abs_angle = fly_rotation + angle

            # Направление луча
            direction = np.array([np.cos(abs_angle), np.sin(abs_angle)])

            # Ищем пересечение
            dist, obj_type = self._cast_ray(fly_position[:2], direction, world)

            # Нормализуем
            rays[i, 0] = dist / self.max_distance
            rays[i, 1] = obj_type / 4.0  # нормализуем тип

        return rays.flatten()  # [num_rays * 2]

    def _cast_ray(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        world: 'World',
    ) -> Tuple[float, int]:
        """
        Один raycasting луч.

        Возвращает: (расстояние, тип объекта)
        """
        step_size = 0.2  # шаг луча
        num_steps = int(self.max_distance / step_size)

        for step in range(num_steps):
            dist = step * step_size
            point = origin + direction * dist

            # Проверяем границы мира
            half = world.size / 2
            if abs(point[0]) >= half or abs(point[1]) >= half:
                return dist, OBJ_WALL

            # Проверяем препятствия
            for obs in world.obstacles:
                if np.linalg.norm(point - obs[:2]) < obs[2]:  # obs = [x, y, radius]
                    return dist, OBJ_WALL

            # Проверяем еду
            for food in world.food_items:
                if not food['eaten'] and np.linalg.norm(point - food['pos'][:2]) < world.config.food_radius:
                    return dist, OBJ_FOOD

            # Проверяем яд
            for poison in world.poison_items:
                if not poison['eaten'] and np.linalg.norm(point - poison['pos'][:2]) < world.config.food_radius:
                    return dist, OBJ_POISON

        return self.max_distance, OBJ_EMPTY
