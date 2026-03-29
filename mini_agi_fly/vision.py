# =============================================================================
# vision.py — 👁️ Система зрения мухи (Raycasting)
# =============================================================================
# Муха "видит" мир через лучи:
# - Испускает NUM_RAYS лучей вокруг себя равномерно
# - Каждый луч проверяет столкновения с объектами
# - Возвращает: расстояние до объекта + тип объекта
#
# Это единственный способ мухи получить информацию о мире!
# Нейросеть учится интерпретировать эти данные сама.
# =============================================================================

import numpy as np
import config


# Типы объектов (числовые коды для нейросети)
OBJECT_TYPES = {
    'nothing': config.OBJ_NOTHING,
    'wall': config.OBJ_WALL,
    'obstacle': config.OBJ_OBSTACLE,
    'poison': config.OBJ_POISON,
    'food': config.OBJ_FOOD,
}


class Ray:
    """Один луч зрения."""

    def __init__(self, origin, direction):
        """
        Args:
            origin: точка начала луча (x, y, z)
            direction: единичный вектор направления (dx, dy, dz)
        """
        self.origin = np.array(origin, dtype=np.float32)
        self.direction = np.array(direction, dtype=np.float32)
        norm = np.linalg.norm(self.direction)
        if norm > 1e-6:
            self.direction = self.direction / norm

    def point_at(self, t):
        """Точка на луче при параметре t."""
        return self.origin + t * self.direction


class VisionSystem:
    """
    Система зрения мухи — Raycasting.

    Генерирует NUM_RAYS лучей вокруг мухи и проверяет
    столкновения с объектами мира.

    Выходные данные для нейросети:
    - Массив из NUM_RAYS * 2 чисел
    - Для каждого луча: [нормализованное_расстояние, тип_объекта]
    """

    def __init__(self):
        # Предварительно вычисляем углы лучей
        self.ray_angles = self._compute_ray_angles()
        # Визуализация лучей (для рендерера)
        self.ray_hits = []  # список (hit_point, obj_type) для рендера

    def _compute_ray_angles(self):
        """
        Вычисляем углы всех лучей.

        Лучи распределены равномерно по кругу горизонтально,
        плюс небольшой наклон вниз чтобы видеть пол.

        Returns:
            список (yaw_angle, pitch_angle) в радианах
        """
        angles = []
        for i in range(config.NUM_RAYS):
            # Горизонтальный угол — равномерно по кругу
            yaw = (i / config.NUM_RAYS) * 2 * np.pi
            # Небольшой наклон вниз (чтобы видеть объекты на земле)
            pitch = -np.radians(config.RAY_VERTICAL_ANGLE)
            angles.append((yaw, pitch))
        return angles

    def cast_rays(self, fly_pos, fly_yaw, world):
        """
        Испускаем все лучи из позиции мухи.

        Args:
            fly_pos: позиция мухи (x, y, z)
            fly_yaw: угол поворота мухи (радианы)
            world: объект мира с методом get_objects()

        Returns:
            obs: массив float32 формы (NUM_RAYS * 2,)
                 [dist_0, type_0, dist_1, type_1, ..., dist_N, type_N]
                 все нормализованы в [0, 1]
        """
        obs = np.zeros(config.NUM_RAYS * 2, dtype=np.float32)
        self.ray_hits = []

        for i, (yaw_offset, pitch) in enumerate(self.ray_angles):
            # Абсолютный угол луча = угол мухи + смещение
            total_yaw = fly_yaw + yaw_offset

            # Вектор направления луча
            dx = np.cos(pitch) * np.cos(total_yaw)
            dy = np.sin(pitch)  # Вертикальная составляющая
            dz = np.cos(pitch) * np.sin(total_yaw)

            ray = Ray(fly_pos, [dx, dy, dz])

            # Проверяем столкновение
            dist, obj_type = self._check_ray(ray, world)

            # Нормализуем расстояние в [0, 1]
            obs[i * 2] = dist / config.RAY_LENGTH
            obs[i * 2 + 1] = obj_type

            # Для визуализации сохраняем точку попадания
            hit_point = ray.point_at(dist)
            self.ray_hits.append((hit_point, obj_type))

        return obs

    def _check_ray(self, ray, world):
        """
        Проверяем столкновение одного луча с объектами мира.

        Алгоритм:
        1. Проверяем столкновение со стенами (границы мира)
        2. Проверяем столкновение с каждым объектом
        3. Возвращаем ближайшее попадание

        Args:
            ray: объект Ray
            world: объект мира

        Returns:
            (distance, obj_type): расстояние и тип объекта
        """
        min_dist = config.RAY_LENGTH
        min_type = OBJECT_TYPES['nothing']

        # ─── Проверяем стены (границы мира) ───────────────────────────────────
        half = config.WORLD_SIZE / 2
        wall_dist = self._ray_vs_walls(ray, half)
        if wall_dist < min_dist:
            min_dist = wall_dist
            min_type = OBJECT_TYPES['wall']

        # ─── Проверяем объекты мира ───────────────────────────────────────────
        for obj in world.get_objects():
            dist = self._ray_vs_sphere(ray, obj['pos'], obj['radius'])
            if dist is not None and dist < min_dist:
                min_dist = dist
                min_type = obj['type_code']

        return min_dist, min_type

    def _ray_vs_sphere(self, ray, center, radius):
        """
        Пересечение луча со сферой.

        Геометрия: |ray(t) - center|² = radius²
        Решаем квадратное уравнение.

        Returns:
            float или None: расстояние до пересечения
        """
        oc = ray.origin - np.array(center, dtype=np.float32)
        a = np.dot(ray.direction, ray.direction)
        b = 2.0 * np.dot(oc, ray.direction)
        c = np.dot(oc, oc) - radius * radius

        discriminant = b * b - 4 * a * c

        if discriminant < 0:
            return None  # Нет пересечения

        sqrt_d = np.sqrt(discriminant)
        t1 = (-b - sqrt_d) / (2 * a)
        t2 = (-b + sqrt_d) / (2 * a)

        # Берём ближайшее положительное
        if t1 > 0.01:
            return t1
        if t2 > 0.01:
            return t2
        return None

    def _ray_vs_walls(self, ray, half_size):
        """
        Проверяем столкновение луча с бесконечными плоскостями стен.

        Мир ограничен квадратом [-half_size, +half_size] в XZ плоскости.

        Returns:
            float: расстояние до ближайшей стены
        """
        min_t = config.RAY_LENGTH

        # Проверяем 4 плоскости: x=+half, x=-half, z=+half, z=-half
        planes = [
            (0, half_size),    # +X стена
            (0, -half_size),   # -X стена
            (2, half_size),    # +Z стена
            (2, -half_size),   # -Z стена
        ]

        for axis, val in planes:
            d = ray.direction[axis]
            if abs(d) < 1e-6:
                continue  # Луч параллелен плоскости
            t = (val - ray.origin[axis]) / d
            if 0.01 < t < min_t:
                # Проверяем что точка попадания внутри ограниченного квадрата
                hit = ray.point_at(t)
                other_axis = 2 if axis == 0 else 0
                if abs(hit[other_axis]) <= half_size:
                    min_t = t

        return min_t

    def get_observation_size(self):
        """Размер вектора наблюдений от зрения."""
        return config.NUM_RAYS * 2
