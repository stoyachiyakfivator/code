# =============================================================================
# world.py — 🌍 3D Мир: объекты, респавн, взаимодействие
# =============================================================================
# Мир мухи:
# - Зелёная плоскость с текстурой (пол)
# - Еда (зелёные сферы) — дают энергию
# - Яд (фиолетовые сферы) — отнимают энергию
# - Препятствия (серые кубы)
# - Стены по краям мира
#
# Объекты периодически респавнятся в случайных местах.
# =============================================================================

import numpy as np
import config
from vision import OBJECT_TYPES


class WorldObject:
    """Базовый класс объекта мира."""

    def __init__(self, pos, obj_type, radius=0.4):
        """
        Args:
            pos: позиция (x, y, z)
            obj_type: тип объекта ('food', 'poison', 'obstacle')
            radius: радиус сферы коллизии
        """
        self.pos = np.array(pos, dtype=np.float32)
        self.obj_type = obj_type
        self.radius = radius
        self.active = True       # Активен ли объект (или съеден/уничтожен)
        self.pulse_phase = np.random.uniform(0, 2 * np.pi)  # Для анимации пульсации

        # Числовой код типа для нейросети (зрение)
        self.type_code = OBJECT_TYPES.get(obj_type, OBJECT_TYPES['nothing'])

    def to_dict(self):
        """Словарь для системы зрения."""
        return {
            'pos': self.pos,
            'radius': self.radius,
            'type_code': self.type_code,
            'obj_type': self.obj_type,
        }


class Food(WorldObject):
    """Еда — зелёная светящаяся сфера."""

    def __init__(self, pos):
        super().__init__(pos, 'food', radius=0.45)
        self.energy_value = 30.0  # Сколько энергии даёт

    def update(self, dt):
        """Лёгкое покачивание еды."""
        self.pulse_phase += dt * 2.0


class Poison(WorldObject):
    """Яд — фиолетовая сфера с дымком."""

    def __init__(self, pos):
        super().__init__(pos, 'poison', radius=0.4)
        self.damage = 20.0

    def update(self, dt):
        """Анимация дымка."""
        self.pulse_phase += dt * 1.5


class Obstacle(WorldObject):
    """Препятствие — камень/куб."""

    def __init__(self, pos, size=1.0):
        super().__init__(pos, 'obstacle', radius=size * 0.7)
        self.size = size


class World:
    """
    3D мир мухи.

    Управляет всеми объектами, их спавном и взаимодействием с мухой.
    """

    def __init__(self):
        self.food_items = []
        self.poison_items = []
        self.obstacles = []
        self.time = 0.0
        self.time_since_respawn = 0.0

        # Статистика
        self.total_food_spawned = 0
        self.total_poison_spawned = 0

        # Инициализируем мир
        self._spawn_obstacles()
        self._fill_world()

    def _random_pos(self, exclude_center_radius=0.0):
        """
        Случайная позиция в мире.

        Args:
            exclude_center_radius: не спавнить в радиусе от центра

        Returns:
            (x, y, z)
        """
        half = config.WORLD_SIZE / 2 - 1.5  # Отступ от стен

        while True:
            x = np.random.uniform(-half, half)
            z = np.random.uniform(-half, half)
            y = 0.0

            if exclude_center_radius > 0:
                dist = np.sqrt(x**2 + z**2)
                if dist < exclude_center_radius:
                    continue

            # Проверяем что не слишком близко к препятствиям
            too_close = False
            for obs in self.obstacles:
                d = np.sqrt((x - obs.pos[0])**2 + (z - obs.pos[2])**2)
                if d < obs.radius + 1.0:
                    too_close = True
                    break

            if not too_close:
                return [x, y, z]

    def _spawn_obstacles(self):
        """Создаём препятствия (они статичны — не пропадают)."""
        self.obstacles = []
        for _ in range(config.NUM_OBSTACLES):
            pos = self._random_pos(exclude_center_radius=3.0)
            pos[1] = 0.5  # Немного над землёй
            size = np.random.uniform(0.8, 2.0)
            self.obstacles.append(Obstacle(pos, size))

    def _fill_world(self):
        """Заполняем мир едой и ядом."""
        self.food_items = []
        self.poison_items = []

        for _ in range(config.NUM_FOOD):
            pos = self._random_pos(exclude_center_radius=2.0)
            pos[1] = 0.3
            self.food_items.append(Food(pos))
            self.total_food_spawned += 1

        for _ in range(config.NUM_POISON):
            pos = self._random_pos(exclude_center_radius=2.0)
            pos[1] = 0.3
            self.poison_items.append(Poison(pos))
            self.total_poison_spawned += 1

    def _respawn_food(self, fly_pos=None):
        """Добавляем новую еду если стало мало."""
        active_food = sum(1 for f in self.food_items if f.active)
        if active_food < config.NUM_FOOD // 2:
            for _ in range(config.NUM_FOOD - active_food):
                pos = self._random_pos(exclude_center_radius=config.MIN_SPAWN_DISTANCE)
                if fly_pos is not None:
                    # Не спавним слишком близко к мухе
                    while np.linalg.norm(np.array(pos) - fly_pos) < config.MIN_SPAWN_DISTANCE:
                        pos = self._random_pos()
                pos[1] = 0.3
                self.food_items.append(Food(pos))
                self.total_food_spawned += 1

    def _respawn_poison(self, fly_pos=None):
        """Добавляем новый яд если стало мало."""
        active_poison = sum(1 for p in self.poison_items if p.active)
        if active_poison < config.NUM_POISON // 2:
            for _ in range(config.NUM_POISON - active_poison):
                pos = self._random_pos(exclude_center_radius=config.MIN_SPAWN_DISTANCE)
                pos[1] = 0.3
                self.poison_items.append(Poison(pos))
                self.total_poison_spawned += 1

    def update(self, dt, fly_pos=None):
        """
        Обновление мира.

        Args:
            dt: временной шаг
            fly_pos: позиция мухи (для умного респавна)
        """
        self.time += dt
        self.time_since_respawn += dt

        # Обновляем анимации объектов
        for food in self.food_items:
            if food.active:
                food.update(dt)

        for poison in self.poison_items:
            if poison.active:
                poison.update(dt)

        # Периодический респавн
        if self.time_since_respawn >= config.RESPAWN_INTERVAL:
            self._respawn_food(fly_pos)
            self._respawn_poison(fly_pos)
            self.time_since_respawn = 0.0

        # Очищаем устаревшие объекты
        self.food_items = [f for f in self.food_items if f.active]
        self.poison_items = [p for p in self.poison_items if p.active]

    def check_interaction(self, fly_pos):
        """
        Проверяем взаимодействие мухи с объектами.

        Args:
            fly_pos: позиция мухи (x, y, z)

        Returns:
            str или None: 'food', 'poison' или None
        """
        fly_p = np.array(fly_pos)

        # Проверяем еду
        for food in self.food_items:
            if not food.active:
                continue
            dist = np.linalg.norm(fly_p - food.pos)
            if dist < food.radius + config.FLY_BODY_RADIUS:
                food.active = False
                return 'food'

        # Проверяем яд
        for poison in self.poison_items:
            if not poison.active:
                continue
            dist = np.linalg.norm(fly_p - poison.pos)
            if dist < poison.radius + config.FLY_BODY_RADIUS:
                poison.active = False
                return 'poison'

        return None

    def check_obstacle_collision(self, pos, radius):
        """
        Проверяем столкновение с препятствиями.

        Args:
            pos: позиция объекта
            radius: радиус объекта

        Returns:
            numpy array: вектор коррекции (или нули если нет столкновения)
        """
        correction = np.zeros(3)
        pos_arr = np.array(pos)

        for obs in self.obstacles:
            dist = np.linalg.norm(pos_arr[[0, 2]] - obs.pos[[0, 2]])  # только XZ
            min_dist = obs.radius + radius

            if dist < min_dist and dist > 0.001:
                # Вектор коррекции — отталкиваем от препятствия
                push_dir = (pos_arr - obs.pos) / dist
                push_dir[1] = 0  # Только горизонтально
                overlap = min_dist - dist
                correction += push_dir * overlap

        return correction

    def get_objects(self):
        """
        Возвращает список всех активных объектов для системы зрения.

        Returns:
            список словарей с полями: pos, radius, type_code, obj_type
        """
        objects = []

        for food in self.food_items:
            if food.active:
                objects.append(food.to_dict())

        for poison in self.poison_items:
            if poison.active:
                objects.append(poison.to_dict())

        for obs in self.obstacles:
            objects.append(obs.to_dict())

        return objects

    def reset(self):
        """Полный сброс мира."""
        self.time = 0.0
        self.time_since_respawn = 0.0
        self._fill_world()

    def get_stats(self):
        """Статистика мира."""
        return {
            'active_food': sum(1 for f in self.food_items if f.active),
            'active_poison': sum(1 for p in self.poison_items if p.active),
            'total_food_spawned': self.total_food_spawned,
            'obstacles': len(self.obstacles),
            'world_time': self.time,
        }
