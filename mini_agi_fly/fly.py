# =============================================================================
# fly.py — 🪰 Класс мухи: тело, ноги, физика
# =============================================================================
# Муха — это физическое существо:
# - Тело (эллипсоид) с позицией, скоростью, ориентацией
# - 6 ног, каждая с 2 суставами
# - Простая физическая симуляция: гравитация, трение, столкновения
#
# ВАЖНО: Муха НЕ умеет ходить изначально!
# Нейросеть управляет углами суставов.
# Через обучение муха сама открывает принцип координации ног.
# =============================================================================

import numpy as np
import config
from vision import VisionSystem, OBJECT_TYPES


class Joint:
    """
    Один сустав ноги мухи.

    Сустав имеет угол (в радианах) и угловую скорость.
    Нейросеть задаёт желаемый угол, физика постепенно его достигает.
    """

    def __init__(self, rest_angle=0.0):
        self.angle = rest_angle         # Текущий угол (радианы)
        self.angular_velocity = 0.0    # Угловая скорость
        self.target_angle = rest_angle # Целевой угол (задаётся нейросетью)

    def update(self, dt):
        """
        Обновление сустава.

        Простая PD-регулятор (пропорционально-дифференциальный):
        - P: тянем к целевому углу
        - D: демпфирование (гасим колебания)
        """
        # Proportional term
        error = self.target_angle - self.angle
        # Derivative term
        kp, kd = 20.0, 2.0
        torque = kp * error - kd * self.angular_velocity

        # Ограничиваем момент
        torque = np.clip(torque, -config.JOINT_TORQUE, config.JOINT_TORQUE)

        # Обновляем угловую скорость и угол
        self.angular_velocity += torque * dt
        self.angular_velocity *= 0.85  # Демпфирование
        self.angle += self.angular_velocity * dt

        # Ограничиваем угол
        max_rad = np.radians(config.MAX_JOINT_ANGLE)
        self.angle = np.clip(self.angle, -max_rad, max_rad)


class Leg:
    """
    Нога мухи с двумя суставами.

    Структура: Тело → Coxa (тазобедренный) → Femur (бедро) → Тибия (голень) → Земля

    В 3D:
    - Сустав 0 (coxa): поворот вбок
    - Сустав 1 (femur): подъём/опускание

    Кончик ноги (тибия) взаимодействует с землёй.
    """

    def __init__(self, attach_offset, side_angle):
        """
        Args:
            attach_offset: смещение точки крепления от центра тела (x, y, z)
            side_angle: базовый угол ноги в сторону (радианы)
        """
        self.attach_offset = np.array(attach_offset, dtype=np.float32)
        self.side_angle = side_angle

        # Суставы
        self.joint0 = Joint(rest_angle=0.0)          # Боковой (coxa)
        self.joint1 = Joint(rest_angle=-np.pi / 4)   # Вертикальный (femur, начало согнут вниз)

        # Кончик ноги
        self.tip_pos = np.zeros(3, dtype=np.float32)
        self.on_ground = False   # Касается ли ноги земли
        self.ground_force = np.zeros(3, dtype=np.float32)  # Сила реакции опоры

    def update(self, body_pos, body_yaw, dt):
        """
        Обновление положения ноги в пространстве.

        Args:
            body_pos: позиция тела мухи (x, y, z)
            body_yaw: угол поворота тела (радианы)
            dt: временной шаг

        Returns:
            ground_force: вертикальная сила реакции опоры
        """
        self.joint0.update(dt)
        self.joint1.update(dt)

        # Абсолютный угол ноги = базовый + угол тела + угол сустава0
        abs_yaw = body_yaw + self.side_angle + self.joint0.angle

        # Крепление ноги — точка на теле
        cos_yaw = np.cos(body_yaw)
        sin_yaw = np.sin(body_yaw)
        attach_world = body_pos + np.array([
            cos_yaw * self.attach_offset[0] - sin_yaw * self.attach_offset[2],
            self.attach_offset[1],
            sin_yaw * self.attach_offset[0] + cos_yaw * self.attach_offset[2],
        ])

        # Направление ноги
        leg_dir_x = np.cos(abs_yaw)
        leg_dir_z = np.sin(abs_yaw)

        # Сегмент 1 (femur): от крепления к середине ноги
        mid_x = attach_world[0] + leg_dir_x * config.LEG_SEGMENT_LENGTH * np.cos(self.joint1.angle)
        mid_y = attach_world[1] + config.LEG_SEGMENT_LENGTH * np.sin(self.joint1.angle)
        mid_z = attach_world[2] + leg_dir_z * config.LEG_SEGMENT_LENGTH * np.cos(self.joint1.angle)

        # Сегмент 2 (tibia): от середины к кончику
        tip_x = mid_x + leg_dir_x * config.LEG_SEGMENT_LENGTH
        tip_y = mid_y - config.LEG_SEGMENT_LENGTH * 0.5  # Наклон вниз к земле
        tip_z = mid_z + leg_dir_z * config.LEG_SEGMENT_LENGTH

        self.tip_pos = np.array([tip_x, tip_y, tip_z])

        # Проверка касания земли
        self.on_ground = self.tip_pos[1] <= config.GROUND_Y + 0.01
        if self.on_ground:
            self.tip_pos[1] = config.GROUND_Y
            # Сила реакции опоры — вертикальная
            vertical_penetration = max(0, config.GROUND_Y - tip_y)
            ground_force_magnitude = vertical_penetration * 500.0  # Жёсткость грунта
            self.ground_force = np.array([0, ground_force_magnitude, 0])
        else:
            self.ground_force = np.zeros(3)

        return self.ground_force

    def get_joint_angles(self):
        """Возвращает углы суставов как numpy array."""
        return np.array([self.joint0.angle, self.joint1.angle], dtype=np.float32)

    def set_target_angles(self, angles):
        """Устанавливает целевые углы суставов (действие нейросети)."""
        max_rad = np.radians(config.MAX_JOINT_ANGLE)
        self.joint0.target_angle = float(np.clip(angles[0], -max_rad, max_rad))
        self.joint1.target_angle = float(np.clip(angles[1], -max_rad, max_rad))

    def get_positions(self, body_pos, body_yaw):
        """
        Возвращает позиции всех точек ноги для рендеринга.

        Returns:
            (attach, mid, tip): три точки ноги в мировых координатах
        """
        abs_yaw = body_yaw + self.side_angle + self.joint0.angle
        cos_yaw = np.cos(body_yaw)
        sin_yaw = np.sin(body_yaw)

        attach = body_pos + np.array([
            cos_yaw * self.attach_offset[0] - sin_yaw * self.attach_offset[2],
            self.attach_offset[1],
            sin_yaw * self.attach_offset[0] + cos_yaw * self.attach_offset[2],
        ])

        leg_dir_x = np.cos(abs_yaw)
        leg_dir_z = np.sin(abs_yaw)

        mid = np.array([
            attach[0] + leg_dir_x * config.LEG_SEGMENT_LENGTH * np.cos(self.joint1.angle),
            attach[1] + config.LEG_SEGMENT_LENGTH * np.sin(self.joint1.angle),
            attach[2] + leg_dir_z * config.LEG_SEGMENT_LENGTH * np.cos(self.joint1.angle),
        ])

        tip = np.array([
            mid[0] + leg_dir_x * config.LEG_SEGMENT_LENGTH,
            mid[1] - config.LEG_SEGMENT_LENGTH * 0.5,
            mid[2] + leg_dir_z * config.LEG_SEGMENT_LENGTH,
        ])

        return attach, mid, tip


class Fly:
    """
    Муха — физический агент в 3D мире.

    Состояние:
    - Позиция (x, y, z)
    - Скорость (vx, vy, vz)
    - Угол поворота (yaw)
    - Угловая скорость поворота
    - 6 ног с 2 суставами каждая
    - Энергия (выживание)

    Действия (управление нейросетью):
    - Угол каждого сустава каждой ноги (12 чисел)
    - Угловая скорость поворота тела (1 число)
    """

    def __init__(self, world, fly_id=0):
        """
        Args:
            world: объект мира (для получения наблюдений)
            fly_id: идентификатор мухи (для мультиагентного обучения)
        """
        self.world = world
        self.fly_id = fly_id

        # ─── Позиция и скорость ────────────────────────────────────────────────
        self.pos = np.array([0.0, config.FLY_BODY_RADIUS * 2, 0.0], dtype=np.float32)
        self.vel = np.zeros(3, dtype=np.float32)
        self.yaw = 0.0       # Угол поворота (рыскание)
        self.yaw_vel = 0.0   # Угловая скорость поворота

        # ─── Инициализируем ноги ──────────────────────────────────────────────
        self.legs = self._create_legs()

        # ─── Состояние мухи ───────────────────────────────────────────────────
        self.energy = config.FLY_START_ENERGY
        self.alive = True
        self.age = 0          # Шагов прожито
        self.food_eaten = 0   # Еды съедено
        self.poison_eaten = 0 # Яда съедено
        self.total_reward = 0.0
        self.distance_traveled = 0.0  # Пройденное расстояние

        # ─── Система зрения ───────────────────────────────────────────────────
        self.vision = VisionSystem()

        # ─── LSTM состояние ───────────────────────────────────────────────────
        self.lstm_state = None  # Будет инициализировано при первом шаге

        # ─── Для системы наград ───────────────────────────────────────────────
        self.prev_pos = self.pos.copy()
        self.steps_without_food = 0  # Счётчик шагов без еды

    def _create_legs(self):
        """
        Создаём 6 ног мухи.

        Расположение ног:
        - 3 с левой стороны, 3 с правой
        - Смещены по длине тела: передние, средние, задние
        """
        legs = []

        # Расположение ног: (x_offset, y_offset, z_offset, side_angle)
        # x — вправо, y — вверх, z — вперёд
        body_r = config.FLY_BODY_RADIUS

        leg_positions = [
            # Левые ноги (смотрят влево -π/2)
            (body_r * 0.7,  -body_r * 0.3,  body_r * 0.8,  -np.pi * 0.55),   # Передняя левая
            (body_r * 0.8,  -body_r * 0.3,  0.0,            -np.pi * 0.5),    # Средняя левая
            (body_r * 0.7,  -body_r * 0.3, -body_r * 0.8,  -np.pi * 0.45),   # Задняя левая

            # Правые ноги (смотрят вправо +π/2)
            (-body_r * 0.7, -body_r * 0.3,  body_r * 0.8,   np.pi * 0.55),   # Передняя правая
            (-body_r * 0.8, -body_r * 0.3,  0.0,             np.pi * 0.5),    # Средняя правая
            (-body_r * 0.7, -body_r * 0.3, -body_r * 0.8,   np.pi * 0.45),   # Задняя правая
        ]

        for x_off, y_off, z_off, side_angle in leg_positions:
            leg = Leg(
                attach_offset=[x_off, y_off, z_off],
                side_angle=side_angle
            )
            legs.append(leg)

        return legs

    def get_observation(self):
        """
        Получить полное наблюдение для нейросети.

        Вектор наблюдений:
        [pos_x, pos_y, pos_z,          # 3 — позиция
         vel_x, vel_y, vel_z,          # 3 — скорость
         ray_0_dist, ray_0_type,       # 2*NUM_RAYS — зрение
         ...,
         energy,                       # 1 — энергия (нормализованная)
         joint_00, joint_01, ...,      # NUM_LEGS*2 — углы суставов
         yaw]                          # 1 — угол поворота

        Returns:
            numpy array формы (INPUT_SIZE,)
        """
        # Позиция (нормализованная)
        half = config.WORLD_SIZE / 2
        pos_norm = np.array([
            self.pos[0] / half,
            self.pos[1] / config.WALL_HEIGHT,
            self.pos[2] / half,
        ], dtype=np.float32)

        # Скорость (нормализованная)
        max_vel = 10.0
        vel_norm = np.clip(self.vel / max_vel, -1, 1).astype(np.float32)

        # Зрение
        vision_obs = self.vision.cast_rays(self.pos, self.yaw, self.world)

        # Энергия (нормализованная)
        energy_norm = np.array([self.energy / config.FLY_MAX_ENERGY], dtype=np.float32)

        # Углы суставов (нормализованные)
        joint_angles = []
        for leg in self.legs:
            joint_angles.extend(leg.get_joint_angles())
        max_angle = np.radians(config.MAX_JOINT_ANGLE)
        joint_obs = np.array(joint_angles, dtype=np.float32) / max_angle

        # Угол поворота
        yaw_norm = np.array([self.yaw / np.pi], dtype=np.float32)

        # Concatenate всё
        obs = np.concatenate([pos_norm, vel_norm, vision_obs, energy_norm, joint_obs, yaw_norm])
        return obs

    def apply_action(self, action):
        """
        Применяем действие нейросети к телу мухи.

        Args:
            action: numpy array формы (ACTION_SIZE,)
                    - первые NUM_LEGS*2 = углы суставов в [-1, 1]
                    - последнее число = угловая скорость поворота [-1, 1]
        """
        num_joint_actions = config.NUM_LEGS * config.JOINTS_PER_LEG
        joint_actions = action[:num_joint_actions]

        # Устанавливаем целевые углы суставов
        for i, leg in enumerate(self.legs):
            j_start = i * config.JOINTS_PER_LEG
            # Преобразуем [-1, 1] в реальные углы
            max_rad = np.radians(config.MAX_JOINT_ANGLE)
            angles = joint_actions[j_start:j_start + config.JOINTS_PER_LEG] * max_rad
            leg.set_target_angles(angles)

        # Поворот тела
        if len(action) > num_joint_actions:
            turn_speed = float(action[num_joint_actions])
            self.yaw_vel = turn_speed * 3.0  # Масштаб угловой скорости

    def physics_step(self, dt):
        """
        Один шаг физической симуляции.

        Args:
            dt: временной шаг (секунды)
        """
        self.prev_pos = self.pos.copy()

        # ─── Обновляем ноги ───────────────────────────────────────────────────
        total_ground_force = np.zeros(3)
        legs_on_ground = 0

        for leg in self.legs:
            gf = leg.update(self.pos, self.yaw, dt)
            total_ground_force += gf
            if leg.on_ground:
                legs_on_ground += 1

        # ─── Гравитация ───────────────────────────────────────────────────────
        gravity_force = np.array([0, -config.GRAVITY * config.FLY_BODY_MASS, 0])

        # ─── Движение от ног ──────────────────────────────────────────────────
        # Ноги на земле создают горизонтальное движение через трение
        leg_propulsion = np.zeros(3)
        if legs_on_ground > 0:
            for leg in self.legs:
                if leg.on_ground:
                    # Движение от поворота суставов
                    joint_vel = leg.joint0.angular_velocity + leg.joint1.angular_velocity

                    # Направление движения зависит от угла ноги
                    leg_dir = np.array([
                        np.cos(self.yaw + leg.side_angle),
                        0,
                        np.sin(self.yaw + leg.side_angle),
                    ])

                    # Сила пропульсии от ноги
                    force_mag = joint_vel * config.JOINT_TORQUE * 0.1
                    leg_propulsion += leg_dir * force_mag

        # ─── Суммарная сила ───────────────────────────────────────────────────
        total_force = gravity_force + total_ground_force + leg_propulsion

        # ─── Обновляем скорость и позицию ────────────────────────────────────
        acceleration = total_force / config.FLY_BODY_MASS
        self.vel += acceleration * dt

        # Трение о землю (горизонтальное)
        if self.pos[1] <= config.GROUND_Y + config.FLY_BODY_RADIUS + 0.1:
            self.vel[0] *= config.GROUND_FRICTION
            self.vel[2] *= config.GROUND_FRICTION

        # Ограничиваем максимальную скорость
        max_vel = 8.0
        horiz_speed = np.sqrt(self.vel[0]**2 + self.vel[2]**2)
        if horiz_speed > max_vel:
            scale = max_vel / horiz_speed
            self.vel[0] *= scale
            self.vel[2] *= scale

        # Обновляем позицию
        self.pos += self.vel * dt

        # ─── Поворот тела ─────────────────────────────────────────────────────
        self.yaw += self.yaw_vel * dt
        self.yaw_vel *= 0.9  # Демпфирование угловой скорости

        # ─── Граница земли ────────────────────────────────────────────────────
        if self.pos[1] < config.GROUND_Y + config.FLY_BODY_RADIUS:
            self.pos[1] = config.GROUND_Y + config.FLY_BODY_RADIUS
            if self.vel[1] < 0:
                self.vel[1] = 0

        # ─── Границы мира (стены) ─────────────────────────────────────────────
        half = config.WORLD_SIZE / 2 - config.FLY_BODY_RADIUS
        wall_hit = False

        if abs(self.pos[0]) > half:
            self.pos[0] = np.sign(self.pos[0]) * half
            self.vel[0] *= -0.3
            wall_hit = True

        if abs(self.pos[2]) > half:
            self.pos[2] = np.sign(self.pos[2]) * half
            self.vel[2] *= -0.3
            wall_hit = True

        # ─── Пройденное расстояние ────────────────────────────────────────────
        moved = np.linalg.norm(self.pos[[0, 2]] - self.prev_pos[[0, 2]])  # только XZ
        self.distance_traveled += moved

        return wall_hit

    def step(self, action, dt):
        """
        Один полный шаг агента:
        1. Применяем действие
        2. Симулируем физику
        3. Проверяем взаимодействие с миром
        4. Вычисляем награду

        Args:
            action: numpy array действий
            dt: временной шаг

        Returns:
            reward: float
            done: bool (умерла ли муха)
            info: dict с дополнительной информацией
        """
        # Применяем действие
        self.apply_action(action)

        # Несколько подшагов физики для стабильности
        reward = 0.0
        wall_hit = False
        sub_dt = dt / config.PHYSICS_STEPS_PER_FRAME
        for _ in range(config.PHYSICS_STEPS_PER_FRAME):
            wh = self.physics_step(sub_dt)
            wall_hit = wall_hit or wh

        # Штраф за стену
        if wall_hit:
            reward += config.REWARD_WALL_HIT

        # Проверяем взаимодействие с едой/ядом
        interaction = self.world.check_interaction(self.pos)
        if interaction == 'food':
            reward += config.REWARD_FOOD
            self.energy = min(config.FLY_MAX_ENERGY, self.energy + 30.0)
            self.food_eaten += 1
            self.steps_without_food = 0
        elif interaction == 'poison':
            reward += config.REWARD_POISON
            self.energy -= 20.0
            self.poison_eaten += 1

        # Потеря энергии за шаг (голод)
        self.energy -= config.FLY_ENERGY_DECAY

        # Штраф за каждый шаг (мотивация действовать эффективно)
        reward += config.REWARD_STEP

        # Бонус за движение
        speed = np.linalg.norm(self.vel[[0, 2]])  # Горизонтальная скорость
        if speed > config.REWARD_MOVEMENT_THRESHOLD:
            reward += config.REWARD_MOVEMENT * (speed / 5.0)

        # Штраф за простой без еды
        self.steps_without_food += 1

        # Обновляем возраст
        self.age += 1
        self.total_reward += reward

        # Проверяем смерть
        done = False
        if self.energy <= 0:
            reward += config.REWARD_ENERGY_EMPTY
            done = True
            self.alive = False

        info = {
            'energy': self.energy,
            'food_eaten': self.food_eaten,
            'poison_eaten': self.poison_eaten,
            'age': self.age,
            'speed': speed,
            'wall_hit': wall_hit,
        }

        return reward, done, info

    def reset(self, random_pos=True):
        """
        Сбрасываем муху в начальное состояние.

        Args:
            random_pos: случайная начальная позиция
        """
        if random_pos:
            half = config.WORLD_SIZE / 2 * 0.8
            self.pos = np.array([
                np.random.uniform(-half, half),
                config.FLY_BODY_RADIUS * 2,
                np.random.uniform(-half, half),
            ], dtype=np.float32)
        else:
            self.pos = np.array([0.0, config.FLY_BODY_RADIUS * 2, 0.0], dtype=np.float32)

        self.vel = np.zeros(3, dtype=np.float32)
        self.yaw = np.random.uniform(0, 2 * np.pi)
        self.yaw_vel = 0.0

        # Сбрасываем суставы
        for leg in self.legs:
            leg.joint0.angle = 0.0
            leg.joint0.angular_velocity = 0.0
            leg.joint1.angle = -np.pi / 4
            leg.joint1.angular_velocity = 0.0

        self.energy = config.FLY_START_ENERGY
        self.alive = True
        self.age = 0
        self.food_eaten = 0
        self.poison_eaten = 0
        self.total_reward = 0.0
        self.distance_traveled = 0.0
        self.steps_without_food = 0
        self.prev_pos = self.pos.copy()
        self.lstm_state = None

    def get_speed(self):
        """Горизонтальная скорость мухи."""
        return float(np.linalg.norm(self.vel[[0, 2]]))

    def get_fitness(self):
        """
        Показатель приспособленности для эволюции.
        Чем больше — тем лучше муха выжила.
        """
        return (
            self.food_eaten * 100.0
            - self.poison_eaten * 50.0
            + self.age * 0.1
            + self.total_reward
        )
