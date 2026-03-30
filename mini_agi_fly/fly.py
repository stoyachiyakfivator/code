"""
🪰 Тело мухи (Fly)
==================
Симулирует физику тела мухи:
- 6 ног × 2 сустава = 12 степеней свободы
- PD-контроллер для управления суставами
- Внутренние состояния: энергия, голод, безопасность

Внутренние состояния:
- hunger: растёт на 0.1 за шаг, уменьшается на 5 при еде
- safety_level: уменьшается при яде, восстанавливается медленно
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

from .config import FlyConfig, cfg


@dataclass
class Joint:
    """Один сустав ноги мухи."""
    angle: float = 0.0          # текущий угол (радианы)
    velocity: float = 0.0       # угловая скорость
    target_angle: float = 0.0   # целевой угол (задаётся мозгом)

    # Физика
    kp: float = 10.0            # пропорциональный коэффициент PD
    kd: float = 1.0             # дифференциальный коэффициент PD
    max_torque: float = 5.0
    max_angle: float = np.pi / 2  # ограничение угла

    def update(self, dt: float = 0.033):
        """Обновляет угол через PD-контроллер."""
        # PD торк
        error = self.target_angle - self.angle
        torque = self.kp * error - self.kd * self.velocity
        torque = np.clip(torque, -self.max_torque, self.max_torque)

        # Интегрируем ускорение
        self.velocity += torque * dt
        self.velocity *= 0.9  # демпфирование
        self.angle += self.velocity * dt

        # Ограничиваем угол
        self.angle = np.clip(self.angle, -self.max_angle, self.max_angle)


@dataclass
class Leg:
    """Одна нога мухи — два сустава."""
    index: int                           # номер ноги (0-5)
    base_angle: float = 0.0             # базовый угол крепления
    joints: List[Joint] = field(default_factory=lambda: [Joint(), Joint()])

    def get_tip_position(self, body_pos: np.ndarray) -> np.ndarray:
        """
        Вычисляет позицию кончика ноги через прямую кинематику.
        Упрощённая 2D кинематика.
        """
        leg_length = 0.5  # длина сегмента ноги
        angle1 = self.base_angle + self.joints[0].angle
        angle2 = angle1 + self.joints[1].angle

        # Первый сегмент
        x1 = body_pos[0] + leg_length * np.cos(angle1)
        y1 = body_pos[1] + leg_length * np.sin(angle1)

        # Второй сегмент
        x2 = x1 + leg_length * np.cos(angle2)
        y2 = y1 + leg_length * np.sin(angle2)

        return np.array([x2, y2, body_pos[2] - 0.5])

    def update(self, dt: float = 0.033):
        """Обновляет оба сустава."""
        for joint in self.joints:
            joint.update(dt)

    def set_targets(self, angles: Tuple[float, float]):
        """Устанавливает целевые углы суставов."""
        self.joints[0].target_angle = float(np.clip(angles[0], -np.pi/2, np.pi/2))
        self.joints[1].target_angle = float(np.clip(angles[1], -np.pi/2, np.pi/2))


class Fly:
    """
    Тело мухи с 6 ногами и внутренними состояниями.
    Принимает команды от мозга и симулирует физику.
    """

    def __init__(self, config: FlyConfig = None):
        self.config = config or cfg.fly

        # Позиция и ориентация в мире
        self.position = np.array([0.0, 0.0, 0.5], dtype=np.float32)
        self.rotation = 0.0      # угол поворота вокруг Z (рад)
        self.velocity = np.zeros(3, dtype=np.float32)

        # 6 ног, равномерно распределённых вокруг тела
        self.legs: List[Leg] = []
        for i in range(6):
            base_angle = i * (2 * np.pi / 6)  # 0°, 60°, 120°, ...
            self.legs.append(Leg(index=i, base_angle=base_angle))

        # Внутренние состояния
        self.energy = self.config.initial_energy
        self.hunger = 0.0         # голод [0, 10]
        self.safety_level = 1.0   # безопасность [0, 1]

        # Счётчик шагов
        self.step_count = 0
        self.is_alive = True

    def reset(self, position: Optional[np.ndarray] = None):
        """Сбрасывает состояние мухи."""
        if position is not None:
            self.position = position.astype(np.float32)
        else:
            self.position = np.array([0.0, 0.0, 0.5], dtype=np.float32)

        self.rotation = 0.0
        self.velocity = np.zeros(3, dtype=np.float32)
        self.energy = self.config.initial_energy
        self.hunger = 0.0
        self.safety_level = 1.0
        self.step_count = 0
        self.is_alive = True

        # Сбрасываем все суставы
        for leg in self.legs:
            for joint in leg.joints:
                joint.angle = 0.0
                joint.velocity = 0.0
                joint.target_angle = 0.0

    def apply_action(self, action: np.ndarray, dt: float = 0.033):
        """
        Применяет действие от мозга.

        Аргументы:
            action: [13] — 12 углов суставов + 1 поворот тела
            dt: временной шаг
        """
        # Первые 12 — углы суставов (по 2 на каждую ногу)
        joint_actions = action[:12]
        for leg_idx, leg in enumerate(self.legs):
            j1 = joint_actions[leg_idx * 2]
            j2 = joint_actions[leg_idx * 2 + 1]
            leg.set_targets((j1 * np.pi / 2, j2 * np.pi / 2))

        # Последний — поворот тела
        rotation_delta = float(action[12]) * 0.1  # максимум 0.1 рад/шаг
        self.rotation += rotation_delta

        # Обновляем суставы
        for leg in self.legs:
            leg.update(dt)

        # Движение на основе положения ног
        self._update_locomotion(dt)

        # Обновляем внутренние состояния
        self._update_internal(dt)

        self.step_count += 1

    def _update_locomotion(self, dt: float):
        """
        Упрощённая локомоция: движение в направлении ориентации.
        Скорость зависит от активности ног.
        """
        # Средняя активность ног определяет скорость
        total_activity = 0.0
        for leg in self.legs:
            for joint in leg.joints:
                total_activity += abs(joint.velocity)
        avg_activity = total_activity / (len(self.legs) * 2)

        # Движение вперёд
        speed = min(avg_activity * 0.5, 2.0)
        self.velocity[0] = speed * np.cos(self.rotation)
        self.velocity[1] = speed * np.sin(self.rotation)
        self.velocity[2] = 0.0

        # Обновляем позицию
        self.position += self.velocity * dt

        # Ограничиваем высоту
        self.position[2] = max(0.5, self.position[2])

        # Тратим энергию на движение
        energy_cost = speed * self.config.energy_drain
        self.energy = max(0.0, self.energy - energy_cost)

    def _update_internal(self, dt: float):
        """Обновляет внутренние состояния."""
        standard_dt = self.config.standard_dt

        # Голод растёт со временем (0.1 за шаг при standard_dt)
        self.hunger = min(10.0, self.hunger + cfg.motivation.hunger_rate * dt / standard_dt)

        # При высоком голоде тратим больше энергии
        if self.hunger > 5.0:
            self.energy = max(0.0, self.energy - 0.1 * dt / standard_dt)

        # Безопасность медленно восстанавливается
        self.safety_level = min(1.0, self.safety_level + cfg.motivation.safety_recovery_rate * dt / standard_dt)

        # Смерть от истощения
        if self.energy <= 0:
            self.is_alive = False

    def on_eat_food(self):
        """Муха съела еду."""
        self.hunger = max(0.0, self.hunger - cfg.motivation.hunger_food_reduction)
        self.energy = min(100.0, self.energy + 20.0)

    def on_eat_poison(self):
        """Муха съела яд."""
        self.safety_level = max(0.0, self.safety_level - cfg.motivation.safety_poison_penalty)
        self.energy = max(0.0, self.energy - 20.0)

    def get_proprioception(self) -> np.ndarray:
        """
        Возвращает проприоцептивные данные:
        12 углов суставов + 12 угловых скоростей = 24 числа
        """
        angles = []
        velocities = []
        for leg in self.legs:
            for joint in leg.joints:
                angles.append(joint.angle / (np.pi / 2))  # нормализуем
                velocities.append(np.clip(joint.velocity, -5, 5) / 5.0)

        return np.array(angles + velocities, dtype=np.float32)

    def get_internal_state_array(self) -> np.ndarray:
        """
        Возвращает внутреннее состояние как массив:
        [энергия/100, голод/10, безопасность]
        """
        return np.array([
            self.energy / 100.0,
            self.hunger / 10.0,
            self.safety_level,
        ], dtype=np.float32)

    def get_leg_tip_positions(self) -> List[np.ndarray]:
        """Позиции кончиков всех ног."""
        return [leg.get_tip_position(self.position) for leg in self.legs]

    @property
    def color(self) -> Tuple[float, float, float]:
        """Цвет мухи зависит от её состояния."""
        if self.hunger > cfg.motivation.hunger_threshold:
            return (1.0, 0.2, 0.2)   # красный — голодная
        elif self.safety_level < 0.3:
            return (0.8, 0.0, 0.0)   # тёмно-красный — в опасности
        elif self.energy > 70.0:
            return (0.2, 0.8, 0.2)   # зелёный — всё хорошо
        else:
            return (1.0, 0.9, 0.0)   # жёлтый — любопытная/нейтральная
