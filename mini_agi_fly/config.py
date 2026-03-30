"""
Конфигурация всех гиперпараметров системы Mini AGI Fly.
Содержит настройки для каждого из 5 модулей мозга.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class PerceptionConfig:
    """Настройки энкодера восприятия."""
    # Размеры входных данных
    ray_count: int = 16          # количество лучей raycasting
    ray_features: int = 2        # признаков на луч (расстояние + тип)
    proprio_dim: int = 24        # проприоцепция: 12 углов + 12 скоростей
    internal_dim: int = 3        # внутреннее состояние: энергия, голод, безопасность

    # Размер выходного embedding
    embed_dim: int = 64          # размерность latent вектора

    # Скрытые слои энкодера
    hidden_dims: List[int] = field(default_factory=lambda: [128, 128])

    @property
    def input_dim(self) -> int:
        return self.ray_count * self.ray_features + self.proprio_dim + self.internal_dim


@dataclass
class WorldModelConfig:
    """Настройки модели мира (RSSM)."""
    embed_dim: int = 64          # размер входного embedding от Perception
    action_dim: int = 13         # размер вектора действий

    # Детерминированное состояние (GRU hidden state)
    deter_dim: int = 256         # размер детерминированного состояния

    # Стохастическое состояние
    stoch_dim: int = 32          # размер стохастического состояния
    stoch_classes: int = 32      # число категорий (дискретное стохастическое)

    # Скрытые слои
    hidden_dim: int = 256        # размер скрытых слоёв MLP

    # Размер полного latent состояния
    @property
    def latent_dim(self) -> int:
        return self.deter_dim + self.stoch_dim * self.stoch_classes

    # Обучение
    kl_scale: float = 1.0        # вес KL-дивергенции в ELBO loss
    kl_free: float = 1.0         # free bits для KL
    grad_clip: float = 100.0     # обрезка градиентов


@dataclass
class MotivationConfig:
    """Настройки системы мотивации."""
    # Скорости изменения внутренних состояний
    hunger_rate: float = 0.1         # голод растёт на 0.1 за шаг
    hunger_food_reduction: float = 5.0  # еда уменьшает голод на 5
    safety_poison_penalty: float = 0.3  # яд снижает безопасность
    safety_recovery_rate: float = 0.05  # безопасность восстанавливается

    # Веса компонентов награды
    extrinsic_weight: float = 1.0    # внешняя награда (еда/яд)
    novelty_weight: float = 0.3      # новизна (prediction error)
    uncertainty_weight: float = 0.1  # снижение неопределённости
    homeostatic_weight: float = 0.5  # гомеостаз (поддержание норм)

    # Пороги для адаптации весов
    hunger_threshold: float = 7.0    # выше этого — фокус на еде
    curiosity_decay: float = 0.99    # распад накопленного любопытства


@dataclass
class PlanningConfig:
    """Настройки планировщика (MPC через модель мира)."""
    horizon: int = 15                # горизонт планирования (шагов)
    num_trajectories: int = 64       # число воображаемых траекторий
    top_k: int = 10                  # сколько лучших траекторий использовать
    temperature: float = 1.0         # температура сэмплирования действий
    discount: float = 0.99           # дисконтирование наград


@dataclass
class PolicyConfig:
    """Настройки Actor-Critic политики."""
    action_dim: int = 13             # выходная размерность действий
    hidden_dim: int = 256            # скрытые слои

    # Actor
    log_std_min: float = -10.0       # минимальное log std
    log_std_max: float = 2.0         # максимальное log std

    # Critic
    num_critics: int = 2             # количество критиков (для стабильности)

    # Обучение
    imagination_horizon: int = 15    # горизонт воображаемых rollout'ов
    entropy_coef: float = 3e-4       # коэффициент энтропийной регуляризации
    lambda_return: float = 0.95      # lambda для lambda-returns
    discount: float = 0.99           # дисконтирование


@dataclass
class TrainingConfig:
    """Настройки обучения."""
    buffer_size: int = 100_000       # размер буфера replay
    batch_size: int = 16             # размер батча для обучения
    sequence_length: int = 64        # длина последовательности в батче

    # Частота обновлений
    world_model_update_every: int = 5     # обновлять world model каждые N шагов
    policy_update_every: int = 10         # обновлять policy каждые N шагов
    world_model_grad_steps: int = 1       # шагов градиента за обновление
    policy_grad_steps: int = 1

    # Скорости обучения
    world_model_lr: float = 3e-4
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4

    # Прочее
    grad_clip: float = 100.0
    device: str = "cpu"              # "cpu" или "cuda"


@dataclass
class FlyConfig:
    """Настройки тела мухи."""
    num_legs: int = 6                # количество ног
    joints_per_leg: int = 2          # суставов на ногу
    action_dim: int = 13             # 12 суставов + 1 поворот тела
    max_energy: float = 100.0        # максимальная энергия
    initial_energy: float = 50.0
    energy_drain: float = 0.1        # трата энергии за шаг движения
    standard_dt: float = 0.033       # стандартный временной шаг симуляции (сек)

    # Планирование весов (смешивание MPC + Policy)
    plan_weight_initial: float = 1.0    # начальный вес планирования
    plan_weight_final: float = 0.2      # финальный вес планирования
    plan_weight_decay_steps: int = 10000  # шагов до финального веса


@dataclass
class WorldConfig:
    """Настройки симулируемого мира."""
    size: float = 20.0               # размер мира
    num_food: int = 15               # количество еды
    num_poison: int = 5              # количество яда
    num_obstacles: int = 10          # количество препятствий
    food_reward: float = 10.0        # награда за еду
    poison_penalty: float = 15.0     # штраф за яд
    food_radius: float = 0.5         # радиус сбора еды


@dataclass
class Config:
    """Главная конфигурация всего проекта."""
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    motivation: MotivationConfig = field(default_factory=MotivationConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    fly: FlyConfig = field(default_factory=FlyConfig)
    world: WorldConfig = field(default_factory=WorldConfig)

    # Общие параметры симуляции
    max_episode_steps: int = 1000
    fps: int = 30
    seed: int = 42


# Глобальный экземпляр конфигурации
cfg = Config()
