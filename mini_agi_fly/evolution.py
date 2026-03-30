"""
🧬 Эволюция (Evolution)
========================
Эволюционный алгоритм для популяции мух.
Лучшие мухи передают свои "гены" (веса нейросетей) следующему поколению.

Алгоритм:
1. Оцениваем каждую муху по фитнесу (выживаемость, еда)
2. Отбираем лучших (элитизм)
3. Создаём потомков через мутацию весов
4. Следующее поколение = элита + потомки
"""

import numpy as np
import torch
import copy
from typing import List, Tuple, Optional

from .brain import FlyBrain
from .config import cfg


class Individual:
    """Один индивид в популяции — муха с мозгом."""

    def __init__(self, brain: FlyBrain):
        self.brain = brain
        self.fitness = 0.0        # суммарный фитнес за эпизод
        self.food_eaten = 0       # съедено еды
        self.steps_alive = 0      # шагов прожито
        self.generation = 0       # номер поколения

    def reset_fitness(self):
        """Сбрасывает фитнес для нового эпизода."""
        self.fitness = 0.0
        self.food_eaten = 0
        self.steps_alive = 0


class EvolutionManager:
    """
    Менеджер эволюции популяции мух.
    Управляет отбором, скрещиванием и мутацией.
    """

    def __init__(
        self,
        population_size: int = 4,
        elite_fraction: float = 0.5,
        mutation_rate: float = 0.1,
        mutation_std: float = 0.02,
    ):
        self.population_size = population_size
        self.elite_count = max(1, int(population_size * elite_fraction))
        self.mutation_rate = mutation_rate
        self.mutation_std = mutation_std
        self.generation = 0

        # Создаём начальную популяцию
        self.population: List[Individual] = [
            Individual(FlyBrain()) for _ in range(population_size)
        ]

    def get_best(self) -> Individual:
        """Возвращает лучшего индивида."""
        return max(self.population, key=lambda x: x.fitness)

    def evolve(self) -> List[Individual]:
        """
        Выполняет один шаг эволюции.
        Возвращает новую популяцию.
        """
        # Сортируем по фитнесу
        sorted_pop = sorted(self.population, key=lambda x: x.fitness, reverse=True)

        # Элита переходит без изменений
        elite = sorted_pop[:self.elite_count]
        new_pop = list(elite)

        # Добираем потомков через мутацию лучших
        while len(new_pop) < self.population_size:
            # Выбираем родителя из элиты
            parent = elite[np.random.randint(len(elite))]
            child = self._mutate(parent)
            child.generation = self.generation + 1
            new_pop.append(child)

        self.generation += 1
        self.population = new_pop[:self.population_size]

        return self.population

    def _mutate(self, individual: Individual) -> Individual:
        """
        Создаёт мутировавшего потомка.
        Добавляет шум к весам нейросети с вероятностью mutation_rate.
        """
        # Глубокое копирование мозга
        new_brain = FlyBrain()

        # Копируем веса + добавляем шум
        src_state = individual.brain.perception.state_dict()
        dst_state = new_brain.perception.state_dict()
        for key in src_state:
            param = src_state[key].clone()
            if np.random.random() < self.mutation_rate:
                noise = torch.randn_like(param) * self.mutation_std
                param = param + noise
            dst_state[key] = param
        new_brain.perception.load_state_dict(dst_state)

        # Аналогично для world model и policy
        for src_model, dst_model in [
            (individual.brain.world_model, new_brain.world_model),
            (individual.brain.policy, new_brain.policy),
        ]:
            src_sd = src_model.state_dict()
            dst_sd = dst_model.state_dict()
            for key in src_sd:
                param = src_sd[key].clone()
                if np.random.random() < self.mutation_rate:
                    noise = torch.randn_like(param.float()) * self.mutation_std
                    param = param.float() + noise
                dst_sd[key] = param
            dst_model.load_state_dict(dst_sd)

        child = Individual(new_brain)
        return child

    def print_stats(self):
        """Выводит статистику поколения."""
        fitnesses = [ind.fitness for ind in self.population]
        best = max(fitnesses)
        avg = np.mean(fitnesses)
        print(
            f"Поколение {self.generation}: "
            f"лучший={best:.1f}, средний={avg:.1f}, "
            f"лучший_еда={self.get_best().food_eaten}"
        )
