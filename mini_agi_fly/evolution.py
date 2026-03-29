# =============================================================================
# evolution.py — 🧬 Эволюция: передача мозга, мутации, отбор
# =============================================================================
# Эволюционная стратегия:
#
# 1. Несколько мух живут одновременно
# 2. В конце поколения оцениваем приспособленность каждой
# 3. Лучшие мухи "передают" свои веса следующему поколению
# 4. С небольшой вероятностью применяем мутации
#
# Это похоже на биологическую эволюцию, но ускоренная.
# Комбинируется с PPO для более быстрого обучения.
# =============================================================================

import numpy as np
import copy
import os
import json
import torch

import config
from brain import PPOTrainer


class GenerationStats:
    """Статистика одного поколения."""

    def __init__(self, generation):
        self.generation = generation
        self.total_reward = []
        self.food_eaten = []
        self.poison_eaten = []
        self.age = []
        self.fitness = []

    def add_fly_result(self, fly):
        """Добавляем результат мухи."""
        self.total_reward.append(fly.total_reward)
        self.food_eaten.append(fly.food_eaten)
        self.poison_eaten.append(fly.poison_eaten)
        self.age.append(fly.age)
        self.fitness.append(fly.get_fitness())

    def summary(self):
        """Краткая сводка поколения."""
        if not self.fitness:
            return {}
        return {
            'generation': self.generation,
            'best_fitness': max(self.fitness),
            'avg_fitness': np.mean(self.fitness),
            'avg_food': np.mean(self.food_eaten),
            'avg_poison': np.mean(self.poison_eaten),
            'avg_age': np.mean(self.age),
            'avg_reward': np.mean(self.total_reward),
        }


class Evolution:
    """
    Эволюционный менеджер.

    Управляет популяцией мух, отбором лучших,
    передачей весов и мутациями.
    """

    def __init__(self, device='cpu'):
        self.device = device
        self.generation = 1
        self.history = []         # История поколений
        self.all_time_best = None  # Лучшие веса за всё время
        self.all_time_best_fitness = float('-inf')

        # Каждая муха имеет свой тренер (нейросеть)
        # Но все используют ОБЩИЙ БУФЕР ОПЫТА для PPO
        self.trainers = [PPOTrainer(device) for _ in range(config.NUM_FLIES)]
        self.current_gen_stats = GenerationStats(self.generation)

        # Для сохранения истории обучения (графики)
        self.reward_history = []     # Награды по поколениям
        self.fitness_history = []    # Приспособленность по поколениям

    def get_trainer(self, fly_idx):
        """Получить тренер для мухи с данным индексом."""
        return self.trainers[fly_idx % len(self.trainers)]

    def evaluate_generation(self, flies):
        """
        Оцениваем всех мух поколения.

        Args:
            flies: список объектов Fly

        Returns:
            sorted_indices: индексы мух, отсортированные по приспособленности (лучшие первые)
        """
        stats = GenerationStats(self.generation)
        fitnesses = []

        for i, fly in enumerate(flies):
            stats.add_fly_result(fly)
            fitnesses.append((i, fly.get_fitness()))

        # Сортируем по приспособленности (лучшие первые)
        fitnesses.sort(key=lambda x: x[1], reverse=True)
        sorted_indices = [idx for idx, _ in fitnesses]

        # Сохраняем статистику
        summary = stats.summary()
        self.history.append(summary)
        self.current_gen_stats = stats

        # Обновляем исторические данные для графиков
        if summary:
            self.reward_history.append(summary.get('avg_reward', 0))
            self.fitness_history.append(summary.get('avg_fitness', 0))

        # Обновляем лучшие веса за всё время
        best_idx = sorted_indices[0]
        best_fitness = flies[best_idx].get_fitness()
        if best_fitness > self.all_time_best_fitness:
            self.all_time_best_fitness = best_fitness
            self.all_time_best = self.trainers[best_idx].clone_weights()

        return sorted_indices

    def breed_next_generation(self, sorted_indices):
        """
        Создаём следующее поколение.

        Стратегия:
        - Лучшие TOP_K_PARENTS мухи передают веса
        - Остальные получают мутированные копии лучших

        Args:
            sorted_indices: индексы мух по убыванию приспособленности
        """
        parents = sorted_indices[:config.TOP_K_PARENTS]
        parent_weights = [self.trainers[i].clone_weights() for i in parents]

        print(f"\n🧬 Поколение {self.generation} завершено!")
        if self.current_gen_stats.fitness:
            summary = self.current_gen_stats.summary()
            print(f"   Лучшая приспособленность: {summary['best_fitness']:.1f}")
            print(f"   Средняя еда: {summary['avg_food']:.1f}")
            print(f"   Рекорд всех времён: {self.all_time_best_fitness:.1f}")

        self.generation += 1

        # Создаём следующее поколение
        for i, trainer in enumerate(self.trainers):
            if i < config.TOP_K_PARENTS:
                # Лучшие мухи — сохраняем их веса (elitism)
                # Только очищаем буфер
                trainer.reset_buffer()
            else:
                # Остальные — мутированные копии родителей
                parent_idx = i % len(parent_weights)
                parent_w = parent_weights[parent_idx]
                mutated_w = trainer.mutate_weights(parent_w)

                # Устанавливаем мутированные веса
                trainer.set_weights(mutated_w)
                trainer.reset_buffer()

    def crossover_weights(self, weights1, weights2):
        """
        Скрещивание весов двух нейросетей.

        Для каждого параметра случайно выбираем из родителя 1 или 2.

        Args:
            weights1, weights2: словари с весами

        Returns:
            dict: скрещенные веса
        """
        child_weights = {}
        for k in weights1:
            # Маска для выбора генов
            if weights1[k].dim() == 0:
                # Скалярный параметр
                child_weights[k] = weights1[k] if np.random.rand() > 0.5 else weights2[k]
            else:
                mask = torch.rand_like(weights1[k].float()) > 0.5
                child_weights[k] = torch.where(mask, weights1[k], weights2[k])

        return child_weights

    def save(self, path):
        """Сохранение состояния эволюции."""
        os.makedirs(path, exist_ok=True)

        # Сохраняем все нейросети
        for i, trainer in enumerate(self.trainers):
            trainer.save(os.path.join(path, f'trainer_{i}.pt'))

        # Сохраняем лучшие веса
        if self.all_time_best is not None:
            torch.save(self.all_time_best, os.path.join(path, 'best_weights.pt'))

        # Сохраняем историю
        meta = {
            'generation': self.generation,
            'all_time_best_fitness': self.all_time_best_fitness,
            'reward_history': self.reward_history,
            'fitness_history': self.fitness_history,
        }
        with open(os.path.join(path, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        print(f"💾 Сохранено поколение {self.generation} → {path}")

    def load(self, path):
        """Загрузка состояния эволюции."""
        if not os.path.exists(path):
            return False

        # Загружаем нейросети
        for i, trainer in enumerate(self.trainers):
            trainer_path = os.path.join(path, f'trainer_{i}.pt')
            if os.path.exists(trainer_path):
                trainer.load(trainer_path)

        # Загружаем лучшие веса
        best_path = os.path.join(path, 'best_weights.pt')
        if os.path.exists(best_path):
            self.all_time_best = torch.load(best_path, map_location=self.device)

        # Загружаем историю
        meta_path = os.path.join(path, 'meta.json')
        if os.path.exists(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            self.generation = meta.get('generation', 1)
            self.all_time_best_fitness = meta.get('all_time_best_fitness', float('-inf'))
            self.reward_history = meta.get('reward_history', [])
            self.fitness_history = meta.get('fitness_history', [])

        print(f"📂 Загружено поколение {self.generation}")
        return True

    def get_stats(self):
        """Статистика для UI."""
        summary = self.current_gen_stats.summary() if self.current_gen_stats.fitness else {}
        return {
            'generation': self.generation,
            'all_time_best': self.all_time_best_fitness,
            'reward_history': self.reward_history[-50:],   # Последние 50 поколений
            'fitness_history': self.fitness_history[-50:],
            **summary,
        }
