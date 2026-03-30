"""
🚀 Главная точка входа симуляции Mini AGI Fly
=============================================
Запускает симуляцию мухи с настоящим AGI мозгом из 5 модулей.

Использование:
    python main.py                    # обычный режим с визуализацией
    python main.py --headless         # быстрое обучение без графики
    python main.py --load brain.pt    # загрузить сохранённый мозг
    python main.py --visualize-brain  # показать внутренние состояния мозга
    python main.py --evolution        # режим эволюции (несколько мух)
"""

import argparse
import time
import numpy as np
import sys
import os

# Добавляем родительскую директорию в path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mini_agi_fly.config import cfg
from mini_agi_fly.brain import FlyBrain
from mini_agi_fly.fly import Fly
from mini_agi_fly.world import World
from mini_agi_fly.vision import RaycastVision
from mini_agi_fly.renderer import Renderer
from mini_agi_fly.ui import HUD
from mini_agi_fly.evolution import EvolutionManager


def build_observation(fly: Fly, vision: RaycastVision, world: World) -> dict:
    """
    Формирует словарь наблюдений для мозга.
    Объединяет: raycasting + проприоцепция + внутреннее состояние
    """
    rays = vision.cast(fly.position, fly.rotation, world)
    proprio = fly.get_proprioception()
    internal = fly.get_internal_state_array()

    return {
        'rays': rays,                    # [num_rays * 2]
        'proprioception': proprio,       # [24]
        'internal_state': internal,      # [3]
    }


def run_simulation(args):
    """Запускает основной цикл симуляции."""
    headless = args.headless
    visualize_brain = args.visualize_brain

    # Инициализация компонентов
    fly = Fly(cfg.fly)
    world = World(cfg.world, seed=cfg.seed)
    vision = RaycastVision(
        num_rays=cfg.perception.ray_count,
        max_distance=10.0,
    )
    brain = FlyBrain(cfg)
    renderer = Renderer(headless=headless, visualize_brain=visualize_brain)
    hud = HUD(headless=headless)

    # Загружаем мозг если указано
    if args.load and os.path.exists(args.load):
        print(f"Загружаем мозг из {args.load}...")
        brain.load(args.load)

    # Начальный спавн
    spawn_pos = world.find_safe_spawn()
    fly.reset(spawn_pos)
    brain.reset()

    print("=" * 60)
    print("🪰🧠 Mini AGI Fly — запуск симуляции")
    print("=" * 60)
    print(f"Мозг: {sum(p.numel() for p in brain.perception.parameters()):,} параметров (Perception)")
    print(f"      {sum(p.numel() for p in brain.world_model.parameters()):,} параметров (World Model)")
    print(f"      {sum(p.numel() for p in brain.policy.parameters()):,} параметров (Policy)")
    print(f"Мир: {cfg.world.num_food} еды, {cfg.world.num_poison} яда, {cfg.world.num_obstacles} препятствий")
    print(f"Режим: {'headless' if headless else 'visualize'}")
    print("=" * 60)

    step = 0
    episode = 0
    episode_reward = 0.0
    fps_counter = 0
    fps_time = time.time()
    current_fps = 0.0

    # Основной цикл
    max_steps = args.max_steps if args.max_steps > 0 else float('inf')

    while step < max_steps:
        # FPS
        fps_counter += 1
        if time.time() - fps_time > 1.0:
            current_fps = fps_counter / (time.time() - fps_time)
            fps_counter = 0
            fps_time = time.time()

        # Строим наблюдение
        obs = build_observation(fly, vision, world)

        # Делаем шаг в мире
        extrinsic_reward, world_events = world.step(fly.position)

        # Обновляем внутреннее состояние мухи
        if world_events['ate_food']:
            fly.on_eat_food()
        if world_events['ate_poison']:
            fly.on_eat_poison()

        # Корректируем позицию (не выходить за границы)
        fly.position = world.clamp_position(fly.position)

        done = not fly.is_alive or step % cfg.max_episode_steps == 0

        # Шаг мозга: наблюдение → действие
        action = brain.step(
            observation=obs,
            extrinsic_reward=extrinsic_reward,
            done=done,
            events=world_events,
        )

        # Применяем действие к телу
        fly.apply_action(action)

        episode_reward += extrinsic_reward

        # Обновляем HUD
        hud.update(fly, brain, step, extrinsic_reward)

        # Рендерим
        if not headless and step % 1 == 0:
            renderer.render(fly, world, brain, step)
            if renderer.engine == 'pygame':
                screen = renderer._pygame_screen
                hud.render(screen, fly, brain, step, current_fps)
                renderer._pygame.display.flip()

        hud.print_stats(fly, brain, step)

        # Конец эпизода
        if done:
            episode += 1
            if headless or episode % 10 == 0:
                print(
                    f"Эпизод {episode}: "
                    f"шаги={step % cfg.max_episode_steps}, "
                    f"награда={episode_reward:.1f}, "
                    f"еда={world.total_food_eaten}"
                )

            # Сбрасываем
            spawn_pos = world.find_safe_spawn()
            fly.reset(spawn_pos)
            brain.reset()
            world.reset()
            episode_reward = 0.0

        step += 1

        # Небольшая задержка для визуализации
        if not headless:
            time.sleep(0.01)

        # Сохраняем периодически
        if step % 5000 == 0 and args.save:
            brain.save(args.save)
            print(f"💾 Мозг сохранён в {args.save}")

    renderer.close()
    if args.save:
        brain.save(args.save)
        print(f"💾 Финальный мозг сохранён в {args.save}")


def run_evolution(args):
    """Запускает режим эволюции: несколько мух конкурируют."""
    print("🧬 Режим эволюции: популяция мух")

    evo = EvolutionManager(
        population_size=args.pop_size,
        elite_fraction=0.5,
        mutation_rate=0.1,
        mutation_std=0.02,
    )

    world = World(cfg.world)
    vision = RaycastVision(num_rays=cfg.perception.ray_count)

    for gen in range(args.generations):
        print(f"\n=== Поколение {gen + 1}/{args.generations} ===")

        # Оцениваем каждого индивида
        for ind_idx, individual in enumerate(evo.population):
            fly = Fly(cfg.fly)
            brain = individual.brain

            spawn_pos = world.find_safe_spawn()
            fly.reset(spawn_pos)
            brain.reset()
            world.reset()

            total_reward = 0.0
            individual.reset_fitness()

            for step in range(args.episode_steps):
                obs = build_observation(fly, vision, world)
                ext_reward, events = world.step(fly.position)

                if events['ate_food']:
                    fly.on_eat_food()
                    individual.food_eaten += 1
                if events['ate_poison']:
                    fly.on_eat_poison()

                fly.position = world.clamp_position(fly.position)
                done = not fly.is_alive

                action = brain.step(obs, ext_reward, done, events)
                fly.apply_action(action)

                total_reward += ext_reward
                individual.steps_alive += 1

                if done:
                    break

            individual.fitness = total_reward + individual.food_eaten * 5.0
            print(
                f"  Муха {ind_idx + 1}: "
                f"фитнес={individual.fitness:.1f}, "
                f"еда={individual.food_eaten}, "
                f"шагов={individual.steps_alive}"
            )

        evo.evolve()
        evo.print_stats()


def main():
    parser = argparse.ArgumentParser(
        description="🪰🧠 Mini AGI Fly — симуляция AGI мухи"
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Запуск без графики (быстрее обучение)"
    )
    parser.add_argument(
        "--visualize-brain", action="store_true",
        help="Показывать внутренние состояния мозга"
    )
    parser.add_argument(
        "--load", type=str, default="",
        help="Путь к сохранённому мозгу (brain.pt)"
    )
    parser.add_argument(
        "--save", type=str, default="brain.pt",
        help="Путь для сохранения мозга"
    )
    parser.add_argument(
        "--max-steps", type=int, default=0,
        help="Максимум шагов (0 = бесконечно)"
    )
    parser.add_argument(
        "--evolution", action="store_true",
        help="Режим эволюции (несколько мух)"
    )
    parser.add_argument(
        "--pop-size", type=int, default=4,
        help="Размер популяции для эволюции"
    )
    parser.add_argument(
        "--generations", type=int, default=10,
        help="Число поколений для эволюции"
    )
    parser.add_argument(
        "--episode-steps", type=int, default=500,
        help="Шагов на эпизод в режиме эволюции"
    )

    args = parser.parse_args()

    if args.evolution:
        run_evolution(args)
    else:
        run_simulation(args)


if __name__ == "__main__":
    main()
