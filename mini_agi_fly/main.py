# =============================================================================
# main.py — 🚀 Точка входа. Запуск симуляции.
# =============================================================================
# Здесь всё собирается вместе:
# 1. Создаём мир
# 2. Создаём мух с мозгами
# 3. Запускаем цикл симуляции
# 4. Учим мух через PPO
# 5. Эволюция в конце каждого поколения
#
# Запуск:
#   python main.py           — с 3D визуализацией
#   python main.py --headless — без визуализации (быстрее)
#   python main.py --load     — загрузить сохранение
# =============================================================================

import sys
import os
import argparse
import numpy as np
import time

# Добавляем текущую директорию в путь
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config

# Проверяем наличие зависимостей
def check_dependencies():
    """Проверяем что всё установлено."""
    missing = []
    try:
        import torch
    except ImportError:
        missing.append('torch')
    try:
        import numpy
    except ImportError:
        missing.append('numpy')

    if missing:
        print(f"❌ Не установлены зависимости: {', '.join(missing)}")
        print(f"   Установи их: pip install {' '.join(missing)}")
        sys.exit(1)

check_dependencies()

from world import World
from fly import Fly
from brain import PPOTrainer
from evolution import Evolution
from ui import HUD, ConsoleUI


# ─────────────────────────────────────────────────────────────────────────────
# Аргументы командной строки
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Mini AGI Fly Simulation')
parser.add_argument('--headless', action='store_true',
                    help='Запуск без графики (быстрое обучение)')
parser.add_argument('--load', action='store_true',
                    help='Загрузить сохранённое состояние')
parser.add_argument('--flies', type=int, default=config.NUM_FLIES,
                    help=f'Количество мух (по умолчанию {config.NUM_FLIES})')
parser.add_argument('--save-dir', type=str, default=config.SAVE_DIR,
                    help='Директория для сохранений')
args = parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Симуляция без Ursina (headless режим)
# ─────────────────────────────────────────────────────────────────────────────
class HeadlessSimulation:
    """
    Симуляция без графики.
    Максимальная скорость обучения.
    """

    def __init__(self):
        print("\n" + "═" * 60)
        print("  🪰 Mini AGI Fly — Симуляция мухи с AGI")
        print("  Режим: HEADLESS (без графики, максимальная скорость)")
        print("═" * 60)

        # Создаём мир
        self.world = World()

        # Создаём мух
        num_flies = args.flies
        self.flies = [Fly(self.world, i) for i in range(num_flies)]
        for fly in self.flies:
            fly.reset()

        # Эволюция (содержит нейросети)
        self.evolution = Evolution()

        # Консольный UI
        self.console_ui = ConsoleUI()

        # Загружаем если нужно
        if args.load or config.AUTO_LOAD:
            self.evolution.load(args.save_dir)

        self.generation_step = 0
        self.total_steps = 0
        self.paused = False

        print(f"\n📌 Настройки:")
        print(f"   🪰 Мух: {num_flies}")
        print(f"   🧠 Размер входа: {config.INPUT_SIZE}")
        print(f"   🎯 Размер действия: {config.ACTION_SIZE}")
        print(f"   📈 Шагов/поколение: {config.GENERATION_STEPS}")
        print(f"   🧬 Всего поколений: бесконечно")
        print(f"\n  Ctrl+C для выхода\n")

    def run(self):
        """Главный цикл симуляции."""
        dt = config.PHYSICS_DT

        try:
            while True:
                self._simulation_step(dt)

        except KeyboardInterrupt:
            print("\n\n⚠️  Симуляция остановлена пользователем")
            self._save()

    def _simulation_step(self, dt):
        """Один шаг симуляции."""
        self.generation_step += 1
        self.total_steps += 1

        # ─── Обновляем мир ────────────────────────────────────────────────────
        active_fly_pos = self.flies[0].pos if self.flies else None
        self.world.update(dt, active_fly_pos)

        # ─── Шаг каждой мухи ──────────────────────────────────────────────────
        all_done = True
        for i, fly in enumerate(self.flies):
            if not fly.alive:
                continue

            all_done = False
            trainer = self.evolution.get_trainer(i)

            # Получаем наблюдение
            obs = fly.get_observation()

            # Получаем действие от нейросети
            action, log_prob, value, new_lstm_state = trainer.get_action(obs, fly.lstm_state)
            fly.lstm_state = new_lstm_state

            # Сохраняем предыдущее наблюдение для ICM
            prev_obs = obs.copy()

            # Выполняем действие
            reward, done, info = fly.step(action, dt)

            # Добавляем curiosity reward
            if trainer.icm is not None:
                new_obs = fly.get_observation()
                curiosity_r = trainer.add_icm_reward(prev_obs, new_obs, action)
                reward += curiosity_r

            # Сохраняем опыт в буфер
            trainer.store(obs, action, log_prob, value, reward, float(done), fly.lstm_state)

            # PPO обновление если накопили достаточно опыта
            if len(trainer.buf_obs) >= config.ROLLOUT_STEPS:
                new_obs = fly.get_observation()
                losses = trainer.update(new_obs, fly.lstm_state)

        # ─── Обновляем UI ─────────────────────────────────────────────────────
        if self.generation_step % 100 == 0:
            stats = self.evolution.get_stats()
            self.console_ui.update(self.flies, stats, self.generation_step)

        # ─── Конец поколения ──────────────────────────────────────────────────
        if all_done or self.generation_step >= config.GENERATION_STEPS:
            stats = self.evolution.get_stats()
            self.console_ui.print_generation_result(stats)

            # Эволюция: оцениваем и создаём новое поколение
            sorted_indices = self.evolution.evaluate_generation(self.flies)
            self.evolution.breed_next_generation(sorted_indices)

            # Сбрасываем всё
            self.world.reset()
            for fly in self.flies:
                fly.reset()

            self.generation_step = 0

            # Сохраняем периодически
            if self.evolution.generation % config.SAVE_INTERVAL == 0:
                self._save()

    def _save(self):
        """Сохраняем прогресс."""
        self.evolution.save(args.save_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Симуляция с Ursina (3D режим)
# ─────────────────────────────────────────────────────────────────────────────
class UrsinaSimulation:
    """
    Полная симуляция с 3D визуализацией на Ursina.
    """

    def __init__(self, app):
        """
        Args:
            app: Ursina application
        """
        print("\n" + "═" * 60)
        print("  🪰 Mini AGI Fly — 3D Симуляция")
        print("  Режим: 3D ВИЗУАЛИЗАЦИЯ (Ursina)")
        print("═" * 60)

        self.app = app

        # Создаём мир и мух
        self.world = World()
        num_flies = args.flies
        self.flies = [Fly(self.world, i) for i in range(num_flies)]
        for fly in self.flies:
            fly.reset()

        # Эволюция
        self.evolution = Evolution()

        # Загружаем если нужно
        if args.load or config.AUTO_LOAD:
            self.evolution.load(args.save_dir)

        # Рендерер
        from renderer import Renderer
        self.renderer = Renderer(self.world, self.flies)

        # HUD
        self.hud = HUD()

        # Состояние
        self.paused = False
        self.fast_mode = False
        self.show_rays = config.SHOW_RAYS
        self.generation_step = 0
        self.total_steps = 0

        print(f"\n  ✅ Сцена создана!")
        print(f"  🪰 Мух: {num_flies}")
        print(f"\n  Управление:")
        print(f"  Space — пауза | Tab — ускорить | 1/2/3 — камера")
        print(f"  V — лучи зрения | R — сброс | Esc — выход\n")

    def update(self):
        """
        Главный цикл — вызывается Ursina каждый кадр.
        """
        from ursina import time as ursina_time, held_keys

        dt = ursina_time.dt
        if dt <= 0 or dt > 0.1:
            dt = config.PHYSICS_DT

        # ─── Обработка клавиш ────────────────────────────────────────────────
        self._handle_input()

        if self.paused:
            return

        # В fast mode делаем несколько шагов за кадр
        steps_per_frame = config.FAST_MODE_MULTIPLIER if self.fast_mode else 1

        for _ in range(steps_per_frame):
            self._simulation_step(dt / steps_per_frame if self.fast_mode else dt)

        # ─── Обновляем визуализацию ───────────────────────────────────────────
        if not self.fast_mode:
            self.renderer.update(dt)

        # ─── Обновляем HUD ────────────────────────────────────────────────────
        stats = self.evolution.get_stats()
        self.hud.update(self.flies, stats, self.paused, dt)

    def _handle_input(self):
        """Обработка нажатий клавиш."""
        try:
            from ursina import held_keys, mouse
        except ImportError:
            return

        # Space — пауза
        if held_keys.get('space'):
            self._toggle_pause()
            time.sleep(0.2)  # Защита от двойного нажатия

        # Tab — fast mode
        if held_keys.get('tab'):
            self.fast_mode = not self.fast_mode
            mode_name = "БЫСТРЫЙ" if self.fast_mode else "НОРМАЛЬНЫЙ"
            self.hud.show_event(f"⚡ Режим: {mode_name}")
            time.sleep(0.2)

        # 1/2/3 — камера
        if held_keys.get('1'):
            self.renderer.set_camera_mode(1)
            self.hud.show_event("📷 Камера: Следование", color.cyan if URSINA_AVAILABLE else None)
            time.sleep(0.2)
        elif held_keys.get('2'):
            self.renderer.set_camera_mode(2)
            self.hud.show_event("📷 Камера: Сверху")
            time.sleep(0.2)
        elif held_keys.get('3'):
            self.renderer.set_camera_mode(3)
            self.hud.show_event("📷 Камера: Орбита")
            time.sleep(0.2)

        # V — лучи зрения
        if held_keys.get('v'):
            self.show_rays = not self.show_rays
            self.renderer.set_rays_visible(self.show_rays)
            status = "ВКЛ" if self.show_rays else "ВЫКЛ"
            self.hud.show_event(f"👁️ Лучи зрения: {status}")
            time.sleep(0.2)

        # R — сброс
        if held_keys.get('r'):
            self._reset()
            self.hud.show_event("🔄 Сброс симуляции")
            time.sleep(0.3)

    def _toggle_pause(self):
        """Пауза/продолжение."""
        self.paused = not self.paused
        self.hud.set_paused(self.paused)

    def _simulation_step(self, dt):
        """Один шаг симуляции."""
        self.generation_step += 1
        self.total_steps += 1

        # Обновляем мир
        active_fly_pos = self.flies[0].pos if self.flies else None
        self.world.update(dt, active_fly_pos)

        # Шаг каждой мухи
        all_done = True
        for i, fly in enumerate(self.flies):
            if not fly.alive:
                continue
            all_done = False

            trainer = self.evolution.get_trainer(i)
            obs = fly.get_observation()

            action, log_prob, value, new_lstm_state = trainer.get_action(obs, fly.lstm_state)
            fly.lstm_state = new_lstm_state

            prev_obs = obs.copy()
            reward, done, info = fly.step(action, dt)

            # Curiosity reward
            if trainer.icm is not None:
                new_obs = fly.get_observation()
                curiosity_r = trainer.add_icm_reward(prev_obs, new_obs, action)
                reward += curiosity_r

            trainer.store(obs, action, log_prob, value, reward, float(done), fly.lstm_state)

            # PPO обновление
            if len(trainer.buf_obs) >= config.ROLLOUT_STEPS:
                new_obs = fly.get_observation()
                trainer.update(new_obs, fly.lstm_state)

        # Конец поколения
        if all_done or self.generation_step >= config.GENERATION_STEPS:
            sorted_indices = self.evolution.evaluate_generation(self.flies)
            self.evolution.breed_next_generation(sorted_indices)

            self.world.reset()
            for fly in self.flies:
                fly.reset()

            self.generation_step = 0

            if self.evolution.generation % config.SAVE_INTERVAL == 0:
                self.evolution.save(args.save_dir)

    def _reset(self):
        """Полный сброс."""
        self.world.reset()
        for fly in self.flies:
            fly.reset()
        self.generation_step = 0

    def input(self, key):
        """
        Обработчик клавиш Ursina.
        Ursina вызывает этот метод автоматически.
        """
        if key == 'space':
            self._toggle_pause()
        elif key == 'tab':
            self.fast_mode = not self.fast_mode
        elif key == '1':
            self.renderer.set_camera_mode(1)
        elif key == '2':
            self.renderer.set_camera_mode(2)
        elif key == '3':
            self.renderer.set_camera_mode(3)
        elif key == 'v':
            self.show_rays = not self.show_rays
            self.renderer.set_rays_visible(self.show_rays)
        elif key == 'r':
            self._reset()
        elif key == 'escape':
            self.evolution.save(args.save_dir)
            import sys
            sys.exit(0)


# Флаг для управления в update
URSINA_AVAILABLE = False
try:
    from ursina import color as ursina_color
    URSINA_AVAILABLE = True
except ImportError:
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Точка входа
# ─────────────────────────────────────────────────────────────────────────────
def main():
    """Главная функция."""

    if args.headless:
        # ─── Режим без графики ────────────────────────────────────────────────
        sim = HeadlessSimulation()
        sim.run()

    else:
        # ─── Режим с Ursina 3D ────────────────────────────────────────────────
        try:
            from ursina import Ursina, window, application
            from ursina import time as ursina_time

            # Создаём приложение Ursina
            app = Ursina(
                title=config.WINDOW_TITLE,
                borderless=False,
                fullscreen=False,
                development_mode=False,
            )

            # Настройки окна
            window.fps_counter.enabled = True
            window.exit_button.visible = False
            if hasattr(window, 'size'):
                window.size = (config.WINDOW_WIDTH, config.WINDOW_HEIGHT)

            # Создаём симуляцию
            sim = UrsinaSimulation(app)

            # Подключаем обновление
            from ursina import Entity

            class SimUpdater(Entity):
                """Невидимая Entity которая вызывает update() каждый кадр."""
                def __init__(self, simulation):
                    super().__init__()
                    self.sim = simulation

                def update(self):
                    self.sim.update()

                def input(self, key):
                    self.sim.input(key)

            updater = SimUpdater(sim)

            # Запускаем!
            app.run()

        except ImportError as e:
            print(f"\n⚠️  Ursina не установлена: {e}")
            print("   Установи: pip install ursina")
            print("   Или запусти в headless режиме: python main.py --headless\n")

            # Автоматически переключаемся в headless
            print("🔄 Автоматически переключаюсь в headless режим...\n")
            sim = HeadlessSimulation()
            sim.run()

        except Exception as e:
            print(f"\n❌ Ошибка при запуске Ursina: {e}")
            import traceback
            traceback.print_exc()
            print("\n🔄 Переключаюсь в headless режим...")
            sim = HeadlessSimulation()
            sim.run()


if __name__ == '__main__':
    main()
