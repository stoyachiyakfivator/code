# =============================================================================
# ui.py — 📊 HUD и интерфейс пользователя
# =============================================================================
# Отображает информацию на экране:
# - Энергия мухи (полоска)
# - Поколение и статистика
# - Количество знаний в мозге
# - График обучения (награда по поколениям)
# - FPS
# - Подсказки по управлению
# =============================================================================

import numpy as np
import time

try:
    from ursina import (
        Entity, Text, camera, color, Vec3, Vec2,
        WindowPanel, Slider, Button, window
    )
    URSINA_AVAILABLE = True
except ImportError:
    URSINA_AVAILABLE = False

import config


class HUD:
    """
    Heads-Up Display — информация на экране.

    Всё отображается поверх 3D сцены.
    """

    def __init__(self):
        if not URSINA_AVAILABLE:
            self.enabled = False
            return

        self.enabled = True
        self._last_fps_update = time.time()
        self._fps_counter = 0
        self._fps_display = 0.0

        # ─── Основная информация (левый верхний угол) ─────────────────────────
        self.info_text = Text(
            text='',
            position=(-0.85, 0.45),
            scale=1.2,
            color=color.white,
            background=True,
        )

        # ─── Энергия — полоска ────────────────────────────────────────────────
        # Фон полоски
        self.energy_bg = Entity(
            model='quad',
            color=color.rgba(0, 0, 0, 150),
            scale=(0.25, 0.025),
            position=(-0.72, 0.38),
            parent=camera.ui,
        )
        # Сама полоска
        self.energy_bar = Entity(
            model='quad',
            color=color.rgb(50, 220, 50),
            scale=(0.24, 0.022),
            position=(-0.72, 0.38),
            parent=camera.ui,
        )
        # Надпись "Энергия"
        self.energy_label = Text(
            text='⚡ ЭНЕРГИЯ',
            position=(-0.85, 0.40),
            scale=0.9,
            color=color.yellow,
        )

        # ─── График обучения (правый нижний угол) ─────────────────────────────
        self.graph_text = Text(
            text='',
            position=(0.35, -0.3),
            scale=0.8,
            color=color.cyan,
        )

        # ─── Управление (нижний центр) ────────────────────────────────────────
        self.controls_text = Text(
            text='[Space] Пауза  [Tab] Ускорить  [1/2/3] Камера  [V] Лучи  [R] Сброс',
            position=(-0.5, -0.45),
            scale=0.8,
            color=color.rgba(200, 200, 200, 180),
        )

        # ─── Заголовок ────────────────────────────────────────────────────────
        self.title_text = Text(
            text='🪰 Mini AGI Fly',
            position=(-0.15, 0.47),
            scale=1.5,
            color=color.yellow,
        )

        # ─── Сообщения (события) ──────────────────────────────────────────────
        self.event_text = Text(
            text='',
            position=(-0.3, 0.2),
            scale=2.0,
            color=color.white,
        )
        self._event_timer = 0.0

        # ─── Пауза ────────────────────────────────────────────────────────────
        self.pause_text = Text(
            text='⏸ ПАУЗА',
            position=(-0.08, 0.0),
            scale=3.0,
            color=color.yellow,
            enabled=False,
        )

    def show_event(self, text, event_color=None):
        """
        Показать кратковременное сообщение (еда, яд и т.д.).

        Args:
            text: текст сообщения
            event_color: цвет (None = белый)
        """
        if not self.enabled:
            return
        self.event_text.text = text
        self.event_text.color = event_color or color.white
        self._event_timer = 1.5

    def update(self, flies, evolution_stats, paused, dt):
        """
        Обновляем все элементы HUD.

        Args:
            flies: список мух
            evolution_stats: статистика эволюции
            paused: пауза ли
            dt: временной шаг
        """
        if not self.enabled:
            return

        # ─── FPS ──────────────────────────────────────────────────────────────
        self._fps_counter += 1
        now = time.time()
        if now - self._last_fps_update >= 0.5:
            self._fps_display = self._fps_counter / (now - self._last_fps_update)
            self._fps_counter = 0
            self._last_fps_update = now

        # ─── Лучшая муха ──────────────────────────────────────────────────────
        if flies:
            best_fly = max(flies, key=lambda f: f.energy)

            # Обновляем полоску энергии
            energy_ratio = best_fly.energy / config.FLY_MAX_ENERGY
            energy_ratio = max(0.0, min(1.0, energy_ratio))
            self.energy_bar.scale_x = 0.24 * energy_ratio

            # Цвет полоски зависит от уровня энергии
            if energy_ratio > 0.6:
                self.energy_bar.color = color.rgb(50, 220, 50)    # Зелёный
            elif energy_ratio > 0.3:
                self.energy_bar.color = color.rgb(255, 200, 0)    # Жёлтый
            else:
                self.energy_bar.color = color.rgb(255, 50, 50)    # Красный

            # Основная информация
            gen = evolution_stats.get('generation', 1)
            best_fitness = evolution_stats.get('all_time_best', 0)
            avg_food = evolution_stats.get('avg_food', 0)

            info_lines = [
                f"🧬 Поколение: {gen}",
                f"⚡ Энергия: {best_fly.energy:.0f}/{config.FLY_MAX_ENERGY:.0f}",
                f"🍎 Съедено: {best_fly.food_eaten}",
                f"☠️  Яд: {best_fly.poison_eaten}",
                f"👣 Шагов: {best_fly.age}",
                f"🏆 Рекорд: {best_fitness:.0f}",
                f"📈 Ср. еда/ген: {avg_food:.1f}",
                f"🖥️  FPS: {self._fps_display:.0f}",
            ]
            self.info_text.text = '\n'.join(info_lines)

        # ─── График обучения ──────────────────────────────────────────────────
        reward_hist = evolution_stats.get('reward_history', [])
        if len(reward_hist) >= 2:
            graph_lines = ["📊 Награды (последние поколения):"]
            # ASCII гистограмма
            recent = reward_hist[-10:]
            max_r = max(abs(r) for r in recent) if recent else 1
            for i, r in enumerate(recent):
                bar_len = int(abs(r) / max(max_r, 0.1) * 15)
                bar = '█' * bar_len
                sign = '+' if r >= 0 else '-'
                graph_lines.append(f"  {sign}{bar} {r:.0f}")
            self.graph_text.text = '\n'.join(graph_lines)

        # ─── Событие (fade out) ───────────────────────────────────────────────
        if self._event_timer > 0:
            self._event_timer -= dt
            alpha = int(min(255, self._event_timer * 255))
            self.event_text.color = color.rgba(
                self.event_text.color.r,
                self.event_text.color.g,
                self.event_text.color.b,
                alpha,
            )
            if self._event_timer <= 0:
                self.event_text.text = ''

        # ─── Пауза ────────────────────────────────────────────────────────────
        self.pause_text.enabled = paused

    def set_paused(self, paused):
        """Показать/скрыть надпись ПАУЗА."""
        if self.enabled:
            self.pause_text.enabled = paused


class ConsoleUI:
    """
    Консольный UI — для режима без Ursina.
    Выводит информацию в терминал.
    """

    def __init__(self):
        self._last_print = time.time()
        self._print_interval = 2.0  # Обновление каждые 2 секунды
        self._step = 0

    def update(self, flies, evolution_stats, generation_step):
        """Выводит статистику в консоль."""
        now = time.time()
        self._step += 1

        if now - self._last_print < self._print_interval:
            return

        self._last_print = now

        # Очищаем строку (простая анимация)
        print('\r' + ' ' * 80, end='\r')

        if not flies:
            return

        best_fly = max(flies, key=lambda f: f.energy)
        gen = evolution_stats.get('generation', 1)

        # Прогресс-бар энергии
        energy_ratio = best_fly.energy / config.FLY_MAX_ENERGY
        bar_len = 20
        filled = int(energy_ratio * bar_len)
        bar = '█' * filled + '░' * (bar_len - filled)

        print(f"\r🧬 Ген {gen:4d} | "
              f"⚡ [{bar}] {best_fly.energy:.0f} | "
              f"🍎 {best_fly.food_eaten:3d} | "
              f"☠️  {best_fly.poison_eaten:3d} | "
              f"👣 {best_fly.age:5d} | "
              f"Шаг: {generation_step:5d}/{config.GENERATION_STEPS}",
              end='', flush=True)

    def print_generation_result(self, evolution_stats):
        """Выводит результаты поколения."""
        print()  # Новая строка
        print("─" * 70)
        gen = evolution_stats.get('generation', 1)
        best_f = evolution_stats.get('best_fitness', 0)
        avg_f = evolution_stats.get('avg_fitness', 0)
        avg_food = evolution_stats.get('avg_food', 0)
        avg_poison = evolution_stats.get('avg_poison', 0)
        print(f"  Поколение {gen} завершено:")
        print(f"  🏆 Лучшая приспособленность: {best_f:.1f}")
        print(f"  📊 Средняя приспособленность: {avg_f:.1f}")
        print(f"  🍎 Средняя еда: {avg_food:.1f} | ☠️  Средний яд: {avg_poison:.1f}")
        print("─" * 70)
