"""
📊 HUD (Heads-Up Display) — интерфейс симуляции
================================================
Отображает информацию о состоянии мухи:
- Hunger bar (голод)
- Safety bar (безопасность)
- Curiosity level (любопытство)
- World model loss (насколько хорошо предсказывает мир)
- Planning visualization (лучший план)
- FPS, шаги, статистика
"""

import numpy as np
from typing import Optional, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from .fly import Fly
    from .brain import FlyBrain


class HUD:
    """
    Heads-Up Display для симуляции.
    Рендерит статистику поверх визуализации мира.
    """

    def __init__(self, headless: bool = False):
        self.headless = headless
        self._pygame = None
        self._font = None
        self._small_font = None

        if not headless:
            self._init_hud()

        # История для графиков
        self._reward_history = []
        self._loss_history = []
        self._max_history = 200

    def _init_hud(self):
        """Инициализирует шрифты для HUD."""
        try:
            import pygame
            self._pygame = pygame
            self._font = pygame.font.SysFont("monospace", 14, bold=True)
            self._small_font = pygame.font.SysFont("monospace", 12)
        except ImportError:
            pass

    def update(self, fly: 'Fly', brain: Optional['FlyBrain'], step: int, reward: float):
        """Обновляет историю данных."""
        self._reward_history.append(reward)
        if len(self._reward_history) > self._max_history:
            self._reward_history.pop(0)

        if brain:
            self._loss_history.append(brain.world_model_loss)
            if len(self._loss_history) > self._max_history:
                self._loss_history.pop(0)

    def render(
        self,
        screen,
        fly: 'Fly',
        brain: Optional['FlyBrain'] = None,
        step: int = 0,
        fps: float = 0.0,
    ):
        """
        Рендерит HUD поверх экрана.

        Аргументы:
            screen: pygame surface
            fly: объект мухи
            brain: мозг мухи (опционально)
            step: текущий шаг
            fps: текущий FPS
        """
        if self.headless or self._pygame is None:
            return

        pg = self._pygame
        panel_x = 10
        panel_y = 10
        panel_w = 220
        line_h = 20

        # Полупрозрачная панель фона
        overlay = pg.Surface((panel_w, 300), pg.SRCALPHA)
        overlay.fill((0, 0, 0, 140))
        screen.blit(overlay, (panel_x, panel_y))

        y = panel_y + 5

        def draw_text(text, color=(255, 255, 255)):
            nonlocal y
            surf = self._small_font.render(text, True, color)
            screen.blit(surf, (panel_x + 5, y))
            y += line_h

        def draw_bar(label, value, max_val, color_low, color_high):
            nonlocal y
            # Метка
            label_surf = self._small_font.render(f"{label}:", True, (200, 200, 200))
            screen.blit(label_surf, (panel_x + 5, y))

            # Полоса
            bar_x = panel_x + 80
            bar_w = 130
            bar_h = 12
            fraction = min(1.0, max(0.0, value / max_val))

            # Фон полосы
            pg.draw.rect(screen, (50, 50, 50), (bar_x, y + 2, bar_w, bar_h))

            # Заполнение
            fill_color = tuple(
                int(color_low[i] + fraction * (color_high[i] - color_low[i]))
                for i in range(3)
            )
            pg.draw.rect(screen, fill_color, (bar_x, y + 2, int(bar_w * fraction), bar_h))

            # Значение
            val_surf = self._small_font.render(f"{value:.1f}", True, (255, 255, 255))
            screen.blit(val_surf, (bar_x + bar_w + 5, y))

            y += line_h

        # Заголовок
        title = self._font.render("🪰 AGI FLY BRAIN", True, (100, 200, 255))
        screen.blit(title, (panel_x + 5, y))
        y += line_h + 3

        draw_text(f"Шаг: {step:,}", (220, 220, 100))
        draw_text(f"FPS: {fps:.1f}", (180, 180, 180))

        y += 3
        # Внутренние состояния
        draw_text("— СОСТОЯНИЕ МУХИ —", (150, 200, 255))

        draw_bar("Энергия", fly.energy, 100.0,
                 (200, 50, 50), (50, 200, 50))
        draw_bar("Голод", 10.0 - fly.hunger, 10.0,
                 (200, 50, 50), (50, 180, 50))  # Сытость: полная = не голодная
        draw_bar("Безопас.", fly.safety_level, 1.0,
                 (200, 50, 50), (50, 150, 255))

        if brain:
            y += 3
            draw_text("— МОЗГ —", (150, 200, 255))

            # Любопытство
            draw_bar("Любоп.", brain.motivation.state.curiosity, 1.0,
                     (100, 100, 50), (255, 220, 0))

            # World model loss
            wm_loss = brain.world_model_loss
            loss_color = (50, 200, 50) if wm_loss < 0.1 else (200, 150, 50) if wm_loss < 0.5 else (200, 50, 50)
            draw_text(f"WM Loss: {wm_loss:.4f}", loss_color)

            # Шаги обучения
            draw_text(f"Опыт: {len(brain.replay_buffer):,}", (150, 150, 200))

            # Лучший план
            if brain.last_plan_rewards:
                best_plan = max(brain.last_plan_rewards)
                plan_color = (50, 200, 50) if best_plan > 0 else (200, 100, 50)
                draw_text(f"Лучший план: {best_plan:.1f}", plan_color)

        # Мини-график наград внизу экрана
        if len(self._reward_history) > 2:
            self._draw_reward_graph(screen, 10, 520, 220, 60)

    def _draw_reward_graph(self, screen, x, y, w, h):
        """Рисует мини-график наград."""
        pg = self._pygame

        # Фон
        pg.draw.rect(screen, (20, 20, 30), (x, y, w, h))
        pg.draw.rect(screen, (60, 60, 80), (x, y, w, h), 1)

        history = self._reward_history[-w:]
        if not history:
            return

        max_r = max(abs(r) for r in history) + 0.1
        mid_y = y + h // 2

        # Нулевая линия
        pg.draw.line(screen, (80, 80, 80), (x, mid_y), (x + w, mid_y), 1)

        # График
        points = []
        for i, r in enumerate(history):
            px = x + int(i * w / len(history))
            py = mid_y - int(r / max_r * (h // 2 - 2))
            points.append((px, py))

        if len(points) > 1:
            pg.draw.lines(screen, (50, 200, 100), False, points, 1)

        # Метка
        if self._small_font:
            label = self._small_font.render("Награда", True, (150, 150, 150))
            screen.blit(label, (x + 2, y + 2))

    def print_stats(self, fly: 'Fly', brain: Optional['FlyBrain'], step: int):
        """Выводит статистику в консоль (для headless режима)."""
        if not self.headless:
            return
        if step % 500 == 0:
            internal = ""
            if brain:
                internal = (
                    f" | WM_loss={brain.world_model_loss:.4f}"
                    f" | опыт={len(brain.replay_buffer)}"
                )
            print(
                f"[Шаг {step:6d}] "
                f"энергия={fly.energy:.1f} "
                f"голод={fly.hunger:.1f} "
                f"безопас.={fly.safety_level:.2f}"
                + internal
            )
