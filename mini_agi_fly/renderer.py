"""
🎮 Renderer — 3D визуализация симуляции
========================================
Визуализирует мир мухи в реальном времени.

Особенности:
- Показывает воображаемые пути планирования (тонкие линии)
- Цвет мухи меняется от состояния (голодная=красная, любопытная=жёлтая, сытая=зелёная)
- Показывает лучи зрения

Использует Ursina (3D game engine) или fallback на matplotlib (2D).
"""

import numpy as np
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .fly import Fly
    from .world import World
    from .brain import FlyBrain


class Renderer:
    """
    Рендерер симуляции. Автоматически определяет движок:
    - Ursina (3D) если установлена
    - Matplotlib (2D) как запасной вариант
    - Headless (ничего) для обучения без графики
    """

    def __init__(self, headless: bool = False, visualize_brain: bool = False):
        self.headless = headless
        self.visualize_brain = visualize_brain
        self.engine = None
        self._pygame_screen = None
        self._pygame_font = None

        if not headless:
            self._init_engine()

    def _init_engine(self):
        """Инициализирует движок рендеринга."""
        # Пробуем pygame (2D, простой)
        try:
            import pygame
            pygame.init()
            self._pygame = pygame
            self._pygame_screen = pygame.display.set_mode((800, 600))
            pygame.display.set_caption("🪰 Mini AGI Fly")
            self._pygame_font = pygame.font.SysFont("monospace", 14)
            self.engine = 'pygame'
            return
        except ImportError:
            pass

        # Fallback — просто текстовый вывод
        self.engine = 'text'

    def render(
        self,
        fly: 'Fly',
        world: 'World',
        brain: Optional['FlyBrain'] = None,
        step: int = 0,
    ):
        """Рендерит текущий кадр."""
        if self.headless:
            return

        if self.engine == 'pygame':
            self._render_pygame(fly, world, brain, step)
        elif self.engine == 'text':
            self._render_text(fly, world, step)

    def _render_pygame(self, fly, world, brain, step):
        """2D рендеринг через pygame."""
        pg = self._pygame
        screen = self._pygame_screen
        screen_w, screen_h = 800, 600

        # Обрабатываем события
        for event in pg.event.get():
            if event.type == pg.QUIT:
                pg.quit()
                return

        screen.fill((20, 20, 30))  # тёмный фон

        # Масштаб: мир 20x20 -> экран 600x600
        world_size = world.size
        scale = min(screen_w, screen_h) * 0.8 / world_size
        offset_x = screen_w * 0.5
        offset_y = screen_h * 0.5

        def world_to_screen(wx, wy):
            sx = int(offset_x + wx * scale)
            sy = int(offset_y - wy * scale)  # инвертируем Y
            return sx, sy

        # Границы мира
        half = world_size / 2
        corners = [
            world_to_screen(-half, -half),
            world_to_screen(half, -half),
            world_to_screen(half, half),
            world_to_screen(-half, half),
        ]
        pg.draw.polygon(screen, (40, 40, 60), corners, 2)

        # Препятствия
        for obs in world.obstacles:
            sx, sy = world_to_screen(obs[0], obs[1])
            radius = int(obs[2] * scale)
            pg.draw.circle(screen, (80, 80, 100), (sx, sy), max(radius, 5))

        # Еда (зелёные точки)
        for food in world.food_items:
            if not food['eaten']:
                sx, sy = world_to_screen(food['pos'][0], food['pos'][1])
                # Пульсация
                pulse = int(4 + 2 * np.sin(step * 0.1))
                pg.draw.circle(screen, (50, 255, 50), (sx, sy), pulse)

        # Яд (фиолетовые точки)
        for poison in world.poison_items:
            if not poison['eaten']:
                sx, sy = world_to_screen(poison['pos'][0], poison['pos'][1])
                pulse = int(4 + 2 * np.sin(step * 0.1 + np.pi))
                pg.draw.circle(screen, (200, 50, 255), (sx, sy), pulse)

        # Воображаемые пути планирования (тонкие линии)
        if self.visualize_brain and brain is not None and brain.last_plan_rewards:
            # Показываем 5 лучших предсказанных наград как линии от мухи
            fly_sx, fly_sy = world_to_screen(fly.position[0], fly.position[1])
            num_dirs = min(5, len(brain.last_plan_rewards))
            for i in range(num_dirs):
                reward = brain.last_plan_rewards[i]
                # Рисуем линию в разных направлениях
                angle = fly.rotation + i * (2 * np.pi / num_dirs)
                length = min(abs(reward) * 3, 60)
                color = (0, 200, 200) if reward > 0 else (200, 100, 0)
                end_x = int(fly_sx + length * np.cos(angle))
                end_y = int(fly_sy - length * np.sin(angle))
                pg.draw.line(screen, color, (fly_sx, fly_sy), (end_x, end_y), 1)

        # Ноги мухи
        fly_sx, fly_sy = world_to_screen(fly.position[0], fly.position[1])
        for leg in fly.legs:
            tip = leg.get_tip_position(fly.position)
            tip_sx, tip_sy = world_to_screen(tip[0], tip[1])
            pg.draw.line(screen, (150, 150, 150), (fly_sx, fly_sy), (tip_sx, tip_sy), 1)

        # Тело мухи
        r, g, b = fly.color
        fly_color = (int(r * 255), int(g * 255), int(b * 255))
        pg.draw.circle(screen, fly_color, (fly_sx, fly_sy), 8)

        # Направление мухи
        dir_x = int(fly_sx + 15 * np.cos(fly.rotation))
        dir_y = int(fly_sy - 15 * np.sin(fly.rotation))
        pg.draw.line(screen, (255, 255, 255), (fly_sx, fly_sy), (dir_x, dir_y), 2)

        pg.display.flip()

    def _render_text(self, fly, world, step):
        """Простой текстовый вывод состояния."""
        if step % 100 == 0:
            print(
                f"Шаг {step}: позиция=({fly.position[0]:.1f}, {fly.position[1]:.1f}) "
                f"энергия={fly.energy:.1f} голод={fly.hunger:.1f} "
                f"безопасность={fly.safety_level:.2f}"
            )

    def close(self):
        """Закрывает рендерер."""
        if self.engine == 'pygame':
            try:
                self._pygame.quit()
            except Exception:
                pass
