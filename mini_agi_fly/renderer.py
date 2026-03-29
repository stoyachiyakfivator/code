# =============================================================================
# renderer.py — 🎮 3D Визуализация (Ursina Engine)
# =============================================================================
# Создаёт красивый 3D мир:
# - Зелёная трава (плоскость)
# - Тело мухи (эллипсоид) + 6 ног (цилиндры)
# - Еда (светящиеся зелёные сферы)
# - Яд (фиолетовые сферы с эффектом)
# - Препятствия (камни)
# - Лучи зрения (линии)
# - Красивое небо и освещение
# =============================================================================

import numpy as np

# Ursina импортируется при инициализации
try:
    from ursina import (
        Ursina, Entity, camera, color, Vec3, Vec2,
        DirectionalLight, AmbientLight, Sky, Mesh,
        curve, distance, held_keys, application,
        window, mouse
    )
    from ursina.prefabs.first_person_controller import FirstPersonController
    URSINA_AVAILABLE = True
except ImportError:
    URSINA_AVAILABLE = False
    print("⚠️  Ursina не установлена. Запуск в режиме без визуализации.")

import config


def ursina_color(rgba):
    """Конвертирует (r, g, b, a) в Ursina Color."""
    if not URSINA_AVAILABLE:
        return None
    return color.rgba(*[int(c * 255) for c in rgba])


class FlyRenderer:
    """
    Рендерер мухи в Ursina.

    Создаёт визуальное представление мухи:
    - Тело (сфера/эллипсоид)
    - 6 ног (по 2 сегмента каждая)
    - Глаза (маленькие сферы)
    """

    def __init__(self, fly_id=0):
        """
        Args:
            fly_id: номер мухи (для цветовой кодировки)
        """
        if not URSINA_AVAILABLE:
            return

        self.fly_id = fly_id
        self.leg_entities = []  # Список Entity для ног

        # Цвет мухи (разные мухи — разные оттенки)
        body_colors = [
            color.rgb(30, 30, 30),    # Чёрная
            color.rgb(60, 30, 10),    # Тёмно-коричневая
            color.rgb(20, 40, 20),    # Тёмно-зелёная
            color.rgb(40, 20, 40),    # Фиолетовая
        ]
        self.body_color = body_colors[fly_id % len(body_colors)]

        # ─── Тело мухи ────────────────────────────────────────────────────────
        self.body = Entity(
            model='sphere',
            color=self.body_color,
            scale=(config.FLY_BODY_RADIUS * 2.5,
                   config.FLY_BODY_RADIUS * 1.5,
                   config.FLY_BODY_RADIUS * 3.5),
        )

        # ─── Глаза ────────────────────────────────────────────────────────────
        eye_color = color.rgb(255, 50, 50)  # Красные глаза
        self.eye_left = Entity(
            model='sphere',
            color=eye_color,
            scale=config.FLY_BODY_RADIUS * 0.5,
            parent=self.body,
            position=Vec3(-0.25, 0.3, 0.8),
        )
        self.eye_right = Entity(
            model='sphere',
            color=eye_color,
            scale=config.FLY_BODY_RADIUS * 0.5,
            parent=self.body,
            position=Vec3(0.25, 0.3, 0.8),
        )

        # ─── Ноги ─────────────────────────────────────────────────────────────
        # Создаём 6 ног × 2 сегмента = 12 цилиндров
        leg_color = color.rgb(50, 50, 50)
        for _ in range(config.NUM_LEGS * 2):
            segment = Entity(
                model='cylinder',
                color=leg_color,
                scale=(0.04, 1.0, 0.04),
            )
            self.leg_entities.append(segment)

        # ─── Лучи зрения ──────────────────────────────────────────────────────
        self.ray_entities = []
        if config.SHOW_RAYS:
            for _ in range(config.NUM_RAYS):
                ray_ent = Entity(
                    model='cube',
                    color=color.rgba(255, 255, 0, 80),
                    scale=(0.02, 0.02, config.RAY_LENGTH),
                    enabled=config.SHOW_RAYS,
                )
                self.ray_entities.append(ray_ent)

    def update(self, fly):
        """
        Обновляем позиции всех элементов мухи в 3D.

        Args:
            fly: объект Fly с текущим состоянием
        """
        if not URSINA_AVAILABLE:
            return

        # ─── Обновляем тело ───────────────────────────────────────────────────
        self.body.position = Vec3(float(fly.pos[0]), float(fly.pos[1]), float(fly.pos[2]))
        # Поворот: Ursina использует градусы
        self.body.rotation_y = -np.degrees(fly.yaw)

        # ─── Обновляем ноги ───────────────────────────────────────────────────
        for i, leg in enumerate(fly.legs):
            attach, mid, tip = leg.get_positions(fly.pos, fly.yaw)

            # Сегмент 1: от крепления к середине
            seg1 = self.leg_entities[i * 2]
            self._update_segment(seg1, attach, mid)

            # Сегмент 2: от середины к кончику
            seg2 = self.leg_entities[i * 2 + 1]
            self._update_segment(seg2, mid, tip)

        # ─── Обновляем лучи зрения ────────────────────────────────────────────
        for i, (hit_point, obj_type) in enumerate(fly.vision.ray_hits):
            if i >= len(self.ray_entities):
                break
            ray_ent = self.ray_entities[i]
            if not ray_ent.enabled:
                continue

            # Направление луча
            ray_start = fly.pos
            length = float(np.linalg.norm(hit_point - ray_start))
            if length < 0.01:
                continue

            mid_point = (ray_start + hit_point) / 2
            ray_ent.position = Vec3(float(mid_point[0]), float(mid_point[1]), float(mid_point[2]))
            ray_ent.scale = Vec3(0.02, 0.02, max(0.1, length))

            # Направление
            dx = float(hit_point[0] - ray_start[0])
            dy = float(hit_point[1] - ray_start[1])
            dz = float(hit_point[2] - ray_start[2])

            # Поворот цилиндра
            yaw = np.degrees(np.arctan2(dx, dz))
            pitch = np.degrees(np.arctan2(dy, np.sqrt(dx**2 + dz**2)))
            ray_ent.rotation = Vec3(-pitch, -yaw, 0)

            # Цвет луча зависит от типа объекта
            from vision import OBJECT_TYPES
            if abs(obj_type - OBJECT_TYPES['food']) < 0.1:
                ray_ent.color = color.rgba(0, 255, 0, 100)
            elif abs(obj_type - OBJECT_TYPES['poison']) < 0.1:
                ray_ent.color = color.rgba(180, 0, 255, 100)
            elif abs(obj_type - OBJECT_TYPES['wall']) < 0.1:
                ray_ent.color = color.rgba(255, 100, 0, 80)
            else:
                ray_ent.color = color.rgba(255, 255, 0, 50)

    def _update_segment(self, entity, start, end):
        """
        Позиционируем цилиндр между двумя точками.

        Args:
            entity: Entity Ursina (цилиндр)
            start: начальная точка (numpy array)
            end: конечная точка (numpy array)
        """
        diff = end - start
        length = float(np.linalg.norm(diff))
        if length < 0.001:
            entity.scale = Vec3(0.04, 0.001, 0.04)
            return

        mid = (start + end) / 2
        entity.position = Vec3(float(mid[0]), float(mid[1]), float(mid[2]))

        # Длина сегмента
        entity.scale_y = length

        # Поворот цилиндра вдоль оси
        yaw = np.degrees(np.arctan2(float(diff[0]), float(diff[2])))
        pitch = np.degrees(np.arcsin(float(np.clip(diff[1] / length, -1, 1))))
        entity.rotation = Vec3(-pitch, -yaw, 0)

    def set_rays_visible(self, visible):
        """Показать/скрыть лучи зрения."""
        for ray_ent in self.ray_entities:
            ray_ent.enabled = visible

    def destroy(self):
        """Удаляем все Entity."""
        if not URSINA_AVAILABLE:
            return
        self.body.enabled = False
        for seg in self.leg_entities:
            seg.enabled = False
        for ray in self.ray_entities:
            ray.enabled = False


class WorldRenderer:
    """Рендерер мира: земля, еда, яд, препятствия."""

    def __init__(self, world):
        """
        Args:
            world: объект World
        """
        if not URSINA_AVAILABLE:
            return

        self.world = world
        self._food_entities = {}    # id(food) → Entity
        self._poison_entities = {}  # id(poison) → Entity
        self._obstacle_entities = []

        self._create_ground()
        self._create_walls()
        self._create_obstacles()
        self._setup_lighting()

    def _create_ground(self):
        """Создаём зелёный пол с текстурой."""
        self.ground = Entity(
            model='plane',
            scale=(config.WORLD_SIZE, 1, config.WORLD_SIZE),
            position=(0, config.GROUND_Y, 0),
            color=color.rgb(40, 100, 40),   # Тёмно-зелёный
            texture='grass',                 # Текстура травы (встроенная Ursina)
            texture_scale=(config.WORLD_SIZE / 4, config.WORLD_SIZE / 4),
        )

    def _create_walls(self):
        """Создаём полупрозрачные стены по краям мира."""
        half = config.WORLD_SIZE / 2
        wall_color = color.rgba(150, 150, 200, 80)
        wall_h = config.WALL_HEIGHT

        self.walls = []
        wall_configs = [
            ((half, wall_h / 2, 0),         (0.1, wall_h, config.WORLD_SIZE)),  # +X
            ((-half, wall_h / 2, 0),        (0.1, wall_h, config.WORLD_SIZE)),  # -X
            ((0, wall_h / 2, half),         (config.WORLD_SIZE, wall_h, 0.1)),  # +Z
            ((0, wall_h / 2, -half),        (config.WORLD_SIZE, wall_h, 0.1)),  # -Z
        ]

        for pos, scale in wall_configs:
            wall = Entity(
                model='cube',
                color=wall_color,
                position=Vec3(*pos),
                scale=Vec3(*scale),
            )
            self.walls.append(wall)

    def _create_obstacles(self):
        """Создаём препятствия (камни)."""
        for obs in self.world.obstacles:
            ent = Entity(
                model='cube',
                color=color.rgb(100, 90, 70),   # Каменный цвет
                position=Vec3(float(obs.pos[0]), float(obs.pos[1]), float(obs.pos[2])),
                scale=Vec3(obs.size, obs.size * 0.7, obs.size),
            )
            self._obstacle_entities.append(ent)

    def _setup_lighting(self):
        """Настройка освещения."""
        # Солнечный свет
        self.sun = DirectionalLight()
        self.sun.look_at(Vec3(1, -2, 1))
        self.sun.color = color.rgb(255, 240, 200)   # Тёплый белый

        # Ambient (рассеянный свет)
        self.ambient = AmbientLight()
        self.ambient.color = color.rgb(60, 80, 120)  # Холодный синеватый

    def update(self):
        """Обновляем визуальные объекты мира."""
        if not URSINA_AVAILABLE:
            return

        # Синхронизируем еду
        active_food_ids = set()
        for food in self.world.food_items:
            if not food.active:
                continue
            fid = id(food)
            active_food_ids.add(fid)
            if fid not in self._food_entities:
                # Создаём новую Entity для еды
                ent = Entity(
                    model='sphere',
                    color=color.rgb(50, 220, 50),   # Зелёный
                    position=Vec3(float(food.pos[0]), float(food.pos[1]), float(food.pos[2])),
                    scale=food.radius * 2,
                )
                self._food_entities[fid] = ent

            # Пульсация
            ent = self._food_entities[fid]
            pulse = 1.0 + 0.1 * np.sin(food.pulse_phase)
            ent.scale = food.radius * 2 * pulse
            ent.position = Vec3(
                float(food.pos[0]),
                float(food.pos[1] + 0.05 * np.sin(food.pulse_phase)),
                float(food.pos[2])
            )

        # Удаляем съеденную еду
        eaten_ids = set(self._food_entities.keys()) - active_food_ids
        for fid in eaten_ids:
            self._food_entities[fid].enabled = False
            del self._food_entities[fid]

        # Синхронизируем яд
        active_poison_ids = set()
        for poison in self.world.poison_items:
            if not poison.active:
                continue
            pid = id(poison)
            active_poison_ids.add(pid)
            if pid not in self._poison_entities:
                ent = Entity(
                    model='sphere',
                    color=color.rgb(150, 0, 200),   # Фиолетовый
                    position=Vec3(float(poison.pos[0]), float(poison.pos[1]), float(poison.pos[2])),
                    scale=poison.radius * 2,
                )
                self._poison_entities[pid] = ent

            ent = self._poison_entities[pid]
            pulse = 1.0 + 0.05 * np.sin(poison.pulse_phase * 1.3)
            ent.scale = poison.radius * 2 * pulse

        # Удаляем яд который пропал
        gone_ids = set(self._poison_entities.keys()) - active_poison_ids
        for pid in gone_ids:
            self._poison_entities[pid].enabled = False
            del self._poison_entities[pid]


class CameraController:
    """
    Управление камерой.

    Режимы:
    1 — следование за мухой (3-е лицо)
    2 — вид сверху
    3 — свободная камера
    """

    def __init__(self):
        if not URSINA_AVAILABLE:
            return

        self.mode = 1
        self.target_fly_idx = 0
        self._free_camera_speed = 10.0
        self._orbit_angle = 0.0
        self._orbit_height = config.CAMERA_FOLLOW_HEIGHT

        # Начальная позиция
        camera.position = Vec3(0, config.CAMERA_FOLLOW_HEIGHT, -config.CAMERA_FOLLOW_DISTANCE)
        camera.rotation = Vec3(15, 0, 0)

    def update(self, flies, dt):
        """
        Обновление позиции камеры.

        Args:
            flies: список мух
            dt: временной шаг
        """
        if not URSINA_AVAILABLE or not flies:
            return

        # Следим за лучшей мухой (по энергии)
        best_fly = max(flies, key=lambda f: f.energy)
        target_pos = best_fly.pos

        if self.mode == 1:
            # ─── Режим 1: следование за мухой ────────────────────────────────
            target_cam_pos = Vec3(
                float(target_pos[0]),
                float(target_pos[1]) + config.CAMERA_FOLLOW_HEIGHT,
                float(target_pos[2]) - config.CAMERA_FOLLOW_DISTANCE,
            )
            # Плавное движение камеры
            camera.position = camera.position + (target_cam_pos - camera.position) * config.CAMERA_FOLLOW_SMOOTH
            # Смотрим на муху
            fly_pos_v3 = Vec3(float(target_pos[0]), float(target_pos[1]), float(target_pos[2]))
            camera.look_at(fly_pos_v3)

        elif self.mode == 2:
            # ─── Режим 2: вид сверху ─────────────────────────────────────────
            camera.position = Vec3(
                float(target_pos[0]),
                float(target_pos[1]) + 20.0,
                float(target_pos[2]),
            )
            camera.rotation = Vec3(90, 0, 0)

        elif self.mode == 3:
            # ─── Режим 3: вращение вокруг мухи ───────────────────────────────
            self._orbit_angle += dt * 15.0  # Медленное вращение
            r = config.CAMERA_FOLLOW_DISTANCE * 1.5
            cam_x = float(target_pos[0]) + r * np.cos(np.radians(self._orbit_angle))
            cam_z = float(target_pos[2]) + r * np.sin(np.radians(self._orbit_angle))
            camera.position = Vec3(cam_x, float(target_pos[1]) + config.CAMERA_FOLLOW_HEIGHT, cam_z)
            fly_pos_v3 = Vec3(float(target_pos[0]), float(target_pos[1]), float(target_pos[2]))
            camera.look_at(fly_pos_v3)

    def set_mode(self, mode):
        """Переключить режим камеры."""
        self.mode = mode


class Renderer:
    """
    Главный рендерер — управляет всей 3D сценой.
    """

    def __init__(self, world, flies):
        """
        Args:
            world: объект World
            flies: список объектов Fly
        """
        if not URSINA_AVAILABLE:
            print("⚠️  Запуск без 3D визуализации (установи Ursina: pip install ursina)")
            self.enabled = False
            return

        self.enabled = True
        self.world_renderer = WorldRenderer(world)
        self.fly_renderers = [FlyRenderer(i) for i in range(len(flies))]
        self.camera_ctrl = CameraController()
        self.show_rays = config.SHOW_RAYS

        # Skybox
        try:
            self.sky = Sky()
        except Exception:
            pass

        # Хранение ссылок
        self._flies = flies
        self._world = world

    def update(self, dt):
        """
        Обновляем всю сцену.

        Args:
            dt: временной шаг (время между кадрами)
        """
        if not self.enabled:
            return

        # Обновляем мир (еда, яд)
        self.world_renderer.update()

        # Обновляем мух
        for i, (fly_r, fly) in enumerate(zip(self.fly_renderers, self._flies)):
            fly_r.update(fly)

        # Обновляем камеру
        self.camera_ctrl.update(self._flies, dt)

    def set_rays_visible(self, visible):
        """Показать/скрыть лучи зрения."""
        self.show_rays = visible
        for fly_r in self.fly_renderers:
            fly_r.set_rays_visible(visible)

    def set_camera_mode(self, mode):
        """Переключить режим камеры."""
        self.camera_ctrl.set_mode(mode)
