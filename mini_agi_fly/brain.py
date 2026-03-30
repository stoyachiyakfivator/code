"""
🧠 Главный мозг (Brain Controller)
===================================
Объединяет все 5 модулей в единую AGI-систему:

1. 👁️  Восприятие (Perception)    — сырые данные → embedding
2. 🧭  Модель мира (World Model)   — обновляет belief state, предсказывает будущее
3. 🎯  Мотивация (Motivation)      — считает внутренние награды
4. 🗺️  Планирование (Planning)     — прокручивает варианты в голове
5. 🎮  Политика (Policy)           — выбирает действие

Цикл работы мозга за 1 шаг:
  сырые данные → embedding → belief state → мотивация → планирование → действие

Обучение:
- Experience replay buffer для хранения прошлого опыта
- Периодическое обучение world model на батчах из буфера
- Периодическое обучение policy в воображении
"""

import torch
import torch.optim as optim
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .config import Config, cfg
from .perception import PerceptionEncoder
from .world_model import WorldModel, RSSMState
from .motivation import MotivationSystem, InternalState
from .planning import PlanningModule
from .policy import ActorCriticPolicy


@dataclass
class Experience:
    """Одна единица опыта в replay buffer."""
    obs: dict                    # наблюдение (словарь с rays, proprioception, internal_state)
    action: np.ndarray           # действие
    reward: float                # суммарная награда (внешняя + внутренняя)
    next_obs: dict               # следующее наблюдение
    done: bool                   # конец эпизода


class ReplayBuffer:
    """
    Experience Replay Buffer — хранит прошлый опыт мухи.
    Позволяет учиться на случайных батчах из прошлого.
    """

    def __init__(self, capacity: int, sequence_length: int):
        self.capacity = capacity
        self.sequence_length = sequence_length
        self._episodes: deque = deque(maxlen=capacity // sequence_length)
        self._current_episode: List[Experience] = []

    def add(self, experience: Experience):
        """Добавляет опыт в текущий эпизод."""
        self._current_episode.append(experience)
        if experience.done or len(self._current_episode) >= self.sequence_length * 4:
            self._episodes.append(list(self._current_episode))
            self._current_episode = []

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
    ) -> Optional[List[List[Experience]]]:
        """
        Сэмплирует batch_size последовательностей длиной seq_len.
        Возвращает None если данных недостаточно.
        """
        valid_episodes = [ep for ep in self._episodes if len(ep) >= seq_len]
        if len(valid_episodes) < batch_size:
            return None

        indices = np.random.choice(len(valid_episodes), batch_size, replace=True)
        sequences = []
        for idx in indices:
            ep = valid_episodes[idx]
            start = np.random.randint(0, len(ep) - seq_len + 1)
            sequences.append(ep[start:start + seq_len])

        return sequences

    def __len__(self) -> int:
        total = sum(len(ep) for ep in self._episodes)
        total += len(self._current_episode)
        return total


class FlyBrain:
    """
    🧠 Главный мозг мухи — настоящий AGI из 5 модулей.

    Использование:
        brain = FlyBrain()
        action = brain.step(observation, reward, done)
    """

    def __init__(self, config: Config = None):
        self.config = config or cfg
        c = self.config

        # Определяем устройство
        self.device = torch.device(c.training.device)

        # ─────────────────────────────────────────────
        # 5 МОДУЛЕЙ МОЗГА
        # ─────────────────────────────────────────────

        # Модуль 1: Восприятие
        self.perception = PerceptionEncoder(c.perception).to(self.device)

        # Модуль 2: Модель мира
        self.world_model = WorldModel(c.world_model).to(self.device)

        # Модуль 3: Мотивация
        self.motivation = MotivationSystem(c.motivation)

        # Модуль 4: Планирование
        self.planning = PlanningModule(self.world_model, c.planning)

        # Модуль 5: Политика
        latent_dim = c.world_model.latent_dim
        self.policy = ActorCriticPolicy(latent_dim, c.policy).to(self.device)

        # ─────────────────────────────────────────────
        # ОПТИМИЗАТОРЫ
        # ─────────────────────────────────────────────
        t = c.training
        self.world_model_opt = optim.Adam(
            list(self.perception.parameters()) + list(self.world_model.parameters()),
            lr=t.world_model_lr,
        )
        self.actor_opt = optim.Adam(
            self.policy.actor.parameters(),
            lr=t.actor_lr,
        )
        self.critic_opt = optim.Adam(
            self.policy.critic.parameters(),
            lr=t.critic_lr,
        )

        # ─────────────────────────────────────────────
        # СОСТОЯНИЕ МОЗГА
        # ─────────────────────────────────────────────
        self.rssm_state: Optional[RSSMState] = None
        self.prev_action: Optional[torch.Tensor] = None
        self.replay_buffer = ReplayBuffer(t.buffer_size, t.sequence_length)

        # Текущее наблюдение для буфера
        self._prev_obs: Optional[dict] = None

        # Статистика обучения
        self.step_count = 0
        self.train_stats: Dict[str, float] = {}

        # Последний предсказанный план (для визуализации)
        self.last_plan_rewards: List[float] = []
        self.last_latent: Optional[torch.Tensor] = None

    def reset(self):
        """Сбрасывает состояние в начале нового эпизода."""
        self.rssm_state = self.world_model.initial_state(1, self.device)
        self.prev_action = torch.zeros(1, self.config.world_model.action_dim, device=self.device)
        self.motivation.reset()
        self._prev_obs = None

    def step(
        self,
        observation: dict,
        extrinsic_reward: float = 0.0,
        done: bool = False,
        events: dict = None,
    ) -> np.ndarray:
        """
        Главный цикл мозга за 1 шаг симуляции.

        Аргументы:
            observation: словарь с 'rays', 'proprioception', 'internal_state'
            extrinsic_reward: внешняя награда от мира
            done: конец эпизода
            events: события (ate_food, ate_poison, и т.д.)

        Возвращает:
            action: numpy array [action_dim] — действие для тела мухи
        """
        if self.rssm_state is None:
            self.reset()

        events = events or {}
        events['extrinsic_reward'] = extrinsic_reward

        with torch.no_grad():
            # ─── Шаг 1: ВОСПРИЯТИЕ ───
            obs_tensors = self._obs_to_tensors(observation)
            embedding = self.perception.encode_observation(obs_tensors)

            # ─── Шаг 2: ОБНОВЛЕНИЕ МОДЕЛИ МИРА ───
            # Ошибка предсказания = насколько хорошо модель предсказала текущее наблюдение
            if self.prev_action is not None:
                pred_embedding = self.world_model.decode_obs(
                    self.world_model.get_latent(self.rssm_state)
                )
                pred_error = float(
                    torch.nn.functional.mse_loss(pred_embedding, embedding).item()
                )
                events['prediction_error'] = pred_error

                # Обновляем belief state с наблюдением (posterior)
                self.rssm_state, _ = self.world_model.observe(
                    self.rssm_state, self.prev_action, embedding
                )

            latent = self.world_model.get_latent(self.rssm_state)
            self.last_latent = latent

            # ─── Шаг 3: МОТИВАЦИЯ ───
            total_reward, reward_components = self.motivation.step(events)

            # ─── Шаг 4: ПЛАНИРОВАНИЕ ───
            best_action, plan_rewards = self.planning.plan(self.rssm_state, self.device)
            self.last_plan_rewards = plan_rewards

            # ─── Шаг 5: ДЕЙСТВИЕ ───
            # Используем политику для финального действия
            policy_action = self.policy.get_action(latent)  # [1, action_dim]

            # Смешиваем plan и policy (weighted blend)
            # На ранних этапах обучения больше опираемся на планирование
            fly_cfg = self.config.fly
            decay = fly_cfg.plan_weight_decay_steps
            plan_weight = fly_cfg.plan_weight_final + (
                fly_cfg.plan_weight_initial - fly_cfg.plan_weight_final
            ) * max(0.0, 1.0 - self.step_count / decay)
            final_action = (
                plan_weight * best_action.unsqueeze(0)
                + (1 - plan_weight) * policy_action
            )

        # ─── Шаг 6: СОХРАНЕНИЕ В БУФЕР ───
        if self._prev_obs is not None:
            exp = Experience(
                obs=self._prev_obs,
                action=self.prev_action.cpu().numpy().squeeze(0),
                reward=total_reward,
                next_obs=observation,
                done=done,
            )
            self.replay_buffer.add(exp)

        self._prev_obs = observation
        self.prev_action = final_action.to(self.device)
        self.step_count += 1

        # ─── Шаг 7: ОБУЧЕНИЕ ───
        t = self.config.training
        if self.step_count % t.world_model_update_every == 0:
            for _ in range(t.world_model_grad_steps):
                wm_stats = self._train_world_model()
                if wm_stats:
                    self.train_stats.update(wm_stats)

        if self.step_count % t.policy_update_every == 0:
            for _ in range(t.policy_grad_steps):
                policy_stats = self._train_policy()
                if policy_stats:
                    self.train_stats.update(policy_stats)

        return final_action.squeeze(0).cpu().numpy()

    def _obs_to_tensors(self, obs: dict) -> dict:
        """Конвертирует наблюдения в тензоры."""
        result = {}
        for key, val in obs.items():
            if isinstance(val, np.ndarray):
                result[key] = torch.FloatTensor(val).to(self.device)
            elif isinstance(val, torch.Tensor):
                result[key] = val.to(self.device)
            else:
                result[key] = torch.FloatTensor([val]).to(self.device)
        return result

    def _train_world_model(self) -> Optional[Dict[str, float]]:
        """
        Обучает модель мира на батче последовательностей из replay buffer.
        """
        t = self.config.training
        sequences = self.replay_buffer.sample_sequences(t.batch_size, t.sequence_length)
        if sequences is None:
            return None

        # Преобразуем последовательности в тензоры
        batch_embeddings = []
        batch_actions = []
        batch_rewards = []
        batch_continues = []

        for seq in sequences:
            seq_embeddings = []
            seq_actions = []
            seq_rewards = []
            seq_continues = []

            for exp in seq:
                obs_t = self._obs_to_tensors(exp.obs)
                with torch.no_grad():
                    emb = self.perception.encode_observation(obs_t)
                seq_embeddings.append(emb.squeeze(0))
                seq_actions.append(torch.FloatTensor(exp.action).to(self.device))
                seq_rewards.append(exp.reward)
                seq_continues.append(0.0 if exp.done else 1.0)

            batch_embeddings.append(torch.stack(seq_embeddings))
            batch_actions.append(torch.stack(seq_actions))
            batch_rewards.append(torch.FloatTensor(seq_rewards).to(self.device))
            batch_continues.append(torch.FloatTensor(seq_continues).to(self.device))

        # [B, T, dim] -> [T, B, dim]
        embeddings = torch.stack(batch_embeddings).permute(1, 0, 2)
        actions = torch.stack(batch_actions).permute(1, 0, 2)
        rewards = torch.stack(batch_rewards).permute(1, 0)
        continues = torch.stack(batch_continues).permute(1, 0)

        T, B = embeddings.shape[:2]

        # Прокатываем RSSM по последовательности
        state = self.world_model.initial_state(B, self.device)
        prior_logits_list = []
        posterior_logits_list = []
        latents_list = []

        # Начальное действие — нулевое
        prev_action = torch.zeros(B, self.config.world_model.action_dim, device=self.device)

        for t_step in range(T):
            state, obs_dict = self.world_model.observe(state, prev_action, embeddings[t_step])
            prior_logits_list.append(obs_dict['prior_logits'])
            posterior_logits_list.append(obs_dict['posterior_logits'])
            latents_list.append(obs_dict['latent'])
            prev_action = actions[t_step]

        # Стекаем
        prior_logits = torch.stack(prior_logits_list).view(T * B, -1)
        posterior_logits = torch.stack(posterior_logits_list).view(T * B, -1)
        latents = torch.stack(latents_list).view(T * B, -1)
        emb_flat = embeddings.view(T * B, -1)
        rew_flat = rewards.view(T * B)
        cont_flat = continues.view(T * B)

        # Вычисляем loss
        loss_dict = self.world_model.compute_loss(
            prior_logits, posterior_logits,
            latents, emb_flat,
            rew_flat, cont_flat,
        )

        self.world_model_opt.zero_grad()
        loss_dict['total'].backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.perception.parameters()) + list(self.world_model.parameters()),
            self.config.training.grad_clip,
        )
        self.world_model_opt.step()

        return {
            'wm_loss': float(loss_dict['total'].item()),
            'wm_kl': float(loss_dict['kl'].item()),
            'wm_reward': float(loss_dict['reward'].item()),
        }

    def _train_policy(self) -> Optional[Dict[str, float]]:
        """
        Обучает политику через воображаемые rollout'ы.
        Actor-Critic обучение в воображении.
        """
        t = self.config.training
        H = self.config.policy.imagination_horizon

        if self.last_latent is None:
            return None

        # Начинаем rollout из текущего состояния
        batch_size = min(16, max(1, len(self.replay_buffer) // 100))

        state = RSSMState(
            deter=self.rssm_state.deter.expand(batch_size, -1).contiguous().detach(),
            stoch=self.rssm_state.stoch.expand(batch_size, -1).contiguous().detach(),
        )

        # Воображаемый rollout
        def actor_fn(latent):
            return self.policy.get_action(latent)

        rollout = self.planning.imagine_rollout(state, actor_fn, H, self.device)

        latents = rollout['latents']    # [H, B, latent_dim]
        rewards = rollout['rewards']    # [H, B]
        continues = rollout['continues'] # [H, B]

        # Добавляем bootstrap ценность
        with torch.no_grad():
            bootstrap_value = self.policy.critic(latents[-1])  # [B]

        # Вычисляем ценности для всех шагов + bootstrap
        with torch.no_grad():
            all_latents = torch.cat([latents, latents[-1].unsqueeze(0)], dim=0)
            values = self.policy.critic(all_latents.view(-1, latents.shape[-1]))
            values = values.view(H + 1, -1)

        # Lambda-returns
        lambda_returns = self.policy.compute_lambda_returns(rewards, values, continues)

        # Обучаем критик
        self.critic_opt.zero_grad()
        critic_loss = self.policy.compute_critic_loss(
            latents.view(-1, latents.shape[-1]),
            lambda_returns.view(-1),
        )
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.policy.critic.parameters(),
            t.grad_clip,
        )
        self.critic_opt.step()

        # Обучаем actor
        self.actor_opt.zero_grad()
        actor_loss_dict = self.policy.compute_actor_loss(
            latents.view(-1, latents.shape[-1]),
            lambda_returns.view(-1),
        )
        actor_loss_dict['total'].backward()
        torch.nn.utils.clip_grad_norm_(
            self.policy.actor.parameters(),
            t.grad_clip,
        )
        self.actor_opt.step()

        # Мягкое обновление целевого критика
        self.policy._update_target(tau=0.02)

        return {
            'actor_loss': float(actor_loss_dict['actor'].item()),
            'critic_loss': float(critic_loss.item()),
            'entropy': float(actor_loss_dict['entropy'].item()),
        }

    def save(self, path: str):
        """Сохраняет состояние мозга."""
        torch.save({
            'perception': self.perception.state_dict(),
            'world_model': self.world_model.state_dict(),
            'policy': self.policy.state_dict(),
            'step_count': self.step_count,
            'train_stats': self.train_stats,
        }, path)

    def load(self, path: str):
        """Загружает состояние мозга."""
        checkpoint = torch.load(path, map_location=self.device)
        self.perception.load_state_dict(checkpoint['perception'])
        self.world_model.load_state_dict(checkpoint['world_model'])
        self.policy.load_state_dict(checkpoint['policy'])
        self.step_count = checkpoint.get('step_count', 0)
        self.train_stats = checkpoint.get('train_stats', {})

    @property
    def internal_state(self) -> InternalState:
        """Текущее внутреннее состояние мухи."""
        return self.motivation.state

    @property
    def world_model_loss(self) -> float:
        """Последний loss модели мира."""
        return self.train_stats.get('wm_loss', 0.0)
