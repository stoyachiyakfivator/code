# =============================================================================
# brain.py — 🧠 Нейросеть мухи: PPO + LSTM + ICM
# =============================================================================
# Реализация полноценного AGI мозга:
#
# 1. Actor-Critic архитектура (PPO — Proximal Policy Optimization)
#    - Actor: выбирает действия (как двигать ногами, куда повернуться)
#    - Critic: оценивает насколько хорошо текущее состояние
#
# 2. LSTM — долгосрочная память
#    - Муха помнит что было несколько шагов назад
#    - Важно для стратегического поведения (запомнить где еда)
#
# 3. ICM (Intrinsic Curiosity Module) — внутреннее любопытство
#    - Forward model: предсказывает следующее состояние
#    - Inverse model: предсказывает действие по двум состояниям
#    - Ошибка предсказания = curiosity reward (интерес к новому)
#
# Принцип: муха начинает с НУЛЕВЫМ знанием и учится ВСЕМУ сама!
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.distributions import Normal
import os

import config


class LSTMActorCritic(nn.Module):
    """
    Основная нейросеть Actor-Critic с LSTM памятью.

    Архитектура:
    Вход → Энкодер (FC) → LSTM → Actor (выход действий) + Critic (оценка состояния)
    """

    def __init__(self):
        super().__init__()

        # ─── Энкодер входных данных ───────────────────────────────────────────
        # Преобразует входной вектор в более компактное представление
        self.encoder = nn.Sequential(
            nn.Linear(config.INPUT_SIZE, config.HIDDEN_SIZE),
            nn.LayerNorm(config.HIDDEN_SIZE),
            nn.ELU(),
            nn.Linear(config.HIDDEN_SIZE, config.HIDDEN_SIZE),
            nn.LayerNorm(config.HIDDEN_SIZE),
            nn.ELU(),
        )

        # ─── LSTM память ──────────────────────────────────────────────────────
        # Позволяет мухе "помнить" что происходило раньше
        self.lstm = nn.LSTM(
            input_size=config.HIDDEN_SIZE,
            hidden_size=config.LSTM_HIDDEN_SIZE,
            num_layers=config.LSTM_NUM_LAYERS,
            batch_first=True,
        )

        # ─── Actor — принимает решения ────────────────────────────────────────
        # Выдаёт среднее (mu) и логарифм стандартного отклонения (log_std)
        # нормального распределения действий
        self.actor_mu = nn.Sequential(
            nn.Linear(config.LSTM_HIDDEN_SIZE, config.HIDDEN_SIZE // 2),
            nn.ELU(),
            nn.Linear(config.HIDDEN_SIZE // 2, config.ACTION_SIZE),
            nn.Tanh(),  # Ограничиваем действия в диапазоне [-1, 1]
        )

        # log_std — обучаемый параметр (не зависит от состояния)
        self.log_std = nn.Parameter(torch.zeros(config.ACTION_SIZE))

        # ─── Critic — оценивает состояние ─────────────────────────────────────
        # Выдаёт одно число — ожидаемую суммарную награду из данного состояния
        self.critic = nn.Sequential(
            nn.Linear(config.LSTM_HIDDEN_SIZE, config.HIDDEN_SIZE // 2),
            nn.ELU(),
            nn.Linear(config.HIDDEN_SIZE // 2, 1),
        )

        # Инициализация весов (важно для стабильного обучения)
        self._init_weights()

    def _init_weights(self):
        """Ортогональная инициализация — лучше работает для RL."""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

        # Actor: меньший gain для стабильности
        nn.init.orthogonal_(self.actor_mu[-2].weight, gain=0.01)
        # Critic: меньший gain
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(self, obs, lstm_state=None):
        """
        Прямой проход.

        Args:
            obs: наблюдение формы (batch, seq_len, input_size) или (batch, input_size)
            lstm_state: (h_n, c_n) — скрытое состояние LSTM

        Returns:
            action_dist: распределение действий
            value: оценка состояния
            new_lstm_state: обновлённое состояние LSTM
        """
        # Если пришёл одномерный вход — добавляем размерности batch и seq
        if obs.dim() == 1:
            obs = obs.unsqueeze(0).unsqueeze(0)
        elif obs.dim() == 2:
            obs = obs.unsqueeze(1)

        batch_size = obs.shape[0]
        seq_len = obs.shape[1]

        # Кодируем каждый шаг последовательности
        x = obs.view(batch_size * seq_len, config.INPUT_SIZE)
        x = self.encoder(x)
        x = x.view(batch_size, seq_len, config.HIDDEN_SIZE)

        # Через LSTM (память)
        if lstm_state is None:
            x, new_lstm_state = self.lstm(x)
        else:
            x, new_lstm_state = self.lstm(x, lstm_state)

        # Берём только последний шаг
        x = x[:, -1, :]  # (batch, lstm_hidden)

        # Actor
        mu = self.actor_mu(x)
        std = torch.exp(self.log_std.clamp(-4, 2))
        action_dist = Normal(mu, std)

        # Critic
        value = self.critic(x)

        return action_dist, value, new_lstm_state

    def get_action_and_value(self, obs, lstm_state=None, action=None):
        """
        Получить действие и оценку.

        Returns:
            action: действие (семплированное или данное)
            log_prob: логарифм вероятности действия
            entropy: энтропия (мера "случайности" политики)
            value: оценка состояния
            new_lstm_state: обновлённое состояние LSTM
        """
        action_dist, value, new_lstm_state = self.forward(obs, lstm_state)

        if action is None:
            action = action_dist.sample()

        log_prob = action_dist.log_prob(action).sum(-1)  # Суммируем по размерности действий
        entropy = action_dist.entropy().sum(-1)

        return action, log_prob, entropy, value.squeeze(-1), new_lstm_state


class ICM(nn.Module):
    """
    Intrinsic Curiosity Module (ICM) — модуль внутреннего любопытства.

    Состоит из:
    1. Feature Encoder: obs → feature_vector (компактное представление состояния)
    2. Forward Model: feature_t + action → предсказание feature_{t+1}
       (ошибка = мера "удивления" = curiosity reward)
    3. Inverse Model: feature_t + feature_{t+1} → предсказание действия
       (учит энкодер выделять важные для управления признаки)
    """

    def __init__(self):
        super().__init__()

        # ─── Энкодер признаков ────────────────────────────────────────────────
        self.feature_encoder = nn.Sequential(
            nn.Linear(config.INPUT_SIZE, config.ICM_HIDDEN_SIZE),
            nn.ELU(),
            nn.Linear(config.ICM_HIDDEN_SIZE, config.ICM_FEATURE_SIZE),
            nn.ELU(),
        )

        # ─── Forward model ────────────────────────────────────────────────────
        # Предсказывает следующее состояние по текущему и действию
        self.forward_model = nn.Sequential(
            nn.Linear(config.ICM_FEATURE_SIZE + config.ACTION_SIZE, config.ICM_HIDDEN_SIZE),
            nn.ELU(),
            nn.Linear(config.ICM_HIDDEN_SIZE, config.ICM_FEATURE_SIZE),
        )

        # ─── Inverse model ────────────────────────────────────────────────────
        # Предсказывает действие по двум состояниям
        self.inverse_model = nn.Sequential(
            nn.Linear(config.ICM_FEATURE_SIZE * 2, config.ICM_HIDDEN_SIZE),
            nn.ELU(),
            nn.Linear(config.ICM_HIDDEN_SIZE, config.ACTION_SIZE),
        )

    def forward(self, obs_t, obs_t1, action):
        """
        Args:
            obs_t: наблюдение в момент t
            obs_t1: наблюдение в момент t+1
            action: выполненное действие

        Returns:
            curiosity_reward: внутренняя награда (ошибка forward model)
            forward_loss: потеря forward model (для обучения)
            inverse_loss: потеря inverse model (для обучения)
        """
        # Кодируем состояния
        phi_t = self.feature_encoder(obs_t)
        phi_t1 = self.feature_encoder(obs_t1)

        # Forward model: предсказываем следующее состояние
        phi_t1_pred = self.forward_model(torch.cat([phi_t, action], dim=-1))
        forward_loss = 0.5 * F.mse_loss(phi_t1_pred, phi_t1.detach(), reduction='none').sum(-1)

        # Curiosity reward = ошибка предсказания (чем непредсказуемее — тем интереснее)
        curiosity_reward = config.CURIOSITY_SCALE * forward_loss.detach()

        # Inverse model: предсказываем действие
        action_pred = self.inverse_model(torch.cat([phi_t, phi_t1], dim=-1))
        inverse_loss = 0.5 * F.mse_loss(action_pred, action, reduction='none').sum(-1).mean()

        return curiosity_reward, forward_loss.mean(), inverse_loss


class PPOTrainer:
    """
    Тренер PPO (Proximal Policy Optimization).

    PPO — один из лучших алгоритмов обучения с подкреплением.
    Ключевая идея: не менять политику слишком сильно за один шаг
    (используя клиппинг отношения вероятностей).
    """

    def __init__(self, device='cpu'):
        self.device = device

        # Создаём нейросети
        self.net = LSTMActorCritic().to(device)
        self.icm = ICM().to(device) if config.ICM_ENABLED else None

        # Один оптимизатор для всего
        params = list(self.net.parameters())
        if self.icm is not None:
            params += list(self.icm.parameters())
        self.optimizer = optim.Adam(params, lr=config.LEARNING_RATE, eps=1e-5)

        # Буфер для хранения опыта
        self.reset_buffer()

        # Статистика обучения
        self.total_steps = 0
        self.num_updates = 0
        self.episode_rewards = []
        self.recent_losses = []

    def reset_buffer(self):
        """Очищаем буфер опыта."""
        self.buf_obs = []
        self.buf_actions = []
        self.buf_log_probs = []
        self.buf_values = []
        self.buf_rewards = []
        self.buf_dones = []
        self.buf_lstm_h = []
        self.buf_lstm_c = []

    def store(self, obs, action, log_prob, value, reward, done, lstm_state):
        """Сохраняем один шаг опыта в буфер."""
        self.buf_obs.append(obs)
        self.buf_actions.append(action)
        self.buf_log_probs.append(log_prob)
        self.buf_values.append(value)
        self.buf_rewards.append(reward)
        self.buf_dones.append(done)
        if lstm_state is not None:
            self.buf_lstm_h.append(lstm_state[0])
            self.buf_lstm_c.append(lstm_state[1])

    def compute_gae(self, rewards, values, dones, last_value):
        """
        GAE (Generalized Advantage Estimation) — оценка преимущества.

        advantage_t = r_t + γ·V(s_{t+1}) - V(s_t)
        + γλ·advantage_{t+1}

        Args:
            rewards: список наград
            values: список оценок critic
            dones: список флагов конца эпизода
            last_value: оценка последнего состояния (bootstrap)

        Returns:
            advantages: преимущества для каждого шага
            returns: целевые значения для critic
        """
        advantages = []
        gae = 0.0

        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:
                next_value = last_value
                next_done = 0.0
            else:
                next_value = values[i + 1]
                next_done = dones[i + 1]

            delta = rewards[i] + config.GAMMA * next_value * (1 - next_done) - values[i]
            gae = delta + config.GAMMA * config.GAE_LAMBDA * (1 - next_done) * gae
            advantages.insert(0, gae)

        advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        returns = advantages + torch.tensor(values, dtype=torch.float32, device=self.device)

        return advantages, returns

    def update(self, last_obs, last_lstm_state):
        """
        Обновление нейросети по собранному опыту (PPO).

        Вызывается каждые ROLLOUT_STEPS шагов.
        """
        if len(self.buf_obs) < 2:
            return {}

        # ─── Вычисляем целевые значения ───────────────────────────────────────
        last_obs_t = torch.FloatTensor(last_obs).to(self.device)
        with torch.no_grad():
            _, last_value, _ = self.net.forward(last_obs_t, last_lstm_state)
            last_value = last_value.item()

        values_list = [v.item() if isinstance(v, torch.Tensor) else v for v in self.buf_values]
        advantages, returns = self.compute_gae(
            self.buf_rewards, values_list, self.buf_dones, last_value
        )

        # Нормализуем преимущества (стабилизирует обучение)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ─── Преобразуем буфер в тензоры ──────────────────────────────────────
        obs_batch = torch.FloatTensor(np.array(self.buf_obs)).to(self.device)
        actions_batch = torch.stack(self.buf_actions).to(self.device) if isinstance(self.buf_actions[0], torch.Tensor) \
            else torch.FloatTensor(np.array(self.buf_actions)).to(self.device)
        old_log_probs = torch.stack(self.buf_log_probs).to(self.device) if isinstance(self.buf_log_probs[0], torch.Tensor) \
            else torch.FloatTensor(self.buf_log_probs).to(self.device)

        T = len(self.buf_obs)

        # ─── PPO эпохи обновления ─────────────────────────────────────────────
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_icm_loss = 0
        update_count = 0

        for epoch in range(config.PPO_EPOCHS):
            # Перемешиваем данные
            perm = torch.randperm(T)

            for start in range(0, T - config.MINI_BATCH_SIZE, config.MINI_BATCH_SIZE):
                idx = perm[start:start + config.MINI_BATCH_SIZE]

                mb_obs = obs_batch[idx]
                mb_actions = actions_batch[idx]
                mb_old_log_probs = old_log_probs[idx]
                mb_advantages = advantages[idx]
                mb_returns = returns[idx]

                # Получаем новые log_prob и value
                action_dist, new_values, _ = self.net.forward(mb_obs)
                new_log_probs = action_dist.log_prob(mb_actions).sum(-1)
                entropy = action_dist.entropy().sum(-1).mean()

                # PPO Clipped Objective
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                obj1 = ratio * mb_advantages
                obj2 = torch.clamp(ratio, 1 - config.PPO_EPSILON, 1 + config.PPO_EPSILON) * mb_advantages
                policy_loss = -torch.min(obj1, obj2).mean()

                # Value Loss (MSE)
                new_values = new_values.squeeze(-1)
                value_loss = F.mse_loss(new_values, mb_returns)

                # ICM потеря
                icm_loss = torch.tensor(0.0, device=self.device)
                if self.icm is not None and start + config.MINI_BATCH_SIZE < T:
                    next_idx = idx.clone()
                    next_idx = torch.clamp(next_idx + 1, 0, T - 1)
                    mb_obs_next = obs_batch[next_idx]
                    _, fwd_loss, inv_loss = self.icm(mb_obs, mb_obs_next, mb_actions)
                    icm_loss = (config.ICM_FORWARD_COEFF * fwd_loss +
                                config.ICM_INVERSE_COEFF * inv_loss) * config.ICM_LOSS_WEIGHT

                # Общая потеря
                loss = (policy_loss
                        + config.VALUE_LOSS_COEFF * value_loss
                        - config.ENTROPY_COEFF * entropy
                        + icm_loss)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), config.MAX_GRAD_NORM)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                total_icm_loss += icm_loss.item()
                update_count += 1

        # Очищаем буфер после обновления
        self.reset_buffer()
        self.num_updates += 1
        self.total_steps += T

        if update_count == 0:
            return {}

        return {
            'policy_loss': total_policy_loss / update_count,
            'value_loss': total_value_loss / update_count,
            'entropy': total_entropy / update_count,
            'icm_loss': total_icm_loss / update_count,
        }

    def add_icm_reward(self, obs_t, obs_t1, action):
        """
        Вычисляет внутреннюю награду любопытства.

        Args:
            obs_t: текущее наблюдение
            obs_t1: следующее наблюдение
            action: выполненное действие

        Returns:
            float: внутренняя награда
        """
        if self.icm is None:
            return 0.0

        with torch.no_grad():
            obs_t_t = torch.FloatTensor(obs_t).unsqueeze(0).to(self.device)
            obs_t1_t = torch.FloatTensor(obs_t1).unsqueeze(0).to(self.device)
            action_t = torch.FloatTensor(action).unsqueeze(0).to(self.device)
            curiosity_reward, _, _ = self.icm(obs_t_t, obs_t1_t, action_t)
            return curiosity_reward.item()

    def get_action(self, obs, lstm_state=None):
        """
        Получить действие для текущего наблюдения.

        Args:
            obs: numpy array наблюдения
            lstm_state: скрытое состояние LSTM

        Returns:
            action: numpy array действия
            log_prob: логарифм вероятности
            value: оценка состояния
            new_lstm_state: новое состояние LSTM
        """
        obs_t = torch.FloatTensor(obs).to(self.device)

        with torch.no_grad():
            action, log_prob, _, value, new_lstm_state = self.net.get_action_and_value(
                obs_t, lstm_state
            )

        return (action.cpu().numpy().squeeze(),
                log_prob.item(),
                value.item(),
                new_lstm_state)

    def save(self, path):
        """Сохранение модели."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save({
            'net_state_dict': self.net.state_dict(),
            'icm_state_dict': self.icm.state_dict() if self.icm else None,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'num_updates': self.num_updates,
        }, path)

    def load(self, path):
        """Загрузка модели."""
        if not os.path.exists(path):
            return False
        checkpoint = torch.load(path, map_location=self.device)
        self.net.load_state_dict(checkpoint['net_state_dict'])
        if self.icm and checkpoint.get('icm_state_dict'):
            self.icm.load_state_dict(checkpoint['icm_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.total_steps = checkpoint.get('total_steps', 0)
        self.num_updates = checkpoint.get('num_updates', 0)
        return True

    def clone_weights(self):
        """Клонируем веса нейросети (для эволюции)."""
        return {k: v.clone() for k, v in self.net.state_dict().items()}

    def set_weights(self, weights):
        """Устанавливаем веса нейросети."""
        self.net.load_state_dict(weights)

    def mutate_weights(self, weights, rate=None, scale=None):
        """
        Мутируем веса — случайные изменения для эволюции.

        Args:
            weights: веса для мутации
            rate: вероятность мутации каждого параметра
            scale: масштаб мутации

        Returns:
            dict: мутированные веса
        """
        rate = rate or config.MUTATION_RATE
        scale = scale or config.MUTATION_SCALE

        new_weights = {}
        for k, v in weights.items():
            noise_mask = torch.rand_like(v.float()) < rate
            noise = torch.randn_like(v.float()) * scale
            new_weights[k] = v + (noise * noise_mask).to(v.dtype)

        return new_weights
