"""
Модуль 2: Модель Мира (World Model) — КЛЮЧЕВОЙ
==============================================
Реализует Recurrent State Space Model (RSSM) — как в Dreamer V3.
Это "воображение" мухи — она может представить, что будет если пойдёт направо.

Архитектура RSSM:
- Детерминированный путь: GRU хранит историю (память)
- Стохастический путь: предсказывает вероятностное распределение следующего состояния

Модель предсказывает:
- Следующий embedding (что будет дальше)
- Награду (что получу)
- Продолжение эпизода (жив ли я)

Обучается через variational inference (ELBO loss).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional, NamedTuple

from .config import WorldModelConfig, cfg


class RSSMState(NamedTuple):
    """Полное состояние RSSM = детерминированное + стохастическое."""
    deter: torch.Tensor   # [B, deter_dim] — скрытое состояние GRU
    stoch: torch.Tensor   # [B, stoch_dim * stoch_classes] — стохастическое состояние


class RSSM(nn.Module):
    """
    Recurrent State Space Model — сердце модели мира.

    Реализует цикл:
    1. prior: предсказывает следующее состояние только из истории (без наблюдения)
    2. posterior: уточняет предсказание с учётом нового наблюдения
    """

    def __init__(self, config: WorldModelConfig = None):
        super().__init__()
        self.config = config or cfg.world_model
        c = self.config

        stoch_total = c.stoch_dim * c.stoch_classes

        # GRU для детерминированного состояния (память)
        # Вход: предыдущее стохастическое состояние + действие
        self.gru_input_dim = stoch_total + c.action_dim
        self.gru = nn.GRUCell(self.gru_input_dim, c.deter_dim)

        # Prior: предсказывает logits стохастического состояния из deter
        self.prior_net = nn.Sequential(
            nn.Linear(c.deter_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, stoch_total),
        )

        # Posterior: уточняет из deter + embedding наблюдения
        self.posterior_net = nn.Sequential(
            nn.Linear(c.deter_dim + c.embed_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, stoch_total),
        )

    @property
    def latent_dim(self) -> int:
        return self.config.latent_dim

    def initial_state(self, batch_size: int, device: torch.device) -> RSSMState:
        """Создаёт начальное нулевое состояние."""
        c = self.config
        stoch_total = c.stoch_dim * c.stoch_classes
        return RSSMState(
            deter=torch.zeros(batch_size, c.deter_dim, device=device),
            stoch=torch.zeros(batch_size, stoch_total, device=device),
        )

    def get_latent(self, state: RSSMState) -> torch.Tensor:
        """Возвращает полный latent вектор = deter + stoch."""
        return torch.cat([state.deter, state.stoch], dim=-1)

    def _sample_stoch(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Сэмплирует стохастическое состояние из logits.
        Используем straight-through gradient trick.
        """
        c = self.config
        # Reshaping logits в [B, stoch_dim, stoch_classes]
        logits = logits.view(-1, c.stoch_dim, c.stoch_classes)
        # Сэмплируем через straight-through categorical
        dist = torch.distributions.OneHotCategorical(logits=logits)
        sample = dist.sample()
        # Straight-through: градиент проходит через softmax
        sample = sample + (F.softmax(logits, dim=-1) - F.softmax(logits, dim=-1).detach())
        return sample.view(-1, c.stoch_dim * c.stoch_classes)

    def imagine_step(
        self,
        prev_state: RSSMState,
        action: torch.Tensor,
    ) -> Tuple[RSSMState, torch.Tensor]:
        """
        Воображаемый шаг: предсказывает следующее состояние без наблюдения.

        Аргументы:
            prev_state: предыдущее состояние RSSM
            action: [B, action_dim] вектор действий

        Возвращает:
            next_state: следующее состояние
            prior_logits: logits prior распределения
        """
        c = self.config
        # Детерминированный шаг через GRU
        gru_input = torch.cat([prev_state.stoch, action], dim=-1)
        new_deter = self.gru(gru_input, prev_state.deter)

        # Prior: предсказываем стохастическое состояние
        prior_logits = self.prior_net(new_deter)
        new_stoch = self._sample_stoch(prior_logits)

        next_state = RSSMState(deter=new_deter, stoch=new_stoch)
        return next_state, prior_logits

    def observe_step(
        self,
        prev_state: RSSMState,
        action: torch.Tensor,
        embedding: torch.Tensor,
    ) -> Tuple[RSSMState, torch.Tensor, torch.Tensor]:
        """
        Шаг наблюдения: обновляет состояние с учётом нового наблюдения.

        Аргументы:
            prev_state: предыдущее состояние
            action: [B, action_dim]
            embedding: [B, embed_dim] — сжатое наблюдение от Perception

        Возвращает:
            next_state: обновлённое состояние (posterior)
            prior_logits: logits prior (для KL loss)
            posterior_logits: logits posterior (для KL loss)
        """
        c = self.config
        # Детерминированный шаг
        gru_input = torch.cat([prev_state.stoch, action], dim=-1)
        new_deter = self.gru(gru_input, prev_state.deter)

        # Prior
        prior_logits = self.prior_net(new_deter)

        # Posterior: уточняем с наблюдением
        posterior_input = torch.cat([new_deter, embedding], dim=-1)
        posterior_logits = self.posterior_net(posterior_input)
        new_stoch = self._sample_stoch(posterior_logits)

        next_state = RSSMState(deter=new_deter, stoch=new_stoch)
        return next_state, prior_logits, posterior_logits

    def kl_loss(
        self,
        prior_logits: torch.Tensor,
        posterior_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Вычисляет KL-дивергенцию между posterior и prior.
        Использует free bits для стабильности.
        """
        c = self.config

        # Reshape в [B, stoch_dim, stoch_classes]
        prior_log = F.log_softmax(prior_logits.view(-1, c.stoch_dim, c.stoch_classes), dim=-1)
        post_log = F.log_softmax(posterior_logits.view(-1, c.stoch_dim, c.stoch_classes), dim=-1)
        post_probs = F.softmax(posterior_logits.view(-1, c.stoch_dim, c.stoch_classes), dim=-1)

        # KL(posterior || prior) — используем уже вычисленные post_probs
        kl = (post_probs * (post_log - prior_log)).sum(dim=-1)  # [B, stoch_dim]
        kl = kl.mean(dim=-1)  # [B]

        # Free bits: игнорируем KL меньше порога
        kl = torch.clamp(kl, min=c.kl_free)

        return kl.mean()


class WorldModel(nn.Module):
    """
    Полная модель мира — включает RSSM + декодеры для предсказаний.

    Предсказывает:
    - Embedding следующего наблюдения (реконструкция мира)
    - Награду
    - Вероятность продолжения эпизода
    """

    def __init__(self, config: WorldModelConfig = None):
        super().__init__()
        self.config = config or cfg.world_model
        c = self.config

        # Ядро RSSM
        self.rssm = RSSM(config)

        latent_dim = self.rssm.latent_dim

        # Декодер наблюдений: восстанавливает embedding из latent state
        self.obs_decoder = nn.Sequential(
            nn.Linear(latent_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, c.embed_dim),
        )

        # Предсказатель награды
        self.reward_predictor = nn.Sequential(
            nn.Linear(latent_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Linear(c.hidden_dim, 1),
        )

        # Предсказатель вероятности продолжения (жив ли я)
        self.continue_predictor = nn.Sequential(
            nn.Linear(latent_dim, c.hidden_dim // 2),
            nn.LayerNorm(c.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(c.hidden_dim // 2, 1),
        )

    def initial_state(self, batch_size: int, device: torch.device) -> RSSMState:
        """Создаёт начальное состояние."""
        return self.rssm.initial_state(batch_size, device)

    def get_latent(self, state: RSSMState) -> torch.Tensor:
        """Возвращает latent вектор из состояния."""
        return self.rssm.get_latent(state)

    def observe(
        self,
        state: RSSMState,
        action: torch.Tensor,
        embedding: torch.Tensor,
    ) -> Tuple[RSSMState, Dict[str, torch.Tensor]]:
        """
        Шаг наблюдения — обновляет belief state.

        Возвращает новое состояние и словарь для вычисления loss.
        """
        next_state, prior_logits, post_logits = self.rssm.observe_step(
            state, action, embedding
        )

        latent = self.get_latent(next_state)

        return next_state, {
            'prior_logits': prior_logits,
            'posterior_logits': post_logits,
            'latent': latent,
        }

    def imagine(
        self,
        state: RSSMState,
        action: torch.Tensor,
    ) -> Tuple[RSSMState, torch.Tensor]:
        """Воображаемый шаг без наблюдения."""
        next_state, prior_logits = self.rssm.imagine_step(state, action)
        latent = self.get_latent(next_state)
        return next_state, latent

    def decode_obs(self, latent: torch.Tensor) -> torch.Tensor:
        """Восстанавливает embedding наблюдения из latent."""
        return self.obs_decoder(latent)

    def predict_reward(self, latent: torch.Tensor) -> torch.Tensor:
        """Предсказывает награду из latent состояния."""
        return self.reward_predictor(latent).squeeze(-1)

    def predict_continue(self, latent: torch.Tensor) -> torch.Tensor:
        """Предсказывает вероятность выживания из latent состояния."""
        return torch.sigmoid(self.continue_predictor(latent)).squeeze(-1)

    def compute_loss(
        self,
        prior_logits: torch.Tensor,
        posterior_logits: torch.Tensor,
        latents: torch.Tensor,
        embeddings: torch.Tensor,
        rewards: torch.Tensor,
        continues: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Вычисляет суммарный ELBO loss для обучения модели мира.

        Аргументы:
            prior_logits, posterior_logits: логиты для KL loss
            latents: latent состояния [T, B, latent_dim]
            embeddings: реальные embedding наблюдений [T, B, embed_dim]
            rewards: реальные награды [T, B]
            continues: продолжение эпизода [T, B] (1 = жив, 0 = конец)
        """
        # KL loss
        kl = self.rssm.kl_loss(prior_logits, posterior_logits)

        # Reconstruction loss (предсказание следующего наблюдения)
        pred_obs = self.decode_obs(latents)
        obs_loss = F.mse_loss(pred_obs, embeddings)

        # Reward prediction loss
        pred_reward = self.predict_reward(latents)
        reward_loss = F.mse_loss(pred_reward, rewards)

        # Continue prediction loss
        pred_continue = self.continue_predictor(latents).squeeze(-1)
        continue_loss = F.binary_cross_entropy_with_logits(pred_continue, continues)

        # Суммарный loss
        c = self.config
        total = obs_loss + reward_loss + continue_loss + c.kl_scale * kl

        return {
            'total': total,
            'kl': kl,
            'obs': obs_loss,
            'reward': reward_loss,
            'continue': continue_loss,
        }
