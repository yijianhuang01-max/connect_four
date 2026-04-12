from __future__ import annotations

import random
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from core.config import TrainerConfig
from core.game import ConnectNGame, GameState, player_view
from data.dataset import iter_dataset_batches, load_dataset_files
from rl.checkpoints import (
    LeaderboardEntry,
    OpponentMatchSummary,
    bootstrap_leaderboard,
    checkpoint_path,
    elo_expected_score,
    latest_checkpoint_ordinal,
    latest_checkpoint_path,
    latest_leaderboard_entry,
    rounded_score,
    select_top_opponents,
    write_leaderboard,
)
from rl.network import build_q_network
from rl.policies import choose_action, greedy_action
from rl.replay import ReplayBatch, ReplayBuffer
from rl.search import SearchConfig


class DQNTrainer:
    def __init__(self, config: TrainerConfig):
        self.config = config
        if self.config.checkpoint_episode_interval <= 0:
            raise ValueError("CHECKPOINT_EPISODE_INTERVAL must be greater than 0.")
        if self.config.checkpoint_epoch_interval <= 0:
            raise ValueError("CHECKPOINT_EPOCH_INTERVAL must be greater than 0.")
        if self.config.opponent_number <= 0:
            raise ValueError("OPPONENT_NUMBER must be greater than 0.")
        if self.config.checkpoint_match_games <= 0 or self.config.checkpoint_match_games % 2 != 0:
            raise ValueError("CHECKPOINT_MATCH_GAMES must be a positive even number.")

        self.game = ConnectNGame(config.game)
        self.device = torch.device(config.device)
        self.rng = random.Random(config.random_seed)
        np.random.seed(config.random_seed)
        torch.manual_seed(config.random_seed)
        self.search_config = SearchConfig(
            enabled=config.search_enabled,
            max_depth=config.search_max_depth,
            time_limit_ms=config.search_time_limit_ms,
            use_transposition=config.search_use_transposition,
            top_k_ordering=config.search_top_k_ordering,
            network_guidance_weight=config.search_network_guidance_weight,
            heuristic_weight=config.search_heuristic_weight,
        )

        self.online_q = build_q_network(config.game, architecture=config.network_arch).to(self.device)
        self.target_q = build_q_network(config.game, architecture=config.network_arch).to(self.device)
        self.target_q.load_state_dict(self.online_q.state_dict())
        self.target_q.eval()

        self.optimizer = torch.optim.Adam(self.online_q.parameters(), lr=config.learning_rate)
        self.replay_buffer = ReplayBuffer(
            capacity=config.replay_capacity,
            board_shape=config.game.board_shape,
            action_size=config.game.action_size,
        )
        self.global_step = 0
        self.loss_history: deque[float] = deque(maxlen=200)
        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        self._next_checkpoint_ordinal = (
            latest_checkpoint_ordinal(self.config.model_dir, self.config.game.board_size) + 1
        )

    @property
    def latest_checkpoint_path(self) -> Path | None:
        return latest_checkpoint_path(self.config.model_dir, self.config.game.board_size)

    def _load_model_from_checkpoint(self, path: Path) -> torch.nn.Module:
        payload = torch.load(path, map_location=self.device)
        architecture = payload.get("network_arch", self.config.network_arch)
        model = build_q_network(self.config.game, architecture=architecture).to(self.device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        return model

    def _transition_arrays(self, state: GameState, next_state: GameState, action: int, reward: float, done: bool):
        legal_mask = self.game.legal_action_mask(state.board).astype(np.bool_)
        next_legal_mask = self.game.legal_action_mask(next_state.board).astype(np.bool_)
        value_sign = 1.0 if next_state.current_player == state.current_player else -1.0
        return (
            player_view(state.board, state.current_player).copy(),
            action,
            reward,
            player_view(next_state.board, next_state.current_player).copy(),
            done,
            legal_mask,
            next_legal_mask,
            value_sign,
        )

    def remember(self, state: GameState, action: int, next_state: GameState, reward: float, done: bool) -> None:
        transition = self._transition_arrays(state, next_state, action, reward, done)
        self.replay_buffer.add(*transition)

    def _masked_max(self, q_values: torch.Tensor, legal_masks: torch.Tensor) -> torch.Tensor:
        masked_q = q_values.masked_fill(~legal_masks, torch.finfo(q_values.dtype).min)
        return masked_q.max(dim=1).values

    def _optimize_batch(self, batch: ReplayBatch) -> float:
        q_values = self.online_q(batch.states)
        chosen_q = q_values.gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q_values = self.target_q(batch.next_states)
            next_values = self._masked_max(next_q_values, batch.next_legal_masks)
            next_values = torch.where(batch.dones, torch.zeros_like(next_values), next_values)
            targets = batch.rewards + self.config.gamma * batch.value_signs * next_values
        loss = F.smooth_l1_loss(chosen_q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_q.parameters(), max_norm=5.0)
        self.optimizer.step()
        self.loss_history.append(float(loss.item()))
        self.global_step += 1
        if self.global_step % self.config.target_update_interval == 0:
            self.target_q.load_state_dict(self.online_q.state_dict())
        return float(loss.item())

    def _recent_loss_mean(self) -> float:
        if not self.loss_history:
            return float("nan")
        return float(sum(self.loss_history) / len(self.loss_history))

    def _format_recent_side_outcomes(self, recent_matches: deque[tuple[int, int]]) -> str:
        red_wins = red_losses = red_draws = 0
        blue_wins = blue_losses = blue_draws = 0
        for learning_player, winner in recent_matches:
            if learning_player == self.config.game.red_value:
                if winner == self.config.game.red_value:
                    red_wins += 1
                elif winner == self.config.game.blue_value:
                    red_losses += 1
                else:
                    red_draws += 1
            else:
                if winner == self.config.game.blue_value:
                    blue_wins += 1
                elif winner == self.config.game.red_value:
                    blue_losses += 1
                else:
                    blue_draws += 1
        return (
            f"red|win={red_wins}|loss={red_losses}|draw={red_draws}| "
            f"blue|win={blue_wins}|loss={blue_losses}|draw={blue_draws}|"
        )

    def _model_action(
        self,
        model: torch.nn.Module,
        state: GameState,
        *,
        depth: int,
        epsilon: float = 0.0,
        rng: random.Random | None = None,
    ) -> int:
        if self.config.search_enabled:
            policy = "epsilon_search" if epsilon > 0.0 else "search"
            return choose_action(
                policy,
                state=state,
                game=self.game,
                rng=rng,
                model=model,
                device=str(self.device),
                epsilon=epsilon,
                search_config=self.search_config,
                search_depth=depth,
            )
        policy = "epsilon_greedy" if epsilon > 0.0 else "greedy"
        return choose_action(
            policy,
            state=state,
            game=self.game,
            rng=rng,
            model=model,
            device=str(self.device),
            epsilon=epsilon,
        )

    def _raw_model_action(self, model: torch.nn.Module, state: GameState) -> int:
        return greedy_action(model, state, self.game, str(self.device))

    def _resolve_training_opponent(self) -> tuple[torch.nn.Module, dict]:
        entries = bootstrap_leaderboard(
            self.config.model_dir,
            self.config.game.board_size,
            self.config.checkpoint_base_score,
        )
        opponents = select_top_opponents(entries, self._next_checkpoint_ordinal, 1)
        if not opponents:
            return self.online_q, {"mode": "self", "ordinal": None, "score": None, "path": None}
        opponent = opponents[0]
        path = self.config.model_dir / opponent.filename
        return self._load_model_from_checkpoint(path), {
            "mode": "checkpoint",
            "ordinal": opponent.ordinal,
            "score": opponent.score,
            "path": path,
        }

    def _log_training_opponent(self, episode_start: int, episode_end: int, opponent_info: dict) -> None:
        if opponent_info["mode"] == "self":
            print(
                f"[online] interval={episode_start}-{episode_end} "
                "opponent=self (no saved checkpoint available)"
            )
            return
        print(
            f"[online] interval={episode_start}-{episode_end} "
            f"opponent=checkpoint#{opponent_info['ordinal']} "
            f"score={opponent_info['score']:.4f} path={opponent_info['path']}"
        )

    def train_replay_step(self) -> float | None:
        if len(self.replay_buffer) < self.config.batch_size:
            return None
        batch = self.replay_buffer.sample(self.config.batch_size, str(self.device))
        return self._optimize_batch(batch)

    def _batch_from_numpy(self, batch: dict) -> ReplayBatch:
        return ReplayBatch(
            states=torch.from_numpy(batch["states"]).to(self.device),
            actions=torch.from_numpy(batch["actions"]).to(self.device),
            rewards=torch.from_numpy(batch["rewards"]).to(self.device),
            next_states=torch.from_numpy(batch["next_states"]).to(self.device),
            dones=torch.from_numpy(batch["dones"]).to(self.device),
            legal_masks=torch.from_numpy(batch["legal_action_masks"]).to(self.device),
            next_legal_masks=torch.from_numpy(batch["next_legal_action_masks"]).to(self.device),
            value_signs=torch.from_numpy(batch["value_signs"]).to(self.device),
        )

    def _play_checkpoint_match(
        self,
        candidate_model: torch.nn.Module,
        opponent_model: torch.nn.Module,
        games: int,
    ) -> tuple[int, int, int]:
        wins = draws = losses = 0
        with torch.no_grad():
            for game_index in range(games):
                candidate_player = (
                    self.config.game.red_value
                    if game_index < games // 2
                    else self.config.game.blue_value
                )
                state = self.game.initial_state()
                while not state.done:
                    if state.current_player == candidate_player:
                        action = self._model_action(
                            candidate_model,
                            state,
                            depth=self.config.eval_search_depth,
                        )
                    else:
                        action = self._model_action(
                            opponent_model,
                            state,
                            depth=self.config.eval_search_depth,
                        )
                    state, _ = self.game.step(state, action)
                if state.winner == 0:
                    draws += 1
                elif state.winner == candidate_player:
                    wins += 1
                else:
                    losses += 1
        return wins, draws, losses

    def _build_self_compete_entry(
        self,
        ordinal: int,
        stage: str | None,
        stage_step: int | None,
    ) -> tuple[LeaderboardEntry, dict]:
        entries = bootstrap_leaderboard(
            self.config.model_dir,
            self.config.game.board_size,
            self.config.checkpoint_base_score,
        )
        parent_entry = latest_leaderboard_entry(entries)
        parent_ordinal = parent_entry.ordinal if parent_entry else None

        if ordinal == 1 or not entries:
            score = rounded_score(self.config.checkpoint_base_score)
            entry = LeaderboardEntry(
                ordinal=ordinal,
                filename=checkpoint_path(
                    self.config.model_dir,
                    self.config.game.board_size,
                    ordinal,
                ).name,
                score=score,
                stage=stage,
                stage_step=stage_step,
                parent_ordinal=parent_ordinal,
                opponents=tuple(),
                match_games=0,
                wins=0,
                draws=0,
                losses=0,
            )
            summary = {
                "candidate_ordinal": ordinal,
                "initial_score": score,
                "final_score": score,
                "opponents": [],
            }
            return entry, summary

        initial_score = float(parent_entry.score)
        candidate_score = initial_score
        opponents = select_top_opponents(entries, ordinal, self.config.opponent_number)
        opponent_summaries: list[OpponentMatchSummary] = []
        total_wins = total_draws = total_losses = 0

        self.online_q.eval()
        for opponent in opponents:
            opponent_model = self._load_model_from_checkpoint(self.config.model_dir / opponent.filename)
            wins, draws, losses = self._play_checkpoint_match(
                self.online_q,
                opponent_model,
                self.config.checkpoint_match_games,
            )
            total_wins += wins
            total_draws += draws
            total_losses += losses

            actual_score = (wins + 0.5 * draws) / self.config.checkpoint_match_games
            expected_score = elo_expected_score(candidate_score, opponent.score)
            candidate_score_before = candidate_score
            candidate_score = candidate_score + self.config.checkpoint_score_k * (
                actual_score - expected_score
            )
            opponent_summaries.append(
                OpponentMatchSummary(
                    ordinal=opponent.ordinal,
                    filename=opponent.filename,
                    score=rounded_score(opponent.score),
                    wins=wins,
                    draws=draws,
                    losses=losses,
                    actual_score=rounded_score(actual_score),
                    expected_score=rounded_score(expected_score),
                    candidate_score_before=rounded_score(candidate_score_before),
                    candidate_score_after=rounded_score(candidate_score),
                )
            )

        final_score = rounded_score(candidate_score)
        entry = LeaderboardEntry(
            ordinal=ordinal,
            filename=checkpoint_path(
                self.config.model_dir,
                self.config.game.board_size,
                ordinal,
            ).name,
            score=final_score,
            stage=stage,
            stage_step=stage_step,
            parent_ordinal=parent_ordinal,
            opponents=tuple(opponent_summaries),
            match_games=self.config.checkpoint_match_games * len(opponent_summaries),
            wins=total_wins,
            draws=total_draws,
            losses=total_losses,
        )
        summary = {
            "candidate_ordinal": ordinal,
            "initial_score": rounded_score(initial_score),
            "final_score": final_score,
            "opponents": [asdict(item) for item in opponent_summaries],
        }
        return entry, summary

    def _log_self_compete_summary(self, entry: LeaderboardEntry, summary: dict, path: Path) -> None:
        print(
            f"Checkpoint candidate #{entry.ordinal} initial score: {summary['initial_score']:.4f}"
        )
        if not summary["opponents"]:
            print("No older checkpoints available. Assigned base score.")
        else:
            for opponent in summary["opponents"]:
                print(
                    "Opponent "
                    f"#{opponent['ordinal']} score={opponent['score']:.4f} "
                    f"W/D/L={opponent['wins']}/{opponent['draws']}/{opponent['losses']} "
                    f"actual={opponent['actual_score']:.4f}"
                )
        print(f"Final checkpoint score: {summary['final_score']:.4f}")
        print(f"Saved checkpoint: {path}")

    def _save_scored_checkpoint(self, *, stage: str | None, stage_step: int | None) -> Path:
        ordinal = self._next_checkpoint_ordinal
        entry, summary = self._build_self_compete_entry(ordinal, stage, stage_step)
        path = checkpoint_path(self.config.model_dir, self.config.game.board_size, ordinal)
        payload = {
            "model_state_dict": self.online_q.state_dict(),
            "target_state_dict": self.target_q.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "board_size": self.config.game.board_size,
            "win_length": self.config.game.win_length,
            "network_arch": self.config.network_arch,
            "checkpoint_ordinal": ordinal,
            "checkpoint_score": entry.score,
            "parent_checkpoint_ordinal": entry.parent_ordinal,
            "self_compete_summary": summary,
            "stage": stage,
            "stage_step": stage_step,
        }
        torch.save(payload, path)

        existing_entries = bootstrap_leaderboard(
            self.config.model_dir,
            self.config.game.board_size,
            self.config.checkpoint_base_score,
        )
        entry_map = {item.ordinal: item for item in existing_entries}
        entry_map[entry.ordinal] = entry
        write_leaderboard(
            self.config.model_dir,
            self.config.game.board_size,
            sorted(entry_map.values(), key=lambda item: item.ordinal),
        )

        self._next_checkpoint_ordinal = ordinal + 1
        self._log_self_compete_summary(entry, summary, path)
        self.online_q.train()
        return path

    def offline_pretrain(self, dataset_dir: Path | None = None) -> list[float]:
        dataset_dir = dataset_dir or self.config.model_dir.parent / "datasets"
        files = load_dataset_files(dataset_dir)
        if not files:
            return []
        losses: list[float] = []
        generator = np.random.default_rng(self.config.random_seed)
        self.online_q.train()
        print(
            f"[offline] start epochs={self.config.offline_epochs} files={len(files)} "
            f"batch_size={self.config.offline_batch_size} device={self.device}"
        )
        batch_counter = 0
        for epoch in range(1, self.config.offline_epochs + 1):
            epoch_losses: list[float] = []
            for batch_np in iter_dataset_batches(dataset_dir, self.config.offline_batch_size, rng=generator):
                loss = self._optimize_batch(self._batch_from_numpy(batch_np))
                losses.append(loss)
                epoch_losses.append(loss)
                batch_counter += 1
                if batch_counter % self.config.offline_log_batch_interval == 0:
                    print(
                        f"[offline] epoch={epoch}/{self.config.offline_epochs} "
                        f"batch={batch_counter} global_step={self.global_step} "
                        f"loss={loss:.4f} recent_loss={self._recent_loss_mean():.4f}"
                    )
            if epoch_losses:
                print(
                    f"[offline] epoch {epoch} complete "
                    f"mean_loss={sum(epoch_losses) / len(epoch_losses):.4f} "
                    f"recent_loss={self._recent_loss_mean():.4f} "
                    f"global_step={self.global_step}"
                )
            if epoch % self.config.checkpoint_epoch_interval == 0:
                self._save_scored_checkpoint(stage="offline", stage_step=epoch)
        if self.config.offline_epochs % self.config.checkpoint_epoch_interval != 0:
            self._save_scored_checkpoint(stage="offline", stage_step=self.config.offline_epochs)
        return losses

    def _self_play_episode(
        self,
        epsilon: float,
        opponent_model: torch.nn.Module,
        learning_player: int,
    ) -> tuple[float, int]:
        state = self.game.initial_state()
        total_reward = 0.0
        winner = 0
        self_play = opponent_model is self.online_q
        while not state.done:
            if self_play or state.current_player == learning_player:
                action = self._model_action(
                    self.online_q,
                    state,
                    depth=self.config.self_play_search_depth,
                    epsilon=epsilon,
                    rng=self.rng,
                )
            else:
                action = self._model_action(
                    opponent_model,
                    state,
                    depth=self.config.self_play_search_depth,
                )
            next_state, result = self.game.step(state, action)
            self.remember(state, action, next_state, result.reward, result.done)
            self.train_replay_step()
            total_reward += float(result.reward)
            state = next_state
            winner = result.winner
        return total_reward, winner

    def evaluate_against(self, opponent_policy: str, games: int | None = None) -> dict[str, float]:
        games = games or self.config.eval_games
        wins = draws = losses = 0
        was_training = self.online_q.training
        self.online_q.eval()
        for game_index in range(games):
            model_player = self.config.game.red_value if game_index % 2 == 0 else self.config.game.blue_value
            state = self.game.initial_state()
            while not state.done:
                if state.current_player == model_player:
                    action = self._model_action(
                        self.online_q,
                        state,
                        depth=self.config.eval_search_depth,
                    )
                else:
                    if opponent_policy == "mirror":
                        action = self._model_action(
                            self.online_q,
                            state,
                            depth=self.config.eval_search_depth,
                        )
                    else:
                        action = choose_action(
                            opponent_policy,
                            state=state,
                            game=self.game,
                            rng=self.rng,
                            device=str(self.device),
                        )
                state, _ = self.game.step(state, action)
            if state.winner == 0:
                draws += 1
            elif state.winner == model_player:
                wins += 1
            else:
                losses += 1
        if was_training:
            self.online_q.train()
        return {
            "wins": wins / games,
            "draws": draws / games,
            "losses": losses / games,
        }

    def evaluate_search_vs_raw(self, games: int | None = None) -> dict[str, float] | None:
        if not self.config.search_enabled:
            return None
        games = games or self.config.eval_games
        wins = draws = losses = 0
        was_training = self.online_q.training
        self.online_q.eval()
        for game_index in range(games):
            search_player = self.config.game.red_value if game_index % 2 == 0 else self.config.game.blue_value
            state = self.game.initial_state()
            while not state.done:
                if state.current_player == search_player:
                    action = self._model_action(
                        self.online_q,
                        state,
                        depth=self.config.eval_search_depth,
                    )
                else:
                    action = self._raw_model_action(self.online_q, state)
                state, _ = self.game.step(state, action)
            if state.winner == 0:
                draws += 1
            elif state.winner == search_player:
                wins += 1
            else:
                losses += 1
        if was_training:
            self.online_q.train()
        return {
            "wins": wins / games,
            "draws": draws / games,
            "losses": losses / games,
        }

    def online_fine_tune(self) -> list[dict]:
        history: list[dict] = []
        epsilon = self.config.epsilon_start
        self.online_q.train()
        recent_matches: deque[tuple[int, int]] = deque(maxlen=self.config.online_log_episode_interval)
        interval_length = self.config.checkpoint_episode_interval
        interval_start = 1
        interval_end = min(self.config.online_episodes, interval_length)
        opponent_model, opponent_info = self._resolve_training_opponent()
        print(
            f"[online] start episodes={self.config.online_episodes} "
            f"epsilon_start={epsilon:.4f} epsilon_min={self.config.epsilon_min:.4f} "
            f"replay_capacity={self.config.replay_capacity} batch_size={self.config.batch_size}"
        )
        self._log_training_opponent(interval_start, interval_end, opponent_info)
        for episode in range(1, self.config.online_episodes + 1):
            learning_player = (
                self.config.game.red_value if episode % 2 == 1 else self.config.game.blue_value
            )
            _, winner = self._self_play_episode(epsilon, opponent_model, learning_player)
            recent_matches.append((learning_player, winner))
            epsilon = max(self.config.epsilon_min, epsilon * self.config.epsilon_decay)
            if (
                episode % self.config.online_log_episode_interval == 0
                or episode == 1
                or episode == self.config.online_episodes
            ):
                print(
                    f"[online] episode={episode}/{self.config.online_episodes} "
                    f"epsilon={epsilon:.4f} global_step={self.global_step} "
                    f"replay_size={len(self.replay_buffer)} recent_loss={self._recent_loss_mean():.4f} "
                    f"{self._format_recent_side_outcomes(recent_matches)}"
                )
            if episode % self.config.eval_interval == 0 or episode == self.config.online_episodes:
                evaluation = {
                    "episode": episode,
                    "epsilon": epsilon,
                    "random": self.evaluate_against("random"),
                    "tactical": self.evaluate_against("tactical"),
                    "mirror": self.evaluate_against("mirror"),
                    "search_vs_raw": self.evaluate_search_vs_raw(),
                    "winner": winner,
                }
                history.append(evaluation)
                print(
                    f"[eval] episode={episode} epsilon={epsilon:.4f} "
                    f"random={evaluation['random']} tactical={evaluation['tactical']} "
                    f"mirror={evaluation['mirror']} "
                    f"search_vs_raw={evaluation['search_vs_raw']}"
                )
            if episode % self.config.checkpoint_episode_interval == 0:
                self._save_scored_checkpoint(stage="online", stage_step=episode)
                if episode < self.config.online_episodes:
                    interval_start = episode + 1
                    interval_end = min(self.config.online_episodes, episode + interval_length)
                    opponent_model, opponent_info = self._resolve_training_opponent()
                    self._log_training_opponent(interval_start, interval_end, opponent_info)
        if self.config.online_episodes % self.config.checkpoint_episode_interval != 0:
            self._save_scored_checkpoint(stage="online", stage_step=self.config.online_episodes)
        return history

    def save_checkpoint(
        self,
        path: Path | None = None,
        *,
        stage: str | None = None,
        stage_step: int | None = None,
    ) -> Path:
        if path is not None:
            raise ValueError("Custom checkpoint paths are not supported with scored checkpoint saving.")
        return self._save_scored_checkpoint(stage=stage, stage_step=stage_step)

    def load_checkpoint(self, path: Path | None = None) -> Path:
        path = path or self.latest_checkpoint_path
        if path is None:
            raise FileNotFoundError("No checkpoint found for the current board size.")
        payload = torch.load(path, map_location=self.device)
        self.online_q.load_state_dict(payload["model_state_dict"])
        self.target_q.load_state_dict(payload.get("target_state_dict", payload["model_state_dict"]))
        optimizer_state = payload.get("optimizer_state_dict")
        if optimizer_state:
            self.optimizer.load_state_dict(optimizer_state)
        self.global_step = payload.get("global_step", 0)
        loaded_ordinal = payload.get("checkpoint_ordinal")
        if loaded_ordinal is None:
            loaded_ordinal = latest_checkpoint_ordinal(self.config.model_dir, self.config.game.board_size)
        self._next_checkpoint_ordinal = loaded_ordinal + 1
        return path
