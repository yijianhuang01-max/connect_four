from __future__ import annotations

import random

import numpy as np

from core.config import DatasetConfig
from core.game import ConnectNGame, player_view
from data.augment import augment_transition
from data.dataset import DatasetWriter
from rl.policies import choose_action
from rl.search import SearchConfig


class DatasetGenerator:
    def __init__(self, config: DatasetConfig):
        self.config = config
        self.game = ConnectNGame(config.game)
        self.rng = random.Random(config.random_seed)
        self.search_config = SearchConfig(
            enabled=config.search_enabled,
            max_depth=config.search_max_depth,
            time_limit_ms=config.search_time_limit_ms,
            use_transposition=config.search_use_transposition,
            top_k_ordering=config.search_top_k_ordering,
            network_guidance_weight=0.0,
            heuristic_weight=config.search_heuristic_weight,
        )

    def _build_transition(self, state, next_state, action: int, result) -> dict:
        legal_mask = self.game.legal_action_mask(state.board)
        next_legal_mask = self.game.legal_action_mask(next_state.board)
        value_sign = 1.0 if next_state.current_player == state.current_player else -1.0
        return {
            "state": player_view(state.board, state.current_player).copy(),
            "action": action,
            "reward": float(result.reward),
            "next_state": player_view(next_state.board, next_state.current_player).copy(),
            "done": bool(result.done),
            "legal_action_mask": legal_mask.copy(),
            "next_legal_action_mask": next_legal_mask.copy(),
            "value_sign": value_sign,
        }

    def _sample_policy_name(self) -> str:
        draw = self.rng.random()
        if self.config.search_enabled and draw < self.config.tactical_policy_prob:
            return "search"
        if draw < self.config.tactical_policy_prob:
            return "tactical"
        return "random"

    def generate(self) -> list[str]:
        writer = DatasetWriter(self.config)
        summaries: list[str] = []
        for episode in range(self.config.episodes):
            state = self.game.initial_state()
            while not state.done:
                legal_actions = self.game.legal_actions(state.board)
                invalid_candidates = [
                    action for action in range(self.config.game.action_size) if action not in legal_actions
                ]
                if invalid_candidates and self.rng.random() < self.config.invalid_sampling_prob:
                    action = self.rng.choice(invalid_candidates)
                else:
                    action = choose_action(
                        self._sample_policy_name(),
                        state=state,
                        game=self.game,
                        rng=self.rng,
                        search_config=self.search_config,
                        search_depth=self.config.self_play_search_depth,
                    )
                next_state, result = self.game.step(state, action)
                transition = self._build_transition(state, next_state, action, result)
                writer.add(transition)
                if self.config.augment and not result.invalid:
                    for augmented in augment_transition(transition, self.config.game.board_size):
                        writer.add(augmented)
                state = next_state
            if (episode + 1) % 100 == 0 or episode == self.config.episodes - 1:
                summaries.append(f"Generated episode {episode + 1}/{self.config.episodes}")
        writer.flush()
        return summaries
