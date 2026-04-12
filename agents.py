from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import constants
from core.config import GameConfig
from core.game import ConnectNGame, GameState
from rl.checkpoints import latest_checkpoint_path, list_checkpoint_paths, read_leaderboard
from rl.network import build_q_network
from rl.policies import greedy_action, tactical_action
from rl.search import SearchConfig, search_action


def _reshape_board(board: np.ndarray) -> np.ndarray:
    array = np.asarray(board, dtype=np.int8)
    if array.ndim == 1:
        size = constants.BOARD_SIZE
        array = array.reshape(size, size, size)
    return array


@dataclass(frozen=True)
class ModelChoice:
    path: Path
    ordinal: int
    filename: str
    score: float | None
    stage: str | None
    stage_step: int | None


def list_model_choices(
    model_dir: Path | None = None,
    board_size: int | None = None,
) -> list[ModelChoice]:
    model_dir = model_dir or constants.MODEL_DIR
    board_size = board_size or constants.BOARD_SIZE
    leaderboard_map = {
        entry.ordinal: entry for entry in read_leaderboard(model_dir, board_size)
    }
    choices: list[ModelChoice] = []
    for ordinal, path in reversed(list_checkpoint_paths(model_dir, board_size)):
        entry = leaderboard_map.get(ordinal)
        choices.append(
            ModelChoice(
                path=path,
                ordinal=ordinal,
                filename=path.name,
                score=entry.score if entry is not None else None,
                stage=entry.stage if entry is not None else None,
                stage_step=entry.stage_step if entry is not None else None,
            )
        )
    return choices


class ModelAgent:
    def __init__(self, checkpoint_path: Path | None = None, device: str | None = None):
        self.config = GameConfig()
        self.game = ConnectNGame(self.config)
        self.device = torch.device(device or constants.DEVICE)
        self.model = build_q_network(self.config, architecture=constants.NETWORK_ARCH).to(self.device)
        self.model.eval()
        self.search_config = SearchConfig(
            enabled=constants.SEARCH_ENABLED,
            max_depth=constants.SEARCH_MAX_DEPTH,
            time_limit_ms=constants.SEARCH_TIME_LIMIT_MS,
            use_transposition=constants.SEARCH_USE_TRANSPOSITION,
            top_k_ordering=constants.SEARCH_TOP_K_ORDERING,
            network_guidance_weight=constants.SEARCH_NETWORK_GUIDANCE_WEIGHT,
            heuristic_weight=constants.SEARCH_HEURISTIC_WEIGHT,
        )
        self.checkpoint_path = checkpoint_path or latest_checkpoint_path(
            constants.MODEL_DIR,
            self.config.board_size,
        )
        self.available = self.checkpoint_path is not None and self.checkpoint_path.exists()
        if self.available:
            payload = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(payload["model_state_dict"])

    def select_action(self, board, player: int) -> int:
        board_array = _reshape_board(board).copy()
        state = GameState(board=board_array, current_player=player)
        if constants.SEARCH_ENABLED:
            return search_action(
                state,
                self.game,
                model=self.model if self.available else None,
                device=str(self.device),
                search_config=self.search_config,
                depth=constants.INFERENCE_SEARCH_DEPTH,
            ).action
        if self.available:
            return greedy_action(self.model, state, self.game, str(self.device))
        return tactical_action(state, self.game)


_DEFAULT_AGENT: ModelAgent | None = None


def load_default_agent() -> ModelAgent:
    global _DEFAULT_AGENT
    if _DEFAULT_AGENT is None:
        _DEFAULT_AGENT = ModelAgent()
    return _DEFAULT_AGENT


def agent(state, player):
    model_agent = load_default_agent()
    action = model_agent.select_action(state, player)
    return divmod(action, constants.BOARD_SIZE)
