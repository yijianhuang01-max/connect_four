from __future__ import annotations

import numpy as np
import torch

from core.config import GameConfig
from core.game import ConnectNGame, GameState


class ConnectNEnvironment:
    def __init__(self, game_config: GameConfig | None = None, use_tensor: bool = True):
        self.game_config = game_config or GameConfig()
        self.game = ConnectNGame(self.game_config)
        self.use_tensor = use_tensor
        self._state = self.game.initial_state()

    @property
    def state(self) -> np.ndarray:
        return self._state.board.copy()

    def _export(self, board: np.ndarray):
        if self.use_tensor:
            return torch.from_numpy(board.astype(np.float32, copy=True))
        return board.astype(np.float32, copy=True)

    def reset(self):
        self._state = self.game.initial_state()
        return self._export(self._state.board)

    def step(self, action: int, player: int | None = None):
        if player is not None and player != self._state.current_player:
            self._state = GameState(
                board=self._state.board.copy(),
                current_player=player,
                done=self._state.done,
                winner=self._state.winner,
                last_action=self._state.last_action,
                last_position=self._state.last_position,
                moves_played=self._state.moves_played,
            )
        next_state, result = self.game.step(self._state, action)
        self._state = next_state
        return self._export(next_state.board), result.reward, result.done, result.invalid

    def legal_action_mask(self):
        return self.game.legal_action_mask(self._state.board)


class ConnectFour3DEnv(ConnectNEnvironment):
    pass
