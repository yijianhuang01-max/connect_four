from __future__ import annotations

import numpy as np

from core.config import GameConfig
from core.game import ConnectNGame, GameState


def weak_opponent(state, player, use_tensor: bool = True):
    board = state.detach().cpu().numpy() if hasattr(state, "detach") else np.asarray(state)
    game = ConnectNGame(GameConfig(board_size=board.shape[0], win_length=min(board.shape[0], GameConfig().win_length)))
    game_state = GameState(board=board.copy(), current_player=player)
    for action in game.legal_actions(game_state.board):
        _, result = game.step(game_state, action)
        if result.winner == player:
            return True
    return False
