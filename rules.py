from __future__ import annotations

import numpy as np

from core.config import GameConfig
from core.game import ConnectNGame


def _compat_game(board: np.ndarray | None = None) -> ConnectNGame:
    if board is not None:
        size = int(board.shape[0])
        config = GameConfig(board_size=size, win_length=min(size, GameConfig().win_length))
    else:
        config = GameConfig()
    return ConnectNGame(config)


def drop_piece(board, y, x, player):
    game = _compat_game(np.asarray(board))
    z = game.find_drop_z(np.asarray(board), y, x)
    if z is None:
        return True, None
    board[z][y][x] = player
    return False, z


def _drop_piece(board, y, x):
    game = _compat_game(np.asarray(board))
    z = game.find_drop_z(np.asarray(board), y, x)
    return (z is None), z


def check_win(board, player, current_piece):
    game = _compat_game(np.asarray(board))
    return game.check_win_from_position(np.asarray(board), player, current_piece)
