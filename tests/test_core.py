import unittest

import numpy as np

from core.config import GameConfig
from core.game import ConnectNGame, GameState, player_view


class ConnectNCoreTests(unittest.TestCase):
    def test_space_diagonal_win_is_detected(self):
        game = ConnectNGame(GameConfig(board_size=4, win_length=4))
        board = np.zeros((4, 4, 4), dtype=np.int8)
        for index in range(4):
            board[index, index, index] = 1
        self.assertTrue(game.check_win_from_position(board, 1, (3, 3, 3)))

    def test_invalid_action_does_not_mutate_board(self):
        game = ConnectNGame(GameConfig(board_size=3, win_length=3))
        state = game.initial_state()
        for _ in range(3):
            state, _ = game.step(state, 0)
            if state.done:
                break
        frozen = state.board.copy()
        next_state, result = game.step(state, 0)
        self.assertTrue(result.invalid)
        self.assertTrue(result.done)
        self.assertEqual(result.winner, -state.current_player)
        np.testing.assert_array_equal(frozen, next_state.board)

    def test_player_view_is_sign_symmetric(self):
        board = np.array(
            [
                [[1, 0, -1], [0, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [0, -1, 0], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 0], [0, 0, 1]],
            ],
            dtype=np.int8,
        )
        np.testing.assert_array_equal(player_view(board, 1), -player_view(board, -1))


if __name__ == "__main__":
    unittest.main()
