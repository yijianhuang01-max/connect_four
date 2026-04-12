import unittest

import numpy as np

from core.config import GameConfig
from core.game import ConnectNGame, GameState
from rl.search import SearchConfig, evaluate_state_heuristic, search_action


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.game = ConnectNGame(GameConfig(board_size=3, win_length=3))
        self.search_config = SearchConfig(
            enabled=True,
            max_depth=3,
            time_limit_ms=0,
            use_transposition=True,
            top_k_ordering=8,
            network_guidance_weight=0.0,
            heuristic_weight=1.0,
        )

    def _state(self, board: np.ndarray, current_player: int) -> GameState:
        return GameState(board=board.astype(np.int8), current_player=current_player)

    def test_search_returns_legal_move(self):
        state = self.game.initial_state()
        result = search_action(state, self.game, search_config=self.search_config, depth=2)
        self.assertIn(result.action, self.game.legal_actions(state.board))

    def test_search_finds_immediate_win(self):
        board = self.game.new_board()
        board[0, 0, 0] = 1
        board[0, 0, 1] = 1
        board[0, 1, 0] = -1
        board[0, 1, 1] = -1
        state = self._state(board, current_player=1)

        result = search_action(state, self.game, search_config=self.search_config, depth=2)

        self.assertEqual(result.action, self.game.coords_to_action(0, 2))

    def test_search_blocks_immediate_opponent_win(self):
        board = self.game.new_board()
        board[0, 0, 0] = -1
        board[0, 0, 1] = -1
        board[0, 1, 0] = 1
        state = self._state(board, current_player=1)

        result = search_action(state, self.game, search_config=self.search_config, depth=2)

        self.assertEqual(result.action, self.game.coords_to_action(0, 2))

    def test_search_is_deterministic_for_fixed_state(self):
        board = self.game.new_board()
        board[0, 0, 0] = -1
        board[0, 0, 1] = -1
        board[0, 1, 0] = 1
        state = self._state(board, current_player=1)

        first = search_action(state, self.game, search_config=self.search_config, depth=2)
        second = search_action(state, self.game, search_config=self.search_config, depth=2)

        self.assertEqual(first.action, second.action)
        self.assertEqual(first.score, second.score)
        self.assertEqual(first.nodes, second.nodes)

    def test_center_preference_breaks_neutral_ties(self):
        state = self.game.initial_state()
        result = search_action(state, self.game, search_config=self.search_config, depth=1)
        self.assertEqual(result.action, self.game.coords_to_action(1, 1))

    def test_heuristic_scores_terminal_states_with_correct_sign(self):
        board = self.game.new_board()
        won_state = GameState(board=board, current_player=-1, done=True, winner=1)
        lost_state = GameState(board=board, current_player=1, done=True, winner=-1)

        self.assertGreater(evaluate_state_heuristic(won_state, self.game, perspective_player=1), 0.0)
        self.assertLess(evaluate_state_heuristic(lost_state, self.game, perspective_player=1), 0.0)

    def test_transposition_toggle_does_not_change_best_move(self):
        board = self.game.new_board()
        board[0, 0, 0] = -1
        board[0, 0, 1] = -1
        board[0, 1, 0] = 1
        state = self._state(board, current_player=1)

        with_tt = search_action(
            state,
            self.game,
            search_config=self.search_config,
            depth=2,
        )
        without_tt = search_action(
            state,
            self.game,
            search_config=SearchConfig(
                enabled=True,
                max_depth=3,
                time_limit_ms=0,
                use_transposition=False,
                top_k_ordering=8,
                network_guidance_weight=0.0,
                heuristic_weight=1.0,
            ),
            depth=2,
        )

        self.assertEqual(with_tt.action, without_tt.action)


if __name__ == "__main__":
    unittest.main()
