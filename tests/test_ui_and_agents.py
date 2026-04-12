import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from agents import ModelAgent, list_model_choices
from core.config import GameConfig
from core.game import ConnectNGame
from rl.checkpoints import LeaderboardEntry, write_leaderboard
from rl.network import build_q_network
from ui.app import ConnectNApp


class UIAndAgentTests(unittest.TestCase):
    def test_list_model_choices_filters_by_board_size_and_orders_latest_first(self):
        root = Path("tests_tmp_runtime")
        if root.exists():
            shutil.rmtree(root)
        try:
            model_dir = root / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            for ordinal in (1, 2, 4):
                torch.save({"checkpoint_ordinal": ordinal}, model_dir / f"connect_4_{ordinal}_dqn.pt")
            torch.save({"checkpoint_ordinal": 1}, model_dir / "connect_3_1_dqn.pt")
            write_leaderboard(
                model_dir,
                4,
                [
                    LeaderboardEntry(ordinal=1, filename="connect_4_1_dqn.pt", score=1000.0),
                    LeaderboardEntry(ordinal=2, filename="connect_4_2_dqn.pt", score=1012.5, stage="offline", stage_step=2),
                ],
            )

            choices = list_model_choices(model_dir=model_dir, board_size=4)

            self.assertEqual([choice.ordinal for choice in choices], [4, 2, 1])
            self.assertEqual(choices[0].filename, "connect_4_4_dqn.pt")
            self.assertIsNone(choices[0].score)
            self.assertEqual(choices[1].score, 1012.5)
            self.assertEqual(choices[1].stage, "offline")
            self.assertEqual(choices[1].stage_step, 2)
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_model_agent_loads_explicit_checkpoint_path(self):
        root = Path("tests_tmp_runtime")
        if root.exists():
            shutil.rmtree(root)
        try:
            model_dir = root / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            game_config = GameConfig(board_size=4, win_length=4)
            model = build_q_network(game_config)
            path = model_dir / "connect_4_7_dqn.pt"
            torch.save({"model_state_dict": model.state_dict()}, path)

            agent = ModelAgent(checkpoint_path=path, device="cpu")

            self.assertTrue(agent.available)
            self.assertEqual(agent.checkpoint_path, path)
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_play_game_uses_selected_agents_in_ai_vs_ai(self):
        app = ConnectNApp.__new__(ConnectNApp)
        app.config = GameConfig(board_size=4, win_length=4)
        app.game = ConnectNGame(app.config)
        app._draw_board = mock.Mock()

        red_agent = mock.Mock()
        blue_agent = mock.Mock()
        red_agent.select_action.return_value = 0
        blue_agent.select_action.return_value = 1

        call_count = {"value": 0}

        def fake_step(state, action):
            call_count["value"] += 1
            if call_count["value"] == 1:
                next_state = SimpleNamespace(
                    board=state.board,
                    current_player=-1,
                    done=False,
                    winner=0,
                    last_action=action,
                )
                result = SimpleNamespace(done=False, invalid=False, winner=0)
                return next_state, result
            next_state = SimpleNamespace(
                board=state.board,
                current_player=-1,
                done=True,
                winner=0,
                last_action=action,
            )
            result = SimpleNamespace(done=True, invalid=False, winner=0)
            return next_state, result

        app.game.step = fake_step

        with mock.patch("ui.app.pygame.time.wait"):
            app._play_game(
                "AVA",
                None,
                agents_by_player={1: red_agent, -1: blue_agent},
            )

        red_agent.select_action.assert_called_once()
        blue_agent.select_action.assert_called_once()


if __name__ == "__main__":
    unittest.main()
