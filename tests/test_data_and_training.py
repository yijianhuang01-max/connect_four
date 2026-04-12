import shutil
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import torch

from core.config import DatasetConfig, GameConfig, TrainerConfig
from data.augment import augment_transition
from data.generate import DatasetGenerator
from rl.checkpoints import (
    LeaderboardEntry,
    bootstrap_leaderboard,
    list_checkpoint_paths,
    read_leaderboard,
    select_top_opponents,
    write_leaderboard,
)
from rl.policies import masked_argmax
from rl.trainer import DQNTrainer


class DataAndTrainingTests(unittest.TestCase):
    def test_augmentation_preserves_legal_action_alignment(self):
        size = 4
        transition = {
            "state": np.zeros((size, size, size), dtype=np.float32),
            "action": 1,
            "reward": 0.0,
            "next_state": np.zeros((size, size, size), dtype=np.float32),
            "done": False,
            "legal_action_mask": np.array([True] * (size * size), dtype=np.bool_),
            "next_legal_action_mask": np.array([True] * (size * size), dtype=np.bool_),
            "value_sign": -1.0,
        }
        augmented = augment_transition(transition, size)
        self.assertEqual(len(augmented), 4)
        for item in augmented:
            self.assertTrue(item["legal_action_mask"][item["action"]])
            self.assertTrue(item["next_legal_action_mask"][item["action"]])

    def test_masked_argmax_never_picks_illegal_action(self):
        q_values = torch.tensor([10.0, 1.0, 2.0, 3.0])
        legal_mask = torch.tensor([False, True, False, True])
        self.assertEqual(masked_argmax(q_values, legal_mask), 3)

    def test_trainer_uses_search_policy_selector_when_enabled(self):
        root = Path("tests_tmp_runtime")
        if root.exists():
            shutil.rmtree(root)
        try:
            trainer = DQNTrainer(
                TrainerConfig(
                    game=GameConfig(board_size=3, win_length=3),
                    device="cpu",
                    model_dir=root / "models",
                    search_enabled=True,
                    search_max_depth=2,
                    self_play_search_depth=1,
                    eval_search_depth=1,
                    online_episodes=1,
                    checkpoint_episode_interval=1,
                    offline_epochs=1,
                    checkpoint_epoch_interval=1,
                )
            )
            state = trainer.game.initial_state()
            with mock.patch("rl.trainer.choose_action", return_value=0) as choose_action_mock:
                trainer._model_action(trainer.online_q, state, depth=1, epsilon=0.2)
            self.assertEqual(choose_action_mock.call_args.args[0], "epsilon_search")
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_dataset_and_checkpoint_smoke(self):
        root = Path("tests_tmp_runtime")
        if root.exists():
            shutil.rmtree(root)
        try:
            dataset_dir = root / "datasets"
            model_dir = root / "models"
            dataset_config = DatasetConfig(
                game=GameConfig(board_size=3, win_length=3),
                dataset_dir=dataset_dir,
                chunk_size=16,
                episodes=4,
                augment=True,
            )
            DatasetGenerator(dataset_config).generate()
            files = sorted(dataset_dir.glob("dataset_*.npz"))
            self.assertTrue(files)

            trainer_config = TrainerConfig(
                game=GameConfig(board_size=3, win_length=3),
                device="cpu",
                model_dir=model_dir,
                search_enabled=True,
                search_max_depth=2,
                self_play_search_depth=1,
                eval_search_depth=1,
                offline_epochs=1,
                checkpoint_epoch_interval=1,
                opponent_number=2,
                checkpoint_match_games=4,
                checkpoint_base_score=1000.0,
                checkpoint_score_k=32.0,
                offline_batch_size=8,
                batch_size=8,
                replay_capacity=64,
                online_episodes=1,
                eval_interval=1,
                checkpoint_episode_interval=1,
            )
            trainer = DQNTrainer(trainer_config)
            losses = trainer.offline_pretrain(dataset_dir)
            self.assertTrue(losses)
            checkpoints = list_checkpoint_paths(model_dir, trainer_config.game.board_size)
            self.assertTrue(checkpoints)
            self.assertEqual([ordinal for ordinal, _ in checkpoints], [1])
            first_payload = torch.load(checkpoints[0][1], map_location="cpu")
            self.assertEqual(first_payload["checkpoint_score"], 1000.0)

            history = trainer.online_fine_tune()
            self.assertTrue(history)
            self.assertIsNotNone(history[-1]["search_vs_raw"])
            checkpoints = list_checkpoint_paths(model_dir, trainer_config.game.board_size)
            self.assertEqual([ordinal for ordinal, _ in checkpoints], [1, 2])
            self.assertEqual(checkpoints[0][1].name, "connect_3_1_dqn.pt")
            self.assertEqual(checkpoints[1][1].name, "connect_3_2_dqn.pt")
            leaderboard = read_leaderboard(model_dir, trainer_config.game.board_size)
            self.assertEqual([entry.ordinal for entry in leaderboard], [1, 2])
            self.assertGreaterEqual(leaderboard[1].match_games, 4)

            reloaded = DQNTrainer(trainer_config)
            reloaded.load_checkpoint()
            self.assertEqual(reloaded.global_step, trainer.global_step)
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_leaderboard_bootstrap_and_opponent_selection(self):
        root = Path("tests_tmp_runtime")
        if root.exists():
            shutil.rmtree(root)
        try:
            model_dir = root / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            for ordinal in (1, 2, 3):
                torch.save({"checkpoint_ordinal": ordinal}, model_dir / f"connect_3_{ordinal}_dqn.pt")
            entries = bootstrap_leaderboard(model_dir, 3, 1000.0)
            self.assertEqual([entry.score for entry in entries], [1000.0, 1000.0, 1000.0])

            scored_entries = [
                LeaderboardEntry(ordinal=1, filename="connect_3_1_dqn.pt", score=1000.0),
                LeaderboardEntry(ordinal=2, filename="connect_3_2_dqn.pt", score=1200.0),
                LeaderboardEntry(ordinal=3, filename="connect_3_3_dqn.pt", score=1200.0),
            ]
            write_leaderboard(model_dir, 3, scored_entries)
            selected = select_top_opponents(scored_entries, candidate_ordinal=4, opponent_number=2)
            self.assertEqual([entry.ordinal for entry in selected], [3, 2])
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_candidate_score_updates_against_top_scored_opponents(self):
        root = Path("tests_tmp_runtime")
        if root.exists():
            shutil.rmtree(root)
        try:
            model_dir = root / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            for ordinal in (1, 2, 3):
                torch.save({"checkpoint_ordinal": ordinal}, model_dir / f"connect_3_{ordinal}_dqn.pt")

            entries = [
                LeaderboardEntry(ordinal=1, filename="connect_3_1_dqn.pt", score=1000.0),
                LeaderboardEntry(ordinal=2, filename="connect_3_2_dqn.pt", score=1250.0),
                LeaderboardEntry(ordinal=3, filename="connect_3_3_dqn.pt", score=1100.0),
            ]
            write_leaderboard(model_dir, 3, entries)

            trainer_config = TrainerConfig(
                game=GameConfig(board_size=3, win_length=3),
                device="cpu",
                model_dir=model_dir,
                offline_epochs=1,
                checkpoint_epoch_interval=1,
                checkpoint_match_games=4,
                checkpoint_base_score=1000.0,
                checkpoint_score_k=32.0,
                opponent_number=2,
                online_episodes=1,
                checkpoint_episode_interval=1,
            )
            trainer = DQNTrainer(trainer_config)

            with mock.patch.object(trainer, "_load_model_from_checkpoint", return_value=trainer.online_q):
                with mock.patch.object(
                    trainer,
                    "_play_checkpoint_match",
                    side_effect=[(4, 0, 0), (2, 0, 2)],
                ):
                    entry, summary = trainer._build_self_compete_entry(4, "online", 1)

            self.assertEqual([item["ordinal"] for item in summary["opponents"]], [2, 3])
            self.assertAlmostEqual(summary["initial_score"], 1100.0, places=4)
            self.assertAlmostEqual(entry.score, 1121.4732, places=4)
        finally:
            if root.exists():
                shutil.rmtree(root)

    def test_online_training_opponent_uses_highest_scored_checkpoint(self):
        root = Path("tests_tmp_runtime")
        if root.exists():
            shutil.rmtree(root)
        try:
            model_dir = root / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            for ordinal in (1, 2, 3):
                torch.save({"checkpoint_ordinal": ordinal}, model_dir / f"connect_3_{ordinal}_dqn.pt")

            entries = [
                LeaderboardEntry(ordinal=1, filename="connect_3_1_dqn.pt", score=1000.0),
                LeaderboardEntry(ordinal=2, filename="connect_3_2_dqn.pt", score=1250.0),
                LeaderboardEntry(ordinal=3, filename="connect_3_3_dqn.pt", score=1100.0),
            ]
            write_leaderboard(model_dir, 3, entries)

            trainer = DQNTrainer(
                TrainerConfig(
                    game=GameConfig(board_size=3, win_length=3),
                    device="cpu",
                    model_dir=model_dir,
                    search_enabled=True,
                    search_max_depth=1,
                    self_play_search_depth=1,
                    eval_search_depth=1,
                    online_episodes=1,
                    checkpoint_episode_interval=1,
                    offline_epochs=1,
                    checkpoint_epoch_interval=1,
                )
            )

            with mock.patch.object(
                trainer,
                "_load_model_from_checkpoint",
                return_value=trainer.online_q,
            ) as load_mock:
                opponent_model, opponent_info = trainer._resolve_training_opponent()

            self.assertIs(opponent_model, trainer.online_q)
            self.assertEqual(opponent_info["mode"], "checkpoint")
            self.assertEqual(opponent_info["ordinal"], 2)
            self.assertEqual(load_mock.call_args.args[0], model_dir / "connect_3_2_dqn.pt")
        finally:
            if root.exists():
                shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
