from __future__ import annotations

import argparse

import constants
from core.config import TrainerConfig
from rl.trainer import DQNTrainer


def main():
    parser = argparse.ArgumentParser(description="Train a DQN agent for 3D Connect-N.")
    parser.add_argument("--offline-only", action="store_true", help="Run offline pretraining only.")
    parser.add_argument("--online-only", action="store_true", help="Run online self-play only.")
    parser.add_argument("--load-checkpoint", action="store_true", help="Load the latest checkpoint before training.")
    args = parser.parse_args()

    config = TrainerConfig()
    trainer = DQNTrainer(config)
    latest_checkpoint = trainer.latest_checkpoint_path
    if args.load_checkpoint and latest_checkpoint is not None:
        loaded_path = trainer.load_checkpoint(latest_checkpoint)
        print(f"Loaded checkpoint: {loaded_path}")
    elif args.load_checkpoint:
        print("Load skipped because no checkpoint was found for the current board size.")

    if not args.online_only:
        losses = trainer.offline_pretrain(constants.DATASET_DIR)
        if losses:
            print(f"Offline pretraining complete. Mean loss: {sum(losses) / len(losses):.4f}")
        else:
            print("Offline pretraining skipped because no dataset files were found.")

    if not args.offline_only:
        history = trainer.online_fine_tune()
        if history:
            latest = history[-1]
            print(f"Online fine-tuning complete at episode {latest['episode']}.")
            print(f"Random eval: {latest['random']}")
            print(f"Tactical eval: {latest['tactical']}")
            print(f"Mirror eval: {latest['mirror']}")
            if latest.get("search_vs_raw") is not None:
                print(f"Search-vs-raw eval: {latest['search_vs_raw']}")
        else:
            print("Online fine-tuning completed without evaluation checkpoints.")


if __name__ == "__main__":
    main()
