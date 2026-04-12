from __future__ import annotations

import argparse

from core.config import DatasetConfig
from data.generate import DatasetGenerator


def main():
    parser = argparse.ArgumentParser(description="Generate offline datasets for 3D Connect-N.")
    parser.add_argument("--episodes", type=int, default=None, help="Override the number of generated episodes.")
    args = parser.parse_args()

    config = DatasetConfig()
    if args.episodes is not None:
        config = DatasetConfig(
            game=config.game,
            dataset_dir=config.dataset_dir,
            chunk_size=config.chunk_size,
            episodes=args.episodes,
            augment=config.augment,
            write_compressed=config.write_compressed,
            search_enabled=config.search_enabled,
            search_max_depth=config.search_max_depth,
            search_time_limit_ms=config.search_time_limit_ms,
            search_use_transposition=config.search_use_transposition,
            search_top_k_ordering=config.search_top_k_ordering,
            search_network_guidance_weight=config.search_network_guidance_weight,
            search_heuristic_weight=config.search_heuristic_weight,
            self_play_search_depth=config.self_play_search_depth,
            invalid_sampling_prob=config.invalid_sampling_prob,
            tactical_policy_prob=config.tactical_policy_prob,
            random_policy_prob=config.random_policy_prob,
            num_workers=config.num_workers,
            random_seed=config.random_seed,
        )
    generator = DatasetGenerator(config)
    for message in generator.generate():
        print(message)
    print(f"Datasets written to: {config.dataset_dir}")


if __name__ == "__main__":
    main()
