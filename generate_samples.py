from __future__ import annotations

import numpy as np
import torch

from data.augment import augment_transition, reflect_action, rotate_action


def mirror_state(state, usetensor: bool = True):
    if usetensor and torch.is_tensor(state):
        return (-state).clone()
    return (-np.asarray(state)).copy()


def action_rotate90_180_270(action, board_size: int | None = None):
    from constants import BOARD_SIZE

    size = board_size or BOARD_SIZE
    return (
        rotate_action(action, size, 1),
        rotate_action(action, size, 2),
        rotate_action(action, size, 3),
    )


def generate_rotate_examples(state, action, reward, next_state, done, use_tensor: bool = True):
    from constants import BOARD_SIZE

    legal_mask = np.ones(BOARD_SIZE * BOARD_SIZE, dtype=np.bool_)
    transition = {
        "state": np.asarray(state).copy(),
        "action": action,
        "reward": reward,
        "next_state": np.asarray(next_state).copy(),
        "done": done,
        "legal_action_mask": legal_mask,
        "next_legal_action_mask": legal_mask.copy(),
        "value_sign": -1.0,
    }
    return [
        (
            item["state"],
            item["action"],
            item["reward"],
            item["next_state"],
            item["done"],
        )
        for item in augment_transition(transition, BOARD_SIZE)[:3]
    ]
