from __future__ import annotations

from collections.abc import Callable

import numpy as np


def rotate_action(action: int, board_size: int, quarter_turns: int) -> int:
    quarter_turns %= 4
    y, x = divmod(action, board_size)
    for _ in range(quarter_turns):
        y, x = x, board_size - 1 - y
    return y * board_size + x


def reflect_action(action: int, board_size: int) -> int:
    y, x = divmod(action, board_size)
    return y * board_size + (board_size - 1 - x)


def rotate_board(board: np.ndarray, quarter_turns: int) -> np.ndarray:
    return np.rot90(board, k=quarter_turns, axes=(1, 2)).copy()


def reflect_board(board: np.ndarray) -> np.ndarray:
    return np.flip(board, axis=2).copy()


def transform_mask(
    legal_mask: np.ndarray,
    board_size: int,
    transform: Callable[[int], int],
) -> np.ndarray:
    transformed = np.zeros_like(legal_mask, dtype=np.bool_)
    for action, allowed in enumerate(legal_mask):
        if allowed:
            transformed[transform(action)] = True
    return transformed


def augment_transition(transition: dict, board_size: int) -> list[dict]:
    augmented: list[dict] = []
    base_state = transition["state"]
    base_next_state = transition["next_state"]
    base_mask = transition["legal_action_mask"]
    base_next_mask = transition["next_legal_action_mask"]
    action = int(transition["action"])

    for quarter_turns in (1, 2, 3):
        transform = lambda a, k=quarter_turns: rotate_action(a, board_size, k)
        augmented.append(
            {
                **transition,
                "state": rotate_board(base_state, quarter_turns),
                "next_state": rotate_board(base_next_state, quarter_turns),
                "action": transform(action),
                "legal_action_mask": transform_mask(base_mask, board_size, transform),
                "next_legal_action_mask": transform_mask(base_next_mask, board_size, transform),
            }
        )

    reflected_transform = lambda a: reflect_action(a, board_size)
    augmented.append(
        {
            **transition,
            "state": reflect_board(base_state),
            "next_state": reflect_board(base_next_state),
            "action": reflected_transform(action),
            "legal_action_mask": transform_mask(base_mask, board_size, reflected_transform),
            "next_legal_action_mask": transform_mask(base_next_mask, board_size, reflected_transform),
        }
    )
    return augmented
