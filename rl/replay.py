from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ReplayBatch:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    dones: torch.Tensor
    legal_masks: torch.Tensor
    next_legal_masks: torch.Tensor
    value_signs: torch.Tensor


class ReplayBuffer:
    def __init__(self, capacity: int, board_shape: tuple[int, int, int], action_size: int):
        self.capacity = capacity
        self.board_shape = board_shape
        self.action_size = action_size
        self.states = np.zeros((capacity, *board_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, *board_shape), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        self.legal_masks = np.zeros((capacity, action_size), dtype=np.bool_)
        self.next_legal_masks = np.zeros((capacity, action_size), dtype=np.bool_)
        self.value_signs = np.ones(capacity, dtype=np.float32)
        self.size = 0
        self.position = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        legal_mask: np.ndarray,
        next_legal_mask: np.ndarray,
        value_sign: float,
    ) -> None:
        idx = self.position
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = done
        self.legal_masks[idx] = legal_mask
        self.next_legal_masks[idx] = next_legal_mask
        self.value_signs[idx] = value_sign
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: str) -> ReplayBatch:
        indices = np.random.choice(self.size, size=batch_size, replace=False)
        return ReplayBatch(
            states=torch.from_numpy(self.states[indices]).to(device),
            actions=torch.from_numpy(self.actions[indices]).to(device),
            rewards=torch.from_numpy(self.rewards[indices]).to(device),
            next_states=torch.from_numpy(self.next_states[indices]).to(device),
            dones=torch.from_numpy(self.dones[indices]).to(device),
            legal_masks=torch.from_numpy(self.legal_masks[indices]).to(device),
            next_legal_masks=torch.from_numpy(self.next_legal_masks[indices]).to(device),
            value_signs=torch.from_numpy(self.value_signs[indices]).to(device),
        )

    def __len__(self) -> int:
        return self.size
