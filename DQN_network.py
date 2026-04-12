from core.config import GameConfig
from rl.network import DQN as _DQN


class DQN(_DQN):
    def __init__(self):
        super().__init__(game_config=GameConfig())
