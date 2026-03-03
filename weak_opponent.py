from rules import _drop_piece, check_win
from constants import SIZE, EMPTY, RED, BLUE
import numpy as np
def weak_opponent(state,player,use_tensor=True):
    if use_tensor==True:
        state_3d = state.clone()
        for y in range(SIZE):
            for x in range(SIZE):
                is_full, z = _drop_piece(state_3d,y,x)
                if not is_full:
                    _state_3d = state_3d.clone()
                    _state_3d[z][y][x] = player
                    if check_win(_state_3d, player, (z,y,x))==True:
                        return True 
        return False
    else:
        state_3d = state.copy()
        for y in range(SIZE):
            for x in range(SIZE):
                is_full, z = _drop_piece(state_3d,y,x)
                if not is_full:
                    _state_3d = state_3d.copy()
                    _state_3d[z][y][x] = player
                    if check_win(_state_3d, player, (z,y,x))==True:
                        return True 
        return False