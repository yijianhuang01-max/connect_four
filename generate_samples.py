import torch

from constants import *
import random
import numpy as np
def flip_color(color):    # flip the color
    if color == EMPTY:
        return EMPTY
    elif color == RED:
        return BLUE
    else:
        return RED

def mirror_state(state,usetensor=True): 
    if usetensor:
        state = torch.where(state == EMPTY, torch.tensor(EMPTY, dtype=state.dtype, device=state.device), state) 
        state = torch.where(state == RED, torch.tensor(BLUE, dtype=state.dtype, device=state.device), state) 
        state = torch.where(state == BLUE, torch.tensor(RED, dtype=state.dtype, device=state.device), state) 
        return state
    else:
        state = np.where(state == EMPTY, EMPTY, state) 
        state = np.where(state == RED, BLUE, state) 
        state = np.where(state == BLUE, RED, state)
        return state
def find_top_piece_with_color(state,player):
    piece_list=[]
    for y in range(SIZE):
        for x in range(SIZE):
            arr = state[[y*SIZE+x+i*SIZE**2 for i in range(SIZE)]]
            indices = np.where(arr != EMPTY)[0]
            last_index = arr[indices[-1]] if indices.size > 0 else None
            if last_index is not None and last_index==player:
                piece_list.append((last_index,y,x))
            else:
                continue
    return piece_list
def find_top_piece_with_color(state,player):
    piece_list=[]
    for y in range(SIZE):
        for x in range(SIZE):
            arr = state[[y*SIZE+x+i*SIZE**2 for i in range(SIZE)]]
            indices = np.where(arr != EMPTY)[0]
            last_index = arr[indices[-1]] if indices.size > 0 else None
            if last_index is not None and last_index==player:
                piece_list.append((last_index,y,x))
            else:
                continue
    return piece_list
def generate_negative_examples(state,reward,player):
    new_state = mirror_state(state)
    top_piece_list=find_top_piece_with_color(new_state,player)
    if top_piece_list==[]:
        print("No piece found")
        print("player:", player)
    element=random.choice(top_piece_list)
    z,y,x=element
    new_state[z*SIZE**2+y*SIZE+x]=EMPTY
    new_action = y * SIZE + x
    new_reward = -5*reward
    new_done = False
    return new_state, new_action, new_reward, new_done
def action_rotate90_180_270(action):
    y,x= divmod(action, SIZE)
    new_y90 = x
    new_x90 = SIZE - 1 - y
    new_y180 = SIZE - 1 - y
    new_x180 = SIZE - 1 - x
    new_y270 = SIZE - 1 - x
    new_x270 = y
    return new_y90 * SIZE + new_x90, new_y180 * SIZE + new_x180, new_y270 * SIZE + new_x270
def state_rotate90_180_270(state,use_tensor=True):
    if use_tensor:
        rot90_state=torch.zeros_like(state)
        rot180_state=torch.zeros_like(state)
        rot270_state=torch.zeros_like(state)
        for i in range(SIZE):
            rot90_state[i] = state[i].t().flip(0)
            rot180_state[i] = state[i].flip(0).flip(1)
            rot270_state[i] = state[i].t().flip(1)
        return rot90_state, rot180_state, rot270_state
    else:
        rot90_state = np.zeros_like(state) 
        rot180_state = np.zeros_like(state) 
        rot270_state = np.zeros_like(state)
        for i in range(SIZE):
            rot90_state[i] = np.flipud(state[i].T)
            rot180_state[i] = np.flipud(np.fliplr(state[i]))
            rot270_state[i] = np.fliplr(state[i].T)
        return rot90_state, rot180_state, rot270_state

def generate_rotate_examples(state,action,reward,next_state,done,use_tensor=True):
    if use_tensor:
        rot90_state, rot180_state, rot270_state = state_rotate90_180_270(state)
        new_action_90, new_action_180, new_action_270 = action_rotate90_180_270(action)
        rot90_next_state_90, rot180_next_state_180, rot270_next_state = state_rotate90_180_270(next_state)
        return [(rot90_state, new_action_90, reward,rot90_next_state_90, done),(rot180_state, new_action_180,reward, rot180_next_state_180,done),
                (rot270_state, new_action_270, reward,rot270_next_state, done)]
    else:
        rot90_state, rot180_state, rot270_state = state_rotate90_180_270(state,False)
        new_action_90, new_action_180, new_action_270 = action_rotate90_180_270(action)
        rot90_next_state_90, rot180_next_state_180, rot270_next_state = state_rotate90_180_270(next_state,False)
        return [(rot90_state, new_action_90, reward,rot90_next_state_90, done),(rot180_state, new_action_180,reward, rot180_next_state_180,done),
                (rot270_state, new_action_270, reward,rot270_next_state, done)]