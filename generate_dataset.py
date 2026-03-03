import torch
from constants import SIZE, EMPTY, RED, BLUE
from environment import ConnectFour3DEnv
import numpy as np
from weak_opponent import weak_opponent
from generate_samples import mirror_state,generate_rotate_examples
import random
import os
import re
# Determine device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
env = ConnectFour3DEnv(False)
from buffer import numpy_buffer
win_buffer=numpy_buffer("win",5)
full_buffer=numpy_buffer("full",5)
bad_buffer=numpy_buffer("bad",5)
square_buffer=numpy_buffer("square",5,True)
show_frequency=500
win_number=0
square_number=0
full_number=0
weak_trigger=0
win_buffer_flag=False
full_buffer_flag=False
bad_buffer_flag=False
square_buffer_flag=False

def generate_game_data(player,state):
    global weak_trigger
    global full_number
    global win_number
    global square_number
    global win_buffer_flag
    global full_buffer_flag
    global bad_buffer_flag
    global square_buffer_flag
    done = False
    reward = 0
    if player==RED:
        action = random.randint(0, SIZE*SIZE-1)
        next_state, reward, done,full_flag = env.step(action, player)  # suppose agent is red player
        if reward>0 and win_buffer_flag==False:    
            win_buffer.push(state, action, reward, next_state, done)
            for i in generate_rotate_examples(state,action,reward,next_state,done,False):
                win_buffer_flag =win_buffer.push(*i)
            win_number+=1
        if full_flag and full_buffer_flag==False:
            full_number+=1
            full_buffer.push(state, action, reward, next_state, done)
            for i in generate_rotate_examples(state,action,reward,next_state,done,False):
                full_buffer_flag=full_buffer.push(*i)
        if bad_buffer_flag==False and weak_opponent(next_state,-player,False)==True and done==False:
            # Fix: Efficiently add multiple tuples to the buffer
            bad_buffer.push(state, action, -1, next_state, False)
            for i in generate_rotate_examples(state,action,-1,next_state,False,False):
                bad_buffer_flag=bad_buffer.push(*i)
            weak_trigger+=1
        if bad_buffer_flag==False and weak_opponent(state,player,False)==True and done==False:
            # Fix: Efficiently add multiple tuples to the buffer
            bad_buffer.push(state, action, -1, next_state, False)
            for i in generate_rotate_examples(state,action,-1,next_state,False,False):
                bad_buffer_flag=bad_buffer.push(*i)
            weak_trigger+=1
        if reward==-0.5 and square_buffer_flag==False:    
            square_buffer.push(state, action, reward, next_state, done)
            for i in generate_rotate_examples(state,action,reward,next_state,done,False):
                square_buffer_flag=square_buffer.push(*i)
            square_number+=1    
        state[: :] = next_state
    elif player==BLUE:
        flip_state = mirror_state(state,False)
        action = random.randint(0, SIZE*SIZE-1)
        next_state, reward, done,full_flag = env.step(action, player)  # suppose agent is blue player
        _mirror_next_state = mirror_state(next_state,False)      
        if reward>0 and win_buffer_flag==False:    
            win_buffer.push(flip_state, action, reward, _mirror_next_state, done)
            for i in generate_rotate_examples(flip_state, action, reward, _mirror_next_state, done,False):
                win_buffer_flag=win_buffer.push(*i)
            win_number+=1
        if full_flag and full_buffer_flag==False:
            full_number+=1
            full_buffer.push(flip_state, action, reward, _mirror_next_state, done)
            for i in generate_rotate_examples(flip_state,action,reward,_mirror_next_state,done,False):
                full_buffer_flag=full_buffer.push(*i)
        if bad_buffer_flag==False and weak_opponent(next_state,-player,False)==True and done==False:
            # Fix: Efficiently add multiple tuples to the buffer
            bad_buffer.push(flip_state, action, -1, _mirror_next_state, False)
            for i in generate_rotate_examples(flip_state, action, -1, _mirror_next_state, False,False):
                bad_buffer_flag=bad_buffer.push(*i)
            weak_trigger+=1
        if bad_buffer_flag==False and weak_opponent(state,player,False)==True and done==False:
            # Fix: Efficiently add multiple tuples to the buffer
            bad_buffer.push(flip_state, action, -1, _mirror_next_state, False)
            for i in generate_rotate_examples(flip_state, action, -1, _mirror_next_state, False,False):
                bad_buffer_flag=bad_buffer.push(*i)
            weak_trigger+=1
        if reward==-0.5 and square_buffer_flag==False:    
            square_buffer.push(state, action, reward, _mirror_next_state, done)
            for i in generate_rotate_examples(state,action,reward,_mirror_next_state,done,False):
                square_buffer_flag=square_buffer.push(*i)
            square_number+=1    
        state[: :] = next_state
    return done
def generate_dataset():
    episodes=0
    while(win_buffer_flag==False or full_buffer_flag==False or bad_buffer_flag==False or square_buffer_flag==False):
        if episodes%50000==0:
            print("Episode:",episodes)
            print("Win buffer:",win_buffer_flag)
            print("Full buffer:",full_buffer_flag)
            print("Bad buffer:",bad_buffer_flag)
            print("Square buffer:",square_buffer_flag)
            print("Win number:",win_number)
            print("Full number:",full_number)
            print("Bad number:",weak_trigger)
            print("Square number:",square_number)

        state = env.reset()
        done = False
        player=RED
        
        while not done:
            if player==RED:
                done= generate_game_data(RED,state)
                player=BLUE
            elif player==BLUE:
                done= generate_game_data(BLUE,state)
                player=RED
        episodes+=1

if __name__ == "__main__":
    generate_dataset()