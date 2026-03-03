import numpy as np
from constants import SIZE, EMPTY, RED, BLUE
from rules import check_win,drop_piece
import random
import torch
class ConnectFour3DEnv:
    def __init__(self,use_tensor=True):
        self.size = SIZE
        self.state = None
        self.steps=0
        self.use_tensor=use_tensor
        self.reset()

    def reset(self):
        if self.use_tensor==True:
            self.state = torch.zeros(SIZE, SIZE, SIZE)
        else:
            self.state = np.zeros((SIZE, SIZE, SIZE))
        self.steps=0
        return self.state

    

    def step(self, action:int, player:int): 
        # action is an integer from 0 to SIZE^2-1 representing the (x,y) position
        if self.steps==self.size**3:
            
            return self.state, -0.5, True,False
        else:
            self.steps+=1
            y,x= divmod(action, self.size)
            z=0
            is_full,z = drop_piece(self.state, y, x, player)
            if is_full:
                y_array,x_array=np.where(self.state[SIZE-1]==EMPTY)
                random_index = random.randint(0, len(x_array)-1)
                x = x_array[random_index]
                y = y_array[random_index]
                _,z = drop_piece(self.state, y, x, player)
                if check_win(self.state, player,(z,y,x)):
                    return self.state, -1000.0, False,True
                else:
                    return self.state, -1000.0, True,True
            done =check_win(self.state,player,(z,y,x))
            reward =1.0 if done else 0.0
            return self.state, reward, done,False
    def render(self):
        pass