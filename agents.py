from DQN_network import DQN
from environment import ConnectFour3DEnv
import torch
from constants import SIZE, EMPTY, RED, BLUE
import numpy as np
def select_action(state):
    
    state_tensor = torch.FloatTensor(state).unsqueeze(0)
    q_values = model(state_tensor)
    return q_values.argmax().item()  # choose the action with the highest Q-value
def flip_color(color):    # flip the color
    return RED if color == BLUE else BLUE
def mirror_state(state):    # mirror the state
    new_state = np.vectorize(flip_color)(state)
    return new_state
# load the model for inference
model = DQN()   # create a new model
model.load_state_dict(torch.load("models/dqn_model_389999.pth",map_location=torch.device('cpu')))
model.eval()  # switch to evaluation mode
def agent(state,player):
    if player==RED:
        action = select_action(state)
        y, x = divmod(action,SIZE)
        return y,x
    elif player==BLUE:
        flip_state = mirror_state(state)
        action = select_action(flip_state)
        y, x = divmod(action,SIZE)
        return y,x



