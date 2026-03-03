from constants import SIZE, EMPTY, RED, BLUE
from environment import ConnectFour3DEnv
from DQN_network import DQN
from collections import deque
from weak_opponent import weak_opponent
import random
import torch
import numpy as np
from generate_samples import mirror_state, generate_rotate_examples
from buffer import TensorBuffer
import os

# Determine device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

env = ConnectFour3DEnv()
dqn = DQN()
target_dqn = DQN()

# Move models to the selected device
dqn = dqn.to(device)
target_dqn = target_dqn.to(device)
target_dqn.load_state_dict(dqn.state_dict())
rewards_deque=deque(maxlen=100)  # store the last 100 rewards for monitoring
losses=deque(maxlen=100)  # store the last 100 losses for monitoring
optimizer = torch.optim.Adam(dqn.parameters(), lr=1e-3)
loss_fn = torch.nn.MSELoss()
weak_trigger=0
full_number=0
num_episodes = 500000
gamma = 0.99
epsilon = 1.0
epsilon_min = 0.2
epsilon_decay = 0.999


def select_action(state, epsilon):
    if random.random() < epsilon:
        return random.randint(0, SIZE**2 - 1)  # random action
    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
    q_values = dqn(state_tensor)
    return q_values.argmax().item()  # choose the action with the highest Q-value

buffer = TensorBuffer()

def train_player(player,state):
    global weak_trigger
    global full_number
    done = False
    reward = 0
    if player==RED:
        action = select_action(state, epsilon)
        next_state, reward, done,full_flag = env.step(action, player)  # suppose agent is red player
        if full_flag:
            full_number+=1
            # Fix: Efficiently add multiple tuples to the buffer
            buffer.push_batch(state, action, reward, next_state, done)
            for i in generate_rotate_examples(state,action,reward,next_state,done):
                buffer.push_batch(*i)
        buffer.push(state, action, reward, next_state, done)
        if weak_opponent(next_state,-player)==True and done==False:
            # Fix: Efficiently add multiple tuples to the buffer
            buffer.push_batch(state, action, -1, next_state, False)
            for i in generate_rotate_examples(state,action,-1,next_state,False):
                buffer.push_batch(*i)
            weak_trigger+=1
        if weak_opponent(state,player)==True and done==False:
            # Fix: Efficiently add multiple tuples to the buffer
            buffer.push_batch(state, action, -1, next_state, False)
            for i in generate_rotate_examples(state,action,-1,next_state,False):
                buffer.push_batch(*i)
            weak_trigger+=1
            
        state[: :] = next_state
    elif player==BLUE:
        flip_state = mirror_state(state)
        action = select_action(flip_state, epsilon)
        next_state, reward, done,full_flag = env.step(action, player)  # suppose agent is blue player
        _mirror_next_state = mirror_state(next_state)      
        if full_flag:
            full_number+=1
            # Fix: Efficiently add multiple tuples to the buffer
            buffer.push_batch(flip_state, action, reward, _mirror_next_state, done)
            for i in generate_rotate_examples(flip_state,action,reward,_mirror_next_state,done):
                buffer.push_batch(*i)
        buffer.push(flip_state, action, reward, _mirror_next_state, done)
        if weak_opponent(next_state,-player)==True and done==False:
            # Fix: Efficiently add multiple tuples to the buffer
            buffer.push_batch(flip_state, action, -1, _mirror_next_state, False)
            for i in generate_rotate_examples(flip_state,action,-1,_mirror_next_state,False):
                buffer.push_batch(*i)
            weak_trigger+=1
        if weak_opponent(state,player)==True and done==False:
            # Fix: Efficiently add multiple tuples to the buffer
            buffer.push_batch(flip_state, action, -1, _mirror_next_state, False)
            for i in generate_rotate_examples(flip_state,action,-1,_mirror_next_state,False):
                buffer.push_batch(*i)
            weak_trigger+=1
            
        state[: :] = next_state
    
        global losses
        global rewards_deque
        q_values = dqn(buffer.state_gpu_buffer)
        q_value = q_values.gather(1, buffer.action_gpu_buffer.unsqueeze(1)).squeeze(1)
        next_q_values = target_dqn(buffer.next_state_gpu_buffer)
        next_q_value = next_q_values.max(1)[0]
        expected_q_value = buffer.reward_gpu_buffer + gamma * next_q_value * (torch.logical_not(buffer.done_gpu_buffer))

        loss = loss_fn(q_value, expected_q_value.detach())
        losses.append(loss.item())
        rewards_deque.append(reward)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()    
    return done
        
# Global variable to control training mode
use_dataset = False
def train(use_dataset=False):
    global epsilon
    global losses
    global weak_trigger
    global full_number
    if not use_dataset:
        for episode in range(num_episodes):
            state = env.reset()
            done = False
            player = RED
            
            while not done:
                if player == RED:
                    done = train_player(RED, state)
                    player = BLUE
                elif player == BLUE:
                    done = train_player(BLUE, state)
                    player = RED
            
            # update epsilon
            if epsilon > epsilon_min:
                epsilon *= epsilon_decay

            # update target network every 20 episodes
            if episode % 20 == 0:
                target_dqn.load_state_dict(dqn.state_dict())
                
            if episode % 500 == 0:
                print(f"Episode: {episode}")
                print(f"Average loss: {np.mean(losses):.4f}")
                print(f"Average reward: {np.mean(rewards_deque):.4f}")
                print(f"Weak trigger: {weak_trigger}")
                print(f"Full number: {full_number}")
                full_number = 0
                weak_trigger = 0

            # save the model under the folder "models" every 10000 episodes
            if (episode+1) % 10000 == 0:
                
                os.makedirs("models", exist_ok=True)
                torch.save(dqn.state_dict(), f"models/dqn_model_{episode}.pth")
    else:
        losses = []
        episode = 0
        # Get all .npz files from the datasets folder
        datasets_folder = "datasets"
        all_files = os.listdir(datasets_folder)
        
        # Separate files by prefix
        full_files = [f for f in all_files if f.startswith("full_") and f.endswith(".npz")]
        win_files = [f for f in all_files if f.startswith("win_") and f.endswith(".npz")]
        bad_files = [f for f in all_files if f.startswith("bad_") and f.endswith(".npz")]
        square_files = [f for f in all_files if f.startswith("square_") and f.endswith(".npz")]

        # Sort the files to ensure consistent ordering
        full_files.sort()
        win_files.sort()
        bad_files.sort()
        square_files.sort()
        
        # Combine files in the required order: full -> win -> bad -> square
        ordered_files = full_files + win_files + bad_files + square_files
        
        for idx, filename in enumerate(ordered_files):
            filepath = os.path.join(datasets_folder, filename)
            
            # Load the .npz file
            data = np.load(filepath)
            
            # Extract the arrays - keys depend on how they were saved
            # Based on numpy_buffer implementation, the keys should be like 'file_0_states', etc.
            key_prefix = f'file_{idx%5}_'  # This matches the implementation in buffer.py
            states = data[key_prefix + 'states']
            actions = data[key_prefix + 'actions']
            rewards = data[key_prefix + 'rewards']
            next_states = data[key_prefix + 'next_states']
            dones = data[key_prefix + 'dones']
            
            # Process the data in batches of 500
            batch_size = 5
            file_size=1000_000
            num_batches = file_size // batch_size
            batch_idx=0
              
            
            while True:
                start_idx = (batch_idx%num_batches) * batch_size
                end_idx = start_idx + batch_size
                
                # Extract batch
                batch_states = states[start_idx:end_idx]
                batch_actions = actions[start_idx:end_idx]
                batch_rewards = rewards[start_idx:end_idx]
                batch_next_states = next_states[start_idx:end_idx]
                batch_dones = dones[start_idx:end_idx]
                
                # Convert to PyTorch tensors and move to device
                states_tensor = torch.FloatTensor(batch_states).to(device)
                actions_tensor = torch.LongTensor(batch_actions).to(device)
                rewards_tensor = torch.FloatTensor(batch_rewards).to(device)
                next_states_tensor = torch.FloatTensor(batch_next_states).to(device)
                dones_tensor = torch.BoolTensor(batch_dones).to(device)
                
                # Perform training step
                q_values = dqn(states_tensor)
                q_value = q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
                next_q_values = target_dqn(next_states_tensor)
                next_q_value = next_q_values.max(1)[0]
                expected_q_value = rewards_tensor + gamma * next_q_value * (torch.logical_not(dones_tensor))

                loss = loss_fn(q_value, expected_q_value.detach())
                losses.append(loss.item())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                

                if episode % 100 == 0:  # Update target network every 100 episodes/batches
                    target_dqn.load_state_dict(dqn.state_dict())
                if episode % 2000 == 0:
                    print(f"Training from dataset - File: {filename}, Batch: {batch_idx}")
                    mean_loss = np.mean(losses)
                    print(f"Recent Average loss: {mean_loss:.4f}")
                    if mean_loss < 100:
                        break
                if (episode+1) % 10000 == 0:
                    torch.save(dqn.state_dict(), f"models/dqn_model_{episode}.pth")
                episode += 1
                batch_idx+=1
if __name__ == "__main__":
    train(use_dataset=True)  # Change to False if you want to train from scratch instead of using dataset