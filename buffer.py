import torch
from constants import SIZE, EMPTY, RED, BLUE
import random
import numpy as np
import os
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
buffer_gpu=512
buffer_cpu=64
repeat_number=20
file_size=1000_000
augment_number=1000

import os
import re
import numpy as np

def save_npz_with_index(datasets_dir, name, data_dict):
    os.makedirs(datasets_dir, exist_ok=True)
    files = [f for f in os.listdir(datasets_dir) if f.endswith('.npz') and f.startswith(name)]
    indices = []
    for f in files:
        match = re.match(rf"{name}_(\d+)\.npz", f)
        if match:
            indices.append(int(match.group(1)))
    new_idx = max(indices) + 1 if indices else 0
    filepath = os.path.join(datasets_dir, f"{name}_{new_idx}.npz")
    np.savez(filepath, **data_dict)
    print(f"save successfully: {filepath}")
    



class TensorBuffer:
    def __init__(self):
        
        self.state_gpu_buffer = torch.zeros((buffer_gpu, SIZE, SIZE, SIZE), dtype=torch.float32, device=device)
        self.action_gpu_buffer = torch.zeros(buffer_gpu, dtype=torch.int, device=device)
        self.reward_gpu_buffer = torch.zeros(buffer_gpu, dtype=torch.float32, device=device)
        self.next_state_gpu_buffer = torch.zeros((buffer_gpu, SIZE, SIZE, SIZE), dtype=torch.float32, device=device)
        self.done_gpu_buffer = torch.zeros(buffer_gpu, dtype=torch.bool, device=device)
        
        self.state_cpu_buffer = torch.zeros((buffer_cpu, SIZE, SIZE, SIZE), dtype=torch.float32, device="cpu")
        self.action_cpu_buffer = torch.zeros(buffer_cpu, dtype=torch.int, device="cpu")
        self.reward_cpu_buffer = torch.zeros(buffer_cpu, dtype=torch.float32, device="cpu")
        self.next_state_cpu_buffer = torch.zeros((buffer_cpu, SIZE, SIZE, SIZE), dtype=torch.float32, device="cpu")
        self.done_cpu_buffer = torch.zeros(buffer_cpu, dtype=torch.bool, device="cpu")
        self.push_idx=0
    def push(self, state, action, reward, next_state, done):
        #randomly insert push_number elements into the gpu_buffer when cpu_buffer is full
        if self.push_idx<buffer_cpu:
            self.state_cpu_buffer[self.push_idx] = state
            self.action_cpu_buffer[self.push_idx] = action
            self.reward_cpu_buffer[self.push_idx] = reward
            self.next_state_cpu_buffer[self.push_idx] = next_state
            self.done_cpu_buffer[self.push_idx] = done
            self.push_idx += 1
            if self.push_idx == buffer_cpu:
                start_idx = random.randint(0, buffer_gpu - buffer_cpu)
                state_batch = self.state_cpu_buffer.to(device, non_blocking=True)
                action_batch = self.action_cpu_buffer.to(device, non_blocking=True)
                reward_batch = self.reward_cpu_buffer.to(device, non_blocking=True)
                next_state_batch = self.next_state_cpu_buffer.to(device, non_blocking=True)
                done_batch = self.done_cpu_buffer.to(device, non_blocking=True)

                self.state_gpu_buffer[start_idx:start_idx+buffer_cpu] = state_batch
                self.action_gpu_buffer[start_idx:start_idx+buffer_cpu] = action_batch
                self.reward_gpu_buffer[start_idx:start_idx+buffer_cpu] = reward_batch
                self.next_state_gpu_buffer[start_idx:start_idx+buffer_cpu] = next_state_batch
                self.done_gpu_buffer[start_idx:start_idx+buffer_cpu] = done_batch

                self.push_idx = 0

    def push_batch(self, state, action, reward, next_state, done):
        #randomly insert repeat_number elements into the gpu_buffer through broadcast
        start_idx = random.randint(0, buffer_gpu - repeat_number)
        self.state_gpu_buffer[start_idx:start_idx+repeat_number] = state.to(device)
        self.action_gpu_buffer[start_idx:start_idx+repeat_number] = action
        self.reward_gpu_buffer[start_idx:start_idx+repeat_number] = reward
        self.next_state_gpu_buffer[start_idx:start_idx+repeat_number] = next_state.to(device)
        self.done_gpu_buffer[start_idx:start_idx+repeat_number] = done
        
    def sample(self, batch_size):
        pass


class numpy_buffer:
    def __init__(self,name,file_number,is_augmented=False):
        self.state_batch = np.zeros((file_size, SIZE, SIZE, SIZE), dtype=np.float32)
        self.action_batch = np.zeros(file_size, dtype=np.int8)
        self.reward_batch = np.zeros(file_size, dtype=np.float32)
        self.next_state_batch = np.zeros((file_size, SIZE, SIZE, SIZE), dtype=np.float32)
        self.done_batch = np.zeros(file_size, dtype=bool)
        self.push_idx=0
        self.name=name
        self.file_idx=0
        self.is_augmented=is_augmented
        self.data_dict = {}
        self.file_number=file_number
    def push(self, state, action, reward, next_state, done):
        if self.file_idx <= self.file_number - 1:
            # 如果 push_idx 已经达到 file_size，先保存再退出
            if self.push_idx >= file_size:
                self._save_and_reset()
                return False

            if not self.is_augmented:
                self.state_batch[self.push_idx] = state
                self.action_batch[self.push_idx] = action
                self.reward_batch[self.push_idx] = reward
                self.next_state_batch[self.push_idx] = next_state
                self.done_batch[self.push_idx] = done
                self.push_idx += 1
            else:
                self.state_batch[self.push_idx:self.push_idx+augment_number] = state
                self.action_batch[self.push_idx:self.push_idx+augment_number] = action
                self.reward_batch[self.push_idx:self.push_idx+augment_number] = reward
                self.next_state_batch[self.push_idx:self.push_idx+augment_number] = next_state
                self.done_batch[self.push_idx:self.push_idx+augment_number] = done
                self.push_idx += augment_number

            
            if self.push_idx >= file_size:
                self._save_and_reset()
            return False
        return True

    def _save_and_reset(self):
        file_key = f'file_{self.file_idx}'
        self.data_dict[f'{file_key}_states'] = self.state_batch
        self.data_dict[f'{file_key}_actions'] = self.action_batch
        self.data_dict[f'{file_key}_rewards'] = self.reward_batch
        self.data_dict[f'{file_key}_next_states'] = self.next_state_batch
        self.data_dict[f'{file_key}_dones'] = self.done_batch

        try:
            datasets_dir = "datasets"
            os.makedirs(datasets_dir, exist_ok=True)
            
            save_npz_with_index(datasets_dir, self.name, self.data_dict)
        except Exception as e:
            print(f"Error saving file: {e}")
            return False

        self.push_idx = 0
        self.file_idx += 1
        self.data_dict.clear()
    