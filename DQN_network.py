import torch
import torch.nn as nn
from constants import SIZE
output_dimension=SIZE**2
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.conv1=nn.Conv2d(in_channels=1, out_channels=4,kernel_size=SIZE,stride=1,padding=1,bias=True)
        self.conv2=nn.Conv2d(in_channels=4, out_channels=1,kernel_size=SIZE,stride=1,padding=1,bias=True)
        self.relu=nn.ReLU()
        self.fc1=nn.Linear(SIZE*SIZE, output_dimension)

        self.rnn = nn.RNN(input_size=output_dimension, hidden_size=SIZE*SIZE, num_layers=1, batch_first=True)
    def forward(self, x):
        #(batch_size,SIZE,SIZE,SIZE)->(batch_size*SIZE,1, SIZE, SIZE)
        x = x.reshape(-1, SIZE, SIZE).unsqueeze(1)
        #(batch_size*SIZE,1, SIZE, SIZE)->(batch_size*SIZE, output_dimension)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = x.view(x.size(0), -1)
        x=self.fc1(x)
        #(batch_size*SIZE, output_dimension)->(batch_size, SIZE,output_dimension)
        x = x.reshape(-1, SIZE, output_dimension)
        #(batch_size, SIZE,output_dimension)->(batch_size,SIZE,output_dimension)
        x, _ = self.rnn(x)
        #take the output of the last time step
        x = x[:, -1, :]
        return x
