# 3D Connect Four Game with Deep Q-Network (DQN)

This project implements a 3D Connect Four game with reinforcement learning using Deep Q-Network (DQN) to train an AI agent. The 3D Connect Four game extends the classic Connect Four concept to a three-dimensional grid where players aim to connect four pieces in a row in any direction (horizontal, vertical, or diagonal).

## Project Overview

The project combines game simulation, reinforcement learning, and deep learning techniques to train an AI agent capable of playing 3D Connect Four effectively. It includes mechanisms for generating training data, implementing game rules, and training the neural network using experience replay.

## Primary Classes and Components

### 1. ConnectFour3DEnv (environment.py)

The 3D Connect Four environment class manages the game state and implements game mechanics:

- **State Representation**: Uses a 3D tensor of size (SIZE, SIZE, SIZE) where SIZE=3, resulting in a 3x3x3 game board
- **Game Mechanics**: Handles piece dropping with gravity (pieces stack from bottom to top)
- **Action Space**: 9 possible actions (0-8) representing x,y coordinates on the 3x3 grid
- **Reward System**:
  - +1.0 for winning the game
  - -1000.0 for board overflow (no valid moves)
  - -0.5 for board full draw
  - 0.0 for neutral moves
- **Game Termination**: Ends when a player connects 4 pieces or board is full

### 2. DQN (DQN_network.py)

The Deep Q-Network implementation features a hybrid convolutional-recurrent architecture specifically designed for 3D Connect Four gameplay:

- **Input Layer**: Accepts a 4D tensor of shape (batch_size, SIZE, SIZE, SIZE) representing the 3D game state
- **Preprocessing**: Reshapes the 3D state to (batch_size\*SIZE, 1, SIZE, SIZE) to treat each horizontal layer as a separate 2D image
- **Convolutional Processing**: Two Conv2D layers with ReLU activations:
  - First layer: 1→4 channels, kernel_size=SIZE, extracts spatial features within each layer
  - Second layer: 4→1 channels, kernel_size=SIZE, reduces features while preserving spatial relationships
- **Feature Integration**: Flattens the convolved features and applies a linear transformation via Linear(SIZE\*SIZE → output_dimension)
- **Recurrent Processing**: RNN layer processes sequences of board layers to capture vertical relationships:
  - Input size: output_dimension (SIZE²)
  - Hidden size: SIZE\*SIZE
  - Processes the sequence of SIZE flattened layer representations
- **Output Layer**: Takes the output from the last time step of the RNN, producing a vector of SIZE² Q-values (one for each possible action)
- **Architecture Purpose**: The CNN captures spatial patterns within individual board layers, while the RNN captures relationships between layers in the vertical dimension, making it suitable for the 3D Connect Four game where pieces stack vertically

### 3. TensorBuffer (buffer.py)

Efficient experience replay buffer implementation:

- **Dual Storage**: Maintains both CPU and GPU buffers to optimize memory usage
- **Capacity Management**: 512 items in GPU buffer, 64 in CPU buffer
- **Batch Operations**: Supports efficient batch insertion of experiences
- **Automatic Transfer**: Moves experiences from CPU to GPU when CPU buffer is full

### 4. numpy_buffer (buffer.py)

Specialized buffer for dataset generation:

- **File-based Storage**: Creates .npz files for training data persistence
- **Difficulty Levels**: Manages different game situations (full, win, bad, square)
- **Large-scale Storage**: Handles millions of game states per file
- **Augmentation Support**: Integrates with data augmentation techniques

## Programming Logic

### Training Process

1. **Self-Play Generation**: The agent plays against itself, with one side using epsilon-greedy strategy and the other using a weak opponent heuristic
2. **Experience Collection**: All game transitions are stored in the replay buffer
3. **Q-Learning Updates**: Network weights updated using Bellman equation:
   ```
   Q(s,a) = r + γ * max(Q(s',a'))
   ```
4. **Target Network**: Stable target computation using periodically updated target network
5. **Epsilon Decay**: Exploration rate decreases over time from 1.0 to 0.2

### Reinforcement Learning Components

#### State Representation

- 3D tensor of shape (3, 3, 3) representing the game board
- Values: 0 for empty, 1 for RED player, -1 for BLUE player

#### Action Space

- 9 discrete actions (0-8) representing positions on the 3x3 grid
- Actions translate to (x, y) coordinates using divmod(action, SIZE)

#### Reward Structure

- **Win**: +1.0 reward
- **Loss/Invalid**: -1.0 reward (for bad moves)
- **Draw**: -0.5 reward (board full)
- **Overflow Penalty**: -1000.0 (when board exceeds capacity)
- **Neutral**: 0.0 for standard moves

#### Experience Replay

- Stores game transitions (state, action, reward, next_state, done)
- Samples random batches for training to reduce correlation
- Improves learning stability and data efficiency

### Data Augmentation Strategies

- **Mirror States**: Flips the board horizontally to double training samples
- **Rotation Examples**: Generates rotated versions of experiences
- **Difficulty-Based Sampling**: Prioritizes different game situations (full, win, bad, square)

### Neural Network Training

- **Optimizer**: Adam with learning rate 1e-3
- **Loss Function**: Mean Squared Error between predicted and target Q-values
- **Batch Size**: 500 samples per training iteration
- **Target Update**: Every 100 episodes for stable training

## File Structure

- `DQN_network.py`: Neural network architecture
- `environment.py`: Game environment implementation
- `agents.py`: Agent implementations
- `buffer.py`: Experience replay buffer implementations
- `train.py`: Main training loop
- `generate_dataset.py`: Dataset generation utilities
- `rules.py`: Game rule implementations
- `weak_opponent.py`: Weak opponent heuristics
- `generate_samples.py`: Data augmentation functions
- `render.py`: Visualization components
- `constants.py`: Game constants (SIZE, player values)

## Key Algorithms

### 1. Deep Q-Learning (DQN)

- Temporal difference learning with neural network function approximation
- Experience replay for sample efficiency
- Target network for training stability

### 2. Epsilon-Greedy Policy

- Balances exploration vs exploitation
- Decays from 1.0 to 0.2 over training

### 3. Experience Replay

- Stores past experiences in a buffer
- Samples randomly to break temporal correlations
- Improves data efficiency and learning stability

### 4. Target Network

- Separate network with slowly updated weights
- Provides stable targets for Q-learning updates
- Updated every N episodes

## Running the Project

1. **Training**: Run `python train.py` to begin training,you can adjust the parameters in the train function to
   decide whether to use dataset or not.
2. **Dataset Generation**: Run `python generate_dataset.py` to create training data
3. **Model Evaluation**: Trained models are saved to the `models/` directory
4. **play the game**: Adjust the agent path in the agents.py,run `python main.py` to play the game.
   The project demonstrates how reinforcement learning can be applied to game-playing AI, with special attention to the challenges of 3D game environments and the need for efficient experience replay and neural network architectures.
