# 3D Connect-N with DQN

This project implements a gravity-based `n x n x n` board game in which players win by connecting `WIN_LENGTH` pieces in a straight line in 3D. The codebase has been constructed around a single correct game engine, a cleaner DQN training pipeline, and a dataset workflow that supports offline pretraining plus online self-play.

## Configure the Game

Edit `constants.py` to change the main settings:

- `BOARD_SIZE`: board dimension `n`
- `WIN_LENGTH`: target line length
- `SEARCH_ENABLED`: enable alpha-beta search on top of the network
- `SEARCH_MAX_DEPTH`: default search depth cap
- `SELF_PLAY_SEARCH_DEPTH`: search depth for online self-play
- `INFERENCE_SEARCH_DEPTH`: search depth for gameplay
- `EVAL_SEARCH_DEPTH`: search depth for evaluation and checkpoint matches
- `CHECKPOINT_EPISODE_INTERVAL`: online checkpoint cadence
- `CHECKPOINT_EPOCH_INTERVAL`: offline checkpoint cadence
- `OPPONENT_NUMBER`: number of older checkpoints used for pre-save self-competition
- `CHECKPOINT_MATCH_GAMES`: games played against each selected older checkpoint
- `CHECKPOINT_BASE_SCORE`: starting score for the first checkpoint of a board size
- `CHECKPOINT_SCORE_K`: Elo-style update factor for checkpoint scoring
- reward values
- dataset and model directories
- device, batch sizes, replay capacity, and training schedule

Default configuration:

- `BOARD_SIZE = 4`
- `WIN_LENGTH = BOARD_SIZE`

That gives a true `4 x 4 x 4` connect-4 game, but you can switch to any `n` with `2 <= WIN_LENGTH <= BOARD_SIZE`.

## Project Structure

- `core/`: game configuration, immutable state objects, gravity, legal moves, and full 3D win detection
- `rl/`: DQN networks, replay buffer, policies, evaluation, and trainer
- `data/`: dataset generation, augmentation, chunked `.npz` writing, and dataset loading
- `ui/`: minimal Pygame interface
- `main.py`: launches the UI
- `generate_dataset.py`: generates offline training data
- `train.py`: runs offline pretraining and online self-play fine-tuning

Compatibility wrappers such as `environment.py`, `rules.py`, `agents.py`, and `DQN_network.py` now forward to the new implementation.

## Game Logic

The engine is the single source of truth.

- Actions are column indices in the top-down `y, x` plane
- Gravity places each piece at the lowest empty `z`
- Illegal moves never mutate the board
- Legal-action masks are exposed for training and inference
- Wins are checked against cached 3D line segments, including:
  - axes
  - plane diagonals
  - space diagonals

## Dataset Workflow

Recommended workflow:

1. Generate datasets
2. Offline pretrain from datasets
3. Continue with online self-play

Run dataset generation:

```bash
python generate_dataset.py
```

Optional override:

```bash
python generate_dataset.py --episodes 1500
```

Dataset files are written as chunked compressed `.npz` files under `datasets/`. Each file stores:

- `states`
- `actions`
- `rewards`
- `next_states`
- `dones`
- `legal_action_masks`
- `next_legal_action_masks`
- `value_signs`
- metadata with board size, win length, and augmentation settings

### Augmentation

The generator applies only board symmetries that preserve gravity and action alignment:

- 90 / 180 / 270 degree rotations in the horizontal plane
- horizontal reflection

The code uses current-player normalized board encoding, so player-perspective symmetry is already absorbed into the representation instead of being duplicated as redundant samples.

## Training

Run the default pipeline:

```bash
python train.py
```

Useful options:

```bash
python train.py --offline-only
python train.py --online-only
python train.py --load-checkpoint
```

Training improvements over the old version:

- immutable replay transitions
- legal-action masking in action selection and TD targets
- sampled replay instead of full-buffer updates
- alpha-beta search with heuristic leaf evaluation and optional network guidance
- numbered checkpointing under `models/`
- pre-save self-competition against older checkpoints
- evaluation against random, tactical, mirror, and search-vs-raw baselines

### Search-assisted play

When `SEARCH_ENABLED = True`, the trained agent does not play by taking the raw max-Q move directly. Instead it:

- runs depth-limited alpha-beta search over legal actions
- uses terminal win/loss/draw detection from the engine
- uses a fast heuristic evaluator at leaf nodes
- optionally blends in network Q-values for move ordering and leaf guidance

This same search-backed selector is used for:

- gameplay in `main.py`
- online self-play in `train.py`
- checkpoint self-competition before saving

That keeps checkpoint strength aligned with the actual policy used at inference time.

### Checkpoint naming

Checkpoints now use this filename pattern:

```text
connect_{N}_{n}_dqn.pt
```

- `N` is the current `BOARD_SIZE`
- `n` is the checkpoint ordinal

Examples:

- `connect_4_1_dqn.pt`
- `connect_4_2_dqn.pt`

Checkpoint numbering is continuous across offline and online training for the same board size. If offline training produces checkpoints first, the first online checkpoint continues from the next ordinal instead of restarting at `1`.

### Checkpoint scoring and self-competition

Before every scheduled checkpoint save after the first checkpoint, the current in-memory model competes against the `OPPONENT_NUMBER` highest-scored older checkpoints for the same `BOARD_SIZE`.

- the first checkpoint gets `CHECKPOINT_BASE_SCORE`
- later checkpoints start from the most recent saved checkpoint score
- each selected opponent is played for `CHECKPOINT_MATCH_GAMES`
- the candidate score is updated with a fixed Elo-style rule using `CHECKPOINT_SCORE_K`
- older checkpoint scores do not change retroactively
- the checkpoint is always saved, and the match result is logged to the console

The score registry is stored in:

```text
models/connect_{N}_leaderboard.json
```

This file tracks checkpoint ordinals, filenames, scores, stage metadata, and per-opponent match summaries.

## Play the Game

Launch the Pygame interface:

```bash
python main.py
```

Modes:

- Player vs Player
- Player vs AI
- AI vs AI

The UI keeps a similar minimal look to the original project, but now all state transitions come from the shared engine.

If no trained checkpoint exists, the AI falls back to heuristic search without a network, or to the tactical baseline if search is disabled.

## Tests

Run the regression tests:

```bash
python -m unittest discover tests
```

The tests cover:

- gravity and invalid-move behavior
- 3D diagonal win detection
- player-view symmetry
- augmentation/action remapping
- dataset generation smoke test
- checkpoint save/load smoke test
- search legality, immediate win/block, and center-preference scenarios

## Compute Notes

- Dataset generation is CPU-friendly and chunked to avoid the old monolithic buffers.
- Offline pretraining benefits from a GPU but runs on CPU as well.
- Larger `BOARD_SIZE` values increase both the action space (`n^2`) and board volume (`n^3`), so training cost rises quickly.
- For large boards, start with more offline data and longer online fine-tuning.
