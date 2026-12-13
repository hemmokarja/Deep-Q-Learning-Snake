# Improvements

Candidate improvements to the agent, roughly ordered by expected impact. The recommended order is at the [end](#suggested-order).

## Contents

- [1. Encode "time to release" in the body](#1-encode-time-to-release-in-the-body)
- [2. Global reasoning: the 7 × 7 receptive field](#2-global-reasoning-the-7--7-receptive-field)
- [3. Mirror symmetry](#3-mirror-symmetry)
- [4. N-step returns](#4-n-step-returns)
- [5. Bigger replay buffer, stored once per frame](#5-bigger-replay-buffer-stored-once-per-frame)
- [6. Throughput: vectorized environments](#6-throughput-vectorized-environments)
- [7. More honest evaluation](#7-more-honest-evaluation)
- [8. Diagnose deaths before fixing them](#8-diagnose-deaths-before-fixing-them)
- [9. Exploration late in training](#9-exploration-late-in-training)
- [10. Stability](#10-stability)
- [11. Rainbow components](#11-rainbow-components)
- [Suggested order](#suggested-order)

---

## 1. Encode "time to release" in the body

**Problem.** The observation is not Markov. In a coiled snake, the binary body channel plus the tail marker often cannot tell which way the body runs, so two states that need different actions look identical to the network. The order of the segments is part of the true game state, so encoding it is not a hand-crafted feature and fits the project's "raw board only" premise.

**Proposal.** Store a countdown `k` in each body cell: the number of steps until that cell is free (tail = 1, head = length).

- On a step without food, decrement every body cell by 1. Cells that reach 0 become empty, which handles tail removal automatically.
- On a step with food, skip the decrement.
- The new head always gets `k = length`.
- The collision rule stays the same: `k == 1` (the tail) is safe and `k ≥ 2` is death.

`k` is a lower bound, since eating delays every cell by one step. That is the safe direction.

**Input.** Feed a binary body channel plus a scaled countdown channel, e.g. `k / (H + W)`. This replaces the tail channel.

**Storage.** Keep the replay buffer at uint8 by capping `k` at about 250, which only matters once the snake is longer than 250. Keep the real value in the environment and cap only when storing.

**Touches:** [src/snake/env.py](src/snake/env.py), [src/snake/model.py](src/snake/model.py) (`egocentric_view`), [src/snake/replay.py](src/snake/replay.py).

---

## 2. Global reasoning: the 7 × 7 receptive field

**What the 7 × 7 means.** Three stacked 3 × 3 convolutions give each feature a 7 × 7 view of the input. The agent still sees the whole board: after the convolutions there is a feature vector at all 59 × 59 positions, and the first linear layer has weights for each of them. Food 25 cells away is visible.

**The real limit.** Each feature only describes a 7 × 7 patch. Anything larger has to be worked out by a single 256-unit hidden layer with separate weights for every position and no weight sharing:

- "Is this region enclosed?"
- "Which side has more room?"
- "Can I still reach my tail?"

Connectivity is a classically hard function for shallow networks (Minsky & Papert's result on perceptrons and connectedness). This matches the limitation in the README: the agent traps itself in pockets.

**Options.**

- **Dilated residual convolutions.** Dilations 1, 2, 4, 8, 16 plus a few with dilation 1 give a receptive field of at least 59 for roughly the current cost. This is the cheapest option.
- **One weight-tied 3 × 3 block applied N times** (a learned flood fill). This is the strongest built-in bias toward connectivity. See "Deep Thinking" networks for mazes and DRC (Guez et al. 2019).
- **A U-Net.** Pooling is fine as long as skip connections carry the full-resolution path, which answers the README's argument against pooling.
- **A smaller head.** Once the convolutions see the whole board, the 7.1M position-specific weights in the linear layer are not needed. Global pooling plus the features around the head is enough, and much smaller models learn faster.

**Touches:** [src/snake/model.py](src/snake/model.py) (`QNetwork`), [src/snake/config.py](src/snake/config.py).

---

## 3. Mirror symmetry

The egocentric view already removes rotation, but left/right reflection remains. Flipping the view horizontally (`view.flip(-1)`) and swapping actions 1 ↔ 2 gives another valid transition: free 2× data.

- **Augmentation:** randomly mirror part of each batch in `update`.
- **Built into the network:** average Q(s) with the action-swapped Q(mirror(s)). This guarantees symmetric behaviour at twice the forward cost.

**Touches:** [src/snake/model.py](src/snake/model.py), [src/snake/agent.py](src/snake/agent.py).

---

## 4. N-step returns

Entering a pocket kills the snake dozens of steps later. With 1-step TD, that penalty moves back only one step per target-network lag. N-step returns (n ≈ 3–10) propagate it much faster. With ε = 0.02 the off-policy bias is small.

**Touches:** [src/snake/replay.py](src/snake/replay.py), [src/snake/agent.py](src/snake/agent.py).

---

## 5. Bigger replay buffer, stored once per frame

Late games last 900–1800 steps, so 100k transitions is only about 60–100 recent games, all from nearly the same policy. Storing `next_grid` separately doubles memory. Storing frames in order (next state = index + 1) halves memory, makes 1M transitions about 720 MB, and makes n-step returns easy.

**Touches:** [src/snake/replay.py](src/snake/replay.py), [src/snake/config.py](src/snake/config.py).

---

## 6. Throughput: vectorized environments

Training runs at about 280 steps/s. `act()` runs a batch-1 forward pass with a device sync every step. Running 32–64 games in lockstep with batched action selection should give an order-of-magnitude speedup. Every other experiment in this list, including multiple seeds, gets cheaper.

**Touches:** [src/snake/env.py](src/snake/env.py), [src/snake/agent.py](src/snake/agent.py), [src/snake/runner.py](src/snake/runner.py).

---

## 7. More honest evaluation

- `best.pt` is the best of 20 noisy 10-game evaluations, so the reported 71.2 is biased upward. It is the same max bias the README explains for Double DQN. Re-evaluate `best.pt` on 100+ games with a fresh seed and report that number (mean and median).
- Use more games per evaluation, e.g. 30–50.

**Touches:** [src/snake/config.py](src/snake/config.py) (`eval_episodes`), [README.md](README.md) (Results).

---

## 8. Diagnose deaths before fixing them

Log, for diagnostics only, whether the reachable free area was smaller than the snake when it entered its final region ("trapped") versus a safe path still existing ("blunder"). This tells whether to put effort into the representation and receptive field or elsewhere.

**Touches:** [src/snake/env.py](src/snake/env.py), [src/snake/runner.py](src/snake/runner.py).

---

## 9. Exploration late in training

With ε = 0.02, a long snake makes about one random move every 50 steps, and most are fatal. That caps training scores and skews the data away from long-snake states. Decaying further (e.g. to 0.001 after 1M steps) or using NoisyNets would help.

**Touches:** [src/snake/agent.py](src/snake/agent.py) (`epsilon_at`), [src/snake/config.py](src/snake/config.py).

---

## 10. Stability

The greedy evaluation dropped from 71 to 54 at the end of the run. Learning-rate decay, a larger buffer ([5](#5-bigger-replay-buffer-stored-once-per-frame)) and multiple seeds would show whether that is noise or forgetting.

---

## 11. Rainbow components

Lower priority:

- **Dueling heads:** in many states the action barely matters.
- **Prioritized replay:** deaths are about 0.1% of transitions.
- **Distributional Q:** risk-aware play.
- **γ = 0.995:** survival consequences for a long snake can be more than 100 steps away.

---

## Suggested order

First, set up measurement so each change can be judged:

- Death diagnostics ([8](#8-diagnose-deaths-before-fixing-them)).
- 100-game evaluation ([7](#7-more-honest-evaluation)).

Then:

1. Countdown encoding ([1](#1-encode-time-to-release-in-the-body)).
2. Mirror augmentation ([3](#3-mirror-symmetry)).
3. Dilated or recurrent convolution trunk with a small head ([2](#2-global-reasoning-the-7--7-receptive-field)).
4. N-step returns ([4](#4-n-step-returns)).

Vectorizing the environments ([6](#6-throughput-vectorized-environments)) pays off once comparing variants across seeds.
