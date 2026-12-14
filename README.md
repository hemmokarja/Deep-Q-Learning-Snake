# Deep Q-Learning Snake

A Deep Q-Network (DQN) agent that learns to play Snake from scratch. It is given the whole board as an image, with no hand-crafted features such as "danger ahead" or "food to the left". It learns everything else from trial and error. Built with PyTorch.

<p align="center">
  <img src="assets/snake.gif" alt="Trained agent playing Snake" width="600">
</p>

**Quick Start**

```bash
# install
uv sync

# train from scratch
uv run snake

# watch a trained agent
uv run snake --checkpoint runs/<run>/best.pt --no-learn --gui --fps 25
```

This README first explains the ideas behind Deep Q-learning, then the design choices made in this project and why. Usage is [further down](#usage).

## Contents

- [What is Q-learning?](#what-is-q-learning)
- [Why a neural network fixes the scaling problem](#why-a-neural-network-fixes-the-scaling-problem)
- [What is Deep Q-learning?](#what-is-deep-q-learning)
- [How this project applies it](#how-this-project-applies-it)
- [Results](#results)
- [Usage](#usage)
- [Project structure](#project-structure)
- [References](#references)

---

## What is Q-learning?

To understand Deep Q-learning, you first need plain Q-learning.

### The Q-value

The "Q" stands for *quality*: how good is it to take a given action in a given situation? More precisely, **Q(s, a)** is the total reward the agent can expect to collect if it takes action *a* in state *s* and plays as well as possible from then on.

Rewards in the future count for less than rewards now. A reward *k* steps away is multiplied by $\gamma^k$, where the **discount factor** $\gamma$ is a number slightly below 1. Eating food now is worth more than eating the same food in 30 steps.

Q-values satisfy a simple, recursive relationship (the **Bellman equation**). In words: *the value of a move is the reward it gives right now, plus the discounted value of the best move from wherever you land.*

$$
Q(s, a) = r + \gamma \max_{a'} Q(s', a')
$$

Here $r$ is the immediate reward, $s'$ is the next state, and $\max_{a'} Q(s', a')$ is the value of the best action available there. (Strictly, this is an expectation over what happens next. Snake is deterministic except for where the food appears.)

Once you know the Q-values, playing is trivial: in every state, pick the action with the highest Q-value.

### The Q-table

The catch is that nobody tells the agent the Q-values. It has to learn them from experience. Classic Q-learning stores them in a **Q-table**, with one row per state and one column per action. For a toy version of Snake, a table partway through training might look like this:

| State                        | Straight | Turn right | Turn left |
| ---------------------------- | -------: | ---------: | --------: |
| s₁: wall directly ahead      |    −0.98 |       0.41 |      0.37 |
| s₂: food directly ahead      |     0.95 |       0.12 |      0.10 |
| s₃: open space, food far off |     0.30 |       0.28 |      0.33 |

In s₁ the agent turns right, in s₂ it goes straight, and so on.

The table starts at all zeros, meaning the agent knows nothing. Each time the agent takes action *a* in state *s*, receives reward *r* and lands in *s'*, it nudges that one entry towards the Bellman equation's right-hand side:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \Big[\underbrace{r + \gamma \max_{a'} Q(s', a')}_{\text{target}} - Q(s, a)\Big]
$$

The learning rate $\alpha$ controls the size of the nudge. For example, with $\alpha = 0.5$ and $\gamma = 0.9$: the agent is in s₂, goes straight, and eats the food (r = 1). The next state's entries are still zero, so the target is $1 + 0.9 \cdot 0 = 1$, and the entry moves halfway there: $0 + 0.5 \cdot (1 - 0) = 0.5$. Repeat this many times, over many states, and the values settle.

Note how value spreads backwards. The entry for "one step before the food" only becomes positive *after* the entry for "at the food" has. A reward many steps away reaches the start of the path one step at a time.

### Exploration vs. exploitation

If the agent always picks the action with the highest current estimate, it never tries anything else and never finds out whether something else would be better. So it sometimes acts at random. This is called **exploration**, and choosing the best known action is called **exploitation**.

The standard recipe is **ε-greedy**: with probability ε take a random action, otherwise take the best one. ε starts at 1 (pure exploration, since the table is meaningless anyway) and decreases as the estimates become trustworthy.

### The problem: too many states

A Q-table needs one row per state, and each row is learned *only* by visiting that exact state, usually many times.

This breaks down fast. On this project's 24 × 30 board, even ignoring the snake's body, there are 720 head positions × 4 headings × 719 food positions ≈ **2 million** states. With the body included the count explodes: a snake 21 cells long can be laid out in almost **a billion** different shapes from a single head position. Most states will be visited once or never, so their table entries stay at zero, and the agent has no idea what to do in them.

Deep Q-learning was developed to address exactly this.

---

## Why a neural network fixes the scaling problem

In a table, every entry is independent. Learning that one state is deadly teaches the agent *nothing* about another state, even if the two differ by a single body segment on the far side of the board. To the table they are just two unrelated rows.

A neural network instead computes Q-values as a *function* of what the state looks like. One training step on one state adjusts the network's weights, and those weights are shared by every state. So the update also shifts the estimates for every state with similar features. If the agent learns "a wall directly in front of my head means going straight is bad" in one corner of the board, that knowledge applies in every other corner too, including in states it has never visited.

What follows:

- **Unseen states get sensible estimates.** The agent does not need to explore a state to have a good idea of its value, as long as similar states have been explored.
- **Memory does not grow with the number of states.** The network has a fixed number of weights, whether there are a thousand states or 10³⁰.
- **Experience is reused.** Each game teaches the agent about many states, not just the ones it passed through.

How well this works depends on what "similar" means to the network. It can only generalize across states that *look* similar in its input. A large part of this project's design ([What the agent sees](#what-the-agent-sees)) is about making situations that call for the same action look identical to the network.

Generalization also has a price. Because weights are shared, an update meant for one state also moves the estimates of others, including the estimates that the network's own training targets are built from. The next section explains why that matters and how Deep Q-learning deals with it.

---

## What is Deep Q-learning?

Deep Q-learning replaces the Q-table with a neural network, called the **policy net**. It takes in a state and outputs a Q-value for each of the three actions.

### Where do the correct answers come from?

To train a network, you need a correct answer (a "label") for it to aim at. Nobody knows the true Q-values, so we build a label from a single move, exactly as in the Q-table update:

$$
\text{label} = r + \gamma \max_{a'} Q_{\text{target}}(s', a')
$$

In words: label = reward for this move + γ × highest Q-value of the next state. The policy net's prediction for the move that was actually taken, $Q_{\text{policy}}(s, a)$, is then trained towards this label.

The reward is real and comes from the game. The next state's Q-value is a guess, made by a second network called the **target net**. It is a frozen copy of the policy net.

### Example

> This example is deliberately stylized. It shows *how* reward travels backwards through the labels, not how training actually runs. Real training is noisy and approximate. The choices this project makes are described [later](#learning).

The snake once moved A → B → C and then ate the food. These three moves are saved in memory:

- From A: reward 0, lands in B
- From B: reward 0, lands in C
- From C: reward 1, eats the food (pretend the game ends here)

The policy net trains on each saved move **separately**. The snake doesn't need to walk the path again.

Below, `target(B)` means the highest Q-value the target net gives for state B. A "round" is the training done between two copies. We use γ = 0.9 to keep the numbers readable, and assume the policy net learns its labels exactly in each round.

**Round 1.** The target net knows nothing and says 0 for every state.

- A: 0 + 0.9 × target(B) = 0 + 0.9 × 0 = **0**
- B: 0 + 0.9 × target(C) = 0 + 0.9 × 0 = **0**
- C: the game ended, so just the reward = **1**

The policy net now knows C is worth 1. The target net still thinks it's worth 0.

**Copy the policy net into the target net.** Now the target net knows C is worth 1.

**Round 2.**

- A: 0 + 0.9 × 0 = **0**
- B: 0 + 0.9 × 1 = **0.9**
- C: **1**

Without the copy, `target(C)` would still be 0, and B's label would stay 0 forever.

**Copy again.** Now the target net knows B is worth 0.9.

**Round 3.**

- A: 0 + 0.9 × 0.9 = **0.81**
- B: **0.9**
- C: **1**

A is three moves from the food, yet no label ever looked more than one move ahead. **Each copy let the reward reach one move further back.**

### Why not use just one network?

One network could make its own labels, and rewards would still travel backwards. But A and B may look alike to it. That is precisely the generalization that makes networks useful. When you push up Q(A), Q(B) can rise too. A's label is built from Q(B), so the label moves while you're chasing it, and errors can feed on themselves.

The frozen target net holds the labels still. The copy then brings it up to date.

### Experience replay

In the example, the policy net trained on each saved move separately, long after it happened. This is **experience replay**: every move is stored in a memory (the **replay buffer**) as a *transition* (state, action, reward, next state, whether the game ended). Training batches are drawn from it at random.

Why not just train on each move as it happens?

- **Consecutive moves are nearly identical.** Training on them in order is like showing the network the same example many times in a row. It overfits to whatever is happening right now and forgets the rest. Random sampling mixes old and new, early-game and late-game situations in every batch.
- **Experience is expensive, so reuse it.** Each transition is sampled many times while it is in the buffer, instead of being used once and thrown away.

The buffer has a fixed capacity, so the oldest transitions are eventually overwritten. Exploration works as in Q-learning: the agent acts ε-greedily with respect to the policy net.

For more, see Yannic Kilcher's review of the paper that introduced Deep Q-learning: https://www.youtube.com/watch?v=rFwQDDbYTm4

---

## How this project applies it

The sections above describe the general method. This section describes the specific choices made here, and why.

### Overview: one training step

```mermaid
flowchart LR
    S[Current state] --> A["Choose action<br/>(ε-greedy on policy net)"]
    A --> E[Game step]
    E --> R["Reward, next state,<br/>game over?"]
    R --> B[(Replay buffer)]
    B -- "every 4 steps:<br/>random batch of 32" --> U[Update policy net]
    U --> T[Nudge target net<br/>towards policy net]
    R --> S
```

### The game

- **Board:** 24 × 30 cells. The snake starts with length 3 in the middle, heading right.
- **Actions:** straight, turn right, turn left, relative to the current heading. The snake can never reverse into itself, so there is no pointless suicide action.
- **Rewards:** +1 for eating, −1 for dying (wall or body), 0 otherwise.
  - The scale matters because of the loss function ([Learning](#learning)). With ±1 rewards, most errors stay in the range where the loss behaves well. Larger rewards (e.g. ±10) made errors large and training spiky.
  - There is **no reward shaping**, such as a penalty per step or a bonus for moving towards the food. Discounting already makes food sooner worth more than food later. Shaping can also teach the wrong thing: a "move towards the food" bonus punishes the detour around the snake's own body that is often the only safe path.
- **Game end:** the game *terminates* on death, or on a win when the board is full. It is *truncated* after 720 steps (one per cell) without eating, to stop a policy that circles forever.

  The two are treated differently. After termination there is no future, so the label is just the reward. Truncation is a training safeguard, not a game rule, and the agent cannot see how close it is to the limit. Treating it as death would punish states that look exactly like perfectly good ones. So the label still includes the next state's value:

  ```math
  \text{label} =
  \begin{cases}
  r & \text{if terminated} \\
  r + \gamma \max_{a'} Q_{\text{target}}(s', a') & \text{otherwise (including truncation)}
  \end{cases}
  ```

### What the agent sees

The network gets the **whole board** as a stack of binary images, so it can plan around traps that are further away than the next step.

The board is not fed in as-is. It is transformed into an **egocentric view**: rotated so the snake always faces up, and shifted so the head is always at the center.

Here is a small 4 × 6 board. The snake (`T` tail, `B` body, `H` head) is heading right, and `F` is the food:

```
. . . . . .
. T B B H .
. . . . . F
. . . . . .
```

Here is the same board in the egocentric view. The board is rotated so that "right" (the heading) is up, and placed on a larger canvas with the head (`^`) at the center. `#` is outside the board:

```
# # # # # # # # # # #
# # # # # # # # # # #
# # # # # # # # # # #
# # # # # # # # # # #
# # # # . . F . # # #
# # # # . ^ . . # # #
# # # # . B . . # # #
# # # # . B . . # # #
# # # # . T . . # # #
# # # # . . . . # # #
# # # # # # # # # # #
```

The food is now "one step ahead and one to the right", which is exactly where it is from the snake's point of view.

Why go to the trouble? Recall that a network generalizes across states that *look* similar. These two transformations make situations that call for the same action look *identical*:

- **Rotation:** "straight", "right" and "left" always mean up, right and left in the image. Without it, the network would have to learn four rotated copies of every pattern ("wall ahead" when heading up, down, left, right).
- **Centering:** the fully connected layer (see [The network](#the-network)) has separate weights for every position in the image. Without centering, "obstacle directly in front of the head" would be a different input pattern for each of the 720 possible head positions, and would have to be learned 720 times. With centering it is always the same few input cells.

The canvas is 59 × 59 (`2 × max(24, 30) − 1`). This is large enough that the whole board is visible from any head position, even with the head in a corner. The food is therefore always in view, and no separate "where is the food" input is needed.

The view has four channels:

| Channel  | Meaning                    | Why                                                                                                                                                                                                                                                     |
| -------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| In-board | 1 inside the board, 0 outside | Rather than marking walls with 1s, mark the *board*. The zero padding used by convolutions at the image edge, and everything outside the board, then both automatically read as "wall".                                                              |
| Body     | 1 where the body is        | Obstacles.                                                                                                                                                                                                                                              |
| Tail     | 1 at the tail              | From a plain body mask, a coiled snake is ambiguous: you can't tell which end of the body frees up first. Marking the tail resolves most of this, and the tail cell is the one that will be free next step. That is what makes tail-chasing possible. |
| Food     | 1 at the food              | The goal.                                                                                                                                                                                                                                               |

There is no head channel, because the head is always at the center. There is no stack of previous frames either: the heading is implicit (always up), so a single frame is enough.

### The network

```
input         4 × 59 × 59
conv 3×3     32 × 59 × 59   ReLU
conv 3×3     32 × 59 × 59   ReLU
conv 3×3     32 × 59 × 59   ReLU
conv 1×1      8 × 59 × 59   ReLU
flatten          27,848
linear              256     ReLU
linear                3     Q(straight), Q(right), Q(left)
```

About 7.1M parameters, almost all in the first linear layer.

**Convolutions** detect local patterns that mean the same thing wherever they occur, such as a corridor, a dead end, or a gap in the body. Three stacked 3 × 3 layers see a 7 × 7 neighbourhood around each cell. The **linear layers** then combine these local features with their *positions*.

**No pooling and no stride.** CNNs for image classification usually shrink the image as it goes through the network, using pooling or strided convolutions. Each step summarizes a small patch into one number: "there is *something* in this 2 × 2 area", but no longer exactly where. For recognizing a cat, that is helpful, since a cat one pixel to the left is still a cat. For Snake it is the opposite. After the egocentric transform, a cell's position *is* its meaning. Body directly ahead of the head means "turn now or die". Body one cell diagonally ahead is harmless. Shrinking the image would blur those two together. So every convolution keeps the full 59 × 59 resolution, and the linear layer sees exactly where every feature is.

**The 1 × 1 reduction** compresses the 32 feature channels to 8 per cell before flattening. Keeping full resolution makes the flattened vector large. Without the reduction, the first linear layer would have 32 × 59 × 59 ≈ 111k inputs (≈ 28.5M weights) instead of 27,848 (≈ 7.1M weights).

**32 channels** are enough for an input that has only 4 binary channels. On a 59 × 59 canvas, every channel is expensive.

### Learning

**Double DQN.** The label contains $\max_{a'} Q(s', a')$, the value of the best next action. But Q-values are only estimates, and each one is a bit too high or too low. Taking the max systematically picks whichever estimate happens to be too high. Suppose all three actions are truly worth 0.5, and each estimate is randomly off by ±0.1. The largest of the three is then usually above 0.5, so the label is too high on average. The policy net learns this inflated value. The inflated value then feeds into the labels of the states before it, and the overestimate builds up along the chain.

The max does two jobs at once: it *picks* the action that looks best, and it *scores* that same action with the same noisy estimate. Double DQN splits the jobs between the two networks. The policy net picks the action, and the target net scores it. Suppose the policy net picked an action only because its estimate happened to be too high. The target net's errors are different, so it usually won't share that mistake, and it gives the action a more sober value:

$$
\text{label} = r + \gamma \, Q_{\text{target}}\big(s', \arg\max_{a'} Q_{\text{policy}}(s', a')\big)
$$

**Loss on the taken action only.** The loss compares $Q_{\text{policy}}(s, a)$ with its label, only for the action actually taken. The other two outputs get no gradient. The loss value is then the actual prediction error, which makes the training plots easy to interpret.

**Huber loss.** This loss behaves like squared error for errors under 1 and like absolute error above that, so a single surprising transition cannot produce a huge gradient. With ±1 rewards, typical errors sit in the squared-error range. This is why the reward scale and the loss were chosen together.

**Discount γ = 0.99.** The food can be up to 52 steps away (23 + 29 on a 24 × 30 board). With γ = 0.99, food 52 steps away is still worth $0.99^{52} \approx 0.59$ of food right now. With γ = 0.9 it would be worth $0.9^{52} \approx 0.004$, so the agent would barely care about any food that isn't close.

**Soft target updates.** Instead of copying the policy net into the target net now and then, the target net takes a small step towards the policy net after every update:

$$
\theta_{\text{target}} \leftarrow (1 - \tau)\,\theta_{\text{target}} + \tau\,\theta_{\text{policy}}, \qquad \tau = 0.005
$$

The target net is then a smoothed version of the policy net, trailing it by about $1/\tau = 200$ updates. The common alternative of copying once per game would give very uneven intervals, since games last anywhere from tens to thousands of steps.

**Exploration.** ε decreases linearly from 1.0 to 0 over the first 250k steps. After that the agent always picks its best action, even while learning. It still keeps meeting new situations: the food appears at a random cell, so no two games are alike, and every game produces fresh transitions to learn from. When only playing (not learning), the agent is fully greedy.

**Replay schedule.** The buffer holds the last 100k transitions. Learning starts once it has 20k, so the first batches aren't drawn from a handful of near-identical early games. After that, one batch of 32 is trained every 4 game steps. On average, each transition is therefore replayed 8 times, regardless of how long games are. The buffer stores the compact board (cell codes, head position, heading; ≈ 0.7 KB) rather than the 59 × 59 × 4 view (≈ 14 KB). The view is computed on the GPU when a batch is used.

### Hyperparameters

| Setting                   | Value                       |
| ------------------------- | --------------------------- |
| Board                     | 24 × 30                     |
| Rewards                   | +1 food, −1 death, 0 otherwise |
| Truncation                | 720 steps without food      |
| Discount γ                | 0.99                        |
| Optimizer                 | Adam, learning rate 1e-4    |
| Batch size                | 32                          |
| Train every               | 4 steps                     |
| Replay buffer             | 100,000 transitions         |
| Learning starts           | 20,000 transitions          |
| Target update             | soft, τ = 0.005             |
| ε schedule                | 1.0 → 0 over 250k steps     |
| Total training            | 10M steps                   |
| Evaluation                | 100 greedy games every 50k steps |

All of these are command-line flags (`uv run snake --help`).

---

## Results

One run with the default settings (seed 1): 10M environment steps, about 7,800 games, roughly 16 hours on an AWS `g5.xlarge` instance (one NVIDIA A10G GPU). The hyperparameters were barely tuned, so tuning could likely improve these results materially.

- **Best greedy evaluation:** a mean score of **92.2** over 100 games, at 9.15M steps (`best.pt`). The highest single evaluation game scored 144.
- **The GIF at the top:** `best.pt` playing the best of 100 greedy games, scoring 128.

![Training curves](assets/plot.png)

- **Score:** a steep climb to ~50 by 500k steps, then slow gains (67 at 1M, 83 at 4M) until it levels off at 85–90 from ~6M. With ε = 0, training games are greedy too, so the training mean (blue) tracks the evaluation (red). Single games still range from under 20 to over 130, due to random food placement.
- **Game length:** grows with the score and settles at ~2,000 steps. Almost every game ends in death: of the last 1,000 training games, only one was truncated for going 720 steps without food.
- **TD loss:** dips early, while rewards are rare and the labels are easy to predict. It spikes briefly as the agent starts eating regularly, then settles flat around 8 × 10⁻³ for the remaining 9M+ steps without blowing up. (Unlike in supervised learning, this loss isn't expected to fall towards zero, for three reasons. The labels keep moving as the target net trails the policy net. Random food placement makes every label noisy. And as the agent improves, it keeps reaching new, harder states. A flat loss means training is stable. Progress shows in the score.)
- **Mean Q:** a hand check finds no sign of overestimation. Late in training the agent eats about every $k \approx 22$ steps. A state $j$ steps before the next food is then worth $\gamma^j / (1-\gamma^k)$, and averaged over $j = 1 \dots k$ that is $\gamma / \big(k(1-\gamma)\big) \approx 4.4$. The plotted mean Q peaks at ~4.8 around 1M steps and then settles at about 4.6.
- **Limitations:**
  - The agent eventually traps itself. Its body leaves enclosed pockets that cut up the free space. A score of 90 means a snake of 93 cells, only ~13% of the 720-cell board.
  - The score plateaus after ~6M steps. The extra 4M steps gave only a few points.
  - All numbers come from a single seed.

---

## Usage

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/). The device is picked automatically: CUDA, then Apple MPS, then CPU.

### Setup

```bash
uv sync                # create the environment and install dependencies
uv run snake --help    # list every flag with its description and default
```

### Train

```bash
uv run snake                         # [recommended] train from scratch, headless (fastest)
uv run snake --gui --fps 30          # train with the game window at 30 steps/s
uv run snake --gui --fps 0           # train with the window, uncapped speed
uv run snake --height 12 --width 12  # small board: much faster, good for experiments
uv run snake --total-steps 500000    # shorter run
uv run snake --seed 1                # different seed (weights, games, exploration, sampling)
uv run snake --device cpu            # force a device (auto | cpu | mps | cuda)
uv run snake --lr 5e-5 --gamma 0.98  # change any hyperparameter
uv run snake --no-save-replay        # don't save the replay buffer (~150 MB) with checkpoints
uv run snake --runs-dir experiments  # create run directories somewhere other than runs/
```

Every new run gets its own directory, `runs/<timestamp>/`. Ctrl-C or closing the window stops cleanly and saves `latest.pt`.

### Resume

```bash
uv run snake --checkpoint runs/<run>/latest.pt                       # continue where it left off
uv run snake --checkpoint runs/<run>/latest.pt --total-steps 5000000 # train for longer
uv run snake --checkpoint runs/<run>/latest.pt --lr 5e-5             # continue with a lower learning rate
uv run snake --checkpoint runs/<run>/latest.pt --gui --fps 30        # continue and watch
```

- Resuming continues in the same run directory, using the saved replay buffer.
- The checkpoint's settings are the defaults, so a resumed run keeps its hyperparameters unless a flag overrides them.
- Board size, network shape and buffer size cannot be changed when resuming.
- Resuming from an older checkpoint (e.g. `best.pt`) drops the CSV rows logged after it and overwrites `latest.pt`.

### Watch and evaluate

```bash
uv run snake --checkpoint runs/<run>/best.pt --no-learn --gui --fps 25      # watch the best agent
uv run snake --checkpoint runs/<run>/best.pt --no-learn --max-episodes 100  # headless: score over 100 games
```

`--no-learn` never writes any files. It prints one line per game and a summary at the end.

### Plot

```bash
uv run python scripts/plot_run.py runs/<run>               # writes runs/<run>/plot.png
uv run python scripts/plot_run.py runs/<run> --show        # and opens it in a window
uv run python scripts/plot_run.py runs/<run> --window 200  # rolling mean over 200 games instead of 100
```

The figure has four panels, plotted against environment steps: score (with rolling mean and greedy evaluations), game length, TD loss, and mean Q-value.

### Record a GIF

```bash
uv run python scripts/record_gif.py runs/<run>/best.pt                   # best of 100 greedy games -> assets/snake.gif
uv run python scripts/record_gif.py runs/<run>/best.pt --episodes 300    # pick the best of more games
uv run python scripts/record_gif.py runs/<run>/best.pt --fps 60 --seed 3 # faster playback, different games
```

### Run directory

| File          | Contents                                                                 |
| ------------- | ------------------------------------------------------------------------ |
| `config.json` | All settings of the run                                                  |
| `metrics.csv` | One row per training game: score, length, outcome, ε, mean loss, mean Q |
| `eval.csv`    | One row per evaluation: mean and max score, mean length of 100 greedy games |
| `latest.pt`   | Most recent checkpoint (saved at every evaluation and on exit)           |
| `best.pt`     | Checkpoint with the best evaluation score so far                         |
| `replay.pt`   | Replay buffer, saved next to `latest.pt`                                 |

`best.pt` is chosen by the greedy evaluation, not by training scores. Early training scores are dragged down by ε's random moves, and the policy changes during every training game.

---

## Project structure

```
src/snake/
  __main__.py     entry point: parse flags, run
  config.py       all settings in one dataclass, CLI, checkpoint inheritance
  env.py          the game: rules, rewards, termination and truncation
  model.py        egocentric view and the Q-network
  agent.py        ε-greedy acting, Double DQN update, soft target update
  replay.py       replay buffer (preallocated ring buffer of tensors)
  runner.py       training and playing loops, evaluation, checkpoint schedule
  checkpoint.py   atomic checkpoint save and load
  metrics.py      CSV logging
  render.py       pygame window (only opened with --gui)
scripts/
  plot_run.py     training curves of a run
  record_gif.py   GIF of a trained agent's best game
tests/            game rules, egocentric view, replay buffer
```
