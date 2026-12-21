# Coagulation–Fragmentation Architecture (CF-A) for 30×30 Hard Mazes: Technical Explanation

This document explains the **CF-A** (`CFNet`) architecture, its join-and-split dynamics, its exact parameter budget, its training and evaluation protocol on 30×30 hard mazes, and its comparison against the **WONN** (`MazeWinfreeNet`) baseline. Every equation, tensor shape, parameter count, and implementation detail below is taken directly from the source code.

---

## 1. The Task

### Problem Statement

Given a 30×30 grid maze containing walls, walkable corridors, a single start cell $S$, and a single goal cell $G$, the model must predict which cells belong to the reference walkable path from $S$ to $G$.

### Dataset Format

The benchmark is the 30×30 Maze-hard dataset (`maze-30x30-hard-1k`), organized into `train` and `test` splits (`cf/data/maze_hard.py`):

- Each row in `train.csv` and `test.csv` stores a `source`, a `question` string, an `answer` string, and a numeric `rating`.
- Both `question` and `answer` are 900-character row-major ASCII strings representing a 30×30 grid over the five-character alphabet `#`, space (` `), `S`, `G`, and `o`:
  - `#`: wall
  - ` ` (space): free (walkable) cell
  - `S`: start cell (exactly one per maze)
  - `G`: goal cell (exactly one per maze)
  - `o`: interior path cell (appears only in `answer`, never in `question`)
- **Non-perfect grids:** Unlike perfect (tree-structured) mazes that have a unique simple route between any two cells, Maze-hard grids can be **non-perfect**: several tied routes of equal length may connect $S$ to $G$, and free cells may touch at corners only (`cf/data/maze_hard.py`). Dataset validation (`validate_maze_hard`) checks that every reference label is a single simple 4-neighbour path from $S$ to $G$ lying entirely on free cells, with $S$ and $G$ each having exactly one label neighbour.

### Input Channels and Output

**CF-A (`cf/data/maze_hard.py`, `MazeHardDataset`):**

- **Input tensor** $x \in \{0, 1\}^{3 \times 30 \times 30}$ (`float32`), constructed by `maze_hard_to_channels`:
  - Channel 0 — **walkable mask:** $1.0$ on free cells (including $S$ and $G$), $0.0$ on walls (`#`).
  - Channel 1 — **start one-hot:** $1.0$ at $S$, $0.0$ elsewhere.
  - Channel 2 — **goal one-hot:** $1.0$ at $G$, $0.0$ elsewhere.
- **Target tensor** $y \in \{0, 1\}^{30 \times 30}$ (`float32`): $1.0$ on every cell labeled `o`, `S`, or `G` in `answer`, and $0.0$ elsewhere.
- **Model output:** per-cell path logits of shape $(B, 30, 30)$. Applying the logistic sigmoid $\sigma(\cdot)$ gives per-cell path probabilities in $(0, 1)$, thresholded at $0.5$ to obtain a binary predicted mask $\hat{y} \in \{0, 1\}^{30 \times 30}$.
- `MazeHardDataset` optionally supports 8-fold dihedral symmetry augmentation (`augment=True`, applying a uniformly random rotation in $\{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$ and optional horizontal flip consistently to $x$ and $y$), while keeping `augment=False` on validation and test splits so predictions stay aligned with stored wall, start, and goal metadata.

**WONN (`baselines/WONN/maze/data.py`, `MazeDataset`):**

- Loads flattened `[N, 900]` arrays (`all__inputs.npy`, `all__labels.npy`) and reshapes them to $(30, 30)$ integer grids.
- **Input:** 4-class integer tokens (`0 = wall`, `1 = free`, `2 = start`, `3 = goal`).
- **Output / target:** 5-class integer tokens per cell (`0 = wall`, `1 = free`, `2 = start`, `3 = goal`, `4 = path`, with unmapped values set to `IGNORE_INDEX = -100`).

### Dataset Splits

| Model | Train mazes | Validation mazes | Test mazes | Split construction |
| --- | ---: | ---: | ---: | --- |
| **CF-A** | 900 | 100 | 1,000 | `make_maze_hard_splits` partitions `train.csv` into disjoint 900-train / 100-val subsets via a seeded random permutation; `test.csv` is held out as the 1,000-maze test set (`cf/data/maze_hard.py`, `figures/cfa_architecture/README.md`). |
| **WONN** | 1,000 | — | 1,000 | `build_datasets` loads the official `train` and `test` splits directly with no validation split carved out (`baselines/WONN/maze/data.py`). |

---

## 2. Single and Paired Features

### Why This Method

CF-A was chosen for three design reasons, before any result on these mazes existed:

1. **The state cannot blow up.** The total amount in each cell is fixed once at the start, and both kinds of features stay non-negative. This holds for any number of steps. It does not prove that the model settles on a correct answer.
2. **Decisions can be revised.** Two features can join, and a pair can split again when the surrounding cells change. The idea is that the model can commit to a path and still correct it.
3. **One small step is repeated.** The same few weights are used at every step, so the model is small and can run for more steps at test time than in training.

Section 9 shows separately what the results support.

### Plain-English Analogy

Picture a box of small single Lego bricks on every open square of the maze.

- A **single feature** ($A_1$, amount $c_1$) is one single brick.
- A **paired feature** ($A_2$, amount $c_2$) is one double brick made by snapping **two** single bricks together.
- **Coagulation** (also called **merging**) is snapping two single bricks into one double brick.
- **Fragmentation** (also called **splitting**) is pulling one double brick apart back into two single bricks.

No matter how many times bricks snap together or come apart inside a square, **the total amount of plastic on that square never changes**: one double brick always accounts for two single bricks.

In CF-A, each cell holds continuous real-valued amounts (concentrations) of single features $c_1 \ge 0$ and paired features $c_2 \ge 0$, replicated across `hid` independent channels (for example, 16 or 104 separate "colours" of bricks that do not mix their plastic with one another).

![Single features, paired features, merge/split updates, and mass conservation](../figures/cfa_architecture/fig1_single_paired.png)

### Reaction and Discrete-Time Equations

The reversible join-and-split rule at each grid cell $(r, c)$ and channel $k \in \{1, \dots, \text{hid}\}$ is:

$$2 A_1 \rightleftharpoons A_2$$

At step $t$, denote the local single feature and paired feature concentrations by $c_1^{(t)}$ and $c_2^{(t)}$. A neural rate network (described in Section 3) produces two unconstrained real numbers per cell and channel, $\text{raw\_merge}_t$ and $\text{raw\_split}_t$, which are turned into non-negative **merge flux** $m_t$ and **split flux** $s_t$ (`cf/models/local_cf.py`):

$$m_t = \alpha \, c_1^{(t)} \, \sigma(\text{raw\_merge}_t), \qquad \alpha = \begin{cases} \tfrac{1}{2} & \text{if } \texttt{bound\_flux=True} \text{ (default)} \\ 1 & \text{if } \texttt{bound\_flux=False} \end{cases}$$

$$s_t = \begin{cases} c_2^{(t)} \, \sigma(\text{raw\_split}_t) & \text{if } \texttt{fragmentation=True} \text{ (default)} \\ 0 & \text{if } \texttt{fragmentation=False} \end{cases}$$

where $\sigma(z) = (1 + e^{-z})^{-1}$ is the logistic sigmoid. If optional scalar damping is enabled (`damping=True`), both fluxes are scaled by a single learned scalar $g = \sigma(\text{damp\_logit}) \in (0, 1)$ before updating the state (otherwise $g = 1$):

$$\tilde{m}_t = g \, m_t, \qquad \tilde{s}_t = g \, s_t.$$

The discrete reaction update advances concentrations from step $t$ to step $t + 1$ as:

$$c_1^{(t+1)} = c_1^{(t)} - 2 \tilde{m}_t + 2 \tilde{s}_t$$

$$c_2^{(t+1)} = c_2^{(t)} + \tilde{m}_t - \tilde{s}_t$$

Count the bricks: every unit of merge flux $\tilde{m}_t$ consumes $2$ units of single features and creates $1$ unit of paired features; every unit of split flux $\tilde{s}_t$ consumes $1$ unit of paired features and returns $2$ units of single features.

### Algebraic Proof of Exact Mass Conservation

Define the local mass in cell $(r, c)$ and channel $k$ at step $t$ as:

$$M^{(t)} = c_1^{(t)} + 2 c_2^{(t)}.$$

Substituting the update equations at step $t + 1$:

$$\begin{aligned} M^{(t+1)} &= c_1^{(t+1)} + 2 c_2^{(t+1)} \\ &= \bigl(c_1^{(t)} - 2 \tilde{m}_t + 2 \tilde{s}_t\bigr) + 2\bigl(c_2^{(t)} + \tilde{m}_t - \tilde{s}_t\bigr) \\ &= c_1^{(t)} + 2 c_2^{(t)} + (-2 \tilde{m}_t + 2 \tilde{m}_t) + (2 \tilde{s}_t - 2 \tilde{s}_t) \\ &= c_1^{(t)} + 2 c_2^{(t)} = M^{(t)}. \end{aligned}$$

Two properties follow immediately:

1. **Exact conservation for arbitrary fluxes:** The cancellation $-2\tilde{m}_t + 2\tilde{m}_t = 0$ and $2\tilde{s}_t - 2\tilde{s}_t = 0$ is an algebraic identity. Mass $M = c_1 + 2 c_2$ is conserved **per cell and per channel** at every step (up to floating-point rounding in the implementation), regardless of the magnitudes of $\tilde{m}_t$ and $\tilde{s}_t$, and whether or not flux bounding, fragmentation, or damping is enabled.
2. **Guaranteed non-negativity and boundedness (with `bound_flux=True`):** Starting from $c_1^{(0)} \ge 0$ and $c_2^{(0)} = 0$, suppose $c_1^{(t)} \ge 0$ and $c_2^{(t)} \ge 0$. Because $\sigma(\cdot) \in (0, 1)$, $\alpha = \tfrac{1}{2}$, and $g \in (0, 1]$, we have $0 \le \tilde{m}_t \le \tfrac{1}{2} c_1^{(t)}$ and $0 \le \tilde{s}_t \le c_2^{(t)}$. Therefore:
   $$c_1^{(t+1)} = c_1^{(t)} - 2\tilde{m}_t + 2\tilde{s}_t \ge c_1^{(t)} - 2\Bigl(\tfrac{1}{2} c_1^{(t)}\Bigr) + 0 = 0,$$
   $$c_2^{(t+1)} = c_2^{(t)} + \tilde{m}_t - \tilde{s}_t \ge c_2^{(t)} + 0 - c_2^{(t)} = 0.$$
   By induction, for all $t \ge 0$, concentrations remain non-negative and trapped in the invariant interval $0 \le c_1^{(t)} \le M$ and $0 \le c_2^{(t)} \le M / 2$. Because $c_1^{(t)} = M - 2 c_2^{(t)}$, the state in each cell and channel can never blow up even when unrolled for hundreds of steps.

**Worked numerical check (matching the figure above):** If a cell begins a step with $c_1 = 6.0$ and $c_2 = 1.0$, its mass is $M = 6.0 + 2(1.0) = 8.0$. With $\tilde{m} = 1.0$ and $\tilde{s} = 0.5$:
- $c_1' = 6.0 - 2(1.0) + 2(0.5) = 5.0$,
- $c_2' = 1.0 + 1.0 - 0.5 = 1.5$,
- $M' = 5.0 + 2(1.5) = 8.0$.

---

## 3. CF-A Architecture Step by Step

CF-A (`CFNet` in `cf/models/local_cf.py`) is a **looped (weight-tied) local processor**: it encodes the maze once into an initial single feature field, repeats one shared reaction step $T$ times, and decodes the final concentrations into per-cell path logits.

![End-to-end CF-A architecture from 30x30 maze input to predicted path](../figures/cfa_architecture/fig2_architecture.png)

### Stage-by-Stage Pipeline

Let $B$ be the batch size, `in_ch = 3`, grid size $(H, W) = (30, 30)$, and channel width `hid` (16 or 104). In the CF-A configuration used for Maze-hard (`figures/cfa_architecture/README.md`), `fragmentation=True`, `bound_flux=True`, `wall_aware=True`, `cross_kernel=True`, `cross_kernel_encoder=False`, and `damping=False`.

1. **Encoder and Initial State (`initial_state`):**
   - A $3 \times 3$ convolution (`self.encoder = nn.Conv2d(3, hid, 3, padding=1)`) maps $x$ to `hid` channels. Because `cross_kernel_encoder=False`, the encoder keeps all 9 weights of its $3 \times 3$ kernel.
   - `F.softplus` converts the encoder output to strictly positive initial mass $M$.
   - When `wall_aware=True`, $M$ is multiplied by the walkable channel $x_{:, 0:1}$, setting $M = 0$ on every wall cell.
   - Deterministically (`stochastic=False`, used in `forward` and `logits_at`), all initial mass starts as single features and paired features start at zero:
     $$c_1^{(0)} = M, \qquad c_2^{(0)} = 0.$$
   - (An optional `stochastic=True` mode draws $u \sim U(0, 0.5)$ per entry and sets $c_1^{(0)} = (1 - u) M$, $c_2^{(0)} = \tfrac{1}{2} u M$, keeping the exact same conserved mass $M$.)

2. **Rate Network (`fluxes`):**
   - Concatenates the static input $x$ and current concentrations along the channel dimension: $[x, c_1, c_2]$ of shape $(B, 3 + 2\cdot\text{hid}, 30, 30)$.
   - Applies a two-layer convolutional network with `GELU` nonlinearity:
     - `rate_net[0]`: `Conv2d(3 + 2*hid, hid, 3, padding=1)`
     - `rate_net[1]`: `GELU()`
     - If `wall_aware=True`, the hidden activation $h$ is multiplied by $x_{:, 0:1}$, zeroing out all hidden units on wall cells before the second convolution.
     - `rate_net[2]`: `Conv2d(hid, 2*hid, 3, padding=1)`
   - **4-neighbour cross-kernel mask (`cross_kernel=True`):** Both $3 \times 3$ convolutions in `rate_net` are executed through `_conv3`, which multiplies each filter's $3 \times 3$ weight tensor elementwise by the fixed binary buffer
     $$\text{kernel\_mask} = \begin{pmatrix} 0 & 1 & 0 \\ 1 & 1 & 1 \\ 0 & 1 & 0 \end{pmatrix}.$$
     Each convolution therefore reads only the cell itself and its 4 orthogonal neighbours (north, south, east, west), never diagonally across corners.
   - The $2\cdot\text{hid}$ output channels are split into `raw_merge` and `raw_split` (each `hid` channels), and converted to bounded fluxes $m = \tfrac{1}{2} c_1 \sigma(\text{raw\_merge})$ and $s = c_2 \sigma(\text{raw\_split})$.

3. **Reaction Step (`step`):**
   - Applies optional scalar damping $g$ (for `damping=False`, $g = 1$).
   - Updates $c_1 \leftarrow c_1 - 2m + 2s$ and $c_2 \leftarrow c_2 + m - s$.

4. **Repeated Shared Step (`forward` and `logits_at`):**
   - The exact same `rate_net` weights are reused for all $T$ iterations (`for _ in range(T): c1, c2, _, _, _ = self.step(x, c1, c2)`).
   - Because the step is shared across time and mass-bounded, a model trained with $T_{\text{train}} = 96$ steps can be unrolled to a larger $T^*$ at test time (e.g., $T^* = 192$) without changing any parameters.
   - `logits_at(x, Ts, record=False)` evaluates multiple step counts `Ts` in a single rollout and can optionally record the per-step **residual flux** $\sum |m - s| / \sum M$ (with $0.0$ if total mass is zero) to track how close the system is to equilibrium (`cf/models/local_cf.py`, `cf/train/loop.py`).

5. **Readout (`read`):**
   - Concatenates the final concentrations $[c_1^{(T)}, c_2^{(T)}]$ of shape $(B, 2\cdot\text{hid}, 30, 30)$.
   - Applies a pointwise $1 \times 1$ convolution (`self.readout = nn.Conv2d(2*hid, 1, 1)`) and squeezes the channel axis to produce `logits` of shape $(B, 30, 30)$.
   - When `wall_aware=True`, logits on wall cells ($x_{:, 0} = 0$) are replaced by `-20.0`, making walls impossible to classify as path ($\sigma(-20.0) \approx 2 \times 10^{-9} \ll 0.5$).

### Wall Handling Summary (`wall_aware=True`)

Walls are enforced cleanly in three places inside `CFNet`:

1. **Initialization (`initial_state`):** $M \leftarrow M \cdot x_{:, 0:1}$, so walls begin with $c_1 = c_2 = 0$ and (because $m \propto c_1$, $s \propto c_2$) remain identically zero at every step.
2. **Rate-network hidden layer (`fluxes`):** $h \leftarrow h \cdot x_{:, 0:1}$, preventing signals from leaking through wall cells between `rate_net[0]` and `rate_net[2]`.
3. **Readout (`read`):** `logits.masked_fill(x[:, 0] == 0, -20.0)`, guaranteeing wall cells never cross the $0.5$ probability threshold.

### Nothing Moves Between Cells: Neighbours Only Set the Rates

A defining feature of CF-A is the separation between **local state conservation** and **spatial communication**:

- **Zero mass transport:** Single features and paired features never leave their cell. Every cell's total mass $M_{r,c,k} = c_{1,r,c,k} + 2 c_{2,r,c,k}$ is fixed for all $t \ge 0$ right after the encoder runs.
- **Rate-only coupling:** Neighbouring cells influence cell $(r, c)$ exclusively through `rate_net`, which adjusts the local merge and split speeds (`raw_merge`, `raw_split`).
- **Two-hop receptive field per step:** Each cross-masked convolution sees 1 orthogonal step (4 direct neighbours). Stacking `rate_net[0]` and `rate_net[2]` with wall gating on the intermediate activation $h$ means a single step sees along 4-connected free-cell routes of length up to 2 (including a diagonal cell only when a shared orthogonal neighbour is free; a wall blocks the route). Across $T$ steps, information can therefore propagate up to $2T$ corridor steps—which is why solving long winding 30×30 corridors requires many iterations of the shared step.

![One CF-A step up close: two stacked cross-shaped layers and information reach along a corridor](../figures/cfa_architecture/fig3_one_step_neighbours.png)

### Tensor Shapes for a 30×30 Maze

| Tensor | General shape | `hid = 16` | `hid = 104` | Description |
| --- | --- | --- | --- | --- |
| `x` | `(B, 3, 30, 30)` | `(B, 3, 30, 30)` | `(B, 3, 30, 30)` | Input channels `[walkable, start, goal]` |
| `M`, `c1`, `c2` | `(B, hid, 30, 30)` | `(B, 16, 30, 30)` | `(B, 104, 30, 30)` | Conserved mass, single and paired features |
| `[x, c1, c2]` | `(B, 3 + 2*hid, 30, 30)` | `(B, 35, 30, 30)` | `(B, 211, 30, 30)` | Input to `rate_net[0]` |
| `h` | `(B, hid, 30, 30)` | `(B, 16, 30, 30)` | `(B, 104, 30, 30)` | Wall-gated `GELU` hidden state in `rate_net` |
| `raw` | `(B, 2*hid, 30, 30)` | `(B, 32, 30, 30)` | `(B, 208, 30, 30)` | Output of `rate_net[2]` before `.chunk(2, dim=1)` |
| `raw_merge`, `raw_split`, `m`, `s` | `(B, hid, 30, 30)` | `(B, 16, 30, 30)` | `(B, 104, 30, 30)` | Raw rate logits and applied merge/split fluxes |
| `[c1, c2]` | `(B, 2*hid, 30, 30)` | `(B, 32, 30, 30)` | `(B, 208, 30, 30)` | Input to 1×1 `readout` |
| `logits` | `(B, 30, 30)` | `(B, 30, 30)` | `(B, 30, 30)` | Per-cell path logits after `.squeeze(1)` |

---

## 4. Code Walk-Through

Below are seven short excerpts copied verbatim from the CF codebase, followed by line-by-line explanations.

### Snippet 1 — Model Layers and Cross-Kernel Mask (`cf/models/local_cf.py`, lines 39–50)

```python
        self.encoder = nn.Conv2d(in_ch, hid, 3, padding=1)
        self.rate_net = nn.Sequential(
            nn.Conv2d(in_ch + 2 * hid, hid, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hid, 2 * hid, 3, padding=1),
        )
        self.readout = nn.Conv2d(2 * hid, 1, 1)
        if damping:
            self.damp_logit = nn.Parameter(torch.zeros(()))
        if cross_kernel:
            self.register_buffer("kernel_mask",
                                 torch.tensor([[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]]))
```

- **Line 39:** Defines the $3 \times 3$ encoder mapping the 3 input channels to `hid` channels, preserving the $30 \times 30$ spatial grid (`padding=1`).
- **Lines 40–44:** Defines the two-layer rate network: a $3 \times 3$ conv from `in_ch + 2 * hid` concatenated channels to `hid`, a `GELU` activation, and a second $3 \times 3$ conv outputting `2 * hid` raw rate channels (half merge, half split).
- **Line 45:** Defines the pointwise $1 \times 1$ readout mapping the `2 * hid` concentration channels `(c1, c2)` to a single logit per cell.
- **Lines 46–47:** Optionally creates one scalar learnable parameter `damp_logit` (initialized to 0, so $\sigma(0) = 0.5$) when `damping=True`.
- **Lines 48–50:** When `cross_kernel=True`, registers the fixed $3 \times 3$ plus-shaped binary mask as a non-trainable buffer (`register_buffer`, so it moves to GPU with the model and is saved in state dicts, but is not in `model.parameters()`).

### Snippet 2 — Masked Convolution and State Initialization (`cf/models/local_cf.py`, lines 64–76)

```python
        if not (self.cross_kernel and mask):
            return conv(x)
        w = conv.weight * self.kernel_mask.unsqueeze(0).unsqueeze(0)
        return F.conv2d(x, w, conv.bias, padding=1)

    def initial_state(self, x, stochastic=False, generator=None):
        # c1(0) = softplus(encoder(x)); c2(0) = 0
        M = F.softplus(self._conv3(self.encoder, x,
                                   mask=self.cross_kernel_encoder))
        if self.wall_aware:
            M = M * x[:, 0:1]                       # no mass inside walls
        if not stochastic:
            return M, torch.zeros_like(M)
```

- **Lines 64–65 (inside `_conv3`):** If `cross_kernel` is off or this particular convolution is unmasked (`mask=False`), runs standard `conv(x)`.
- **Lines 66–67:** Broadcasts the $3 \times 3$ `kernel_mask` across `(out_ch, in_ch)` via `.unsqueeze(0).unsqueeze(0)`, zeroes the four corner weights of `conv.weight`, and executes `F.conv2d` with the masked weights and original bias.
- **Lines 69–72:** Starts `initial_state`: runs `self.encoder` through `_conv3` with `mask=self.cross_kernel_encoder` (default `False`, so the encoder keeps its full $3 \times 3$ kernel) and applies `F.softplus` so initial mass $M$ is strictly positive.
- **Lines 73–74:** When `wall_aware=True`, multiplies $M$ by channel 0 (`walkable`), setting mass to zero inside every wall cell.
- **Lines 75–76:** For deterministic rollouts, returns $c_1^{(0)} = M$ and $c_2^{(0)} = 0$.

### Snippet 3 — Computing Bounded Merge and Split Fluxes (`cf/models/local_cf.py`, lines 86–97)

```python
    def fluxes(self, x, c1, c2):
        # h = rate_net([x, c1, c2]); heads raw_merge | raw_split
        h = self._conv3(self.rate_net[0], torch.cat([x, c1, c2], dim=1))
        h = self.rate_net[1](h)
        if self.wall_aware:
            h = h * x[:, 0:1]                        # gate hidden activations by free cell
        raw = self._conv3(self.rate_net[2], h)
        raw_merge, raw_split = raw.chunk(2, dim=1)
        factor = 0.5 if self.bound_flux else 1.0
        m = factor * c1 * torch.sigmoid(raw_merge)   # bounded by available mass
        s = c2 * torch.sigmoid(raw_split) if self.fragmentation else torch.zeros_like(c2)
        return m, s
```

- **Line 86–88:** Concatenates `[x, c1, c2]` along channel dimension `dim=1` and applies the first cross-masked $3 \times 3$ conv `rate_net[0]` (`mask=True` by default).
- **Line 89:** Applies `GELU` (`rate_net[1]`).
- **Lines 90–91:** If `wall_aware=True`, zeroes hidden activations on walls so no message can pass through a wall cell into the second convolution.
- **Line 92:** Applies the second cross-masked $3 \times 3$ conv `rate_net[2]`.
- **Line 93:** Splits the `2 * hid` output channels into two `hid`-channel tensors: `raw_merge` and `raw_split`.
- **Line 94–95:** Sets `factor = 0.5` when `bound_flux=True` (ensuring $2m \le c_1$) and computes the merge flux $m = \text{factor} \cdot c_1 \cdot \sigma(\text{raw\_merge})$.
- **Line 96–97:** Computes the split flux $s = c_2 \cdot \sigma(\text{raw\_split})$ (or zeros if `fragmentation=False`) and returns `(m, s)`.

### Snippet 4 — Damping and Mass-Conserving Reaction Update (`cf/models/local_cf.py`, lines 102–115)

```python
        m, s = self.fluxes(x, c1, c2)
        # g: damping factor, 1 unless damping (g = sigmoid(damp_logit)).
        # The fluxes are scaled by g BEFORE the state update, so the returned
        # m, s are the APPLIED fluxes the state actually changed by.
        g = 1.0
        if self.damping:
            g = torch.sigmoid(self.damp_logit)
            m = g * m
            s = g * s
        # c1 <- c1 + (-2 m + 2 s)  (m, s = applied fluxes)
        c1 = c1 + (-2.0 * m + 2.0 * s)
        # c2 <- c2 + (m - s)
        c2 = c2 + (m - s)
        return c1, c2, m, s, g
```

- **Line 102 (inside `step`):** Obtains raw fluxes `(m, s)` from `self.fluxes(x, c1, c2)`.
- **Lines 106–110:** Defaults damping to `g = 1.0`; if `self.damping` is enabled, computes $g = \sigma(\text{damp\_logit})$ and scales both `m` and `s` before applying the update.
- **Lines 111–112:** Updates single feature concentration: $c_1 \leftarrow c_1 - 2m + 2s$.
- **Lines 113–114:** Updates paired feature concentration: $c_2 \leftarrow c_2 + m - s$, conserving $c_1 + 2 c_2$ identically.
- **Line 115:** Returns the updated states together with the applied fluxes `(m, s)` and damping scalar `g` (used by `logits_at` when `record=True`).

### Snippet 5 — Readout and Shared Recurrent Rollout (`cf/models/local_cf.py`, lines 117–131)

```python
    def read(self, x, c1, c2):
        logits = self.readout(torch.cat([c1, c2], dim=1)).squeeze(1)
        if self.wall_aware:
            logits = logits.masked_fill(x[:, 0] == 0, -20.0)  # walls impossible
        return logits

    def forward(self, x, T):
        # (c1, c2) = (softplus(encoder(x)), 0)                     — initial state
        c1, c2 = self.initial_state(x)
        for _ in range(T):
            # (m, s) = fluxes from rate_net([x, c1, c2])
            # c1 <- c1 + (-2 m + 2 s);  c2 <- c2 + (m - s)          — reaction step
            c1, c2, _, _, _ = self.step(x, c1, c2)
        # logits = readout([c1, c2])                                — readout
        return self.read(x, c1, c2)
```

- **Lines 117–118:** Concatenates final `(c1, c2)`, applies the $1 \times 1$ `readout` convolution, and removes the singleton channel axis to return `(B, H, W)` logits.
- **Lines 119–121:** When `wall_aware=True`, overwrites every wall cell's logit with `-20.0` before returning.
- **Lines 123–125:** `forward(x, T)` initializes `(c1, c2)` deterministically from `x`.
- **Lines 126–129:** Loops `self.step(x, c1, c2)` exactly `T` times using the same shared weights, discarding diagnostic flux outputs.
- **Lines 130–131:** Projects the final `(c1, c2)` state to per-cell logits via `self.read`.

### Snippet 6 — Single Training Step (`cf/train/loop.py`, lines 174–181)

```python
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = F.binary_cross_entropy_with_logits(model(xb, T=T), yb, pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip_norm"])
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(xb)
```

- **Line 174:** Moves the minibatch of inputs `xb` and binary path masks `yb` onto the active device.
- **Line 175:** Runs the full $T$-step rollout `model(xb, T=T)` and computes per-cell weighted binary cross-entropy loss over all $30 \times 30$ cells with positive-class weight `pw`.
- **Lines 176–177:** Clears previous gradients and backpropagates through all $T$ reaction steps.
- **Line 178:** Clips the global L2 gradient norm across all parameters to `hp["grad_clip_norm"]` (`1.0`).
- **Lines 179–180:** Performs one Adam update (`opt.step()`) and advances the cosine learning-rate scheduler **per step** (`sched.step()`).
- **Line 181:** Accumulates the sample-weighted training loss for epoch-level logging.

### Snippet 7 — Per-Maze Evaluation Metrics (`cf/eval/metrics.py`, lines 55–68)

```python
    wall_hits = int((pred & ~free).sum())
    path = trace_path(pred, start, goal)
    single_path = path is not None and len(path) == int(pred.sum())
    strict = wall_hits == 0 and single_path and len(path) == int(gt.sum())
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    return dict(
        strict=int(strict),
        exact=int((pred == gt).all()),
        iou=tp / max(tp + fp + fn, 1),
        precision=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
        covers_path=int(fn == 0 and wall_hits == 0),
```

- **Line 55 (inside `evaluate_mask`):** Counts predicted positive cells that illegally fall on walls.
- **Lines 56–57:** Calls `trace_path` to walk deterministically from `start` to `goal` along 4-connected predicted cells without branching or cycles, and checks that every predicted cell lies on that single traced path (`len(path) == int(pred.sum())`, ruling out islands or spurs).
- **Line 58:** Sets `strict = True` iff there are zero wall hits, the prediction is one simple $S \to G$ path, and its length equals the ground-truth path length `int(gt.sum())`.
- **Lines 59–61:** Computes cell-level true positives (`tp`), false positives (`fp`), and false negatives (`fn`).
- **Lines 62–68:** Returns per-maze `strict` (valid path), `exact` (board match across all 900 cells), `iou`, `precision`, `recall`, and `covers_path` (all ground-truth path cells predicted with zero wall hits).

---

## 5. Parameter Count, Layer by Layer

In `CFNet` (`cf/models/local_cf.py`, lines 39–50) with `in_ch = 3`, `cross_kernel = True`, `cross_kernel_encoder = False`, and `damping = False`:

- A standard 2D convolution `nn.Conv2d(C_in, C_out, k)` with `bias=True` stores $C_{\text{out}} \cdot C_{\text{in}} \cdot k^2$ weights plus $C_{\text{out}}$ biases.
- When cross-masked with `kernel_mask` (5 ones and 4 zeros in the $3 \times 3$ kernel), each filter has $5$ active weights and $4$ masked-out corner weights; all $C_{\text{out}}$ biases remain active.
- `kernel_mask` itself is registered via `register_buffer` (not `nn.Parameter`), so it contributes $0$ parameters. `GELU` contributes $0$ parameters.

### Closed-Form Derivation for Channel Width $H = \text{hid}$

- **`encoder` (`Conv2d(3, H, 3)`, unmasked):**
  - Weights: $H \times 3 \times 9 = 27H$, Biases: $H$ $\implies$ Total $= 28H$, Effective $= 28H$, Masked $= 0$.
- **`rate_net[0]` (`Conv2d(3 + 2H, H, 3)`, cross-masked):**
  - Stored weights: $H(2H + 3) \times 9 = 18H^2 + 27H$, Biases: $H$ $\implies$ Stored $= 18H^2 + 28H$.
  - Effective weights: $H(2H + 3) \times 5 = 10H^2 + 15H$, Biases: $H$ $\implies$ Effective $= 10H^2 + 16H$.
  - Masked weights: $H(2H + 3) \times 4 = 8H^2 + 12H$.
- **`rate_net[1]` (`GELU`):** $0$.
- **`rate_net[2]` (`Conv2d(H, 2H, 3)`, cross-masked):**
  - Stored weights: $2H \times H \times 9 = 18H^2$, Biases: $2H$ $\implies$ Stored $= 18H^2 + 2H$.
  - Effective weights: $2H \times H \times 5 = 10H^2$, Biases: $2H$ $\implies$ Effective $= 10H^2 + 2H$.
  - Masked weights: $2H \times H \times 4 = 8H^2$.
- **`readout` (`Conv2d(2H, 1, 1)`, unmasked):**
  - Weights: $1 \times 2H \times 1 = 2H$, Biases: $1$ $\implies$ Total $= 2H + 1$, Effective $= 2H + 1$, Masked $= 0$.

Summing across all layers:

$$\text{Total stored} = 36H^2 + 60H + 1, \qquad \text{Effective} = 20H^2 + 48H + 1, \qquad \text{Masked} = 16H^2 + 12H.$$

### Exact Breakdown for `hid = 16`

With `in_ch = 3`, `in_ch + 2*hid = 35`, and `2*hid = 32`:

| Layer | Shape `(C_in -> C_out, k)` | Masking | Stored weights + bias = Total | Effective weights + bias = Effective | Masked weights |
| --- | --- | --- | ---: | ---: | ---: |
| `encoder` | `3 -> 16, 3×3` | Full (9/9) | $432 + 16 = 448$ | $432 + 16 = 448$ | $0$ |
| `rate_net[0]` | `35 -> 16, 3×3` | Cross (5/9) | $5{,}040 + 16 = 5{,}056$ | $2{,}800 + 16 = 2{,}816$ | $2{,}240$ |
| `rate_net[1]` | `GELU` | — | $0$ | $0$ | $0$ |
| `rate_net[2]` | `16 -> 32, 3×3` | Cross (5/9) | $4{,}608 + 32 = 4{,}640$ | $2{,}560 + 32 = 2{,}592$ | $2{,}048$ |
| `readout` | `32 -> 1, 1×1` | Full (1/1) | $32 + 1 = 33$ | $32 + 1 = 33$ | $0$ |
| **Total** | | | **10,177** | **5,889** | **4,288** |

Check: $36(16^2) + 60(16) + 1 = 9{,}216 + 960 + 1 = 10{,}177$; $20(16^2) + 48(16) + 1 = 5{,}120 + 768 + 1 = 5{,}889$; $5{,}889 + 4{,}288 = 10{,}177$.

![Layer-by-layer parameter breakdown for hid=16 showing active and masked weights](../figures/cfa_architecture/fig4_parameters.png)

### Exact Breakdown for `hid = 104`

With `in_ch = 3`, `in_ch + 2*hid = 211`, and `2*hid = 208`:

| Layer | Shape `(C_in -> C_out, k)` | Masking | Stored weights + bias = Total | Effective weights + bias = Effective | Masked weights |
| --- | --- | --- | ---: | ---: | ---: |
| `encoder` | `3 -> 104, 3×3` | Full (9/9) | $2{,}808 + 104 = 2{,}912$ | $2{,}808 + 104 = 2{,}912$ | $0$ |
| `rate_net[0]` | `211 -> 104, 3×3` | Cross (5/9) | $197{,}496 + 104 = 197{,}600$ | $109{,}720 + 104 = 109{,}824$ | $87{,}776$ |
| `rate_net[1]` | `GELU` | — | $0$ | $0$ | $0$ |
| `rate_net[2]` | `104 -> 208, 3×3` | Cross (5/9) | $194{,}688 + 208 = 194{,}896$ | $108{,}160 + 208 = 108{,}368$ | $86{,}528$ |
| `readout` | `208 -> 1, 1×1` | Full (1/1) | $208 + 1 = 209$ | $208 + 1 = 209$ | $0$ |
| **Total** | | | **395,617** | **221,313** | **174,304** |

Check: $36(104^2) + 60(104) + 1 = 389{,}376 + 6{,}240 + 1 = 395{,}617$; $20(104^2) + 48(104) + 1 = 216{,}320 + 4{,}992 + 1 = 221{,}313$; $221{,}313 + 174{,}304 = 395{,}617$.

### Why Masked Weights Do Not Count

PyTorch's `nn.Conv2d` stores a dense $3 \times 3$ weight tensor, so a naive parameter count includes all 9 entries per filter. In `_conv3` (`cf/models/local_cf.py`, lines 66–67), however, every forward pass computes:

```python
w = conv.weight * self.kernel_mask.unsqueeze(0).unsqueeze(0)
return F.conv2d(x, w, conv.bias, padding=1)
```

Because the four diagonal entries of `kernel_mask` are exact zeros:

1. **Zero forward contribution:** Every diagonal weight is multiplied by `0.0` before convolution and can never influence any activation or prediction.
2. **Zero gradient and zero training:** By the chain rule, $\partial \mathcal{L} / \partial W_{o,i,u,v} = (\partial \mathcal{L} / \partial w_{o,i,u,v}) \cdot \text{kernel\_mask}_{u,v} = 0$ identically at every corner $(u, v)$. Under `Adam` without weight decay (`cf/train/loop.py`, line 105), those entries never receive a nonzero gradient and never train.

The true capacity of the model is therefore the **effective** parameter count (`5,889` for `hid = 16`; `221,313` for `hid = 104`).

---

## 6. Training

Training utilities live in `cf/train/loop.py` (`train_model`, `evaluate_model`, `sweep_model`), and the Maze-hard CF-A run configuration (`T_train = 96`, 9,000 epochs, `T* = 192` for `hid = 16`) is documented in `figures/cfa_architecture/README.md`.

### Loss Function

Per-cell weighted binary cross-entropy with logits (`F.binary_cross_entropy_with_logits`) computed across all $30 \times 30 = 900$ cells (`cf/train/loop.py`, lines 32–33, 95–97, 175):

$$\mathcal{L}(\hat{z}, y) = \frac{1}{B \cdot 900} \sum_{b=1}^{B} \sum_{r,c} \Bigl[ - w_+ \, y_{b,r,c} \log \sigma(\hat{z}_{b,r,c}) - (1 - y_{b,r,c}) \log\bigl(1 - \sigma(\hat{z}_{b,r,c})\bigr) \Bigr],$$

where `pos_weight` $w_+$ defaults to the inverse class-balance ratio computed from the training split's label density $p = \text{mean}(y_{\text{train}})$:

$$w_+ = \frac{1 - p}{p} = \frac{\text{neg}}{\text{pos}}.$$

Because path cells occupy only a small fraction of the $30 \times 30$ grid, this weighting prevents the trivial all-zero prediction from dominating the loss.

### Optimizer, Learning-Rate Schedule, Batch Size, and Gradient Clipping

- **Optimizer:** `Adam` with initial learning rate `lr = 1e-3` (`cf/train/loop.py`, lines 30, 105).
- **Learning-rate schedule:** `CosineAnnealingLR(opt, T_max = epochs * len(loader))`, stepped **once per minibatch** (`sched.step()` inside the batch loop, lines 109, 180), decaying the learning rate smoothly from `1e-3` to `0` over all planned gradient steps. Even if a wall-clock time budget stops a run early, `T_max` remains fixed to the full planned step count so the schedule is never compressed.
- **Gradient clipping:** Global L2 gradient norm clipped at `1.0` via `clip_grad_norm_(model.parameters(), 1.0)` before every optimizer step (`cf/train/loop.py`, lines 30, 178).
- **Batch size and epochs:** `batch_size = 32` with shuffled DataLoader (`cf/train/loop.py`, lines 31, 104). While `cf/train/loop.py`'s `HYPERPARAMS` default holds `epochs = 40` and `T_train_recurrent = 8` for earlier experiments, the Maze-hard CF-A configuration runs **`T_train = 96`** steps per forward pass for **9,000 epochs** (`figures/cfa_architecture/README.md`).
- **Deterministic resumption:** `train_model` optionally saves end-of-epoch checkpoints containing model, optimizer, scheduler, and DataLoader RNG states along with a `run_id` and configuration `fingerprint` to prevent accidentally resuming a mismatched run.

### Model Selection

After every completed epoch, `train_model` evaluates the model on the 100-maze validation split `val_ds` at the training step count $T$ (`evaluate_model(model, val_ds, T, assert_strict_equals_exact=False)` for Maze-hard). Checkpoints are ranked lexicographically by:

$$(\text{val\_strict},\; \text{val\_iou}),$$

i.e., highest validation valid-path rate (`strict`), with ties broken by highest validation IoU (`cf/train/loop.py`, lines 35, 194–197). When training finishes, `model.load_state_dict(best_state)` restores the best validation checkpoint.

### Choosing the Test Step Count $T^*$ on Validation Only

Because `CFNet` reuses one shared step, the trained checkpoint can be unrolled to any horizon $T$ at inference time. `sweep_model(model, d, Ts)` (`cf/train/loop.py`, lines 236–261) evaluates a set of candidate step counts `Ts` efficiently from **one shared rollout per batch** via `model.logits_at(xb, Ts)` (`cf/models/local_cf.py`, lines 133–156), reading out logits and scoring `evaluate_mask` at each $T \in \text{Ts}$.

To prevent test-set leakage, this $T$-sweep is executed on the **100-maze validation split only** to pick the test-time step count $T^*$ (for the `hid = 16` CF-A model, $T^* = 192$ was selected on validation mazes; `figures/cfa_architecture/README.md`). The held-out 1,000-maze test split is then evaluated at that validation-selected $T^*$.

---

## 7. Metrics

All metrics are computed per maze in `evaluate_mask` (`cf/eval/metrics.py`, lines 50–72) on the thresholded binary prediction $\hat{y}_{r,c} = \mathbb{I}[\sigma(\hat{z}_{r,c}) \ge 0.5]$ against the binary ground-truth path mask $y_{r,c} = \mathbb{I}[\text{gt}_{r,c}]$ and wall mask $w_{r,c} \in \{0, 1\}$ (`free = (wall == 0)`), and then averaged across all mazes in the split by `summarize`.

Define cell-level counts over the $30 \times 30$ grid:

$$\text{TP} = \sum_{r,c} \mathbb{I}[\hat{y}_{r,c} = 1 \land y_{r,c} = 1], \qquad \text{FP} = \sum_{r,c} \mathbb{I}[\hat{y}_{r,c} = 1 \land y_{r,c} = 0],$$

$$\text{FN} = \sum_{r,c} \mathbb{I}[\hat{y}_{r,c} = 0 \land y_{r,c} = 1], \qquad \text{wall\_hits} = \sum_{r,c} \mathbb{I}[\hat{y}_{r,c} = 1 \land w_{r,c} = 1].$$

### Formulas

1. **Board match (`exact`):**
   $$\text{exact} = \mathbb{I}\!\left[\forall (r, c),\; \hat{y}_{r,c} = y_{r,c}\right] \in \{0, 1\}.$$
   Scores $1$ if and only if every single one of the 900 cells matches the reference label mask. This matches WONN's board accuracy and is the directly comparable headline metric on Maze-hard (`cf/eval/metrics.py`, lines 8–10).

2. **Valid path (`strict`):**
   `trace_path(pred, start, goal)` (`cf/eval/metrics.py`, lines 32–47) requires $\hat{y}_S = 1$, $\hat{y}_G = 1$, $S \ne G$, and walks deterministically from $S$ to $G$ along 4-neighbours of predicted cells. At every intermediate cell it demands **exactly one** unvisited 4-neighbour (rejecting any dead end or branch), guards against cycles (`len(path) <= pred.sum()`), and requires $G$ to have **exactly one** predicted 4-neighbour (so $G$ is a true endpoint). Define
   $$\text{single\_path} = \bigl(\text{path} \ne \text{None}\bigr) \land \Bigl(|\text{path}| = \sum_{r,c} \hat{y}_{r,c}\Bigr),$$
   which also rules out disconnected islands or extra cells off the path. Then:
   $$\text{strict} = \mathbb{I}\!\left[\text{wall\_hits} = 0 \;\land\; \text{single\_path} \;\land\; |\text{path}| = \sum_{r,c} y_{r,c}\right] \in \{0, 1\}.$$
   In words, `strict = 1` iff the predicted cells avoid all walls, form one simple 4-connected $S \to G$ path with no extra pixels, and match the length of the label path.

3. **Intersection over Union (`iou`):**
   $$\text{IoU} = \frac{\text{TP}}{\max(\text{TP} + \text{FP} + \text{FN},\; 1)}.$$

4. **Recall (`recall`):**
   $$\text{Recall} = \frac{\text{TP}}{\max(\text{TP} + \text{FN},\; 1)}.$$

(`evaluate_mask` also records `precision` $= \text{TP} / \max(\text{TP} + \text{FP}, 1)$, `covers_path` $= \mathbb{I}[\text{FN} = 0 \land \text{wall\_hits} = 0]$, `wall_hits`, `extra_cells` $= \text{FP}$, and `missed_cells` $= \text{FN}$.)

### Why Board Match and Valid Path Differ

On **perfect** mazes, there is a unique simple path from $S$ to $G$, so any valid simple path of that length must coincide with the label cell-for-cell (`strict == exact`; `cf/eval/metrics.py`, line 12).

On **Maze-hard**, however, mazes can be **non-perfect** and admit **several tied routes of equal length** between $S$ and $G$ (`cf/data/maze_hard.py`, lines 3–7; `cf/eval/metrics.py`, lines 12–15). Each dataset example stores only one route as its reference label $y$. Consequently:

- A prediction that traces a **different, equally short, valid wall-free path** from $S$ to $G$ scores **`strict = 1`** (it genuinely solves the maze) yet **`exact = 0`** (it disagrees cell-wise with the reference label).
- Conversely, because every valid Maze-hard label is itself a wall-free simple $S \to G$ path, `exact = 1` implies `strict = 1`, so $\text{exact} \le \text{strict}$ always holds on valid mazes.

This is why `evaluate_model` disables the perfect-maze assertion (`assert_strict_equals_exact=False`) on Maze-hard (`cf/train/loop.py`, lines 53–56).

---

## 8. WONN: The Baseline

### Oscillators and Phases in Simple Words

WONN (`MazeWinfreeNet` in `baselines/WONN/maze/wnet.py` and `WinfreeOscillatoryLayer` in `baselines/WONN/maze/wlayer.py`) models each cell of the $30 \times 30$ maze as a bank of `ch` coupled oscillators (`ch = 128` in `baselines/WONN/maze/run_train_maze.sh`, default `256` in `wnet.py`).

- Think of each oscillator as a clock hand pointing at an angle $\theta \in [-\pi, \pi]$, called its **phase**.
- Each oscillator also has a **natural frequency** $\omega$—how fast its clock hand wants to rotate on its own. In `MazeInputEmbedding`, $\omega$ is looked up directly from a learned table of 4 token templates (`wall`, `free`, `start`, `goal`), giving $\omega$ of shape $(B, \text{ch}, 30, 30)$.
- Phases start near zero with small random jitter: $\theta^{(0)} = \text{wrap}(0.1 \cdot \varepsilon)$ where $\varepsilon \sim \mathcal{N}(0, I)$ (`wnet.py`, line 329).
- At every step, each oscillator broadcasts an **influence** signal $\sin(\theta)$ to the rest of the grid through a global attention coupling layer, producing an incoming **field**. How strongly an oscillator responds to that field depends on its current **sensitivity** $\cos(\theta)$. Repeating this update $T$ times lets oscillators synchronize into phase patterns that a convolutional decoder maps to 5-class cell predictions.

In the Maze-hard configuration (`wnet.py`, lines 12–14; `run_train_maze.sh`, lines 8–10, 33–58), WONN uses `L = 1` oscillatory layer (so the multi-layer transitions `ThetaUpdate` and `OmegaUpdate` are inactive `nn.Identity()`), `group_size = 1`, `T = 24` steps in training (`T = 25` in the official evaluation script, `run_eval_maze.sh`), `ch = 128`, `heads = 8`, `gamma = 0.1`, `norm = gn` (GroupNorm with 8 groups via `pick_gn_groups`), `coupling = attn` (with rotary position embeddings, `rope=True`), and `output_ksize = 3`.

### Update Equation as Implemented in Code

Define angle wrapping to $[-\pi, \pi]$ as $\text{wrap}(\theta) = \operatorname{atan2}(\sin\theta, \cos\theta)$. At each step $t = 0, \dots, T-1$ (`baselines/WONN/maze/wlayer.py`):

$$\theta^{(t)} \leftarrow \text{wrap}\bigl(\theta^{(t)}\bigr),$$

$$\text{sensitivity}_t = \cos\bigl(\theta^{(t)}\bigr), \qquad \text{influence}_t = \sin\bigl(\theta^{(t)}\bigr),$$

$$\text{field}_t = \operatorname{ReLU}\!\Bigl(\operatorname{GroupNorm}\!\bigl(\operatorname{StandardAttention}(\text{influence}_t)\bigr)\Bigr),$$

$$\Delta \theta_t = \omega + \text{sensitivity}_t \odot \text{field}_t,$$

$$\theta^{(t+1)} = \text{wrap}\!\bigl(\theta^{(t)} + \gamma \, \Delta \theta_t\bigr),$$

where $\gamma = 0.1$ is a fixed (non-trainable, `requires_grad=False`) scalar step size (`wnet.py`, line 220). An interaction energy diagnostic `energy_int = influence * field` is also computed at each step (and summed with a minus sign if `return_es=True`).

After $T$ steps, `self.decoder` (`ThetaEmbedding(ch)` $\to$ `Conv2d(ch, 2*ch, 1)` $\to$ `BatchNorm2d` $\to$ `ReLU` $\to$ `Conv2d(2*ch, ch, 3, padding=1)` $\to$ `BatchNorm2d`) and `self.out = Conv2d(ch, 5, 1)` produce 5-class logits per cell, permuted to $(B, 30, 30, 5)$ (`wnet.py`, lines 236–281, 370–371).

### Exact Code Snippets from WONN

#### Snippet W1 — One Winfree Step (`baselines/WONN/maze/wlayer.py`, lines 74–85)

```python
    def winfree_step(self, theta: torch.Tensor, omega: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        theta = self.wrap_pm_pi(theta)

        sensitivity = torch.cos(theta)
        influence = torch.sin(theta)

        field = self.coupling(influence)
        dtheta = omega + sensitivity * field

        energy_int = influence * field

        return dtheta, energy_int
```

#### Snippet W2 — Iterative Phase Rollout (`baselines/WONN/maze/wlayer.py`, lines 105–116)

```python
        for _ in range(int(T)):
            dtheta, energy_int = self.winfree_step(theta=theta, omega=omega)

            theta = self.wrap_pm_pi(theta + gamma * dtheta)

            if return_thetas:
                thetas.append(theta)

            if return_es:
                es.append((-energy_int).reshape(theta.shape[0], -1).sum(dim=-1))

        return theta, thetas, es
```

### CF-A vs WONN Comparison

| Property | CF-A (`CFNet`) | WONN (`MazeWinfreeNet`) |
| --- | --- | --- |
| **State** | Non-negative real single feature and paired feature concentrations $(c_1, c_2) \in \mathbb{R}_{\ge 0}^{2 \times \text{hid} \times 30 \times 30}$, initialized deterministically as $c_1^{(0)} = \text{softplus}(\text{encoder}(x))$ (zero on walls), $c_2^{(0)} = 0$. | Oscillator phases $\theta \in [-\pi, \pi]^{\text{ch} \times 30 \times 30}$ initialized with random noise $\text{wrap}(0.1\,\mathcal{N}(0, I))$, driven by static learned per-token frequencies $\omega \in \mathbb{R}^{\text{ch} \times 30 \times 30}$. |
| **Conserved quantity** | Exact per-cell, per-channel mass $M = c_1 + 2 c_2$ is invariant at every step; with `bound_flux=True`, $c_1 \in [0, M]$ and $c_2 \in [0, M/2]$. | None (phases stay wrapped on $[-\pi, \pi]$; an interaction energy term `influence * field` is logged optionally when `return_es=True`, not conserved). |
| **Neighbour interaction** | Strictly local: two stacked 4-neighbour cross-masked $3 \times 3$ convolutions (with wall gating in between) set merge/split rates; no mass crosses cell borders (receptive field $\le 2$ free-cell hops per step). | Global: `StandardAttention` (8 heads with RoPE, followed by GroupNorm and ReLU) couples all cells across the grid every step (`coupling='attn'`). |
| **Loss** | Binary cross-entropy with logits (`BCEWithLogits`) over all 900 cells, positive-class weighted by `pos_weight = (1 - density) / density` of the train labels. | 5-class per-cell target (`wall`, `free`, `start`, `goal`, `path`; `IGNORE_INDEX = -100`) configured with class weights `w_wall=1.0`, `w_free=5.0`, `w_start=2.0`, `w_goal=2.0`, `w_path=5.0` (`run_train_maze.sh`, `data.py`). |
| **Output** | 1 logit per cell, shape $(B, 30, 30)$, wall logits clamped to `-20.0`, sigmoid thresholded at `0.5` for binary path mask. | 5 class logits per cell (`wall`, `free`, `start`, `goal`, `path`), shape $(B, 30, 30, 5)$, produced by a `ThetaEmbedding` + 2-conv decoder and $1 \times 1$ output head. |

---

## 9. Results

All runs use one seed (seed 0), so there is no seed spread and small differences should not be over-read. Every model is planned for 9,000 epochs and is scored on the same 1,000 Maze-hard test mazes. The comparable number is **board match**: all 900 cells correct.

### Main Comparison

![Board match of each model at two sizes](../figures/results/fig1_accuracy.png)

| Model | Stored parameters | Effective parameters | Epochs | Board match, one run per maze | Board match, 32 runs with energy vote |
| --- | ---: | ---: | ---: | ---: | ---: |
| CF-A, `hid = 16` | 10,177 | 5,889 | 9,000 | **0.478** ($T^* = 192$) | not applicable (deterministic) |
| Small WONN, `ch = 20`, 2 heads | 10,085 | 10,085 | 9,000 | **0.000** | **0.000** (both votes) |
| Big WONN, `ch = 128`, 8 heads | 396,293 | 396,293 | 9,000 | **0.636** | **0.666** (final energy), 0.643 (path sum) |
| Big CF-A, `hid = 104` | 395,617 | 221,313 | 9,000 | **0.529** ($T^* = 128$) | not applicable (deterministic) |
| WONN as published | about 396,000 | about 396,000 | 9,000 | 0.762 | 0.801 |

The published WONN numbers are from Dai and Song, "Winfree Oscillatory Neural Network", NeurIPS 2026, [arXiv:2605.20922](https://arxiv.org/abs/2605.20922), Tables 3 and 14.

At about 10,000 stored parameters, CF-A solves 47.8 % of the test boards exactly and small WONN solves none. Big WONN is more accurate than the small CF-A, with about 39 times as many stored parameters. Big CF-A, with about as many stored parameters as big WONN, solves 52.9 % (one seed, $T^* = 128$ chosen on the validation mazes): more than the small CF-A, less than big WONN.

![Stored parameters against board match](../figures/results/fig3_size_accuracy.png)

### CF-A (`hid = 16`) by Number of Steps

![CF-A accuracy by number of test steps](../figures/results/fig4_steps.png)

| Steps $T$ | Validation valid path (100 mazes) | Test board match | Test valid path | Test IoU | Test recall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 0.220 | 0.226 | 0.233 | 0.861 | 0.961 |
| 64 | 0.400 | 0.338 | 0.357 | 0.890 | 0.968 |
| 96 (training) | 0.560 | 0.429 | 0.474 | 0.903 | 0.958 |
| 128 | 0.610 | 0.458 | 0.513 | 0.905 | 0.950 |
| **192 (chosen)** | **0.650** | **0.478** | **0.542** | **0.902** | **0.938** |
| 256 | 0.630 | 0.484 | 0.549 | 0.893 | 0.927 |

Running the trained model for twice its training steps raises board match from 0.429 to 0.478 with the same weights. $T = 256$ is slightly better on the test set, but it is not the reported result, because the step count was chosen on validation mazes only. The selected checkpoint is from epoch index 8,035. Predictions never hit a wall, which the wall mask guarantees by construction.

### Learning Curves

![Learning curves of CF-A and big WONN](../figures/results/fig2_learning_curves.png)

The left panel is the small CF-A (`hid = 16`) at $T = 96$. The right panel is big WONN with its moving-average weights at $T = 24$. The metrics, mazes and model sizes differ, so compare the shapes, not the heights, and do not read the panels as a test of learning speed. CF-A stays low and unsteady for about 6,000 epochs and then improves. Big WONN improves early and then flattens; its board match still drops sharply at single measurements (0.18 to 0.636 in the second half of training). There is no curve for small WONN, because its early training log is incomplete.

### Predictions on the Same Mazes

![Predictions of small CF-A, big WONN and small WONN on three test mazes](../figures/results/fig5_same_mazes.png)

The rows are the first test maze that both CF-A and big WONN solve, the first that only CF-A solves, and the first that only big WONN solves. In test maze 0, big WONN marks 4 wrong cells and misses 3 of 112 path cells. In test maze 4, CF-A marks 2 wrong cells and misses 1 of 116. Small WONN misses between 107 and 112 path cells in each of the three mazes.

### Small WONN in Detail

With one run per maze, small WONN reaches wall accuracy 1.000, path precision 0.443, path recall 0.046, and path F1 0.083: it marks only a few path cells. Voting over 32 runs does not help: board match stays 0.000, with path recall 0.043 (final energy) and 0.044 (path sum). Its hyperparameters were **not re-tuned** for the small size, so this result describes the official recipe scaled down, not the best possible WONN with 10,000 parameters.

### Limits of the Comparison

- **Training data:** CF-A trains on 900 mazes and keeps 100 for validation. WONN trains on all 1,000.
- **Checkpoint:** CF-A uses the best validation epoch. WONN uses the exponential-moving-average weights after the last epoch.
- **Randomness:** CF-A is deterministic at test time. WONN starts from random phases, so repeated runs differ slightly.
- **Steps:** one CF-A step is local and one WONN step is global, so step counts are not comparable between the two models.
- **Gap to the paper:** our big WONN is below the published result. It uses the official model and loss settings with seed 0 instead of 137; training was stopped and resumed, and gradient checkpointing was used to save memory. The cause of the gap is not established.
