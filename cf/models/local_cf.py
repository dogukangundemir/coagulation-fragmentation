"""CFNet — Local coagulation-fragmentation looped processor.

Reversible reaction 2 A_1 <=> A_2 with mass M = c1 + 2 c2 conserved exactly at
every step (any flux magnitudes); the optional 1/2 flux bound additionally
guarantees non-negativity of c1, c2.

Shape table
-----------
x                  (B, 3, H, W)    input channels [walkable, start, goal]
c1, c2             (B, hid, H, W)  single / paired feature amounts
M = c1 + 2 c2      (B, hid, H, W)  conserved mass
m, s               (B, hid, H, W)  merge / split fluxes
h (rate-net hidden)(B, hid, H, W)
logits             (B, H, W)       per-cell path logits

Optional global attention
-------------------------
With ``attention`` other than "none" the rate network becomes
K1 -> GELU -> h + Attention(h) -> K2. Attention only changes the rate
logits, so mass conservation and non-negativity of the reaction update
are untouched while one step can move information across the whole grid.

Update rule
-----------
``update="cf"`` is the reaction update above. ``update="residual"`` is the
control without the reaction structure: the same rate network adds its
output to the state directly, and NO conservation or positivity holds.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from cf.models.variants import ATTENTION_MODES, UPDATE_RULES

COARSE_BLOCK = 3
POSITION_BASE = 100.0


def sinusoidal_positions_2d(height, width, channels, device=None, dtype=None):
    """Fixed (height, width, channels) sinusoidal position table.

    The first channels // 2 entries encode the row index, the remaining
    ones the column index, each as sin / cos pairs with geometrically
    spaced frequencies 1 / POSITION_BASE^(k / n_freq). The base is 100
    rather than 10000 because grids are only tens of cells wide. Nothing
    here is learned or stored in the state_dict.
    """
    def axis_table(length, width_ch):
        if width_ch == 0:
            return torch.zeros(length, 0, device=device, dtype=dtype)
        n_freq = (width_ch + 1) // 2
        index = torch.arange(n_freq, device=device, dtype=torch.float32)
        freq = torch.exp(-math.log(POSITION_BASE) * index / n_freq)
        angle = torch.arange(length, device=device,
                             dtype=torch.float32)[:, None] * freq[None, :]
        table = torch.stack([angle.sin(), angle.cos()], dim=2)
        return table.reshape(length, 2 * n_freq)[:, :width_ch].to(dtype)

    row_ch = channels // 2
    rows = axis_table(height, row_ch)[:, None, :].expand(height, width, row_ch)
    cols = axis_table(width, channels - row_ch)[None, :, :].expand(
        height, width, channels - row_ch)
    return torch.cat([rows, cols], dim=2)


class GlobalAttention(nn.Module):
    """Single-head scaled dot-product self-attention over the cell grid.

    forward(h, free) returns the correction that is added to the rate
    network's hidden activations h (B, hid, H, W). `free` (B, 1, H, W) is
    1 on cells that take part and 0 elsewhere: masked cells are never
    attended to (they are removed as keys) and their output is exactly 0.

    Modes
    -----
    coarse  masked mean of h over non-overlapping 3x3 blocks (only free
            cells count; H, W are zero-padded up to a multiple of 3),
            attention over the block tokens, nearest upsampling back to
            the cell grid.
    axial   attention along every row, then along every column of the
            row-updated activations, at full resolution; both passes share
            one set of projections.
    full    attention over all H * W cells.

    Weights: query, value and output projections with bias and a key
    projection without bias (a key bias shifts every score of a query by
    the same amount and cancels in the softmax): 4 hid^2 + 3 hid entries.
    Positions are the fixed table of `sinusoidal_positions_2d`, added to
    the tokens. The output projection starts at zero, so a freshly built
    model computes exactly what the model without attention computes.
    """

    def __init__(self, hid, mode):
        super().__init__()
        if mode not in ATTENTION_MODES or mode == "none":
            raise ValueError("unknown attention mode %r (allowed: %s)"
                             % (mode, " ".join(ATTENTION_MODES[1:])))
        self.mode = mode
        self.query = nn.Linear(hid, hid)
        self.key = nn.Linear(hid, hid, bias=False)
        self.value = nn.Linear(hid, hid)
        self.out = nn.Linear(hid, hid)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _attend(self, tokens, valid):
        """tokens (..., L, hid), valid (..., L) bool -> output-projected
        attention result (..., L, hid). Sequences without any valid key
        attend uniformly instead (their output is masked by the caller)."""
        valid = valid | ~valid.any(dim=-1, keepdim=True)
        # an explicit single-head dimension keeps the fused attention kernels
        # usable for 3-D input (they need 4-D query, key and value)
        mixed = F.scaled_dot_product_attention(
            self.query(tokens).unsqueeze(-3), self.key(tokens).unsqueeze(-3),
            self.value(tokens).unsqueeze(-3),
            attn_mask=valid.unsqueeze(-2).unsqueeze(-3)).squeeze(-3)
        return self.out(mixed)

    def forward(self, h, free):
        if self.mode == "coarse":
            return self._coarse(h, free)
        tokens = h.permute(0, 2, 3, 1)                       # (B, H, W, hid)
        batch, height, width, hid = tokens.shape
        tokens = tokens + sinusoidal_positions_2d(
            height, width, hid, device=h.device, dtype=h.dtype)
        valid = free[:, 0] > 0                               # (B, H, W)
        gate = free.permute(0, 2, 3, 1)                      # (B, H, W, 1)
        if self.mode == "full":
            delta = self._attend(tokens.reshape(batch, height * width, hid),
                                 valid.reshape(batch, height * width))
            delta = delta.reshape(batch, height, width, hid) * gate
        else:                                                # axial
            along_rows = self._attend(tokens, valid) * gate
            columns = (tokens + along_rows).transpose(1, 2)  # (B, W, H, hid)
            along_cols = self._attend(columns, valid.transpose(1, 2))
            delta = along_rows + along_cols.transpose(1, 2) * gate
        return delta.permute(0, 3, 1, 2)

    def _coarse(self, h, free):
        batch, hid, height, width = h.shape
        pad_h = -height % COARSE_BLOCK
        pad_w = -width % COARSE_BLOCK
        h_pad = F.pad(h * free, (0, pad_w, 0, pad_h))
        free_pad = F.pad(free, (0, pad_w, 0, pad_h))
        area = COARSE_BLOCK * COARSE_BLOCK
        count = F.avg_pool2d(free_pad, COARSE_BLOCK) * area  # free cells / block
        blocks = F.avg_pool2d(h_pad, COARSE_BLOCK) * area / count.clamp(min=1.0)
        rows, cols = blocks.shape[-2:]
        tokens = blocks.permute(0, 2, 3, 1) + sinusoidal_positions_2d(
            rows, cols, hid, device=h.device, dtype=h.dtype)
        delta = self._attend(tokens.reshape(batch, rows * cols, hid),
                             (count > 0).reshape(batch, rows * cols))
        delta = delta.reshape(batch, rows, cols, hid).permute(0, 3, 1, 2)
        delta = delta.repeat_interleave(COARSE_BLOCK, dim=2)
        delta = delta.repeat_interleave(COARSE_BLOCK, dim=3)
        return delta[:, :, :height, :width] * free


class CFNet(nn.Module):
    """Looped coagulation-fragmentation cell network.

    attention        "none" (default), "coarse", "axial" or "full": global
                     self-attention between the two rate convolutions (see
                     GlobalAttention). With wall_aware=True walls are masked
                     out; otherwise every cell takes part. "none" builds no
                     extra weights, so its state_dict keys are unchanged.
    attention_every  apply the attention only on steps whose index satisfies
                     step_index % attention_every == 0 (default 1: every
                     step). The rollouts in forward / logits_at pass the
                     index; a direct step() call defaults to index 0.
    update           "cf" (default): the reaction update, M = c1 + 2 c2 is
                     conserved exactly and (with bound_flux) c1, c2 >= 0.
                     "residual": control for the update rule. The same rate
                     network (attention included) emits 2 * hid channels
                     that are ADDED to the state, [c1, c2] <- [c1, c2] +
                     delta, without sigmoid or flux structure. In this mode
                     mass is NOT conserved and c1, c2 may become negative;
                     fragmentation and bound_flux have no effect. Walls stay
                     at zero when wall_aware=True.
    """

    def __init__(self, in_ch=3, hid=16, fragmentation=True, bound_flux=True,
                 wall_aware=False, cross_kernel=False,
                 cross_kernel_encoder=False, damping=False,
                 attention="none", attention_every=1, update="cf"):
        super().__init__()
        if attention not in ATTENTION_MODES:
            raise ValueError("unknown attention %r (allowed: %s)"
                             % (attention, " ".join(ATTENTION_MODES)))
        if update not in UPDATE_RULES:
            raise ValueError("unknown update %r (allowed: %s)"
                             % (update, " ".join(UPDATE_RULES)))
        if int(attention_every) != attention_every or attention_every < 1:
            raise ValueError("attention_every must be a positive integer, "
                             "got %r" % (attention_every,))
        self.attention = attention
        self.attention_every = int(attention_every)
        self.update = update
        self.fragmentation = fragmentation
        self.bound_flux = bound_flux
        self.wall_aware = wall_aware
        self.cross_kernel = cross_kernel
        self.cross_kernel_encoder = cross_kernel_encoder
        self.damping = damping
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
        # created last so the random initialisation of the weights above is
        # the same with and without attention for a fixed seed
        if attention != "none":
            self.global_attention = GlobalAttention(hid, attention)

    def variant_options(self):
        """Non-default attention / update settings, for run identities.

        Empty for the default model, so identities of earlier runs do not
        change. attention_every is listed only when it has an effect.
        """
        options = {}
        if self.attention != "none":
            options["attention"] = self.attention
            if self.attention_every != 1:
                options["attention_every"] = self.attention_every
        if self.update != "cf":
            options["update"] = self.update
        return options

    def _conv3(self, conv, x, mask=True):
        """3x3 conv, optionally restricted to the 4-neighbourhood cross kernel.

        With cross_kernel=True, the two rate convolutions use only the
        centre and four axial neighbours. The encoder uses all nine
        positions unless cross_kernel_encoder is also enabled.
        """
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
        # Draw u on the generator's own device (a CPU generator works even
        # when the model lives on another device, e.g. CUDA — torch.rand with
        # device=M.device and a CPU generator would raise). Without a
        # generator, draw directly on the parameter device.
        dev = generator.device if generator is not None else M.device
        u = torch.rand(M.shape, generator=generator, device=dev, dtype=M.dtype)
        u = 0.5 * u.to(M.device)                  # u ~ U(0, 0.5)
        return (1.0 - u) * M, 0.5 * u * M         # c1, c2 (mass split, M kept)

    def rate_output(self, x, c1, c2, step_index=0):
        """Raw rate-network output (B, 2 * hid, H, W) for one step.

        h = GELU(K1([x, c1, c2])), optionally h <- h + Attention(h) on
        steps with step_index % attention_every == 0, then K2(h).
        """
        h = self._conv3(self.rate_net[0], torch.cat([x, c1, c2], dim=1))
        h = self.rate_net[1](h)
        if self.wall_aware:
            h = h * x[:, 0:1]                        # gate hidden activations by free cell
        if self.attention != "none" and step_index % self.attention_every == 0:
            free = x[:, 0:1] if self.wall_aware else torch.ones_like(x[:, 0:1])
            h = h + self.global_attention(h, free)
        return self._conv3(self.rate_net[2], h)

    def fluxes(self, x, c1, c2, step_index=0):
        # h = rate_net([x, c1, c2]); heads raw_merge | raw_split
        raw = self.rate_output(x, c1, c2, step_index)
        raw_merge, raw_split = raw.chunk(2, dim=1)
        factor = 0.5 if self.bound_flux else 1.0
        m = factor * c1 * torch.sigmoid(raw_merge)   # bounded by available mass
        s = c2 * torch.sigmoid(raw_split) if self.fragmentation else torch.zeros_like(c2)
        return m, s

    def step(self, x, c1, c2, step_index=0):
        if self.update == "residual":
            return self._residual_step(x, c1, c2, step_index)
        # m_t = (1/2)*c1*sigmoid(raw_merge)  (or c1*sigmoid if not bound_flux)
        # s_t = c2*sigmoid(raw_split)       (0 if not fragmentation)
        m, s = self.fluxes(x, c1, c2, step_index)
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

    def _residual_step(self, x, c1, c2, step_index):
        """update="residual": [c1, c2] <- [c1, c2] + g * delta.

        No conservation and no positivity. The two returned increments
        take the place of the fluxes m, s in the step tuple (they are the
        applied changes of c1 and c2, not reaction fluxes).
        """
        d1, d2 = self.rate_output(x, c1, c2, step_index).chunk(2, dim=1)
        if self.wall_aware:
            free = x[:, 0:1]
            d1, d2 = d1 * free, d2 * free
        g = 1.0
        if self.damping:
            g = torch.sigmoid(self.damp_logit)
            d1, d2 = g * d1, g * d2
        return c1 + d1, c2 + d2, d1, d2, g

    def read(self, x, c1, c2):
        logits = self.readout(torch.cat([c1, c2], dim=1)).squeeze(1)
        if self.wall_aware:
            logits = logits.masked_fill(x[:, 0] == 0, -20.0)  # walls impossible
        return logits

    def forward(self, x, T):
        # (c1, c2) = (softplus(encoder(x)), 0)                     — initial state
        c1, c2 = self.initial_state(x)
        for t in range(T):
            # (m, s) = fluxes from rate_net([x, c1, c2])
            # c1 <- c1 + (-2 m + 2 s);  c2 <- c2 + (m - s)          — reaction step
            c1, c2, _, _, _ = self.step(x, c1, c2, t)
        # logits = readout([c1, c2])                                — readout
        return self.read(x, c1, c2)

    def logits_at(self, x, Ts, record=False):
        """Read out logits after each step count in `Ts`, from ONE shared rollout.

        With record=True the returned trace holds per-step c1, c2, M, the
        APPLIED fluxes m, s (already scaled by the damping factor g) and g
        itself, plus a `residual_flux` list: sum|g*m - g*s| / sum M per step.
        The trace starts AFTER step 1: t=0 (the initial state) is not
        included; get it from `initial_state(x)`.
        """
        Ts = sorted(set(Ts))
        c1, c2 = self.initial_state(x)
        out, trace, residual = {}, self._new_trace() if record else None, []
        t = 0
        for T in Ts:
            for _ in range(T - t):
                c1, c2, m, s, g = self.step(x, c1, c2, t)
                t += 1
                if record:
                    self._record(trace, residual, c1, c2, m, s, g)
            out[T] = self.read(x, c1, c2)
        if record:
            trace["residual_flux"] = residual
            return out, trace
        return out

    @staticmethod
    def _new_trace():
        return {"c1": [], "c2": [], "M": [], "m": [], "s": [], "g": []}

    @staticmethod
    def _record(trace, residual, c1, c2, m, s, g):
        for key, val in (("c1", c1), ("c2", c2), ("m", m), ("s", s)):
            trace[key].append(val.detach().cpu())
        M = c1 + 2.0 * c2
        trace["M"].append(M.detach().cpu())
        trace["g"].append(float(g.detach()) if torch.is_tensor(g) else float(g))
        M_total = M.sum().item()
        # all-wall grid: total mass is zero, residual is 0.0 by convention
        residual.append((m - s).abs().sum().item() / M_total
                        if M_total > 0.0 else 0.0)
