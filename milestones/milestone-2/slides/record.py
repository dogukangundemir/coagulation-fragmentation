"""Record the trained small CF-A on test maze 0 for 192 steps: c1, c2, m, s, p of every step."""
import argparse
import sys
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; R = H.parents[2]; sys.path.insert(0, str(R))
from cf.models.local_cf import CFNet
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path,
                    default=R / "runs/cfa_small/states/CF-WallAware_seed0.pt")
args = parser.parse_args()
z = np.load(R / "figures/results/mazes.npz")
x = torch.zeros(1, 3, 30, 30); x[0, 0] = torch.tensor(~z["walls"][0]).float(); s, g = z["starts"][0], z["goals"][0]; x[0, 1, s[0], s[1]] = 1; x[0, 2, g[0], g[1]] = 1
m = CFNet(hid=16, wall_aware=True, cross_kernel=True)
m.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)); m.eval()
lab = z["label"][0]; tr = []; P = {}
with torch.no_grad():
    c1, c2 = m.initial_state(x); P[0] = torch.sigmoid(m.read(x, c1, c2))[0].numpy()
    for t in range(1, 193):
        a1, a2 = c1, c2; c1, c2, mm, ss, _ = m.step(x, c1, c2); P[t] = torch.sigmoid(m.read(x, c1, c2))[0].numpy()
        tr.append([v[0].numpy().copy() for v in (a1, a2, mm, ss, c1, c2)])
assert ((P[192] >= .5) == z["cfa"][0]).all() and (z["cfa"][0] == lab).all(), "does not reproduce the saved prediction"
r, c, k = 12, 20, 0  # Zero-based path cell and channel shown on slide 10.
C1 = np.stack([tr[0][0]] + [q[4] for q in tr]); C2 = np.stack([tr[0][1]] + [q[5] for q in tr]); M_, S_ = np.stack([q[2] for q in tr]), np.stack([q[3] for q in tr])
np.savez_compressed(H / "record_maze0.npz", c1=C1, c2=C2, m=M_, s=S_, p=np.stack([P[t] for t in range(193)]), walls=z["walls"][0], label=lab, start=s, goal=g, walls4=z["walls"][4], cell=[r, c, k])
tot = C1 + 2 * C2; free = ~z["walls"][0]; print("shapes", C1.shape, M_.shape, "| largest change of the total %.2e (largest total %.2f)" % (np.abs(tot - tot[0]).max(), tot.max()))
net = np.abs(M_ - S_)[:, :, free].mean((1, 2)); print("mean |m-s| at steps", {t: float("%.3g" % net[t - 1]) for t in (1, 2, 8, 24, 48, 96, 150, 192)})
print("chosen cell c1", [round(float(C1[t, k, r, c]), 3) for t in (0, 1, 8, 24, 27, 48, 96, 192)], "M", float(tot[0, k, r, c]))
A, B = 2 * M_ / np.maximum(C1[:-1], 1e-12), S_ / np.maximum(C2[:-1], 1e-12)          # sigmoid(a), sigmoid(b)
for t in (2, 24, 96, 192):
    i = t - 1; ok = np.broadcast_to(free, C1[0].shape) & (tot[0] > 1e-3) & (C1[i] > 1e-6) & (C2[i] > 1e-6); star = tot[0] * B[i] / np.maximum(A[i] + B[i], 1e-12); e = np.abs(star - C1[i])[ok] / tot[0][ok]; print("step %d: |c1 - balance value| / M median %.2e, 95%% below %.2e, n %d" % (t, np.median(e), np.quantile(e, .95), ok.sum()))
    d = (star - C1[i])[ok] * (C1[i + 1] - C1[i])[ok]; print("   moves towards the balance value: %.4f, largest A+B/... step factor %.3f" % ((d >= -1e-9).mean(), (A[i] + B[i])[ok].max()))
