#!/usr/bin/env python3
"""用 k_nn=32 的模型重画 Case 3（eps=1e-6）的图。

版式完全沿用 paper_figs/fig_case3_panels.py + paper_style：
  figsize=(2.6, 2.4), pcolormesh(rasterized=True), vmin/vmax = 数据幅值,
  cmap=RdBu_r, figure.dpi=300, savefig.bbox=tight
"""
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case2"))
sys.path.insert(0, os.path.join(HERE, "..", "paper_figs"))
import paper_style as st
from spp_pinn.nd import MovingLayer2D
from spp_pinn.model import MLP

EPS = 1e-6
RUN = os.path.join(HERE, "results_case3_k32", "adaptive_eps1e-06_s0")
OUT = os.path.join(HERE, "case3_figs")
os.makedirs(OUT, exist_ok=True)

TIMES = [0.25, 0.5, 0.75]
TAGS = ["t025", "t050", "t075"]

prob = MovingLayer2D(eps=EPS, T=1.0)
model = MLP(hidden=(64, 64, 64), in_dim=3, T=1.0)
model.load_state_dict(torch.load(os.path.join(RUN, "model.pt"), map_location="cpu"))
model.eval()
pts = np.load(os.path.join(RUN, "points.npz"))["interior"]

n = 161
g = np.linspace(0, 1, n)
X, Y = np.meshgrid(g, g, indexing="ij")
UE, UP = [], []
for tt in TIMES:
    Z = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, tt)])
    parts = []
    for i in range(0, len(Z), 200000):
        with torch.no_grad():
            parts.append(model(torch.as_tensor(Z[i:i + 200000],
                                                dtype=torch.float32)).numpy().ravel())
    UP.append(np.concatenate(parts).reshape(n, n))
    UE.append(prob.exact(Z).reshape(n, n))
UE, UP = np.array(UE), np.array(UP)
amp = float(max(np.abs(UE).max(), np.abs(UP).max()))
print(f"  amp = {amp:.4f}")

for k, (t, tag) in enumerate(zip(TIMES, TAGS)):
    for name, U in (("exact", UE[k]), ("pred", UP[k])):
        ttl = rf"Exact solution, $t={t}$" if name == "exact" else rf"PINN, $t={t}$"
        fig, ax = plt.subplots(figsize=(2.6, 2.4))
        im = ax.pcolormesh(X, Y, U, cmap="RdBu_r", shading="auto",
                           rasterized=True, vmin=-amp, vmax=amp)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$")
        ax.set_title(ttl, fontsize=8, pad=4)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cb.ax.tick_params(labelsize=6, length=2, width=0.5)
        fig.tight_layout(pad=0.2)
        st.save(fig, f"{OUT}/case3_{name}_{tag}.pdf")

    m = np.abs(pts[:, 2] - t) < 0.02
    fig, ax = plt.subplots(figsize=(2.6, 2.4))
    st.density_scatter(ax, pts[m, 0], pts[m, 1], fig=fig, label=r"points per bin")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$")
    ax.set_title(rf"Points, $t={t}$", fontsize=8, pad=4)
    fig.tight_layout(pad=0.2)
    st.save(fig, f"{OUT}/case3_pts_{tag}.pdf")

print("  ✓ 9 张图已生成（300 dpi）")
