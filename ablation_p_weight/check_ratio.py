#!/usr/bin/env python3
"""网格加密下，p=0（纯 RAR）与 p=1（体积权）的**比值**是否稳定。

对每个种子、每个 p，在均匀/分级两种网格、三档加密下算 max|u-u*|，
然后看 p1/p0 的比值随网格如何变化。
"""
import sys, os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case2"))
from spp_pinn.nd import MovingLayer2D
from spp_pinn.model import MLP

EPS = 1e-6
DELTA = 4 * np.sqrt(EPS)


def make_Z(n, mode):
    g = np.linspace(0, 1, n)
    if mode == "uniform":
        X, Y, Tt = np.meshgrid(g, g, g, indexing="ij")
        return np.column_stack([X.ravel(), Y.ravel(), Tt.ravel()])
    out, half = [], n // 2
    for tj in g:
        lo, hi = -tj, 1.0 - tj
        z = np.empty(n)
        z[:half] = np.linspace(max(lo, -DELTA), min(hi, DELTA), half)
        rest = n - half
        left = np.linspace(lo, max(lo, -DELTA), max(1, rest // 2))
        right = np.linspace(min(hi, DELTA), hi, rest - len(left))
        z[half:] = np.concatenate([left, right])[:rest]
        for x2 in g:
            out.append(np.column_stack([tj + z, np.full(n, x2), np.full(n, tj)]))
    return np.vstack(out)


def max_err(model, prob, Z):
    e = np.empty(len(Z))
    with torch.no_grad():
        for i in range(0, len(Z), 200000):
            Zi = torch.as_tensor(Z[i:i+200000], dtype=torch.float32)
            e[i:i+200000] = model(Zi).numpy().ravel() - prob.exact(Z[i:i+200000])
    return float(np.abs(e).max())


def main():
    prob = MovingLayer2D(eps=EPS, T=1.0)
    cache = {}
    print(f"{'grid':<9} {'n':>4} | {'p=0 max' :>11} {'p=1 max':>11} {'ratio':>7}   (3 个种子的中位)")
    for mode in ("uniform", "graded"):
        for n in (61, 121, 241):
            Z = cache.setdefault((mode, n), make_Z(n, mode))
            r0, r1 = [], []
            for s in (0, 1, 2):
                for p, acc in ((0.0, r0), (1.0, r1)):
                    f = os.path.join(HERE, "results", f"adaptive_p{p:g}_s{s}", "model.pt")
                    if not os.path.exists(f):
                        continue
                    m = MLP(hidden=(64, 64, 64), in_dim=3, T=1.0)
                    m.load_state_dict(torch.load(f, map_location="cpu")); m.eval()
                    acc.append(max_err(m, prob, Z))
            if r0 and r1:
                import statistics as st
                a, b = st.median(r0), st.median(r1)
                print(f"{mode:<9} {n:>4} | {a:11.4e} {b:11.4e} {b/a:7.2f}", flush=True)


if __name__ == "__main__":
    main()
