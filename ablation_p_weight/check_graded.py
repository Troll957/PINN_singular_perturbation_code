#!/usr/bin/env python3
"""网格收敛检验：均匀网格 vs 层内分级网格，看 max|u_theta-u*| 是否稳定。

Case 3 的层在 x1=t。分级网格用层相对坐标 zeta=x1-t：
每个 t 上把一半点放进 |zeta| <= 4*sqrt(eps)，其余均匀铺开；
x1=t+zeta 保证落在 [0,1] 内。
"""
import sys, os, json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case2"))
from spp_pinn.nd import MovingLayer2D
from spp_pinn.model import MLP

EPS = 1e-6
SQ = np.sqrt(EPS)
DELTA = 4 * SQ


def exact(Z, prob):
    return prob.exact(Z)


def max_err(model, prob, n, mode):
    g = np.linspace(0, 1, n)
    X, Y, Tt = np.meshgrid(g, g, g, indexing="ij")
    if mode == "uniform":
        Z = np.column_stack([X.ravel(), Y.ravel(), Tt.ravel()])
    else:
        # zeta 方向分级：一半在 |zeta|<=DELTA
        t = g
        out = []
        half = n // 2
        for tj in t:
            lo, hi = -tj, 1.0 - tj
            z = np.empty(n)
            # 层内
            z[:half] = np.linspace(max(lo, -DELTA), min(hi, DELTA), half)
            # 其余两段
            rest = n - half
            left = np.linspace(lo, max(lo, -DELTA), max(1, rest // 2))
            right = np.linspace(min(hi, DELTA), hi, rest - len(left))
            z[half:] = np.concatenate([left, right])[:rest]
            for x2 in g:
                out.append(np.column_stack([tj + z, np.full(n, x2), np.full(n, tj)]))
        Z = np.vstack(out)
    err = np.empty(len(Z))
    with torch.no_grad():
        for i in range(0, len(Z), 200000):
            Zi = torch.as_tensor(Z[i:i+200000], dtype=torch.float32)
            u = model(Zi).numpy().ravel()
            err[i:i+200000] = u - exact(Z[i:i+200000], prob)
    return float(np.abs(err).max()), len(Z)


def main():
    prob = MovingLayer2D(eps=EPS, T=1.0)
    runs = sys.argv[1:] or ["results_k/k4_p1_s2", "results_k/k32_p1_s2"]
    print(f"{'model':<24} {'grid':<10} {'n':>4} {'points':>10} {'max_err':>12}")
    for r in runs:
        p = os.path.join(HERE, r, "model.pt")
        if not os.path.exists(p):
            print(f"  {r}: 无 model.pt"); continue
        m = MLP(hidden=(64, 64, 64), in_dim=3, T=1.0)
        m.load_state_dict(torch.load(p, map_location="cpu")); m.eval()
        for mode in ("uniform", "graded"):
            for n in (61, 121, 241):
                e, np_ = max_err(m, prob, n, mode)
                print(f"{os.path.basename(r):<24} {mode:<10} {n:>4} {np_:>10,} {e:>12.4e}", flush=True)


if __name__ == "__main__":
    main()
