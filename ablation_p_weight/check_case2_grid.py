#!/usr/bin/env python3
"""Case 2：网格加密下 max|u-u*| 的收敛性，以及 自适应/均匀 比值的稳定性。

层在 x1=0 与 x2=0 两面（角点加强）。分级网格把每维一半的点放进 [0, 4√ε]，
于是角点附近被充分采样。
"""
import sys, os, glob, json
import statistics as st
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "server_data_2026-11-29", "ablation_p_weight", "results_case2_k32")
sys.path.insert(0, os.path.join(HERE, "..", "case2"))
from spp_pinn.nd import CornerLayer2D
from spp_pinn.model import MLP

EPS_LIST = [1e-3, 1e-4, 1e-5]


def graded_axis(n, delta):
    half = n // 2
    a = np.linspace(0.0, delta, half)
    b = np.linspace(delta, 1.0, n - half)
    return np.concatenate([a, b[1:]])


def make_Z(n, mode, eps):
    t = np.linspace(0, 1, n)
    if mode == "uniform":
        g = np.linspace(0, 1, n); X1, X2 = np.meshgrid(g, g, indexing="ij")
    else:
        g = graded_axis(n, 4 * np.sqrt(eps)); X1, X2 = np.meshgrid(g, g, indexing="ij")
    X1f, X2f = X1.ravel(), X2.ravel()
    Z = np.empty((len(X1f) * len(t), 3))
    k = 0
    for tt in t:
        m = len(X1f)
        Z[k:k+m, 0] = X1f; Z[k:k+m, 1] = X2f; Z[k:k+m, 2] = tt
        k += m
    return Z


def max_err(model, prob, Z):
    e = np.empty(len(Z))
    with torch.no_grad():
        for i in range(0, len(Z), 200000):
            Zi = torch.as_tensor(Z[i:i+200000], dtype=torch.float32)
            e[i:i+200000] = model(Zi).numpy().ravel() - prob.exact(Z[i:i+200000])
    return float(np.abs(e).max())


def main():
    print(f"{'eps':>7} {'grid':<8} {'n':>4} | {'adaptive':>11} {'uniform':>11} {'ratio':>6}")
    for eps in EPS_LIST:
        prob = CornerLayer2D(eps=eps, T=1.0)
        for mode in ("uniform", "graded"):
            for n in (61, 121, 241):
                Z = make_Z(n, mode, eps)
                vals = {}
                for arm in ("adaptive", "uniform"):
                    fs = glob.glob(os.path.join(ROOT, f"{arm}_eps{eps:g}_s0", "model.pt"))
                    if not fs:
                        continue
                    m = MLP(hidden=(64, 64, 64), in_dim=3, T=1.0)
                    m.load_state_dict(torch.load(fs[0], map_location="cpu")); m.eval()
                    vals[arm] = max_err(m, prob, Z)
                if len(vals) == 2:
                    r = vals["uniform"] / vals["adaptive"]
                    print(f"{eps:>7g} {mode:<8} {n:>4} | {vals['adaptive']:11.4e} "
                          f"{vals['uniform']:11.4e} {r:6.2f}", flush=True)


if __name__ == "__main__":
    main()
