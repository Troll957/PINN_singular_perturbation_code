#!/usr/bin/env python3
"""重算各算例的 layer fraction。

Case 2 的原实现（基类 inside_layer）只统计了 x1<=4√ε 一个面，
对角层而言漏掉了 x2<=4√ε 那一面。这里按并集（任一面内）重算，
并与原值对比。
"""
import sys, os, glob, json
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "..", "server_data_2026-11-29", "ablation_p_weight", "results_case2_k32")
CASES = [
    ("Case 2 adaptive", "adaptive", 1e-3), ("Case 2 fixed", "uniform", 1e-3),
    ("Case 2 adaptive", "adaptive", 1e-4), ("Case 2 fixed", "uniform", 1e-4),
    ("Case 2 adaptive", "adaptive", 1e-5), ("Case 2 fixed", "uniform", 1e-5),
]

print(f"{'run':<28} {'eps':>7} {'旧(x1 only)':>12} {'新(min(x1,x2))':>15} {'差':>7}")
for label, arm, eps in CASES:
    d = os.path.join(ROOT, f"{arm}_eps{eps:g}_s0")
    pf = os.path.join(d, "points.npz")
    if not os.path.exists(pf):
        print(f"  {d}: 无 points.npz"); continue
    P = np.load(pf)["interior"]
    delta = 4 * np.sqrt(eps)
    old = np.mean(P[:, 0] <= delta)
    new = np.mean(np.minimum(P[:, 0], P[:, 1]) <= delta)
    print(f"{label:<28} {eps:>7g} {old:12.3f} {new:15.3f} {new/old:7.2f}")
