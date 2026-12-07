#!/usr/bin/env python3
"""kNN 体积估计在极端密度比下的精度。

构造一个密度已知的点集（一维高斯带状），其精确体积可算：
  在 x1 方向按 N(0, sigma^2) 分布（相对层心），则局部密度的倒数就是体积。
直接比较 kNN 估计值与邻近点间距的解析比值。
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "case2"))
from spp_pinn.nd import knn_quadrature_weights

def test(sigma, n=20000, k=4, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.random(n)
    z = rng.normal(0, sigma, n)
    x1 = np.clip(t + z, 0, 1)
    x2 = rng.random(n)
    Z = np.column_stack([x1, x2, t])
    w = knn_quadrature_weights(Z, 1.0, n_neighbors=k)
    # 解析体积：密度 rho(x1|x2,t) ∝ N(x1-t; 0, sigma^2)，故 |V| = 1/(N*rho)
    rho = np.exp(-((x1 - t) ** 2) / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))
    rho = np.maximum(rho, 1e-300)
    V_exact = 1.0 / (n * rho)
    V_exact = V_exact / V_exact.sum()          # 归一化到与 w 同样的尺度
    ratio = w / V_exact
    return (np.median(ratio), np.percentile(ratio, 5), np.percentile(ratio, 95),
            ratio.max() / max(ratio.min(), 1e-30))

print(f"{'sigma':>9} {'k':>2}  {'中位 w/V':>9} {'5%':>8} {'95%':>8} {'极差':>9}")
for k in (4, 8, 16):
    for sg in (1.0, 0.1, 0.01, 1e-3):
        med, lo, hi, rng_ = test(sg, k=k)
        print(f"{sg:>9g} {k:>2}  {med:9.2f} {lo:8.2f} {hi:8.2f} {rng_:9.1e}")
