#!/usr/bin/env python3
"""定理 1 的直接数值证据：同一个网络，不同点集，泛函值是否稳定。

固定训练好的网络 θ，用受控的密度生成多组点集（层内浓度由宽到窄），
在每组点集上计算

    J_mean = (1/N) Σ r(z_i)²          （算术平均）
    J_vol  = Σ ω_i r(z_i)²            （体积加权，ω 由 kNN 估计）

若定理 1 成立：J_mean 随点集密度变化而漂移，J_vol 保持稳定。

不需要训练。
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case2"))
from spp_pinn.nd import MovingLayer2D, knn_quadrature_weights
from spp_pinn.model import MLP

EPS = 1e-6


def residual(model, prob, Z, chunk=20000):
    out = []
    for i in range(0, len(Z), chunk):
        Zi = torch.as_tensor(Z[i:i + chunk], dtype=torch.float32).clone().requires_grad_(True)
        u = model(Zi)
        g = torch.autograd.grad(u, Zi, torch.ones_like(u), create_graph=True,
                                retain_graph=True)[0]
        lap = torch.zeros_like(u)
        for j in range(2):
            gj = torch.autograd.grad(g[:, j:j + 1], Zi, torch.ones_like(u),
                                     create_graph=True, retain_graph=True)[0]
            lap = lap + gj[:, j:j + 1]
        b = prob.convection(Zi)
        r = (g[:, 2:3] - EPS * lap + b[:, 0:1] * g[:, 0:1] + b[:, 1:2] * g[:, 1:2]
             + prob.reaction(Zi) * u - prob.forcing(Zi).reshape(-1, 1))
        out.append(r.detach().cpu().numpy().ravel())
    return np.concatenate(out)


def sample_banded(rng, n, sigma):
    """层带内浓度受控的点集：x1 - t ~ N(0, sigma²)，其余均匀。"""
    t = rng.random(n)
    z = rng.normal(0.0, sigma, n)
    x1 = np.clip(t + z, 0.0, 1.0)
    x2 = rng.random(n)
    return np.column_stack([x1, x2, t])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/adaptive_p1_s0")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="drift_curve.json")
    a = ap.parse_args()

    prob = MovingLayer2D(eps=EPS, T=1.0)
    m = MLP(hidden=(64, 64, 64), in_dim=3, T=1.0)
    m.load_state_dict(torch.load(os.path.join(a.model, "model.pt"), map_location="cpu"))
    m.eval()
    print(f"  模型: {a.model}")

    sigmas = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 1e-3]
    rows = []
    for sg in sigmas:
        jm, jv = [], []
        for rep in range(a.reps):
            rng = np.random.default_rng(1000 + rep)
            Z = sample_banded(rng, a.n, sg)
            r = residual(m, prob, Z)
            w = knn_quadrature_weights(Z, 1.0, n_neighbors=4)
            jm.append(float(np.mean(r ** 2)))
            jv.append(float(np.sum(w * r ** 2)))
        rows.append(dict(sigma=sg, J_mean=float(np.mean(jm)), J_mean_sd=float(np.std(jm)),
                         J_vol=float(np.mean(jv)), J_vol_sd=float(np.std(jv)),
                         ratio_mean=float(np.mean(jm) / np.mean(jv))))
        x = rows[-1]
        print(f"  sigma={sg:<8g} J_mean={x['J_mean']:.4e} (sd {x['J_mean_sd']:.1e})  "
              f"J_vol={x['J_vol']:.4e} (sd {x['J_vol_sd']:.1e})  "
              f"J_mean/J_vol={x['ratio_mean']:.2f}", flush=True)
    json.dump(rows, open(os.path.join(HERE, a.out), "w"), indent=1)


if __name__ == "__main__":
    main()
