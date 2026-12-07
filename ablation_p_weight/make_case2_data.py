#!/usr/bin/env python3
"""跑 Case 2 的 eps=1e-5 自适应臂（k=32），并按 paper_figs 需要的格式存 npz。

输出 data/case2_eps1e-5_k32.npz，键与 paper_figs/data/case2_eps1e-5.npz 一致。
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case2"))
from spp_pinn.nd import AdaptivePINNND, NDConfig, CornerLayer2D

TIMES = np.array([0.0, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--knn", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=8000)
    ap.add_argument("--n-int0", type=int, default=4096)
    ap.add_argument("--add", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=61)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="data/case2_eps1e-5_k32.npz")
    a = ap.parse_args()

    tag = f"case2_eps{a.eps:g}_k{a.knn}"
    out = os.path.join(HERE, a.out)
    if os.path.exists(out):
        print(f"  [跳过] {out} 已存在"); return
    os.makedirs(os.path.dirname(out), exist_ok=True)

    t0 = time.time()
    cfg = NDConfig(problem="corner2d", eps=a.eps, T=1.0, hidden=(64, 64, 64),
                   activation="tanh", n_int0=a.n_int0, n_ic0=128, n_bc0=64,
                   init_method="halton", rounds=a.rounds,
                   epochs_per_round=a.epochs, add_per_round=a.add,
                   strategy="residual", candidate_pool=20000, beta=1.0,
                   weighting="knn", knn_neighbors=a.knn, lr=2e-3,
                   lr_schedule="cosine", lr_gamma=0.9, weight_mode="init",
                   seed=0, device=a.device, verbose=False, eval_n=a.eval_n)
    s = AdaptivePINNND(cfg); s.run()

    torch.save(s.model.state_dict(), out.replace(".npz", "_model.pt"))
    np.savez_compressed(out.replace(".npz", "_points.npz"),
                        pts_int=s.points.interior, pts_ic=s.points.ic,
                        pts_bc=np.concatenate(list(s.points.bc.values()), 0))
    print("  [训练完成] 模型与点集已存", flush=True)

    prob = CornerLayer2D(eps=a.eps, T=1.0)
    g = np.linspace(0, 1, 161)
    X, Y = np.meshgrid(g, g, indexing="ij")
    UE, UP = [], []
    for tt in TIMES:
        Z = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, tt)])
        UE.append(prob.exact(Z).reshape(161, 161))
        parts = []
        for i in range(0, len(Z), 200000):
            with torch.no_grad():
                parts.append(s.model(torch.as_tensor(Z[i:i+200000], dtype=torch.float32,
                                                      device=cfg.device)).cpu().numpy().ravel())
        UP.append(np.concatenate(parts).reshape(161, 161))
    h = s.history
    np.savez_compressed(
        out, grid=g, times=TIMES, ue=np.array(UE), up=np.array(UP),
        pts_int=s.points.interior, pts_ic=s.points.ic,
        pts_bc=np.concatenate(list(s.points.bc.values()), axis=0),
        rel_l2=np.array([x["rel_l2"] for x in h]),
        max_err=np.array([x["max_err"] for x in h]),
        frac_layer=np.array([x["frac_layer"] for x in h]),
        eps=np.array([a.eps]), case=np.array(["case2"]),
        wall=np.array([time.time() - t0]))
    torch.save(s.model.state_dict(), out.replace(".npz", "_model.pt"))
    f = h[-1]
    print(f"  [完成] {tag}: rel_L2={f['rel_l2']:.4e} max={f['max_err']:.4e} "
          f"({(time.time()-t0)/60:.0f} min) -> {out}", flush=True)


if __name__ == "__main__":
    main()
