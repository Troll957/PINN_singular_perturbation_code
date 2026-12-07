#!/usr/bin/env python3
"""kNN 体积估计的 k 扫描（Case 3，eps=1e-6）。

假设：k=4 的估计在层内噪声大，权重逐点相乘后噪声被放大；
增大 k 会降低噪声，使 p=1 的误差下降。

对每个 (k, seed) 跑一次完整预算：
  n0=4096, K=50, m=500, epochs=8000 -> 29,096 内点, 408,000 步
  strategy="residual", weighting="knn", weight_power=1
"""
from __future__ import annotations
import argparse, json, os, platform, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "case2"))
from spp_pinn.nd import AdaptivePINNND, NDConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=1e-06)
    ap.add_argument("--power", type=float, default=1.0)
    ap.add_argument("--knn", type=int, default=4)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=8000)
    ap.add_argument("--n-int0", type=int, default=4096)
    ap.add_argument("--add", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=61)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-deterministic", action="store_true")
    ap.add_argument("--outdir", default="results_k")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    n_fin = a.n_int0 + a.rounds * a.add
    steps = (a.rounds + 1) * a.epochs

    for seed in [int(s) for s in a.seeds.split(",")]:
        tag = f"k{a.knn}_p{a.power:g}_s{seed}"
        d = os.path.join(a.outdir, tag)
        if os.path.exists(os.path.join(d, "result.json")):
            print(f"[跳过] {tag}", flush=True); continue
        t0 = time.time()
        cfg = NDConfig(
            problem="moving", eps=a.eps, T=1.0, hidden=(64, 64, 64), activation="tanh",
            n_int0=a.n_int0, n_ic0=128, n_bc0=64, init_method="halton",
            rounds=a.rounds, epochs_per_round=a.epochs, add_per_round=a.add,
            strategy="residual", candidate_pool=20000, beta=1.0,
            weighting="knn", weight_power=a.power, knn_neighbors=a.knn,
            lr=2e-3, lr_schedule="cosine", lr_gamma=0.9, weight_mode="init",
            seed=seed, device=a.device, verbose=False, eval_n=a.eval_n,
            deterministic=not a.no_deterministic)
        s = AdaptivePINNND(cfg); s.run()
        last = dict(s.history[-1])
        os.makedirs(d, exist_ok=True)
        json.dump({"tag": tag, "knn": a.knn, "power": a.power, "seed": seed,
                   "eps": a.eps, "final": last, "history": s.history,
                   "w_ic": float(s.w_ic), "w_bc": float(s.w_bc),
                   "wall_s": time.time() - t0,
                   "config": {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in vars(cfg).items()
                              if not k.startswith("_") and not callable(v)}},
                  open(os.path.join(d, "result.json"), "w"), indent=1)
        pts = {"interior": s.points.interior, "ic": s.points.ic}
        for (ax, val), arr in s.points.bc.items():
            pts[f"bc_{ax}_{val:g}"] = arr
        np.savez_compressed(os.path.join(d, "points.npz"), **pts)
        torch.save(s.model.state_dict(), os.path.join(d, "model.pt"))
        print(f"[完成] {tag:16s} rel_L2={last['rel_l2']:.4e} max={last['max_err']:.4e} "
              f"layer={last['frac_layer']:.3f} ({(time.time()-t0)/60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
