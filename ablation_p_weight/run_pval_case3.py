#!/usr/bin/env python3
"""Case 3（移动层）eps=1e-6 的消融：权重指数 p 扫描 + 2x2 因子设计。

预算与论文 Table 5 一致：n0=4096, K=50, m=500, E=8000
  -> 29,096 内点，408,000 Adam 步。

两个设计一次跑完：
  设计一（2x2 因子）：布点 {uniform, adaptive} x 加权 {p=0, p=1}
  设计二（p 扫描）  ：adaptive x p in {0, 0.5, 1, 1.5, 2}
uniform 臂额外跑 p=0.5/1.5/2，用来验证"均匀集上 p 无影响"（定理 2 的推论）。

权重定义：ω_i ∝ |V_i|^p，归一化到 Σω_i = measure。
  p=0 等价于算术平均，p=1 是体积权。

用法：
  python run_pval_case3.py --device cuda --arms adaptive      # 只跑自适应（p 扫描）
  python run_pval_case3.py --device cuda --arms uniform       # 只跑固定集
  python run_pval_case3.py --device cuda --arms both
"""
from __future__ import annotations
import argparse, json, os, platform, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "case2"))
from spp_pinn.nd import AdaptivePINNND, NDConfig

P_ADAPT = [0.0, 0.5, 1.0, 1.5, 2.0]
P_UNIF = [0.0, 0.5, 1.0, 1.5, 2.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=1e-06)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=8000)
    ap.add_argument("--n-int0", type=int, default=4096)
    ap.add_argument("--add", type=int, default=500)
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--eval-n", type=int, default=61)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--pvals", default="",
                    help="限定的 p 值，如 \"1.5,2\"；留空表示扫全部")
    ap.add_argument("--arms", default="both", choices=["adaptive", "uniform", "both"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-deterministic", action="store_true")
    ap.add_argument("--outdir", default="pval_case3")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    n_fin = a.n_int0 + a.rounds * a.add
    steps = (a.rounds + 1) * a.epochs
    n_ic, n_bc = 128 + a.rounds * 16, 64 + a.rounds * 8
    print(f"Case 3 eps={a.eps:g}  {n_fin} interior  {steps} steps  device={a.device}",
          flush=True)
    print(f"arms={a.arms}  seeds={a.seeds}", flush=True)

    only = [float(x) for x in a.pvals.split(",")] if a.pvals else None
    jobs = []
    if a.arms in ("adaptive", "both"):
        jobs += [("adaptive", p) for p in P_ADAPT if only is None or p in only]
    if a.arms in ("uniform", "both"):
        jobs += [("uniform", p) for p in P_UNIF if only is None or p in only]

    for arm, p in jobs:
        for seed in [int(s) for s in a.seeds.split(",")]:
            tag = f"{arm}_p{p:g}_s{seed}"
            d = os.path.join(a.outdir, tag)
            if os.path.exists(os.path.join(d, "result.json")):
                print(f"[跳过] {tag}", flush=True)
                continue
            t0 = time.time()
            fixed = arm == "uniform"
            cfg = NDConfig(
                problem="moving", eps=a.eps, T=1.0, hidden=(64, 64, 64),
                activation="tanh",
                n_int0=n_fin if fixed else a.n_int0,
                n_ic0=n_ic if fixed else 128,
                n_bc0=n_bc if fixed else 64,
                init_method="halton", rounds=a.rounds, epochs_per_round=a.epochs,
                add_per_round=0 if fixed else a.add,
                strategy="fixed" if fixed else "residual",
                candidate_pool=a.pool, beta=1.0,
                weighting="knn", weight_power=p, knn_neighbors=4,
                lr=2e-3, lr_schedule="cosine", lr_gamma=0.9, weight_mode="init",
                seed=seed, device=a.device, verbose=False, eval_n=a.eval_n,
                deterministic=not a.no_deterministic)
            s = AdaptivePINNND(cfg); s.run()
            last = dict(s.history[-1])
            os.makedirs(d, exist_ok=True)
            json.dump({"tag": tag, "arm": arm, "power": p, "seed": seed,
                       "eps": a.eps, "final": last, "history": s.history,
                       "w_ic": float(s.w_ic), "w_bc": float(s.w_bc),
                       "wall_s": time.time() - t0,
                       "config": {k: (list(v) if isinstance(v, tuple) else v)
                                  for k, v in vars(cfg).items()
                                  if not k.startswith("_") and not callable(v)},
                       "env": {"python": platform.python_version(),
                               "torch": torch.__version__, "device": a.device}},
                      open(os.path.join(d, "result.json"), "w"), indent=1)
            pts = {"interior": s.points.interior, "ic": s.points.ic}
            for (ax, val), arr in s.points.bc.items():
                pts[f"bc_{ax}_{val:g}"] = arr
            np.savez_compressed(os.path.join(d, "points.npz"), **pts)
            torch.save(s.model.state_dict(), os.path.join(d, "model.pt"))
            print(f"[完成] {tag:22s} rel_L2={last['rel_l2']:.4e} "
                  f"max={last['max_err']:.4e} layer={last['frac_layer']:.3f} "
                  f"({(time.time()-t0)/60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
