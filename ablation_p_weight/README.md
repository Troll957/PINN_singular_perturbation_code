# 补充实验：邻域数、层占比与评价网格

本目录存放论文第 3 章用到的补充实验脚本与结果记录。

求解器在 `../case2/spp_pinn/`，脚本通过相对路径导入，无需额外安装。

## 脚本

| 脚本 | 作用 | 输出 |
|---|---|---|
| `run_k_sweep.py` | 近邻数 $k_{\mathrm{nn}}\in\{4,\dots,128\}$ 的敏感性，Case 3，3 种子 | `results_k/` |
| `run_case2_k32.py` | Case 2 主表在 $k_{\mathrm{nn}}=32$ 下重跑（3 个 $\varepsilon$ × 2 臂） | `results_case2_k32/` |
| `run_case3_k32.py` | Case 3 主表在 $k_{\mathrm{nn}}=32$ 下重跑（4 个 $\varepsilon$ × 2 臂） | `results_case3_k32/` |
| `check_graded.py` | 单模型在均匀/层内分级网格上的最大误差，$n=61,121,241$ | 终端表 |
| `check_case2_grid.py` | 同上，用于 Case 2 的两个入流面 | 终端表 |
| `recompute_frac.py` | 从已保存的配点集重算层带占比 | 终端表 |
| `make_case2_data.py` | 跑 Case 2 的 $\varepsilon=10^{-5}$ 自适应臂并保存场量，供 `../paper_figs/fig_case2_panels.py` 出图 | `data/*.npz` |
| `make_case3_figs.py` | 由 `results_k/` 的模型生成 Case 3 的场量图 | `case3_figs/` |
| `check_knn.py` | 检查 kNN 体积估计与精确 Voronoi 体积的偏差 | 终端表 |
| `measure_drift.py` | 定理 1 的数值证据：固定网络、改变点集，看算术平均与体积加权的泛函值 | `drift.json` |

## 预算

`run_case2_k32.py` 与 `run_case3_k32.py` 与论文主表一致：

| 参数 | 值 |
|---|---|
| n_int0 / add / rounds | 4096 / 500 / 50 |
| epochs_per_round | 8000 |
| 最终内点 | 29,096 |
| 总步数 | 408,000 |
| 网络 | (64,64,64) tanh，Adam，lr=2e-3，cosine |

`run_k_sweep.py` 另加 `--knn` 参数控制近邻数。

## 结果记录

`results_k/`、`results_case2_k32/`、`results_case3_k32/` 下每次运行一个目录，含

```
result.json   配置 + 逐轮 history + 标定的 w_ic/w_bc
points.npz    最终配点集
model.pt      网络权重（未纳入版本控制，可由脚本重新生成）
```

网络权重不在仓库里：`.gitignore` 排除了 `*.pt`。要重画图时先用对应脚本重跑。

## 汇总示例

```bash
python - <<'PY'
import json, glob, statistics as st
from collections import defaultdict
R = defaultdict(list)
for f in glob.glob("results_k/*/result.json"):
    d = json.load(open(f)); R[d["config"]["knn_neighbors"]].append(d["final"])
for k in sorted(R):
    v = R[k]
    l2 = st.median([x["rel_l2"] for x in v]); mx = st.median([x["max_err"] for x in v])
    print(f'k={k:<4} n={len(v)}  rel_L2={l2:.4e}  max={mx:.4e}')
PY
```
