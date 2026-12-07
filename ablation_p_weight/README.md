# 消融：权重指数 p（Case 3，ε = 10⁻⁶）

本目录存放"权重指数 p"消融实验的脚本与结果，属于论文第 3 章的补充实验。

## 依赖

求解器在 `../case2/spp_pinn/`，脚本通过相对路径导入，无需额外安装。

`spp_pinn/nd.py` 相对早期版本增加了：

1. 配置字段 `weight_power: float = 1.0`
2. 函数 `_apply_weight_power(V, power, measure)`

权重定义：

$$\omega_i=\frac{\lvert V_i\rvert^{p}}{\sum_j\lvert V_j\rvert^{p}}\cdot\lvert Q\rvert$$

- `p=1`（默认）→ 恒等变换，即原来的体积权重，**已有结果逐位不变**
- `p=0` → $\omega_i=\lvert Q\rvert/N$，即算术平均（与 `weighting="mean"` 数值等价，差 $3\times10^{-8}$）

归一化到 $\sum_i\omega_i=\lvert Q\rvert$ 保证**不同 $p$ 的损失量级相同**，$\lambda_{ic},\lambda_{bc}$ 的标定不受影响，比较才干净。

## 预算（与论文 Table 5 一致）

| 参数 | 值 |
|---|---|
| problem | `moving`（Case 3，移动层 $s(t)=t$） |
| eps | 1e-6 |
| n_int0 / add / rounds | 4096 / 500 / 50 |
| epochs_per_round | 8000 |
| 最终内点 | 29,096 |
| 总步数 | 408,000 |
| eval_n | 61（61²×61 网格） |
| 网络 | (64,64,64) tanh，Adam，lr=2e-3，cosine |

## 两个设计

### 设计一：2×2 因子

|  | $p=0$（平均） | $p=1$（体积） |
|---|---|---|
| **均匀集** | vanilla PINN | uniform + volume |
| **自适应集** | RAR + mean | full method |

三种比较：竖着比（加权有没有用）、横着比（布点有没有用）、对角线（两者能否互替）。

### 设计二：$p$ 扫描

$p\in\{0,\,0.5,\,1,\,1.5,\,2\}$，两个臂都跑。

**均匀集上五条曲线应当重合**——$\gamma_i$ 为常数时 $\omega_i\propto\gamma_i^{p}$ 全成正比，$p$ 不起作用。这是定理 2 的推论，也是最强的对照。

## 运行

```bash
# 自适应臂（p 扫描，25 次）
python run_pval_case3.py --device cuda --arms adaptive

# 均匀集臂（25 次）
python run_pval_case3.py --device cuda --arms uniform

# 两个臂都跑（50 次）
python run_pval_case3.py --device cuda --arms both

# 断点续跑：已完成的自动跳过
```

## 输出

```
results/<arm>_p<p>_s<seed>/
  result.json   配置 + 逐轮 history + 标定的 w_ic/w_bc
  points.npz    最终配点集
  model.pt      网络权重
```

## 汇总

```bash
python - <<'PY'
import json, glob, statistics as st
from collections import defaultdict
R = defaultdict(list)
for f in glob.glob("results/*/result.json"):
    d = json.load(open(f)); R[(d["arm"], d["power"])].append(d["final"])
for k in sorted(R):
    v = R[k]; l2=[x["rel_l2"] for x in v]; mx=[x["max_err"] for x in v]
    print(f'{k[0]:9s} p={k[1]:<4} n={len(v)}  rel_L2={st.mean(l2):.4e}  max={st.mean(mx):.4e}')
PY
```
