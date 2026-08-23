# 2025 dissertation figures

这些图来自 2025 年 COMP390 学位论文《Exploring Value Function Factorisation in MAPPO》。论文 LaTeX 源码不在版本库中，只保留结果图。

## 文件对照

| 本目录文件 | 论文原名 | 内容 |
| --- | --- | --- |
| `framework.png` | `basline.png` | Runner–Learner 数据流与 CTDE 训练循环 |
| `matrix_anticoord_return.png` | `Figure1_1.png` | Matrix game `[[2,-2],[-2,5]]` 的 test return |
| `matrix_anticoord_critic_loss.png` | `Figure1_2.png` | 同上，critic loss |
| `matrix_coord_return.png` | `Figure2_1.png` | Matrix game `[[2,0],[0,5]]` 的 test return |
| `matrix_coord_critic_loss.png` | `Figure2_2.png` | 同上，critic loss |
| `matrix_mixed_return.png` | `Figure3_1.png` | Matrix game `[[1,2],[2,0]]` 的 test return |
| `matrix_mixed_critic_loss.png` | `Figure3_2.png` | 同上，critic loss |
| `predator_prey_return.png` | `Figurep_1.png` | Predator-Prey 的 test return（300k steps） |
| `predator_prey_critic_loss.png` | `Figurep_2.png` | 同上，critic loss |

## 读图时必须知道的事

- **图中的 `vdn_mappo` 就是本仓库的 `mappo_vdn`**，命名在 2026 年整理时统一过。三张 matrix game 图的标题都是 `matrix_game_None`，因为三种 payoff 矩阵当时跑在同一个环境名下。
- **阴影带的含义无法从归档中确认。** 原始 Sacred logs 已丢失，不能判断它是跨 seed 的标准差还是跨 test episode 的波动，也不能确认每条曲线用了几个 seed。因此图中曲线的差异不构成统计显著性证据。
- **`ireinforce` 曲线在当前代码中无法复现。** 论文里的 IREINFORCE baseline（无 critic 的 Monte-Carlo policy gradient）没有被收进这个作品集仓库。
- **`[[1,2],[2,0]]` 这个 payoff 矩阵当前代码里也没有。** 仓库只保留了 `matrix_game`（`[[2,-2],[-2,5]]`）和 `matrix_game_sparse`（`[[2,0],[0,5]]`）。
- **Predator-Prey 图对应的是 2025 年的旧 wrapper**，那一版把 predators 和 prey 一起交给同一个 learner。2026 年的 adapter 只把 3 个 predators 暴露给 learner、prey 用 seeded random policy，所以 return 的数值尺度与这些图不可直接比较。
- **运行环境不同。** 论文实验跑在 RTX 3090 / PyTorch 1.12 / `ParallelRunner` 8 个并行环境上；当前仓库把 PyTorch 锁在 CPU wheel，默认 `batch_size_run: 1`。
- **三个 learner 的 advantage 处理尚未对齐。** 只有 `mappo_qmix_learner` 做了 advantage 归一化（`src/learners/mappo_qmix_learner.py` 第 135–138 行），另外两个没有。要做严格公平的重跑，需要先统一这一点。

`../legacy/` 里另有 9 张 advantage / critic loss / policy loss 诊断图，来自同一批实验的另一次导出。
