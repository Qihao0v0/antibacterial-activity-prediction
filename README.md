# D-MPNN on Stokes 2020 E. coli

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](./LICENSE)

在 [Stokes et al. (2020)](https://doi.org/10.1016/j.cell.2020.01.021) 的 *E. coli* 生长抑制数据集上，基于同一套五折 scaffold-grouped 划分，对比 Random Forest、MLP 与三种 D-MPNN 配置的二分类性能。

## 数据与划分

- **数据源**：[scbirlab/stokes-2020-ai](https://huggingface.co/datasets/scbirlab/stokes-2020-ai)（CC BY 4.0）。沿用原论文标签定义，即 *E. coli* BW25113 在 50 µM 下 normalized growth < 0.2（约 80% 生长抑制）视为 active。
- **样本清洗**：原始数据共 2,335 条记录（120 active）。经 RDKit 规范 SMILES 解析后剔除 1 条无法解析的 inactive 记录（SUCRALFATE），最终使用 **2,334 条样本、120 条 active（5.14%）**。另有 16 个分子存在 64 个非有限值的 RDKit 描述符单元（每分子 4 个），在各训练折内以训练集列中位数填补。
- **重划分原因**：Hugging Face 原始页面附带的 scaffold split 中，Stokes test 折包含 351 条记录但 0 个 active，因此本仓库在合并数据后重新划分。
- **获取方式**：`data.py` 自动下载三份 gzip 文件至 `data/stokes2020/` 并做 SHA-256 校验，随后导出 `data/stokes2020.csv` 与 `data/splits.csv`；若自动下载失败，可按 `data.py` 中的文件名与校验值手动放置。

交叉验证采用两级 `StratifiedGroupKFold`：
- **外层五折**：`n_splits=5, shuffle=True, random_state=42`，以 RDKit Murcko scaffold 分组（无环分子以其规范 SMILES 单独成组）。每条样本恰好测试一次。
- **内层划分**：在每折外层训练集上再做 `n_splits=10, shuffle=True, random_state=42+fold`，取 1 折作验证集、9 折作训练集。

训练、验证与测试集之间无 scaffold 重叠。受骨架分组约束，各折验证集约占总样本的 7.5%–11.9%，测试集含 23–25 个阳性样本；各折具体归属记录于 `data/splits.csv`（运行 `data.py` 时也会在终端打印各折样本与阳性数）。

## 模型与训练

| 模型 | 配置 |
|---|---|
| Random Forest | 500 棵树，`max_features=1.0`，`n_jobs=1`，200 维 RDKit 描述符 |
| MLP | 200 → 512 → 256 → 1，ReLU，dropout 0.2 |
| D-MPNN（Stokes 2020） | hidden 1,600，depth 5，FFN 1 层，dropout 0.35 |
| D-MPNN（Liu 2023） | hidden 300，depth 3，FFN 2 层，dropout 0.0 |
| D-MPNN（Wong 2024） | hidden 1,600，depth 5，FFN 3 层，dropout 0.35 |

- **特征表示**：统一使用 Chemprop 2.3.1 的 `V1RDKit2DNormalizedFeaturizer` 生成 200 维归一化 RDKit 描述符。RF 与 MLP 仅使用描述符，D-MPNN 将描述符与图池化表示拼接（表格中 FFN 层数含输出层）。
- **训练细节**：MLP 与 D-MPNN 使用 `Adam(lr=0.001)`、batch size 32、`BCEWithLogitsLoss`，训练 30 个 epoch 并按验证集 AUPRC 保存最佳权重。神经网络输入标准化与前述缺失值填补均只在训练折内拟合。
- **实验设定**：每折均从头训练单模型（不做多模型集成，也不使用类别加权）。基础随机种子为 42，第 `fold` 折使用 `42 + fold`。主要配置见 `experiment.toml`。

## 评价指标

- **主指标**：AUPRC（Average Precision），随机基线约为 0.051。
- **辅助指标**：AUROC、F1（阈值 0.5）、Precision@Top 10% 与 Recall@Top 10%（将每折预测概率前 10% 判为阳性）。
- **汇总口径**：`evaluate.py` 计算五折均值 ± 样本标准差，以及全部 2,334 条样本合并后的 OOF（out-of-fold）指标。逐折预测与指标输出至 `results/`；神经网络另保存训练曲线与最佳权重（权重文件仅保留在本地）。

## 运行

在仓库根目录使用 Python 3.13 与 `uv`（以下以 Windows PowerShell 为例），先同步锁定依赖：

```powershell
uv sync --locked --extra experiment --python 3.13
```

如需 CUDA 12.8 版本的 PyTorch，可在运行前覆盖安装对应构建，之后直接调用 `.venv` 中的解释器，避免 `uv sync` 将其还原：

```powershell
uv pip install --index https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
```

准备数据、训练、汇总指标与绘图：

```powershell
.\.venv\Scripts\python.exe data.py
.\.venv\Scripts\python.exe main.py --device cuda
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe plot.py
```

- `main.py` 默认运行全部五折 × 五个模型，可通过 `--device cpu` 指定 CPU，或通过 `--model rf mlp` 指定模型子集；`--smoke` 仅运行第 1 折且神经网络仅训练 1 个 epoch（输出至 `smoke/`），用于快速验证流程。
- 训练支持按模型重跑，重跑会覆盖同名文件；`evaluate.py` 与 `plot.py` 依赖全部模型的逐折输出。
- 输出目录中的 `environment.json` 记录最近一次运行环境；仓库内已有结果未留存原始环境，后续复现以 `uv.lock` 为准。
- 神经网络的最佳 epoch 写入逐折指标文件；保存的权重文件除 `state_dict` 外，还包含模型配置、随机种子及训练折的填补中位数与标准化参数。

## 结果

| 模型 | AUPRC 均值 ± SD | AUPRC OOF | AUROC 均值 ± SD | F1@0.5 | P@Top10% | R@Top10% | 参数量 | 运行耗时（s） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RF | 0.558 ± 0.168 | 0.542 | 0.853 ± 0.077 | 0.535 ± 0.174 | 0.311 | 0.608 | — | 140 |
| MLP | 0.521 ± 0.085 | 0.493 | 0.854 ± 0.050 | 0.470 ± 0.118 | 0.328 | 0.641 | 234,497 | 25 |
| D-MPNN（Stokes 2020） | 0.515 ± 0.103 | 0.476 | 0.836 ± 0.065 | 0.415 ± 0.247 | 0.323 | 0.633 | 5,571,401 | 217 |
| D-MPNN（Liu 2023） | 0.564 ± 0.124 | 0.457 | 0.863 ± 0.046 | 0.506 ± 0.138 | 0.323 | 0.633 | 414,901 | 58 |
| D-MPNN（Wong 2024） | 0.519 ± 0.130 | 0.479 | 0.839 ± 0.031 | 0.499 ± 0.113 | 0.311 | 0.607 | 11,014,401 | 263 |

> F1 阈值为 0.5；P/R@Top 10% 为五折均值；耗时为五折累计，含拟合、测试预测及神经网络权重与曲线 I/O，不含公共描述符与分子图构建时间。

![五种模型配置的五折交叉验证 AUPRC 对比](./results/figures/auprc.png)

在五折 AUPRC 均值上，D-MPNN（Liu 2023）最高（0.564），RF 次之（0.558），两者逐折配对差仅为 0.006 ± 0.053；而在合并 OOF 口径下 RF 最高（0.542）。两种汇总口径排序不一致，且折间方差较大，各模型之间未拉开明显差距。

- 五折 AUPRC 柱状图：`results/figures/auprc.png`（另含 SVG/PDF）
- 合并 OOF PR 曲线：`results/figures/pr_curves.png`
- 神经网络训练与验证曲线：`results/figures/training.png`
- 逐折明细与汇总表：`results/<模型>_<折号>_metrics.csv`、[results/metrics.csv](results/metrics.csv)

## 范围与局限

- 本实验是对五种架构的受控比较，并非对三篇原论文的复现（原研究在目标病原、活性阈值、数据划分及模型集成上均不相同），结论仅针对当前 *E. coli* 数据集。
- 仅基于单一随机种子的五折划分与单模型训练，未做重复交叉验证、超参数搜索或不确定性估计；加之各测试折仅含 23–25 个阳性样本，单折 AUPRC 波动较大。

## 文件

| 文件 | 作用 |
|---|---|
| `data.py` | 下载、校验、解析数据并生成 scaffold-grouped 划分 |
| `models.py` | MLP 与 D-MPNN 分类器定义 |
| `metrics.py` | AUPRC、AUROC、F1 与 Top 10% 指标实现 |
| `main.py` | 五折训练主流程，输出逐折指标、预测与训练曲线 |
| `evaluate.py` | 校验逐折输出并汇总生成 `results/metrics.csv` |
| `plot.py` | 绘制 AUPRC、PR 曲线与训练曲线 |
| `experiment.toml` | 随机种子、折数、模型与训练超参数配置 |

## 引用

- Stokes, J. M., Yang, K., Swanson, K., et al. (2020). A Deep Learning Approach to Antibiotic Discovery. *Cell*, 180(4), 688–702.e13. https://doi.org/10.1016/j.cell.2020.01.021
- [Liu et al. (2023), Deep learning-guided discovery of an antibiotic targeting *Acinetobacter baumannii*](https://doi.org/10.1038/s41589-023-01349-8)
- [Wong et al. (2024), Discovery of a structural class of antibiotics with explainable deep learning](https://doi.org/10.1038/s41586-023-06887-8)
- [Chemprop](https://github.com/chemprop/chemprop) & [RDKit](https://www.rdkit.org/)

## 许可证

本项目的原创代码采用
[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)。

第三方依赖及数据集遵循其各自的原始许可证。

本项目使用的 [scbirlab/stokes-2020-ai](https://huggingface.co/datasets/scbirlab/stokes-2020-ai)数据集采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)许可证，MITNC-1.0 的限制不适用于该第三方数据集。