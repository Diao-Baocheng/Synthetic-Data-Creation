# Synthetic-Data-Creation

前列腺病理 Gleason 分级基线项目（Patch-level 分类 + Slide-level 多数投票）。

本仓库当前建议以本文件作为**唯一入口文档**，方便组内成员快速上手。

## 1. 项目目标

- 从病理 patch 数据训练分类模型（类别：`G3/G4/G5/normal/stroma`）
- 用 slide 内 patch 预测做多数投票，得到 slide-level 结果
- 为后续“稀缺类别增强/合成数据”提供可对比基线

## 2. 当前主流程（推荐）

### 流程 A：已有 `train/test` CSV（推荐）

如果你已经有显式划分好的 `train_dataset.csv` 和 `test_dataset.csv`：

```bash
python3 baseline_model.py \
	--train-csv-path ./train_dataset.csv \
	--test-csv-path ./test_dataset.csv \
	--epochs 20 \
	--batch-size 16
```

### 流程 B：从 subset_2 生成 patch + CSV

先构建 patch 与 CSV：

```bash
python3 build_subset2_patch_csv.py \
	--root ../subset_2 \
	--out-root ./generated_patches \
	--train-csv ./train_dataset.csv \
	--test-csv ./test_dataset.csv
```

再训练：

```bash
python3 baseline_model.py \
	--train-csv-path ./train_dataset.csv \
	--test-csv-path ./test_dataset.csv
```

## 3. 依赖安装

```bash
bash install_dependencies.sh
```

如需安装扩展依赖（分析/医学图像工具）：

```bash
INSTALL_OPTIONAL=1 bash install_dependencies.sh
```

或手动安装最小依赖：

```bash
pip install torch torchvision pandas pillow tqdm
```

## 4. 训练产物

- 默认最佳模型：`best_resnet50_patch_majority_vote.pth`
- 终端会输出每轮：
	- `Train Loss`
	- `Train Patch Acc`
	- `Test Patch Acc`
	- `Test Slide Acc (majority voting)`

## 5. 参数默认值（以代码为准）

以下默认值来自 `baseline_model.py` 当前实现：

| 参数 | 默认值 |
|---|---|
| `--train-csv-path` | `None` |
| `--test-csv-path` | `None` |
| `--csv-path` | `dataset.csv` |
| `--epochs` | `20` |
| `--batch-size` | `16` |
| `--num-workers` | `2` |
| `--gradient-accum-steps` | `2` |
| `--lr` | `1e-4` |
| `--weight-decay` | `1e-4` |
| `--val-split` | `0.2` |
| `--image-size` | `224` |
| `--seed` | `42` |
| `--save-path` | `best_resnet50_patch_majority_vote.pth` |

## 6. 关键文件说明

- `baseline_model.py`：主训练脚本（ResNet50 + 多数投票）
- `build_subset2_patch_csv.py`：从 subset_2 构建 patch 与 train/test CSV
- `train_dataset.csv` / `test_dataset.csv`：训练/测试清单
- `generated_patches/`：生成的 patch 数据目录
- `install_dependencies.sh`：依赖安装脚本
- `PROJECT_PLAN.md`：实验背景与后续计划
- `config.yaml`：历史配置参考（当前训练脚本不直接读取）

## 7. 团队协作约定（建议）

- 优先使用**显式 Train/Test 划分**，不要在训练脚本里临时随机拆分
- 新实验建议以新文件名保存权重（避免覆盖基线）
- 大文件（模型权重、原始数据）建议放外部存储并在文档记录路径

## 8. 常见问题

- `FileNotFoundError`：先确认 CSV 内 `patch_path` 是本机可访问绝对路径
- 训练慢或显存不足：降低 `--batch-size`，如 `16 -> 8`
- 指标波动大：固定 `--seed` 并保持 train/test CSV 不变

## 9. 整张病例图五色可视化（按 patch 预测着色）

如果你希望在一张完整病例图上看到不同 Gleason 类别的位置分布，可以运行：

```bash
python3 visualize_slide_prediction.py \
	--slide-path /path/to/one_slide.tiff \
	--ckpt-path ./best_resnet50_patch_majority_vote.pth \
	--out-dir ./outputs \
	--patch-size 512 \
	--stride 512 \
	--image-size 224
```

输出文件：

- `*_overlay.png`：原图 + 半透明分类颜色叠加（含图例）
- `*_color_map.png`：纯颜色分类分布图（含图例）
- `*_patch_predictions.csv`：每个 patch 的 `(x, y, pred_label)`

默认颜色：

- `G3`：橙色
- `G4`：红色
- `G5`：紫色
- `normal`：绿色
- `stroma`：蓝色
