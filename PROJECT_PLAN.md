# Gleason分级项目规划（与当前代码一致版）

## 1. 当前基线定义

本仓库当前基线以以下实现为准：

- 训练脚本：`baseline_model.py`
- 模型：`ResNet50 (pretrained=True)`
- 任务：Patch-level 分类 + Slide-level 多数投票
- 类别：`G3 / G4 / G5 / normal / stroma`
- 损失函数：`CrossEntropyLoss`（当前未启用类别加权）
- 优化器：`AdamW`
- 主评估指标：`Test Slide Acc (majority voting)`

## 2. 数据与输入规范

### 推荐输入（团队统一）

优先使用显式划分：

- `train_dataset.csv`
- `test_dataset.csv`

CSV 必须包含字段：

- `patch_path`
- `label`
- `slide_id`

### 备选输入（不推荐）

可使用单一 `--csv-path` 让脚本随机拆分训练/验证，但不利于组内复现与横向对比。

## 3. 标准执行流程

### 流程 A：已有 train/test CSV（推荐）

```bash
python3 baseline_model.py \
	--train-csv-path ./train_dataset.csv \
	--test-csv-path ./test_dataset.csv \
	--epochs 20 \
	--batch-size 16
```

### 流程 B：从 subset_2 构建 CSV 后训练

```bash
python3 build_subset2_patch_csv.py \
	--root ../subset_2 \
	--out-root ./generated_patches \
	--train-csv ./train_dataset.csv \
	--test-csv ./test_dataset.csv

python3 baseline_model.py \
	--train-csv-path ./train_dataset.csv \
	--test-csv-path ./test_dataset.csv
```

## 4. 当前产物与结果解释

训练过程中每轮输出：

- `Train Loss`
- `Train Patch Acc`
- `Test Patch Acc`
- `Test Slide Acc (majority voting)`

默认最佳模型保存为：

- `best_resnet50_patch_majority_vote.pth`

说明：当前脚本默认保存 checkpoint，不会自动生成 `training_history.png / confusion_matrix.png / evaluation_report.csv`。

### 参数默认值（与 README 同步）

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

## 5. 复现实验的团队约定

- 固定使用显式 Train/Test 划分，不在主实验中随机拆分。
- 每次实验使用独立 `--save-path`（避免覆盖）。
- 汇报时必须同时给出：
	- `Test Slide Acc`
	- `Test Patch Acc`
	- 训练参数（epochs/batch-size/lr/seed）

建议命名示例：

- `best_resnet50_seed42_bs16_exp01.pth`
- `best_resnet50_seed42_bs16_exp02_aug.pth`

## 6. 下一阶段改进路线（建议）

### 阶段 1：稳定基线

- 固定 train/test CSV
- 连续跑 3 次不同 seed，给出均值与方差

### 阶段 2：不平衡优化

- 方案 A：在损失函数中加入类别权重
- 方案 B：数据层面做类别重采样
- 方案 C：后续引入合成数据后对比基线

### 阶段 3：模型与策略对比

- 调整 `batch-size` / `gradient-accum-steps`
- 调整 `lr` / `weight-decay`
- 在相同数据划分下做公平对比

## 7. 风险与注意事项

- 如果 `patch_path` 不是本机有效路径，会直接 `FileNotFoundError`。
- 当显存不足时，优先减小 `batch-size`，再调 `gradient-accum-steps`。
- 使用单 CSV 随机拆分时，不同机器/版本可能导致微小差异。

## 8. 与文档的关系

- 统一入口：`README.md`
- 本文件定位：实验口径、执行流程、后续改进计划
- 配置记录：`config.yaml`（当前仅做参数登记，不被主脚本直接读取）

---

最后更新：2026-03-13
