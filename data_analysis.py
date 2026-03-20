"""
数据分析工具：深入分析Gleason分级数据的分布和不平衡问题

该脚本生成：
- 类别分布直方图
- 数据不平衡比例分析
- 预计的类别权重
- 统计摘要报告
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import argparse

sns.set_style("whitegrid")


def analyze_dataset(data_dir):
    """
    分析数据集的类别分布
    
    Args:
        data_dir: 数据目录路径
    
    Returns:
        analysis_results: 分析结果字典
    """
    
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print(f"❌ 错误：目录 {data_dir} 不存在")
        return None
    
    # 收集所有文件
    class_counts = {}
    class_samples = {}
    
    grade_dirs = sorted([d for d in data_path.iterdir() if d.is_dir()])
    
    if not grade_dirs:
        print(f"❌ 错误：未找到子目录（应为 grade_1/, grade_2/ 等）")
        return None
    
    print(f"分析数据集: {data_dir}\n")
    
    # 计数文件
    for grade_dir in grade_dirs:
        grade_name = grade_dir.name
        
        # 查找所有图像文件
        image_count = 0
        image_files = []
        
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif']:
            image_files.extend(grade_dir.glob(ext))
            image_files.extend(grade_dir.glob(ext.upper()))
        
        image_count = len(image_files)
        class_counts[grade_name] = image_count
        class_samples[grade_name] = image_files
    
    # 统计总数
    total_samples = sum(class_counts.values())
    
    # ========================================================================
    # 输出分析结果
    # ========================================================================
    
    print("=" * 70)
    print("类别分布统计".center(70))
    print("=" * 70)
    
    results = []
    for grade_name in sorted(class_counts.keys()):
        count = class_counts[grade_name]
        percentage = (count / total_samples * 100) if total_samples > 0 else 0
        results.append({
            '等级': grade_name,
            '样本数': count,
            '百分比': f"{percentage:.2f}%",
            '权重': f"{total_samples / (len(class_counts) * count):.4f}" if count > 0 else "N/A"
        })
    
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    print("\n")
    
    # ========================================================================
    # 数据不平衡分析
    # ========================================================================
    
    print("=" * 70)
    print("数据不平衡严重性分析".center(70))
    print("=" * 70)
    
    class_values = sorted(class_counts.values())
    max_count = class_values[-1]
    min_count = class_values[0]
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    print(f"样本最多的类别: {max_count} 个")
    print(f"样本最少的类别: {min_count} 个")
    print(f"不平衡比例: {imbalance_ratio:.2f}:1")
    print(f"\n" + "⚠️  " + "不平衡程度评估".center(62) + " ⚠️")
    
    if imbalance_ratio < 2:
        severity = "轻微"
        emoji = "✅"
    elif imbalance_ratio < 5:
        severity = "中等"
        emoji = "⚠️"
    elif imbalance_ratio < 20:
        severity = "严重"
        emoji = "🔴"
    else:
        severity = "极其严重"
        emoji = "⛔"
    
    print(f"{emoji} {severity} ({imbalance_ratio:.2f}:1)")
    print()
    
    # ========================================================================
    # 推荐的处理方法
    # ========================================================================
    
    print("=" * 70)
    print("推荐的处理方法".center(70))
    print("=" * 70)
    
    if imbalance_ratio < 5:
        print("✅ 不平衡程度可接受，使用标准的加权交叉熵损失可能足够")
        recommendations = [
            "1. 使用加权交叉熵损失（权重已在上表中计算）",
            "2. 定期监控测试集上稀缺类别的召回率",
        ]
    elif imbalance_ratio < 20:
        print("⚠️  不平衡程度中等，建议结合多种方法")
        recommendations = [
            "1. 使用加权交叉熵损失",
            "2. 考虑过采样（SMOTE或简单复制）稀缺类别",
            "3. 使用Focal Loss加大对困难样本的惩罚",
            "4. 尝试数据增强（旋转、缩放、色彩调整）",
        ]
    else:
        print("🔴 不平衡程度严重，需要积极的数据处理")
        recommendations = [
            "1. 优先使用加权交叉熵损失",
            "2. 使用SMOTE或其他高级过采样方法",
            "3. 考虑生成式AI合成稀缺类别样本（您的项目重点）",
            "4. 评估使用不同的评估指标（F1、AUC一ROC而非准确率）",
            "5. 考虑多任务学习或迁移学习策略",
        ]
    
    for rec in recommendations:
        print(f"  {rec}")
    print()
    
    # ========================================================================
    # 类别权重计算
    # ========================================================================
    
    print("=" * 70)
    print("为交叉熵损失计算的类别权重".center(70))
    print("=" * 70)
    print("权重公式: w_i = N_total / (N_classes * N_i)")
    print("其中N_i是第i类的样本数\n")
    
    num_classes = len(class_counts)
    
    weights = {}
    for grade_name in sorted(class_counts.keys()):
        count = class_counts[grade_name]
        weight = total_samples / (num_classes * count) if count > 0 else 1.0
        weights[grade_name] = weight
        print(f"{grade_name:15} -> 权重 = {total_samples} / ({num_classes} * {count:5}) = {weight:.4f}")
    
    print()
    
    # ========================================================================
    # PyTorch代码样例
    # ========================================================================
    
    print("=" * 70)
    print("PyTorch中的使用示例".center(70))
    print("=" * 70)
    
    print("\n import torch.nn as nn")
    print(" weights_tensor = torch.tensor([", end="")
    for grade_name in sorted(class_counts.keys()):
        print(f"{weights[grade_name]:.4f}, ", end="")
    print("])\n criterion = nn.CrossEntropyLoss(weight=weights_tensor)")
    
    print()
    
    # ========================================================================
    # 生成可视化
    # ========================================================================
    
    print("=" * 70)
    print("生成可视化图表...".center(70))
    print("=" * 70)
    print()
    
    # 准备绘图数据
    grade_names = sorted(class_counts.keys())
    counts = [class_counts[g] for g in grade_names]
    weights_list = [weights[g] for g in grade_names]
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 类别分布直方图
    ax1 = axes[0, 0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(grade_names)))
    bars = ax1.bar(grade_names, counts, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('样本数', fontsize=11)
    ax1.set_title('类别样本数分布', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # 在柱子上标注数值
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=9)
    
    # 2. 百分比饼图
    ax2 = axes[0, 1]
    ax2.pie(counts, labels=grade_names, autopct='%1.1f%%', colors=colors, startangle=90)
    ax2.set_title('类别分布比例', fontsize=12, fontweight='bold')
    
    # 3. 权重分布
    ax3 = axes[1, 0]
    bars = ax3.bar(grade_names, weights_list, color=colors, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('权重值', fontsize=11)
    ax3.set_title('加权交叉熵中的类别权重', fontsize=12, fontweight='bold')
    ax3.axhline(y=np.mean(weights_list), color='red', linestyle='--', label='平均权重')
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # 在柱子上标注数值
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=9)
    
    # 4. 不平衡比例
    ax4 = axes[1, 1]
    # 标准化为相对于最小值
    normalized_counts = [c / min(counts) for c in counts]
    bars = ax4.bar(grade_names, normalized_counts, color=colors, edgecolor='black', linewidth=1.5)
    ax4.set_ylabel('相对样本数（最小类别=1）', fontsize=11)
    ax4.set_title('类别不平衡可视化', fontsize=12, fontweight='bold')
    ax4.axhline(y=1, color='red', linestyle='--', alpha=0.5)
    ax4.grid(axis='y', alpha=0.3)
    
    # 在柱子上标注数值
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}x',
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('data_distribution_analysis.png', dpi=150, bbox_inches='tight')
    print("✅ 数据分布图已保存: data_distribution_analysis.png\n")
    plt.close()
    
    # ========================================================================
    # 保存详细报告为CSV
    # ========================================================================
    
    report_data = []
    for grade_name in sorted(class_counts.keys()):
        count = class_counts[grade_name]
        percentage = (count / total_samples * 100) if total_samples > 0 else 0
        weight = weights[grade_name]
        report_data.append({
            '等级': grade_name,
            '样本数': count,
            '百分比': f"{percentage:.2f}%",
            '权重': f"{weight:.4f}",
            '相对数量': f"{count / min(counts):.2f}x"
        })
    
    report_df = pd.DataFrame(report_data)
    report_df.to_csv('data_analysis_report.csv', index=False)
    print("✅ 分析报告已保存: data_analysis_report.csv\n")
    
    return {
        'total_samples': total_samples,
        'class_counts': class_counts,
        'weights': weights,
        'imbalance_ratio': imbalance_ratio,
        'recommendations': recommendations
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='分析Gleason分级数据的分布和不平衡问题'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default='./data',
        help='数据目录路径（包含grade_1/, grade_2/ 等）'
    )
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("Gleason分级数据分析工具".center(70))
    print("=" * 70 + "\n")
    
    analyze_dataset(args.data_dir)
