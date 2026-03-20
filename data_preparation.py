"""
数据准备工具：从全切片图像（WSI）生成小的图像块（Patches）

此脚本用于处理千兆像素级别的全切片图像，生成用于机器学习的小块图像。
支持多种医学图像格式。
"""

import os
import numpy as np
from pathlib import Path
import argparse
from PIL import Image
import warnings
warnings.filterwarnings('ignore')
   

def generate_patches_from_image(image_path, patch_size=256, stride=256, output_dir=None):
    """
    从单个图像生成patches
    
    Args:
        image_path: 图像路径
        patch_size: patch大小（像素）
        stride: patch步长（像素）
        output_dir: 输出目录
    
    Returns:
        patch_count: 生成的patch数量
    """
    
    try:
        # 打开图像
        image = Image.open(image_path).convert('RGB')
        image_array = np.array(image)
        
        height, width = image_array.shape[:2]
        
        patch_count = 0
        
        # 生成patches
        for y in range(0, height - patch_size + 1, stride):
            for x in range(0, width - patch_size + 1, stride):
                patch = image_array[y:y+patch_size, x:x+patch_size]
                
                # 可选：跳过空白patch（图像背景过多）
                # if np.mean(patch) > 200:  # 如果平均像素值过高，可能是白色背景
                #     continue
                
                # 保存patch
                if output_dir:
                    patch_image = Image.fromarray(patch)
                    patch_name = f"{Path(image_path).stem}_y{y}_x{x}.tiff"
                    patch_image.save(os.path.join(output_dir, patch_name), compression='tiff_lzw')
                
                patch_count += 1
        
        return patch_count
    
    except Exception as e:
        print(f"❌ 处理 {image_path} 时出错: {e}")
        return 0


def process_dataset(source_dir, output_dir, patch_size=256, stride=None):
    """
    处理整个数据集，为每个等级生成patches
    
    Args:
        source_dir: 源数据目录（包含grade_1/, grade_2/等）
        output_dir: 输出目录
        patch_size: patch大小
        stride: patch步长（如果为None，则等于patch_size，无重叠）
    """
    
    if stride is None:
        stride = patch_size
    
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # 检查源目录
    if not source_path.exists():
        print(f"❌ 源目录不存在: {source_dir}")
        return
    
    # 创建输出目录结构
    grade_dirs = sorted([d for d in source_path.iterdir() if d.is_dir()])
    
    if not grade_dirs:
        print(f"❌ 未在 {source_dir} 中找到等级目录（应为 grade_1/, grade_2/ 等）")
        return
    
    print(f"开始处理数据集...")
    print(f"源目录: {source_dir}")
    print(f"输出目录: {output_dir}")
    print(f"Patch大小: {patch_size}x{patch_size}")
    print(f"步长: {stride}\n")
    
    total_patches = 0
    
    for grade_dir in grade_dirs:
        grade_name = grade_dir.name
        output_grade_dir = output_path / grade_name
        output_grade_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"处理 {grade_name}...")
        
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif']:
            image_files.extend(grade_dir.glob(ext))
            image_files.extend(grade_dir.glob(ext.upper()))
        
        grade_patch_count = 0
        for idx, image_path in enumerate(sorted(image_files), 1):
            patches = generate_patches_from_image(
                str(image_path),
                patch_size=patch_size,
                stride=stride,
                output_dir=str(output_grade_dir)
            )
            grade_patch_count += patches
            print(f"  ✓ {image_path.name}: 生成 {patches} 个patches")
        
        print(f"  {grade_name} 共生成: {grade_patch_count} 个patches\n")
        total_patches += grade_patch_count
    
    print("=" * 60)
    print(f"✅ 处理完成！")
    print(f"总共生成: {total_patches} 个patches")
    print(f"输出目录: {output_dir}")
    print("=" * 60)


def create_sample_data(output_dir, num_classes=5):
    """
    创建示例数据目录结构（用于测试）
    
    Args:
        output_dir: 输出目录
        num_classes: 类别数
    """
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("创建示例数据目录结构...")
    
    for class_idx in range(1, num_classes + 1):
        grade_dir = output_path / f"grade_{class_idx}"
        grade_dir.mkdir(exist_ok=True)
        
        # 生成一个示例图像
        # 图像大小：512x512
        image_array = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        image = Image.fromarray(image_array)
        image.save(grade_dir / f"sample_image.tiff")
        
        print(f"✓ 创建了 grade_{class_idx}/ 目录和示例图像")
    
    print(f"\n✅ 示例数据目录创建完成！")
    print(f"位置: {output_dir}")
    print("\n现在您可以运行:")
    print(f"  python3 data_preparation.py --source {output_dir} --output {output_dir}_patches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='从全切片图像（WSI）或标准图像生成patches'
    )
    
    parser.add_argument(
        '--source',
        type=str,
        default='./data',
        help='源数据目录（包含grade_1/, grade_2/ 等子目录）'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='./data_patches',
        help='输出目录（patches将保存在这里）'
    )
    
    parser.add_argument(
        '--patch-size',
        type=int,
        default=256,
        help='Patch大小（像素），默认256x256'
    )
    
    parser.add_argument(
        '--stride',
        type=int,
        default=None,
        help='Patch步长（像素），默认等于patch_size（无重叠）'
    )
    
    parser.add_argument(
        '--create-sample',
        action='store_true',
        help='创建示例数据目录（用于测试）'
    )
    
    args = parser.parse_args()
    
    if args.create_sample:
        # 创建示例数据
        create_sample_data('./data_sample')
    else:
        # 处理真实数据
        process_dataset(
            args.source,
            args.output,
            patch_size=args.patch_size,
            stride=args.stride
        )
