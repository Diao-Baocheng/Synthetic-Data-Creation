#!/bin/bash

# Gleason分级前列腺癌病理图像分类 - 依赖安装脚本（精简版）

set -e

# 可选依赖开关：
# INSTALL_OPTIONAL=1 bash install_dependencies.sh
INSTALL_OPTIONAL=${INSTALL_OPTIONAL:-0}

echo "=========================================="
echo "安装依赖包"
echo "=========================================="
echo ""

# 检查Python版本
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ 检测到Python版本: $python_version"
echo ""

# 升级pip
echo "正在升级pip..."
pip install --upgrade pip setuptools wheel
echo ""

# 核心依赖（主流程必须）
echo "正在安装核心依赖（主流程）..."
pip install torch torchvision
pip install pandas pillow tqdm
echo ""

if [ "$INSTALL_OPTIONAL" = "1" ]; then
	echo "正在安装可选依赖（扩展分析/医学图像）..."
	pip install numpy scipy scikit-learn matplotlib seaborn
	pip install opencv-python pydicom nibabel scikit-image
	pip install pyyaml tensorboard
	echo ""
else
	echo "跳过可选依赖。若需要安装，执行：INSTALL_OPTIONAL=1 bash install_dependencies.sh"
	echo ""
fi

echo "=========================================="
echo "✅ 所有依赖安装完成！"
echo "=========================================="
echo ""

# 验证安装
echo "验证PyTorch安装..."
python3 -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"
echo ""

echo "验证scikit-learn安装..."
if [ "$INSTALL_OPTIONAL" = "1" ]; then
	python3 -c "import sklearn; print(f'scikit-learn版本: {sklearn.__version__}')"
else
	echo "（已跳过：scikit-learn 属于可选依赖）"
fi
echo ""

echo "✅ 所有验证完成！"
echo ""
echo "现在您可以运行: python3 baseline_model.py"
