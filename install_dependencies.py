"""
安装项目依赖库的脚本
"""
import subprocess
import sys

def install_package(package):
    """安装单个包"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✓ {package} 安装成功")
        return True
    except subprocess.CalledProcessError:
        print(f"✗ {package} 安装失败")
        return False

def main():
    """安装所有依赖"""
    packages = [
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0",
        "opencv-python>=4.8.0",
        "Pillow>=10.0.0",
        "albumentations>=1.3.0",
        "einops>=0.7.0",
        "tqdm>=4.66.0",
        "tensorboard>=2.14.0",
        "pyyaml>=6.0",
        "nibabel>=5.1.0"
    ]
    
    print("开始安装依赖库...")
    print("=" * 50)
    
    success_count = 0
    for package in packages:
        if install_package(package):
            success_count += 1
    
    print("=" * 50)
    print(f"安装完成: {success_count}/{len(packages)} 个包安装成功")
    
    # 验证安装
    print("\n验证安装...")
    try:
        import torch
        import numpy
        import cv2
        import albumentations
        import einops
        import tqdm
        import tensorboard
        import yaml
        import nibabel
        print("✓ 所有主要库验证成功！")
    except ImportError as e:
        print(f"✗ 验证失败: {e}")

if __name__ == "__main__":
    main()
