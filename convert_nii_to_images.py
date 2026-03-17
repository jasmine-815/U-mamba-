"""
将 NIfTI 文件转换为可查看的 PNG 图片
支持批量处理整个数据集
"""

import os
import argparse
import numpy as np
import cv2
from pathlib import Path
import nibabel as nib
from tqdm import tqdm


def normalize_image(img, method='percentile'):
    """
    归一化图像到 0-255 范围
    
    Args:
        img: 输入图像数组
        method: 归一化方法 ('percentile' 或 'minmax')
    """
    if method == 'percentile':
        p1, p99 = np.percentile(img, [1, 99])
        if p99 - p1 < 1e-6:
            # 如果百分位差值太小，使用 min-max
            img_min, img_max = img.min(), img.max()
            if img_max - img_min > 1e-6:
                img = (img - img_min) / (img_max - img_min + 1e-8) * 255
            else:
                img = np.zeros_like(img, dtype=np.uint8)
        else:
            img = np.clip(img, p1, p99)
            img = (img - p1) / (p99 - p1 + 1e-8) * 255
    else:  # minmax
        img_min, img_max = img.min(), img.max()
        if img_max - img_min > 1e-6:
            img = (img - img_min) / (img_max - img_min + 1e-8) * 255
        else:
            img = np.zeros_like(img, dtype=np.uint8)
    
    return img.astype(np.uint8)


def load_nii_canonical(nii_path: str) -> np.ndarray:
    """
    Load NIfTI and reorient to closest canonical orientation (RAS) so that
    volume and mask share the same view when converted to 2D PNG.
    """
    nii_img = nib.load(nii_path)
    try:
        nii_img = nib.as_closest_canonical(nii_img)
    except Exception:
        # If reorientation fails for any reason, fall back to original
        pass
    return nii_img.get_fdata()


def find_best_slice(img_3d):
    """
    找到 3D 图像中最好的切片（有最多数据的切片）
    
    Args:
        img_3d: 3D 图像数组 [H, W, D]
    
    Returns:
        best_slice_idx: 最佳切片索引
    """
    slice_means = []
    for i in range(img_3d.shape[2]):
        slice_data = img_3d[:, :, i]
        if slice_data.max() > 1e-6:
            slice_means.append((i, slice_data[slice_data > 0].mean() if np.any(slice_data > 0) else 0))
    
    if len(slice_means) > 0:
        # 选择平均值最大的切片
        slice_means.sort(key=lambda x: x[1], reverse=True)
        return slice_means[0][0]
    else:
        # 如果没有找到，返回中间切片
        return img_3d.shape[2] // 2


def convert_nii_to_png(nii_path, output_path, slice_idx=None, normalize_method='percentile',
                      mask_mode: str = 'none'):
    """
    将单个 NIfTI 文件转换为 PNG 图片
    
    Args:
        nii_path: NIfTI 文件路径
        output_path: 输出 PNG 文件路径
        slice_idx: 切片索引（None 表示自动选择）
        normalize_method: 归一化方法
    """
    # 加载 NIfTI 文件（统一到 canonical 方向，避免原图/标注视角不一致）
    img = load_nii_canonical(nii_path)
    
    # 处理 3D 图像
    if img.ndim == 3:
        if slice_idx is None:
            # 自动选择最佳切片
            slice_idx = find_best_slice(img)
        img_2d = img[:, :, slice_idx]
    elif img.ndim == 4:
        # 4D 图像：使用中间切片和中间时间点
        img_2d = img[:, :, img.shape[2] // 2, img.shape[3] // 2]
    elif img.ndim == 2:
        img_2d = img
    else:
        raise ValueError(f"Unsupported image dimensions: {img.ndim}")
    
    # 如果是 mask，则按 LiTS 标签进行处理
    if mask_mode != 'none':
        # LiTS: 0=背景, 1=肝脏, 2=肿瘤
        label = np.rint(img_2d).astype(np.uint8)
        label = np.clip(label, 0, 2).astype(np.uint8)

        if mask_mode == 'tumor':
            png = (label == 2).astype(np.uint8) * 255
            cv2.imwrite(output_path, png)
            return slice_idx
        if mask_mode == 'liver':
            png = (label == 1).astype(np.uint8) * 255
            cv2.imwrite(output_path, png)
            return slice_idx
        if mask_mode == 'liver_tumor':
            png = (label > 0).astype(np.uint8) * 255
            cv2.imwrite(output_path, png)
            return slice_idx
        if mask_mode == 'label_012':
            # Training label PNG: keep values {0,1,2} exactly
            cv2.imwrite(output_path, label)
            return slice_idx
        if mask_mode == 'vis_color':
            # Visualization PNG (BGR for cv2):
            # - background: black
            # - liver(1): green
            # - tumor(2): magenta
            vis = np.zeros((label.shape[0], label.shape[1], 3), dtype=np.uint8)
            vis[label == 1] = (0, 255, 0)       # green
            vis[label == 2] = (255, 0, 255)     # magenta
            cv2.imwrite(output_path, vis)
            return slice_idx

        raise ValueError(f"Unknown mask_mode: {mask_mode}")

    # 否则按普通灰度图处理
    img_normalized = normalize_image(img_2d, method=normalize_method)
    cv2.imwrite(output_path, img_normalized)
    
    return slice_idx


def _choose_slice_from_mask(mask_3d: np.ndarray) -> int:
    """
    Choose a slice index from a LiTS mask volume:
    prefer slices containing tumor (label==2), else any non-zero, else middle.
    """
    if mask_3d.ndim != 3:
        return mask_3d.shape[2] // 2 if mask_3d.ndim >= 3 else 0
    tumor_slices = [i for i in range(mask_3d.shape[2]) if (mask_3d[:, :, i] == 2).any()]
    if len(tumor_slices) > 0:
        return tumor_slices[len(tumor_slices) // 2]
    non_zero = [i for i in range(mask_3d.shape[2]) if mask_3d[:, :, i].max() > 1e-6]
    if len(non_zero) > 0:
        return non_zero[len(non_zero) // 2]
    return mask_3d.shape[2] // 2


def convert_lits_pairs(images_dir: Path, masks_dir: Path,
                       out_images_png: Path, out_masks_label: Path, out_masks_vis: Path,
                       normalize_method: str = 'percentile'):
    """
    Convert LiTS2017 pairs so that image PNG and mask PNG use the SAME slice index
    and the SAME canonical orientation, making them directly comparable.
    """
    out_images_png.mkdir(parents=True, exist_ok=True)
    out_masks_label.mkdir(parents=True, exist_ok=True)
    out_masks_vis.mkdir(parents=True, exist_ok=True)

    volume_files: list[Path] = []
    for pattern in ('volume-*.nii.gz', 'volume-*.nii'):
        volume_files.extend(sorted(images_dir.glob(pattern)))
    if len(volume_files) == 0:
        print(f"未找到 volume-*.nii(.gz) 在: {images_dir}")
        return

    print(f"找到 {len(volume_files)} 对 LiTS 文件（按 volume-* 匹配 segmentation-*，并使用相同切片）")
    for vol_path in tqdm(volume_files, desc="成对转换中"):
        name = vol_path.name
        if name.endswith('.nii.gz'):
            idx = name[len('volume-'):-len('.nii.gz')]
            mask_candidates = [masks_dir / f"segmentation-{idx}.nii.gz", masks_dir / f"segmentation-{idx}.nii"]
        else:
            idx = name[len('volume-'):-len('.nii')]
            mask_candidates = [masks_dir / f"segmentation-{idx}.nii", masks_dir / f"segmentation-{idx}.nii.gz"]

        mask_path = next((p for p in mask_candidates if p.exists()), None)
        if mask_path is None:
            print(f"\nWarning: 缺少对应 mask: {vol_path.name} -> segmentation-{idx}.nii(.gz)")
            continue

        # Load canonical volumes
        vol = load_nii_canonical(str(vol_path))
        msk = load_nii_canonical(str(mask_path))

        slice_idx = None
        if msk.ndim == 3:
            slice_idx = _choose_slice_from_mask(np.clip(np.rint(msk), 0, 2).astype(np.uint8))
        elif msk.ndim == 4:
            slice_idx = msk.shape[2] // 2

        out_img = out_images_png / f"volume-{idx}.png"
        out_vis = out_masks_vis / f"segmentation-{idx}.png"
 
        # Only generate:
        # - images_png (grayscale)
        # - masks_png_vis (color visualization: liver=green, tumor=magenta)
        # Training will parse vis colors back to labels in utils/dataset.py
        convert_nii_to_png(str(vol_path), str(out_img), slice_idx=slice_idx, normalize_method=normalize_method, mask_mode='none')
        convert_nii_to_png(str(mask_path), str(out_vis), slice_idx=slice_idx, normalize_method=normalize_method, mask_mode='vis_color')


def convert_dataset(input_dir, output_dir, file_pattern='*.nii*', slice_idx=None, 
                   normalize_method='percentile', create_subdirs=True,
                   mask_mode: str = 'none'):
    """
    批量转换数据集中的 NIfTI 文件
    
    Args:
        input_dir: 输入目录（包含 NIfTI 文件）
        output_dir: 输出目录（保存 PNG 文件）
        file_pattern: 文件匹配模式
        slice_idx: 切片索引（None 表示自动选择）
        normalize_method: 归一化方法
        create_subdirs: 是否保持子目录结构
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 查找所有 NIfTI 文件
    nii_files = []
    for pattern in ['*.nii', '*.nii.gz']:
        nii_files.extend(input_path.rglob(pattern))
    
    if len(nii_files) == 0:
        print(f"未找到 NIfTI 文件在: {input_dir}")
        return
    
    print(f"找到 {len(nii_files)} 个 NIfTI 文件")
    
    # 批量转换
    for nii_file in tqdm(nii_files, desc="转换中"):
        try:
            # 计算相对路径
            if create_subdirs:
                rel_path = nii_file.relative_to(input_path)
                output_file = output_path / rel_path.with_suffix('.png')
                output_file.parent.mkdir(parents=True, exist_ok=True)
            else:
                # 扁平化结构，只保留文件名
                output_file = output_path / (nii_file.stem.replace('.nii', '') + '.png')
            
            # 转换
            _ = convert_nii_to_png(
                str(nii_file),
                str(output_file),
                slice_idx=slice_idx,
                normalize_method=normalize_method,
                mask_mode=mask_mode,
            )
            
        except Exception as e:
            print(f"\n错误: 无法转换 {nii_file}: {e}")
            continue
    
    print(f"\n转换完成！输出目录: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='将 NIfTI 文件转换为 PNG 图片')
    
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入目录（包含 NIfTI 文件）')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录（保存 PNG 文件）')
    parser.add_argument('--slice_idx', type=int, default=None,
                        help='切片索引（None 表示自动选择最佳切片）')
    parser.add_argument('--normalize', type=str, default='percentile',
                        choices=['percentile', 'minmax'],
                        help='归一化方法: percentile 或 minmax（仅对原始图像有效）')
    parser.add_argument('--flat', action='store_true',
                        help='扁平化输出（不保持子目录结构）')
    parser.add_argument('--mask_mode', type=str, default='none',
                        choices=['none', 'tumor', 'liver', 'liver_tumor', 'label_012', 'vis_color'],
                        help='mask 转 PNG 模式：'
                             'none=原图, tumor=只肿瘤(label==2), liver=只肝脏(label==1), '
                             'liver_tumor=肝脏+肿瘤(>0), label_012=训练标签(0/1/2), vis_color=彩色可视化')
    
    args = parser.parse_args()
    
    convert_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        slice_idx=args.slice_idx,
        normalize_method=args.normalize,
        create_subdirs=not args.flat,
        mask_mode=args.mask_mode,
    )


if __name__ == '__main__':
    import sys
    
    # 如果没有参数，直接运行默认配置（自动处理固定路径）
    if len(sys.argv) == 1:
        print("=" * 60)
        print("NIfTI 转 PNG 转换工具 - 自动模式")
        print("=" * 60)
        print("\n正在自动处理固定路径...")
        
        # 固定路径配置（LiTS2017）
        base_dir = Path('./data/train')
        images_dir = base_dir / 'images'
        masks_dir = base_dir / 'masks'
        images_output = base_dir / 'images_png'
        masks_output_vis = base_dir / 'masks_png_vis'
        
        # 成对转换：确保原图与标注使用同一方向 + 同一切片，方便直接比对
        if images_dir.exists() and masks_dir.exists():
            convert_lits_pairs(
                images_dir=images_dir,
                masks_dir=masks_dir,
                out_images_png=images_output,
                out_masks_label=base_dir / 'masks_png_label',  # ignored (kept for backward compat)
                out_masks_vis=masks_output_vis,
                normalize_method='percentile',
            )
        else:
            print(f"\n[跳过] 未找到 images 或 masks 目录: {images_dir} / {masks_dir}")
        
        print("\n" + "=" * 60)
        print("自动转换完成！")
        print("=" * 60)
    else:
        # 有参数时，使用命令行模式
        main()
