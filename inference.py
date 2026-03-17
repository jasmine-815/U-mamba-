"""
Inference script for single image prediction
"""

import os
import argparse
import torch
import numpy as np
import cv2
from PIL import Image

from models.umamba import UMamba
import albumentations as A
from albumentations.pytorch import ToTensorV2


def load_image(image_path, img_size=256, slice_idx=None):
    """Load and preprocess NIfTI image"""
    # Load image
    if image_path.endswith(('.nii', '.nii.gz')):
        import nibabel as nib
        nii_img = nib.load(image_path)
        img = nii_img.get_fdata()
        
        # Handle 3D volumes
        if img.ndim == 3:
            if slice_idx is None:
                # Find a slice with actual data (not all zeros)
                non_zero_slices = [i for i in range(img.shape[2]) if img[:,:,i].max() > 1e-6]
                if len(non_zero_slices) > 0:
                    # Use middle of non-zero slices
                    slice_idx = non_zero_slices[len(non_zero_slices) // 2]
                    print(f'Using slice {slice_idx} (has data)')
                else:
                    # Fallback to middle slice if all are zero
                    slice_idx = img.shape[2] // 2
                    print(f'Warning: All slices appear empty, using middle slice {slice_idx}')
            img = img[:, :, slice_idx]
        elif img.ndim == 4:
            # 4D volume: take middle slice of middle volume
            img = img[:, :, img.shape[2] // 2, img.shape[3] // 2]
        
        # Normalize using percentile to handle outliers
        p1, p99 = np.percentile(img, [1, 99])
        if p99 - p1 < 1e-6:  # Handle case where image is nearly constant
            # Use min/max instead
            img_min, img_max = img.min(), img.max()
            if img_max - img_min > 1e-6:
                img = (img - img_min) / (img_max - img_min + 1e-8) * 255
            else:
                img = np.zeros_like(img, dtype=np.uint8)
        else:
            img = np.clip(img, p1, p99)
            img = (img - p1) / (p99 - p1 + 1e-8) * 255
        img = img.astype(np.uint8)
    else:
        # Fallback for other formats
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
    
    # Preprocess
    transform = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2()
    ])
    
    transformed = transform(image=img)
    img_tensor = transformed['image'].unsqueeze(0)  # Add batch dimension
    
    return img_tensor, img


def predict(model, image_tensor, device):
    """Predict segmentation mask"""
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        output = model(image_tensor)
        pred = torch.softmax(output, dim=1)
        pred = pred.argmax(dim=1).cpu().numpy()[0]
    return pred


def postprocess_prediction(
    prediction: np.ndarray,
    min_liver_area: int = 500,
    min_tumor_area: int = 10,
) -> np.ndarray:
    """
    Simple post-processing to make contours cleaner:
    - remove very small isolated regions for liver and tumor
    - ensure tumor is always inside liver region
    """
    pred = prediction.astype(np.uint8)

    def _remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        out = np.zeros_like(mask, dtype=np.uint8)
        for lab in range(1, num_labels):
            area = stats[lab, cv2.CC_STAT_AREA]
            if area >= min_area:
                out[labels == lab] = 1
        return out

    liver = (pred == 1) | (pred == 2)
    tumor = (pred == 2)

    liver = _remove_small(liver, min_liver_area)
    tumor = _remove_small(tumor, min_tumor_area)

    # enforce tumor subset of liver
    tumor = tumor & liver

    cleaned = np.zeros_like(pred, dtype=np.uint8)
    cleaned[liver > 0] = 1
    cleaned[tumor > 0] = 2
    return cleaned


def _ensure_uint8_grayscale(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _draw_contours(canvas_bgr: np.ndarray, mask: np.ndarray, color_bgr: tuple[int, int, int], thickness: int = 2):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0:
        cv2.drawContours(canvas_bgr, contours, -1, color_bgr, thickness)


def visualize_prediction(image, prediction, save_path=None):
    """
    Visualize prediction with contours:
    - liver region (class 1 + 2) : red contour
    - tumor region (class 2)     : blue contour
    Requirement: tumor is always within liver region by construction.
    """
    image = _ensure_uint8_grayscale(image)

    # Resize prediction to match original image size
    if prediction.shape != image.shape:
        prediction = cv2.resize(
            prediction.astype(np.uint8),
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    # Base canvas: original grayscale converted to BGR
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Postprocess to ensure tumor subset of liver region
    liver_region = (prediction == 1) | (prediction == 2)
    tumor_region = (prediction == 2)

    # Draw contours (BGR)
    _draw_contours(vis, liver_region, color_bgr=(0, 0, 255), thickness=2)  # red
    _draw_contours(vis, tumor_region, color_bgr=(255, 0, 0), thickness=2)  # blue

    if save_path:
        cv2.imwrite(save_path, vis)
    return vis


def create_comparison_image(original_image, prediction_vis, save_path=None):
    """Create side-by-side comparison of original image and prediction visualization with white background."""
    # Ensure original is 3-channel uint8 (grayscale converted to RGB)
    if len(original_image.shape) == 2:
        orig = np.stack([original_image] * 3, axis=-1)
    else:
        orig = original_image.copy()

    if orig.dtype != np.uint8:
        orig = np.clip(orig, 0, 255).astype(np.uint8)

    # Resize original if needed to match prediction visualization
    if orig.shape[:2] != prediction_vis.shape[:2]:
        orig = cv2.resize(
            orig,
            (prediction_vis.shape[1], prediction_vis.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    h, w = orig.shape[:2]
    
    # Create white background canvas
    # Add padding around images and space between them
    padding = 20
    gap = 10
    canvas_h = h + padding * 2 + 40  # Extra space for labels
    canvas_w = w * 2 + padding * 2 + gap
    
    comp = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255  # White background
    
    # Place original image on left (with padding)
    orig_y_start = padding + 40
    orig_y_end = orig_y_start + h
    orig_x_start = padding
    orig_x_end = orig_x_start + w
    comp[orig_y_start:orig_y_end, orig_x_start:orig_x_end] = orig
    
    # Place prediction image on right (with padding)
    pred_y_start = padding + 40
    pred_y_end = pred_y_start + h
    pred_x_start = padding + w + gap
    pred_x_end = pred_x_start + w
    comp[pred_y_start:pred_y_end, pred_x_start:pred_x_end] = prediction_vis

    # Add labels (black text on white background)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    text_color = (0, 0, 0)  # Black text

    cv2.putText(
        comp,
        "Original",
        (orig_x_start, 30),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )
    cv2.putText(
        comp,
        "Prediction",
        (pred_x_start, 30),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )

    if save_path:
        cv2.imwrite(save_path, comp)

    return comp


def _try_find_gt_mask_for_png(image_path: str) -> str | None:
    """
    If image_path looks like: .../data/<split>/images_png/volume-*.png
    try to find:            .../data/<split>/masks_png_vis/segmentation-*.png
    """
    p = image_path.replace("\\", "/")
    if "/images_png/" not in p:
        return None
    mask_path = p.replace("/images_png/", "/masks_png_vis/")
    base = os.path.basename(mask_path)
    if base.startswith("volume-"):
        base = "segmentation-" + base[len("volume-") :]
        mask_path = os.path.join(os.path.dirname(mask_path), base)
    if os.path.exists(mask_path):
        return mask_path
    return None


def create_triplet_image(original_image: np.ndarray, gt_vis: np.ndarray, pred_vis: np.ndarray, save_path: str):
    """Create side-by-side (Original | GT | Prediction) comparison on white background."""
    # Ensure original is 3-channel uint8
    if len(original_image.shape) == 2:
        orig = np.stack([original_image] * 3, axis=-1)
    else:
        orig = original_image.copy()
    if orig.dtype != np.uint8:
        orig = np.clip(orig, 0, 255).astype(np.uint8)

    h, w = orig.shape[:2]

    def _resize(img):
        if img.shape[:2] != (h, w):
            return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        return img

    gt_vis = _resize(gt_vis)
    pred_vis = _resize(pred_vis)

    padding = 20
    gap = 10
    label_h = 40
    canvas_h = h + padding * 2 + label_h
    canvas_w = w * 3 + padding * 2 + gap * 2
    comp = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255

    y0 = padding + label_h
    x0 = padding

    # Place three images
    comp[y0:y0 + h, x0:x0 + w] = orig
    comp[y0:y0 + h, x0 + (w + gap):x0 + (w + gap) + w] = gt_vis
    comp[y0:y0 + h, x0 + 2 * (w + gap):x0 + 2 * (w + gap) + w] = pred_vis

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    text_color = (0, 0, 0)
    cv2.putText(comp, "Original", (x0, 30), font, font_scale, text_color, thickness, cv2.LINE_AA)
    cv2.putText(comp, "GT", (x0 + (w + gap), 30), font, font_scale, text_color, thickness, cv2.LINE_AA)
    cv2.putText(comp, "Prediction", (x0 + 2 * (w + gap), 30), font, font_scale, text_color, thickness, cv2.LINE_AA)

    cv2.imwrite(save_path, comp)
    return comp

def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Initialize model
    model = UMamba(
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        base_dim=args.base_dim,
        depths=args.depths,
        img_size=args.img_size,
        patch_size=args.patch_size
    ).to(device)
    
    # Load checkpoint
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        state = checkpoint.get('model_state_dict', checkpoint)
        try:
            model.load_state_dict(state, strict=True)
            print(f'Loaded checkpoint from {args.checkpoint}')
        except RuntimeError as e:
            # Common case: old 2-class checkpoint vs new 3-class model head
            print(f'Warning: strict checkpoint load failed: {e}')
            print('Trying partial load (excluding final classification head)...')
            model_state = model.state_dict()
            filtered = {}
            skipped = []
            for k, v in state.items():
                if k in model_state and model_state[k].shape == v.shape:
                    filtered[k] = v
                else:
                    skipped.append(k)
            model.load_state_dict(filtered, strict=False)
            print(f'Partially loaded checkpoint from {args.checkpoint}')
            if len(skipped) > 0:
                print(f'Skipped {len(skipped)} keys.')
            # If we skipped many keys, it's likely the architecture (base_dim/depths/img_size/patch_size)
            # does NOT match training; partial loading would yield meaningless predictions.
            if len(skipped) > 20:
                raise RuntimeError(
                    "Checkpoint/model architecture mismatch (too many missing or shape-mismatched keys). "
                    "Make sure inference.py args (base_dim/depths/img_size/patch_size/num_classes) match training."
                )
    else:
        raise ValueError('Checkpoint path is required for inference')
    
    # Load image
    print(f'Loading NIfTI image: {args.image_path}')
    image_tensor, original_image = load_image(
        args.image_path, 
        args.img_size,
        slice_idx=args.slice_idx
    )
    
    # Predict
    print('Running inference...')
    prediction = predict(model, image_tensor, device)
    # Post-process to clean small artifacts / enforce tumor within liver
    prediction = postprocess_prediction(prediction)
    
    # Visualize
    print('Generating visualization...')
    visualization = visualize_prediction(
        original_image,
        prediction,
        save_path=args.output_path
    )
    
    # Save mask if requested
    if args.save_mask:
        base, ext = os.path.splitext(args.output_path)
        mask_path = f"{base}_mask{ext}"
        # Save predicted label mask as 8-bit PNG: values are {0,1,2}
        cv2.imwrite(mask_path, prediction.astype(np.uint8))
        print(f'Saved mask to: {mask_path}')

    # Create side-by-side comparison image
    base, ext = os.path.splitext(args.output_path)
    compare_path = f"{base}_compare{ext}"
    create_comparison_image(original_image, visualization, compare_path)
    print(f'Saved visualization to: {args.output_path}')
    print(f'Saved comparison image to: {compare_path}')
    # Also create Original | GT | Prediction triplet if GT mask exists for this PNG
    gt_mask_path = _try_find_gt_mask_for_png(args.image_path)
    if gt_mask_path is not None:
        gt_bgr = cv2.imread(gt_mask_path, cv2.IMREAD_COLOR)
        if gt_bgr is not None:
            # Convert vis colors back to labels: liver=green ->1, tumor=magenta ->2
            b, g, r = cv2.split(gt_bgr)
            out = np.zeros((gt_bgr.shape[0], gt_bgr.shape[1]), dtype=np.uint8)
            liver = (b == 0) & (g == 255) & (r == 0)
            tumor = (b == 255) & (g == 0) & (r == 255)
            out[liver] = 1
            out[tumor] = 2
            gt_vis = visualize_prediction(original_image, out, save_path=None)
            triplet_path = f"{base}_gt_compare{ext}"
            create_triplet_image(original_image, gt_vis, visualization, triplet_path)
            print(f'Saved GT comparison image to: {triplet_path}')
    liver_px = int(np.sum((prediction == 1) | (prediction == 2)))
    tumor_px = int(np.sum(prediction == 2))
    print(f'Liver pixels: {liver_px} / {prediction.size} ({100 * liver_px / prediction.size:.2f}%)')
    print(f'Tumor pixels: {tumor_px} / {prediction.size} ({100 * tumor_px / prediction.size:.2f}%)')


if __name__ == '__main__':
    import sys
    from pathlib import Path

    # Auto-run mode: no args needed
    if len(sys.argv) == 1:
        class Args:
            # Prefer PNG pipeline if present
            # (dataset conversion produces: ./data/train/images_png/*.png)
            # If set to None, script will auto-pick the first available image.
            # If you want to fix a specific image (e.g. volume-7.png), set it here.
            image_path = r'./data/train/images_png/volume-71.png'
            output_path = './prediction.png'
            save_mask = True
            slice_idx = None

            checkpoint = './outputs/checkpoints/best.pth'
            in_channels = 1
            num_classes = 3
            # Must match train.py auto-run defaults
            base_dim = 32
            depths = [1, 1, 1, 1]
            img_size = 192
            patch_size = 8

        # If image_path is None, auto-pick the first available image.
        if Args.image_path is None:
            cand_dirs = [
                Path('./data/val/images_png'),
                Path('./data/train/images_png'),
                Path('./data/val/images'),
                Path('./data/train/images'),
            ]
            img_path = None
            for d in cand_dirs:
                if d.is_dir():
                    for ext in ('*.png', '*.nii.gz', '*.nii'):
                        files = sorted(d.glob(ext))
                        if len(files) > 0:
                            img_path = str(files[0])
                            break
                if img_path:
                    break
            if img_path is None:
                raise FileNotFoundError("No input image found under ./data/(train|val)/(images_png|images)")
            Args.image_path = img_path
        main(Args())
    else:
        parser = argparse.ArgumentParser(description='Inference with U-Mamba for Liver/Tumor Segmentation (LiTS2017)')

        # Input/Output
        parser.add_argument('--image_path', type=str, required=True, help='Path to input image (.png/.nii/.nii.gz)')
        parser.add_argument('--output_path', type=str, default='./prediction.png', help='Path to save output visualization')
        parser.add_argument('--save_mask', action='store_true', help='Also save predicted label mask PNG')
        parser.add_argument('--slice_idx', type=int, default=None, help='Slice index for 3D NIfTI volumes')

        # Model arguments
        parser.add_argument('--checkpoint', type=str, default='./outputs/checkpoints/best.pth', help='Path to checkpoint file')
        parser.add_argument('--in_channels', type=int, default=1, help='Number of input channels')
        parser.add_argument('--num_classes', type=int, default=3, help='Number of classes (default 3 for LiTS)')
        parser.add_argument('--base_dim', type=int, default=32, help='Base dimension (match training)')
        parser.add_argument('--depths', type=int, nargs='+', default=[1, 1, 1, 1], help='Depths of each stage (match training)')
        parser.add_argument('--img_size', type=int, default=192, help='Image size (match training auto-run)')
        parser.add_argument('--patch_size', type=int, default=8, help='Patch size (match training auto-run)')

        args = parser.parse_args()
        main(args)

