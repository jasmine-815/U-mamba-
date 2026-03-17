"""
Evaluation script for U-Mamba liver tumor segmentation
"""

import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
import cv2
from pathlib import Path

from models.umamba import UMamba
from utils.dataset import create_dataloader
from utils.metrics import calculate_metrics


def evaluate(model, dataloader, device, save_dir=None):
    """Evaluate the model"""
    model.eval()
    total_metrics = {
        'dice': 0.0,
        'iou': 0.0,
        'pixel_acc': 0.0,
        'sensitivity': 0.0,
        'specificity': 0.0
    }
    
    all_results = []
    
    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(tqdm(dataloader, desc='Evaluating')):
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Calculate metrics
            metrics = calculate_metrics(outputs, masks)
            
            for key in total_metrics:
                total_metrics[key] += metrics[key]
            
            # Save predictions if requested
            if save_dir:
                preds = torch.softmax(outputs, dim=1)
                preds = preds.argmax(dim=1).cpu().numpy()
                
                for i in range(images.shape[0]):
                    img = images[i].cpu().numpy()[0]
                    mask = masks[i].cpu().numpy()
                    pred = preds[i]
                    
                    # Denormalize image
                    img = ((img + 1) / 2 * 255).astype(np.uint8)
                    
                    # Save visualization
                    vis = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
                    vis[:, :, 0] = img
                    vis[:, :, 1] = img
                    vis[:, :, 2] = img
                    
                    # Overlay ground truth (green)
                    vis[mask == 1, 1] = 255
                    vis[mask == 1, 0] = 0
                    vis[mask == 1, 2] = 0
                    
                    # Overlay prediction (red)
                    vis[pred == 1, 0] = 255
                    vis[pred == 1, 1] = 0
                    vis[pred == 1, 2] = 0
                    
                    # Save
                    save_path = os.path.join(save_dir, f'pred_{batch_idx}_{i}.png')
                    cv2.imwrite(save_path, vis)
    
    # Average metrics
    avg_metrics = {k: v / len(dataloader) for k, v in total_metrics.items()}
    
    return avg_metrics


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
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f'Loaded checkpoint from {args.checkpoint}')
        if 'epoch' in checkpoint:
            print(f'Checkpoint epoch: {checkpoint["epoch"]}')
    else:
        print('Warning: No checkpoint provided, using random weights')
    
    # Create save directory
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    
    # Data loader
    test_loader = create_dataloader(
        data_dir=args.data_dir,
        mode=args.mode,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        augment=False
    )
    
    # Evaluate
    metrics = evaluate(model, test_loader, device, save_dir=args.save_dir)
    
    # Print results
    print('\n' + '='*50)
    print('Evaluation Results:')
    print('='*50)
    for key, value in metrics.items():
        print(f'{key:20s}: {value:.4f}')
    print('='*50)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate U-Mamba for Liver Tumor Segmentation')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Root directory of dataset')
    parser.add_argument('--mode', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='Dataset split to evaluate')
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint file')
    parser.add_argument('--in_channels', type=int, default=1,
                        help='Number of input channels')
    parser.add_argument('--num_classes', type=int, default=2,
                        help='Number of classes')
    parser.add_argument('--base_dim', type=int, default=64,
                        help='Base dimension')
    parser.add_argument('--depths', type=int, nargs='+', default=[2, 2, 2, 2],
                        help='Depths of each stage')
    parser.add_argument('--img_size', type=int, default=256,
                        help='Image size')
    parser.add_argument('--patch_size', type=int, default=4,
                        help='Patch size')
    
    # Evaluation arguments
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Directory to save prediction visualizations')
    
    args = parser.parse_args()
    main(args)

