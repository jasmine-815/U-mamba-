"""
Training script for U-Mamba liver tumor segmentation
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml
from pathlib import Path

from models.umamba import UMamba
from utils.dataset import create_dataloader
from utils.metrics import calculate_metrics, CombinedLoss


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    total_metrics = {'dice': 0.0, 'iou': 0.0, 'pixel_acc': 0.0}
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        
        # Calculate loss
        loss = criterion(outputs, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Calculate metrics
        with torch.no_grad():
            metrics = calculate_metrics(outputs, masks)
            total_metrics['dice'] += metrics['dice']
            total_metrics['iou'] += metrics['iou']
            total_metrics['pixel_acc'] += metrics['pixel_acc']
        
        total_loss += loss.item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dice': f'{metrics["dice"]:.4f}'
        })
    
    avg_loss = total_loss / len(dataloader)
    avg_metrics = {k: v / len(dataloader) for k, v in total_metrics.items()}
    
    return avg_loss, avg_metrics


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0.0
    total_metrics = {'dice': 0.0, 'iou': 0.0, 'pixel_acc': 0.0}
    
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc='Validating'):
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Calculate loss
            loss = criterion(outputs, masks)
            
            # Calculate metrics
            metrics = calculate_metrics(outputs, masks)
            total_metrics['dice'] += metrics['dice']
            total_metrics['iou'] += metrics['iou']
            total_metrics['pixel_acc'] += metrics['pixel_acc']
            
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    avg_metrics = {k: v / len(dataloader) for k, v in total_metrics.items()}
    
    return avg_loss, avg_metrics


def train_epoch_amp(model, dataloader, criterion, optimizer, scaler, device, epoch, grad_accum_steps: int = 1):
    """Train for one epoch with AMP + optional gradient accumulation (lower VRAM)."""
    model.train()
    total_loss = 0.0
    total_metrics = {'dice': 0.0, 'iou': 0.0, 'pixel_acc': 0.0}

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss = loss / max(1, grad_accum_steps)

        scaler.scale(loss).backward()

        if (batch_idx + 1) % max(1, grad_accum_steps) == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            metrics = calculate_metrics(outputs, masks)
            total_metrics['dice'] += metrics['dice']
            total_metrics['iou'] += metrics['iou']
            total_metrics['pixel_acc'] += metrics['pixel_acc']

        total_loss += loss.item() * max(1, grad_accum_steps)

        pbar.set_postfix({
            'loss': f'{(loss.item() * max(1, grad_accum_steps)):.4f}',
            'dice': f'{metrics["dice"]:.4f}'
        })

    avg_loss = total_loss / len(dataloader)
    avg_metrics = {k: v / len(dataloader) for k, v in total_metrics.items()}
    return avg_loss, avg_metrics


def validate_amp(model, dataloader, criterion, device):
    """Validate with AMP (saves VRAM)."""
    model.eval()
    total_loss = 0.0
    total_metrics = {'dice': 0.0, 'iou': 0.0, 'pixel_acc': 0.0}

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc='Validating'):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                outputs = model(images)
                loss = criterion(outputs, masks)
            metrics = calculate_metrics(outputs, masks)
            total_metrics['dice'] += metrics['dice']
            total_metrics['iou'] += metrics['iou']
            total_metrics['pixel_acc'] += metrics['pixel_acc']
            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    avg_metrics = {k: v / len(dataloader) for k, v in total_metrics.items()}
    return avg_loss, avg_metrics


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        # Speedups for Ampere+ GPUs (safe for training)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'logs'), exist_ok=True)
    
    # Initialize model
    model = UMamba(
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        base_dim=args.base_dim,
        depths=args.depths,
        img_size=args.img_size,
        patch_size=args.patch_size
    ).to(device)
    
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')
    
    # Loss function
    criterion = CombinedLoss(
        dice_weight=args.dice_weight,
        ce_weight=args.ce_weight
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.min_lr
    )
    
    # Data loaders
    train_loader = create_dataloader(
        data_dir=args.data_dir,
        mode='train',
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        augment=True
    )

    # Validation loader (fallback to train split if val split is missing)
    val_images_dir = os.path.join(args.data_dir, 'val', 'images')
    val_masks_dir = os.path.join(args.data_dir, 'val', 'masks')
    has_val = os.path.isdir(val_images_dir) and os.path.isdir(val_masks_dir)

    if has_val:
        val_mode = 'val'
        print("Using validation split: data/val/")
    else:
        val_mode = 'train'
        print("Warning: data/val/ not found. Falling back to train split for validation (no augmentation).")

    val_loader = create_dataloader(
        data_dir=args.data_dir,
        mode=val_mode,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        augment=False
    )
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, 'logs'))

    # AMP scaler
    use_amp = getattr(args, 'use_amp', True) and (device.type == 'cuda')
    grad_accum_steps = int(getattr(args, 'grad_accum_steps', 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    # Training loop
    best_dice = 0.0
    for epoch in range(1, args.epochs + 1):
        # Train
        if use_amp:
            train_loss, train_metrics = train_epoch_amp(
                model, train_loader, criterion, optimizer, scaler, device, epoch, grad_accum_steps=grad_accum_steps
            )
        else:
            train_loss, train_metrics = train_epoch(
                model, train_loader, criterion, optimizer, device, epoch
            )
        
        # Validate
        if use_amp:
            val_loss, val_metrics = validate_amp(model, val_loader, criterion, device)
        else:
            val_loss, val_metrics = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step()
        
        # Log metrics
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('Dice/Train', train_metrics['dice'], epoch)
        writer.add_scalar('Dice/Val', val_metrics['dice'], epoch)
        writer.add_scalar('IoU/Train', train_metrics['iou'], epoch)
        writer.add_scalar('IoU/Val', val_metrics['iou'], epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Print metrics
        print(f'\nEpoch {epoch}/{args.epochs}:')
        print(f'Train - Loss: {train_loss:.4f}, Dice: {train_metrics["dice"]:.4f}, '
              f'IoU: {train_metrics["iou"]:.4f}')
        print(f'Val   - Loss: {val_loss:.4f}, Dice: {val_metrics["dice"]:.4f}, '
              f'IoU: {val_metrics["iou"]:.4f}')
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_dice': val_metrics['dice']
        }
        
        # Save latest
        torch.save(
            checkpoint,
            os.path.join(args.output_dir, 'checkpoints', 'latest.pth')
        )
        
        # Save best
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            torch.save(
                checkpoint,
                os.path.join(args.output_dir, 'checkpoints', 'best.pth')
            )
            print(f'New best model saved! Dice: {best_dice:.4f}')
    
    writer.close()
    print('Training completed!')


if __name__ == '__main__':
    import sys

    # Auto-run mode: no args needed
    if len(sys.argv) == 1:
        class Args:
            # Data
            data_dir = './data'          # dataset root; dataset.py will auto-prefer *_png folders if present
            output_dir = './outputs'

            # Model (LiTS2017 multi-class)
            in_channels = 1
            num_classes = 3  # 0=bg,1=liver,2=tumor
            # Smaller model by default to reduce VRAM
            base_dim = 32
            depths = [1, 1, 1, 1]
            # IMPORTANT: this model's Mamba SSM is O(N) with a Python loop.
            # Reduce sequence length N=(img_size/patch_size)^2 to avoid "looks stuck".
            img_size = 192
            patch_size = 8

            # Training
            # Smaller batch to reduce VRAM
            batch_size = 2
            epochs = 200
            learning_rate = 1e-4
            min_lr = 1e-6
            weight_decay = 1e-4
            dice_weight = 0.5
            ce_weight = 0.5
            num_workers = 0  # safer default on Windows
            use_amp = True
            grad_accum_steps = 1

        main(Args())
    else:
        # CLI mode (still supported)
        parser = argparse.ArgumentParser(description='Train U-Mamba for Liver/Tumor Segmentation (LiTS2017)')

        # Data arguments
        parser.add_argument('--data_dir', type=str, default='./data',
                            help='Root directory of dataset')
        parser.add_argument('--output_dir', type=str, default='./outputs',
                            help='Output directory for checkpoints and logs')

        # Model arguments
        parser.add_argument('--in_channels', type=int, default=1,
                            help='Number of input channels')
        parser.add_argument('--num_classes', type=int, default=3,
                            help='Number of classes (default 3 for LiTS: bg/liver/tumor)')
        parser.add_argument('--base_dim', type=int, default=64,
                            help='Base dimension')
        parser.add_argument('--depths', type=int, nargs='+', default=[2, 2, 2, 2],
                            help='Depths of each stage')
        parser.add_argument('--img_size', type=int, default=256,
                            help='Image size')
        parser.add_argument('--patch_size', type=int, default=4,
                            help='Patch size')

        # Training arguments
        parser.add_argument('--batch_size', type=int, default=8,
                            help='Batch size')
        parser.add_argument('--epochs', type=int, default=50,
                            help='Number of epochs')
        parser.add_argument('--learning_rate', type=float, default=1e-4,
                            help='Learning rate')
        parser.add_argument('--min_lr', type=float, default=1e-6,
                            help='Minimum learning rate')
        parser.add_argument('--weight_decay', type=float, default=1e-4,
                            help='Weight decay')
        parser.add_argument('--dice_weight', type=float, default=0.5,
                            help='Weight for dice loss')
        parser.add_argument('--ce_weight', type=float, default=0.5,
                            help='Weight for cross-entropy loss')
        parser.add_argument('--num_workers', type=int, default=0,
                            help='Number of data loading workers')

        args = parser.parse_args()
        main(args)

