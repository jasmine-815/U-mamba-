"""
Test script to verify model architecture
"""

import torch
from models.umamba import UMamba

def test_model():
    """Test U-Mamba model"""
    print("Testing U-Mamba model...")
    
    # Create model
    model = UMamba(
        in_channels=1,
        num_classes=2,
        base_dim=64,
        depths=[2, 2, 2, 2],
        img_size=256,
        patch_size=4
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Configuration:")
    print(f"  Input channels: 1")
    print(f"  Output classes: 2")
    print(f"  Base dimension: 64")
    print(f"  Depths: [2, 2, 2, 2]")
    print(f"  Image size: 256x256")
    print(f"  Patch size: 4x4")
    print(f"\nParameters:")
    print(f"  Total parameters: {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    x = torch.randn(2, 1, 256, 256)
    print(f"  Input shape: {x.shape}")
    
    model.eval()
    with torch.no_grad():
        y = model(x)
        print(f"  Output shape: {y.shape}")
        print(f"  Output min: {y.min().item():.4f}, max: {y.max().item():.4f}")
    
    # Test with different batch sizes
    print("\nTesting with different batch sizes...")
    for bs in [1, 4, 8]:
        x = torch.randn(bs, 1, 256, 256)
        with torch.no_grad():
            y = model(x)
            print(f"  Batch size {bs}: Input {x.shape} -> Output {y.shape}")
    
    # Test with different image sizes
    print("\nTesting with different image sizes...")
    for size in [128, 256, 512]:
        model_test = UMamba(
            in_channels=1,
            num_classes=2,
            base_dim=64,
            depths=[2, 2, 2, 2],
            img_size=size,
            patch_size=4
        )
        x = torch.randn(1, 1, size, size)
        with torch.no_grad():
            y = model_test(x)
            print(f"  Image size {size}x{size}: Input {x.shape} -> Output {y.shape}")
    
    print("\n✓ All tests passed!")


if __name__ == '__main__':
    test_model()

