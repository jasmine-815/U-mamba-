"""Test script to verify all imports work correctly"""

print("Testing imports...")

try:
    import numpy as np
    print(f"[OK] numpy imported successfully (version: {np.__version__})")
except ImportError as e:
    print(f"[FAIL] numpy import failed: {e}")

try:
    import torch
    print(f"[OK] torch imported successfully (version: {torch.__version__})")
except ImportError as e:
    print(f"[FAIL] torch import failed: {e}")

try:
    import cv2
    print(f"[OK] cv2 imported successfully (version: {cv2.__version__})")
except ImportError as e:
    print(f"[FAIL] cv2 import failed: {e}")

try:
    from utils.dataset import LiverTumorDataset
    print("[OK] utils.dataset imported successfully")
except ImportError as e:
    print(f"[FAIL] utils.dataset import failed: {e}")

print("\nAll imports tested!")

