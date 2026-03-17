"""
Test script to verify file naming and sorting for segmentation-*.nii format
"""

import re

def natural_sort_key(filename):
    """Natural sort key for filenames with numbers"""
    parts = re.split(r'(\d+)', filename)
    return [int(part) if part.isdigit() else part.lower() for part in parts]

def test_file_sorting():
    """Test that files are sorted correctly"""
    # Simulate file list
    test_files = [
        'segmentation-28.nii',
        'segmentation-1.nii',
        'segmentation-10.nii',
        'segmentation-2.nii',
        'segmentation-20.nii',
        'segmentation-3.nii',
    ]
    
    print("Original order:")
    for f in test_files:
        print(f"  {f}")
    
    # Sort with natural sort
    sorted_files = sorted(test_files, key=natural_sort_key)
    
    print("\nSorted order (natural sort):")
    for f in sorted_files:
        print(f"  {f}")
    
    # Expected order
    expected = [
        'segmentation-1.nii',
        'segmentation-2.nii',
        'segmentation-3.nii',
        'segmentation-10.nii',
        'segmentation-20.nii',
        'segmentation-28.nii',
    ]
    
    print("\nExpected order:")
    for f in expected:
        print(f"  {f}")
    
    if sorted_files == expected:
        print("\n[PASS] Sorting test passed!")
    else:
        print("\n[FAIL] Sorting test failed!")
        print(f"Got: {sorted_files}")
        print(f"Expected: {expected}")

def test_file_matching():
    """Test image-mask file matching (segmentation-* -> volume-*)"""
    image_files = [
        'segmentation-1.nii',
        'segmentation-2.nii',
        'segmentation-28.nii',
    ]
    
    mask_files = [
        'volume-1.nii',
        'volume-2.nii',
        'volume-28.nii',
    ]
    
    print("\nFile matching test:")
    print("Image files:")
    for f in image_files:
        print(f"  {f}")
    
    print("\nMask files:")
    for f in mask_files:
        print(f"  {f}")
    
    # Use the same mapping logic as dataset code
    try:
        from utils.dataset import LiverTumorDataset
        mapper = LiverTumorDataset.image_to_mask_filename
    except Exception:
        mapper = None

    # Check if all images have corresponding masks
    missing = []
    for img in image_files:
        expected_mask = None
        if mapper is not None:
            # mapper is an instance method; call it with a dummy self (None is fine)
            expected_mask = mapper(None, img)
        else:
            # Fallback mapping
            expected_mask = img.replace("segmentation-", "volume-", 1)

        if expected_mask not in mask_files:
            missing.append(f"{img} -> {expected_mask}")
    
    if not missing:
        print("\n[PASS] All image files have corresponding mask files!")
    else:
        print(f"\n[FAIL] Missing mask files: {missing}")

if __name__ == '__main__':
    test_file_sorting()
    test_file_matching()

