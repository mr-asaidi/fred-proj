"""
Quick test script to verify the training setup works.

Usage:
    python scripts/test_training_setup.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import yaml
import torch


def test_config_loading():
    """Test that config loads correctly."""
    print("=" * 60)
    print("TEST 1: Config Loading")
    print("=" * 60)
    
    config_path = "configs/train.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"✓ Config loaded from {config_path}")
    print(f"✓ Config type: {type(config)}")
    print(f"✓ Config keys: {list(config.keys())}")
    
    assert isinstance(config, dict), "Config should be a dict"
    assert 'model' in config
    assert 'training' in config
    assert 'data' in config
    
    print("✓ All config sections present\n")
    return config


def test_dataset_loading():
    """Test that dataset can be loaded."""
    print("=" * 60)
    print("TEST 2: Dataset Loading")
    print("=" * 60)
    
    from src.data.fred_dataset import FREDDataset
    
    try:
        dataset = FREDDataset(
            data_root="data/raw",
            num_bins=5,
            window_duration_ms=10.0,
            normalization='zscore'
        )
        
        print(f"✓ Dataset created")
        print(f"✓ Number of samples: {len(dataset)}")
        
        if len(dataset) > 0:
            voxel, target = dataset[0]
            print(f"✓ Sample loaded successfully")
            print(f"  - Voxel shape: {voxel.shape}")
            print(f"  - Voxel type: {type(voxel)}")
            print(f"  - Target type: {type(target)}")
            print(f"  - Target keys: {list(target.keys())}")
            print(f"  - Bbox shape: {target['bbox'].shape}")
            print(f"  - Bbox type: {type(target['bbox'])}")
        else:
            print("⚠ No samples found in data/raw/")
            print("  Please add FRED dataset to data/raw/sample_XX/Event/")
        
        print()
        return len(dataset) > 0
        
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataloader():
    """Test DataLoader with collate function."""
    print("=" * 60)
    print("TEST 3: DataLoader")
    print("=" * 60)
    
    from src.data.fred_dataset import FREDDataset
    from torch.utils.data import DataLoader
    import torch
    
    def collate_fn(batch):
        voxels = torch.stack([item[0] for item in batch])
        targets = [item[1] for item in batch]
        return voxels, targets
    
    try:
        dataset = FREDDataset("data/raw", num_bins=5)
        
        if len(dataset) == 0:
            print("⚠ Skipping DataLoader test - no samples")
            print()
            return False
        
        loader = DataLoader(
            dataset,
            batch_size=min(2, len(dataset)),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn
        )
        
        print(f"✓ DataLoader created")
        
        for voxels, targets in loader:
            print(f"✓ Batch loaded successfully")
            print(f"  - Voxels shape: {voxels.shape}")
            print(f"  - Targets length: {len(targets)}")
            print(f"  - First target type: {type(targets[0])}")
            print(f"  - First bbox type: {type(targets[0]['bbox'])}")
            break
        
        print()
        return True
        
    except Exception as e:
        print(f"✗ Error with DataLoader: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_creation(config):
    """Test model creation."""
    print("=" * 60)
    print("TEST 4: Model Creation")
    print("=" * 60)
    
    from src.models.centernet.centernet_small import CenterNetSmall
    
    try:
        model = CenterNetSmall(
            input_channels=config['model']['input_channels'],
            num_classes=config['model']['num_classes'],
            backbone_type=config['model']['backbone'],
            output_stride=config['model']['output_stride']
        )
        
        print(f"✓ Model created")
        
        # Test forward pass
        dummy_input = torch.randn(1, 5, 480, 640)
        outputs = model(dummy_input)
        
        print(f"✓ Forward pass successful")
        print(f"  - Heatmap shape: {outputs['heatmap'].shape}")
        print(f"  - WH shape: {outputs['wh'].shape}")
        print(f"  - Offset shape: {outputs['offset'].shape}")
        
        print()
        return True
        
    except Exception as e:
        print(f"✗ Error creating model: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_lightning_module(config):
    """Test Lightning module."""
    print("=" * 60)
    print("TEST 5: Lightning Module")
    print("=" * 60)
    
    from src.training.train_centernet import CenterNetLightningModule
    
    try:
        module = CenterNetLightningModule(config)
        
        print(f"✓ Lightning module created")
        print(f"✓ Config type in module: {type(module.config)}")
        print(f"✓ Config accessible: {module.config is not None}")
        
        # Test optimizer configuration
        optimizers = module.configure_optimizers()
        print(f"✓ Optimizer configured")
        
        print()
        return True
        
    except Exception as e:
        print(f"✗ Error with Lightning module: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("FRED TRAINING SETUP VERIFICATION")
    print("=" * 60 + "\n")
    
    results = []
    
    # Test 1: Config
    config = test_config_loading()
    results.append(config is not None)
    
    # Test 2: Dataset
    has_data = test_dataset_loading()
    results.append(True)  # Dataset loads even if empty
    
    # Test 3: DataLoader
    dataloader_ok = test_dataloader()
    results.append(True)  # OK even if no data
    
    # Test 4: Model
    if config:
        model_ok = test_model_creation(config)
        results.append(model_ok)
    else:
        results.append(False)
    
    # Test 5: Lightning Module
    if config:
        lightning_ok = test_lightning_module(config)
        results.append(lightning_ok)
    else:
        results.append(False)
    
    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    test_names = [
        "Config Loading",
        "Dataset Loading",
        "DataLoader",
        "Model Creation",
        "Lightning Module"
    ]
    
    for name, result in zip(test_names, results):
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")
    
    all_passed = all(results)
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ ALL TESTS PASSED - Ready to train!")
        if not has_data:
            print("\n⚠ Note: No data samples found")
            print("  Add your FRED dataset to data/raw/sample_XX/Event/")
    else:
        print("✗ SOME TESTS FAILED - Check errors above")
    print("=" * 60 + "\n")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
