#!/usr/bin/env python
"""
Profile data loading for E-72 to find bottleneck
"""
import time
import json
from data.data_loader import SHAPValueLoader, DatasetMixer, FeatureLoader
from configs.configs import get_config

def profile_step(name, func):
    """Profile a single step"""
    print(f"\n{'='*60}")
    print(f"Profiling: {name}")
    print(f"{'='*60}")
    start = time.time()
    result = func()
    elapsed = time.time() - start
    print(f"Time: {elapsed:.2f}s")
    return result, elapsed

def main():
    print("E-72 Data Loading Profiling")
    print("="*60)
    
    # Load config
    config = get_config('v1.3')
    
    # Load test config
    with open('configs/test_configs.json', 'r') as f:
        all_configs = json.load(f)
    test_config = all_configs['E-72']
    
    print(f"\nTest Configuration:")
    print(f"  Real: {test_config['real']}")
    print(f"  Synthetic: {test_config['syn']}")
    
    # Step 1: Load SHAP values
    shap_loader, t1 = profile_step(
        "Load SHAP values",
        lambda: SHAPValueLoader(config.data.shap_csv_path)
    )
    
    # Step 2: Initialize feature loader
    feature_loader, t2 = profile_step(
        "Initialize FeatureLoader",
        lambda: FeatureLoader(config.data.feature_base_path)
    )
    
    # Step 3: Initialize mixer
    mixer, t3 = profile_step(
        "Initialize DatasetMixer",
        lambda: DatasetMixer(feature_loader)
    )
    
    # Step 4: Mix train dataset
    def mix_train():
        print("  Mixing train data...")
        samples, features = mixer.mix_datasets(test_config, 'train')
        print(f"  Train samples: {len(samples)}")
        print(f"  Features shape: {features.shape}")
        return samples, features
    
    train_data, t4 = profile_step("Mix train dataset", mix_train)
    
    # Step 5: Mix val dataset
    def mix_val():
        print("  Mixing val data...")
        samples, features = mixer.mix_datasets(test_config, 'val')
        print(f"  Val samples: {len(samples)}")
        print(f"  Features shape: {features.shape}")
        return samples, features
    
    val_data, t5 = profile_step("Mix val dataset", mix_val)
    
    # Step 6: Mix test dataset
    def mix_test():
        print("  Mixing test data...")
        samples, features = mixer.mix_datasets(test_config, 'test')
        print(f"  Test samples: {len(samples)}")
        print(f"  Features shape: {features.shape}")
        return samples, features
    
    test_data, t6 = profile_step("Mix test dataset", mix_test)
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"1. Load SHAP values:      {t1:>8.2f}s")
    print(f"2. Init FeatureLoader:    {t2:>8.2f}s")
    print(f"3. Init DatasetMixer:     {t3:>8.2f}s")
    print(f"4. Mix train dataset:     {t4:>8.2f}s  ({len(train_data[0])} samples)")
    print(f"5. Mix val dataset:       {t5:>8.2f}s  ({len(val_data[0])} samples)")
    print(f"6. Mix test dataset:      {t6:>8.2f}s  ({len(test_data[0])} samples)")
    print(f"{'='*60}")
    total = t1 + t2 + t3 + t4 + t5 + t6
    print(f"TOTAL:                    {total:>8.2f}s")
    print(f"{'='*60}")
    
    # Bottleneck analysis
    times = [('Load SHAP', t1), ('Init Loader', t2), ('Init Mixer', t3),
             ('Mix train', t4), ('Mix val', t5), ('Mix test', t6)]
    times_sorted = sorted(times, key=lambda x: x[1], reverse=True)
    
    print("\nBottleneck Analysis (sorted by time):")
    for name, t in times_sorted:
        percentage = (t / total) * 100
        print(f"  {name:20s}: {t:>8.2f}s ({percentage:>5.1f}%)")

if __name__ == "__main__":
    main()
