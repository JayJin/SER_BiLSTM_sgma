"""
E-72 specific optimization configuration
Extreme memory-saving settings for very large datasets
"""

def get_e72_optimized_settings():
    """
    Get optimized settings specifically for E-72 and similar large test cases
    
    E-72 configuration:
    - emodb 100% + CE-EN 75% + CE-KO 75% + CE-CH 75% + CE-JP 75% = 400% data
    - ~13,000 training samples
    - Requires aggressive memory optimization
    """
    return {
        # Data loading
        'use_chunked': True,
        'chunk_size': 500,  # Smaller chunks for better memory distribution
        
        # Training
        'batch_size': 4,  # Very small batch size
        'gradient_accumulation_steps': 8,  # Accumulate to effective batch_size=32
        'num_workers': 2,  # Reduce parallel loading
        
        # SHAP
        'shap_interval': 0,  # Disable SHAP during training
        'background_samples': 0,
        
        # Memory management
        'clear_cache_interval': 20,  # Clear cache every 20 batches
        'pin_memory': False,  # Disable pinned memory to save GPU memory
        
        # Sequence length
        'max_seq_len': 400,  # Further reduce sequence length
        
        # Early stopping
        'patience': 10,  # Shorter patience to finish faster
        
        # Checkpointing
        'save_interval': 999999,  # Don't save intermediate checkpoints
    }


def apply_e72_optimization(config, test_case: str):
    """
    Apply E-72 optimizations if test case matches
    
    Args:
        config: Base experiment configuration
        test_case: Test case identifier
        
    Returns:
        Modified config with E-72 optimizations applied
    """
    if test_case != 'E-72':
        return config
    
    print("\n" + "="*80)
    print("E-72 EXTREME OPTIMIZATION MODE ACTIVATED")
    print("="*80)
    
    settings = get_e72_optimized_settings()
    
    # Apply settings
    config.training.batch_size = settings['batch_size']
    config.training.gradient_accumulation_steps = settings['gradient_accumulation_steps']
    config.training.shap_interval = settings['shap_interval']
    config.training.background_samples = settings['background_samples']
    config.training.patience = settings['patience']
    
    print(f"  Batch size: {settings['batch_size']} (effective: {settings['batch_size'] * settings['gradient_accumulation_steps']})")
    print(f"  Chunk size: {settings['chunk_size']}")
    print(f"  SHAP interval: {settings['shap_interval']} (disabled)")
    print(f"  Max seq length: {settings['max_seq_len']}")
    print(f"  Num workers: {settings['num_workers']}")
    print(f"  Cache clear interval: {settings['clear_cache_interval']} batches")
    print("="*80 + "\n")
    
    return config, settings


if __name__ == "__main__":
    # Test
    from configs.configs import get_config
    
    config = get_config('v1.3')
    config, settings = apply_e72_optimization(config, 'E-72')
    
    print(f"\nOptimized config:")
    print(f"  batch_size: {config.training.batch_size}")
    print(f"  gradient_accumulation_steps: {config.training.gradient_accumulation_steps}")
    print(f"  shap_interval: {config.training.shap_interval}")
    print(f"\nSettings dict:")
    for key, value in settings.items():
        print(f"  {key}: {value}")
