"""
Memory-optimized configuration overrides for large datasets
"""

def get_memory_optimized_config(config, dataset_size):
    """
    Adjust configuration based on dataset size to prevent CUDA OOM
    
    Args:
        config: Base configuration
        dataset_size: Number of training samples
    
    Returns:
        Modified configuration
    """
    # Small dataset (< 1000 samples): use default settings
    if dataset_size < 1000:
        return config
    
    # Medium dataset (1000-5000 samples): reduce batch size slightly
    elif dataset_size < 5000:
        config.training.batch_size = 16
        config.training.shap_interval = 150
        return config
    
    # Large dataset (5000-10000 samples): more aggressive reduction
    elif dataset_size < 10000:
        config.training.batch_size = 16
        config.training.shap_interval = 200
        config.training.background_samples = 16
        return config
    
    # Very large dataset (>= 10000 samples): maximum optimization
    else:
        config.training.batch_size = 8
        config.training.shap_interval = 0  # Disable SHAP calculation during training
        config.training.background_samples = 16
        # Also reduce gradient accumulation
        config.training.gradient_accumulation_steps = 4  # Effective batch size = 8 * 4 = 32
        return config


def estimate_memory_usage(config, num_samples):
    """
    Estimate GPU memory usage
    
    Returns:
        Estimated memory in MB
    """
    # Model parameters
    hidden_dim = config.model.hidden_dim
    num_layers = config.model.num_lstm_layers
    num_heads = config.model.num_attention_heads
    
    # Rough estimation
    model_params = (
        hidden_dim * hidden_dim * num_layers * 8 +  # LSTM
        hidden_dim * num_heads * 4 +  # Attention
        hidden_dim * 6 * 4  # FC layers
    )
    
    # Model memory (weights + gradients + optimizer states)
    model_memory = model_params * 4 * 3 / 1024 / 1024  # bytes to MB
    
    # Batch memory
    batch_size = config.training.batch_size
    seq_len = 900  # approximate max sequence length
    feature_dim = 39
    
    batch_memory = batch_size * seq_len * feature_dim * 4 / 1024 / 1024
    
    # Activation memory (rough estimate)
    activation_memory = batch_size * hidden_dim * 2 * num_layers * 4 / 1024 / 1024
    
    total = model_memory + batch_memory + activation_memory
    
    return {
        'model': model_memory,
        'batch': batch_memory,
        'activation': activation_memory,
        'total': total
    }
