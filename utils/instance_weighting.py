"""
Instance Weighting Utilities

Provides functions for:
1. Temperature scaling (smoothing)
2. Weight clipping
3. Weight normalization
4. Hard selection (threshold-based filtering)
"""

import numpy as np
import torch
from typing import Optional, Tuple


def smooth_weights(scores: np.ndarray, 
                  temperature: float = 1.0) -> np.ndarray:
    """
    Apply temperature scaling to similarity scores.
    
    Higher temperature -> more uniform weights
    Lower temperature -> more peaked distribution
    
    Formula: smoothed_weight = score ^ (1 / temperature)
    
    Args:
        scores: (N,) similarity scores in [0, 1]
        temperature: Temperature parameter (> 0)
    
    Returns:
        smoothed_scores: (N,) smoothed scores
    
    Examples:
        >>> scores = np.array([0.5, 0.7, 0.9])
        >>> smooth_weights(scores, temperature=1.0)  # No change
        array([0.5, 0.7, 0.9])
        >>> smooth_weights(scores, temperature=2.0)  # More uniform
        array([0.707, 0.837, 0.949])
        >>> smooth_weights(scores, temperature=0.5)  # More peaked
        array([0.25, 0.49, 0.81])
    """
    if temperature <= 0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    
    if temperature == 1.0:
        return scores  # No smoothing
    
    return np.power(scores, 1.0 / temperature)


def clip_weights(weights: np.ndarray, 
                max_clip: float = 2.0, 
                min_clip: float = 0.0) -> np.ndarray:
    """
    Clip weights to prevent excessive influence.
    
    Args:
        weights: (N,) weight values
        max_clip: Maximum allowed weight
        min_clip: Minimum allowed weight
    
    Returns:
        clipped_weights: (N,) weights clipped to [min_clip, max_clip]
    
    Examples:
        >>> weights = np.array([0.1, 1.0, 2.5, 3.0])
        >>> clip_weights(weights, max_clip=2.0)
        array([0.1, 1.0, 2.0, 2.0])
    """
    return np.clip(weights, min_clip, max_clip)


def normalize_weights(weights: np.ndarray, 
                     strategy: str = 'none') -> np.ndarray:
    """
    Normalize weights according to strategy.
    
    Args:
        weights: (N,) weight values
        strategy: Normalization strategy
            - 'none': No normalization
            - 'sum': Normalize so sum(weights) = len(weights)
            - 'mean': Normalize so mean(weights) = 1.0
            - 'max': Normalize so max(weights) = 1.0
    
    Returns:
        normalized_weights: (N,) normalized weights
    """
    if strategy == 'none':
        return weights
    elif strategy == 'sum':
        # Sum normalization: sum(weights) = N
        return weights * (len(weights) / (weights.sum() + 1e-8))
    elif strategy == 'mean':
        # Mean normalization: mean(weights) = 1.0
        return weights / (weights.mean() + 1e-8)
    elif strategy == 'max':
        # Max normalization: max(weights) = 1.0
        return weights / (weights.max() + 1e-8)
    else:
        raise ValueError(f"Unknown normalization strategy: {strategy}")


def apply_hard_threshold(scores: np.ndarray, 
                        threshold: Optional[float] = None) -> np.ndarray:
    """
    Apply hard threshold to filter out low-quality samples.
    
    Samples with score < threshold get weight 0.0 (excluded)
    
    Args:
        scores: (N,) similarity scores
        threshold: Minimum score threshold (None = no filtering)
    
    Returns:
        filtered_scores: (N,) scores with values below threshold set to 0
    """
    if threshold is None:
        return scores
    
    filtered = scores.copy()
    filtered[filtered < threshold] = 0.0
    return filtered


def compute_instance_weights(similarity_scores: np.ndarray,
                            is_synthetic: np.ndarray,
                            temperature: float = 1.0,
                            clip_max: float = 2.0,
                            clip_min: float = 0.0,
                            hard_threshold: Optional[float] = None,
                            normalization: str = 'none') -> np.ndarray:
    """
    Compute final instance weights for training.
    
    Pipeline:
    1. Original samples: weight = 1.0
    2. Synthetic samples:
       a. Apply hard threshold (optional)
       b. Apply temperature smoothing
       c. Apply clipping
       d. Apply normalization
    
    Args:
        similarity_scores: (N,) similarity scores for all samples
        is_synthetic: (N,) boolean mask (True = synthetic, False = original)
        temperature: Temperature for smoothing
        clip_max: Maximum weight
        clip_min: Minimum weight
        hard_threshold: Hard selection threshold (None = no filtering)
        normalization: Normalization strategy
    
    Returns:
        weights: (N,) final instance weights
    """
    weights = np.ones_like(similarity_scores, dtype=np.float32)
    
    # Process synthetic samples
    syn_mask = is_synthetic
    syn_scores = similarity_scores[syn_mask]
    
    if len(syn_scores) > 0:
        # 1. Hard threshold (optional)
        if hard_threshold is not None:
            syn_scores = apply_hard_threshold(syn_scores, hard_threshold)
        
        # 2. Temperature smoothing
        syn_weights = smooth_weights(syn_scores, temperature)
        
        # 3. Clipping
        syn_weights = clip_weights(syn_weights, clip_max, clip_min)
        
        # 4. Assign to output
        weights[syn_mask] = syn_weights
    
    # 5. Normalization (applied to all weights)
    weights = normalize_weights(weights, normalization)
    
    return weights


def compute_weighted_loss(loss_per_sample: torch.Tensor,
                         weights: torch.Tensor,
                         reduction: str = 'mean') -> torch.Tensor:
    """
    Compute weighted loss.
    
    Args:
        loss_per_sample: (N,) per-sample loss values
        weights: (N,) per-sample weights
        reduction: 'mean', 'sum', or 'none'
    
    Returns:
        weighted_loss: Scalar or (N,) tensor
    """
    weighted = loss_per_sample * weights
    
    if reduction == 'mean':
        return weighted.mean()
    elif reduction == 'sum':
        return weighted.sum()
    elif reduction == 'none':
        return weighted
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


def get_weight_statistics(weights: np.ndarray, 
                         is_synthetic: np.ndarray) -> dict:
    """
    Compute statistics about instance weights.
    
    Args:
        weights: (N,) instance weights
        is_synthetic: (N,) boolean mask
    
    Returns:
        stats: Dictionary of statistics
    """
    orig_weights = weights[~is_synthetic]
    syn_weights = weights[is_synthetic]
    
    stats = {
        'total_samples': len(weights),
        'original_samples': len(orig_weights),
        'synthetic_samples': len(syn_weights),
        'mean_weight': weights.mean(),
        'std_weight': weights.std(),
        'min_weight': weights.min(),
        'max_weight': weights.max(),
    }
    
    if len(orig_weights) > 0:
        stats.update({
            'original_mean_weight': orig_weights.mean(),
            'original_std_weight': orig_weights.std(),
        })
    
    if len(syn_weights) > 0:
        stats.update({
            'synthetic_mean_weight': syn_weights.mean(),
            'synthetic_std_weight': syn_weights.std(),
            'synthetic_zero_weights': (syn_weights == 0).sum(),
        })
    
    return stats


# Batch-level utilities for PyTorch training loop

def prepare_weighted_batch(batch: dict,
                          similarity_scores_dict: dict,
                          config: dict) -> Tuple[torch.Tensor, dict]:
    """
    Prepare a batch for weighted training.
    
    Args:
        batch: Batch from dataloader (contains 'uid' or 'file_path')
        similarity_scores_dict: Mapping from uid -> similarity score
        config: Instance weighting config
    
    Returns:
        weights: (batch_size,) weight tensor
        stats: Batch statistics
    """
    # Extract UIDs or file paths
    uids = batch.get('uid', batch.get('file_path'))
    is_synthetic = batch.get('is_synthetic').cpu().numpy()
    
    # Get similarity scores
    batch_size = len(uids)
    scores = np.ones(batch_size)
    
    for i, uid in enumerate(uids):
        if uid in similarity_scores_dict:
            scores[i] = similarity_scores_dict[uid]
    
    # Compute weights
    weights = compute_instance_weights(
        scores,
        is_synthetic,
        temperature=config.get('temperature', 1.0),
        clip_max=config.get('clip_max', 2.0),
        hard_threshold=config.get('min_weight_threshold'),
        normalization=config.get('normalization', 'none')
    )
    
    # Statistics
    stats = get_weight_statistics(weights, is_synthetic)
    
    return torch.from_numpy(weights).float(), stats


if __name__ == "__main__":
    # Example usage
    print("=== Instance Weighting Examples ===\n")
    
    # Example 1: Temperature scaling
    scores = np.array([0.3, 0.5, 0.7, 0.9])
    print("Original scores:", scores)
    print("Temperature=1.0:", smooth_weights(scores, 1.0))
    print("Temperature=2.0:", smooth_weights(scores, 2.0))
    print("Temperature=0.5:", smooth_weights(scores, 0.5))
    print()
    
    # Example 2: Complete pipeline
    similarity_scores = np.array([1.0, 1.0, 0.8, 0.6, 0.4, 0.2])
    is_synthetic = np.array([False, False, True, True, True, True])
    
    weights = compute_instance_weights(
        similarity_scores,
        is_synthetic,
        temperature=1.0,
        clip_max=2.0,
        hard_threshold=0.3
    )
    
    print("Similarity scores:", similarity_scores)
    print("Is synthetic:", is_synthetic)
    print("Final weights:", weights)
    print()
    
    stats = get_weight_statistics(weights, is_synthetic)
    print("Statistics:", stats)
