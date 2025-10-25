"""
Weighted Loss Functions for Instance-based Domain Adaptation

Implements loss functions with per-sample weighting based on similarity scores.
Includes stability mechanisms (weight clipping, temperature scaling).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict


class WeightedCrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss with per-sample weights.
    
    Supports:
    - Instance weighting based on similarity scores
    - Weight clipping for stability
    - Temperature scaling for weight smoothing
    """
    
    def __init__(self,
                 weight_clip_max: float = 5.0,
                 weight_clip_min: float = 0.2,
                 temperature: float = 1.0,
                 use_smoothing: bool = True):
        """
        Args:
            weight_clip_max: Maximum allowed weight (prevent over-emphasis)
            weight_clip_min: Minimum allowed weight (prevent ignoring samples)
            temperature: Temperature for weight smoothing (higher = smoother)
            use_smoothing: Apply temperature-based smoothing
        """
        super().__init__()
        self.weight_clip_max = weight_clip_max
        self.weight_clip_min = weight_clip_min
        self.temperature = temperature
        self.use_smoothing = use_smoothing
        
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')
    
    def process_weights(self, weights: torch.Tensor) -> torch.Tensor:
        """
        Apply clipping and smoothing to raw similarity scores.
        
        Args:
            weights: (batch_size,) raw similarity scores
        
        Returns:
            processed_weights: (batch_size,) stable weights
        """
        # Temperature scaling (smoothing)
        if self.use_smoothing and self.temperature != 1.0:
            # Softmax with temperature to smooth distribution
            weights_exp = torch.exp(weights / self.temperature)
            weights = weights_exp / (weights_exp.mean() + 1e-8)
        
        # Clip to prevent extreme values
        weights = torch.clamp(weights, self.weight_clip_min, self.weight_clip_max)
        
        return weights
    
    def forward(self, 
                predictions: torch.Tensor, 
                targets: torch.Tensor,
                sample_weights: Optional[torch.Tensor] = None,
                is_synthetic: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute weighted cross-entropy loss.
        
        Args:
            predictions: (batch_size, num_classes) logits
            targets: (batch_size,) class labels
            sample_weights: (batch_size,) similarity scores or None
            is_synthetic: (batch_size,) bool tensor, True for synthetic samples
        
        Returns:
            loss: scalar weighted loss
        """
        # Compute per-sample CE loss
        losses = self.ce_loss(predictions, targets)
        
        # Apply weights
        if sample_weights is not None:
            # Process weights for stability
            weights = self.process_weights(sample_weights)
            
            # Apply only to synthetic samples if specified
            if is_synthetic is not None:
                final_weights = torch.ones_like(weights)
                final_weights[is_synthetic] = weights[is_synthetic]
            else:
                final_weights = weights
            
            # Weighted average
            weighted_losses = losses * final_weights
            loss = weighted_losses.sum() / (final_weights.sum() + 1e-8)
        else:
            # Standard CE loss
            loss = losses.mean()
        
        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss with instance weighting.
    
    Focal loss down-weights easy examples and focuses on hard examples.
    Combined with instance weighting for synthetic data filtering.
    """
    
    def __init__(self,
                 alpha: float = 0.25,
                 gamma: float = 2.0,
                 weight_clip_max: float = 5.0,
                 weight_clip_min: float = 0.2):
        """
        Args:
            alpha: Weighting factor for balanced classes
            gamma: Focusing parameter (higher = more focus on hard examples)
            weight_clip_max: Maximum sample weight
            weight_clip_min: Minimum sample weight
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight_clip_max = weight_clip_max
        self.weight_clip_min = weight_clip_min
    
    def forward(self,
                predictions: torch.Tensor,
                targets: torch.Tensor,
                sample_weights: Optional[torch.Tensor] = None,
                is_synthetic: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute focal loss with optional instance weighting.
        """
        # Get class probabilities
        probs = F.softmax(predictions, dim=1)
        
        # Get probability of true class
        targets_one_hot = F.one_hot(targets, num_classes=predictions.size(1)).float()
        pt = (probs * targets_one_hot).sum(dim=1)
        
        # Focal weight
        focal_weight = (1 - pt) ** self.gamma
        
        # Cross-entropy term
        ce = -torch.log(pt + 1e-8)
        
        # Focal loss
        focal_losses = self.alpha * focal_weight * ce
        
        # Apply instance weights
        if sample_weights is not None:
            weights = torch.clamp(sample_weights, self.weight_clip_min, self.weight_clip_max)
            
            if is_synthetic is not None:
                final_weights = torch.ones_like(weights)
                final_weights[is_synthetic] = weights[is_synthetic]
            else:
                final_weights = weights
            
            weighted_losses = focal_losses * final_weights
            loss = weighted_losses.sum() / (final_weights.sum() + 1e-8)
        else:
            loss = focal_losses.mean()
        
        return loss


class GradualUnweightingLoss(nn.Module):
    """
    Loss that gradually reduces the importance of instance weights over training.
    
    Rationale: Early training benefits from careful weighting, but later training
    should see all data equally to prevent bias.
    """
    
    def __init__(self,
                 base_loss: nn.Module,
                 unweighting_epochs: int = 100,
                 final_weight_strength: float = 0.1):
        """
        Args:
            base_loss: Underlying weighted loss function
            unweighting_epochs: Epochs over which to reduce weight strength
            final_weight_strength: Final strength of weights (0 = no weighting, 1 = full weighting)
        """
        super().__init__()
        self.base_loss = base_loss
        self.unweighting_epochs = unweighting_epochs
        self.final_weight_strength = final_weight_strength
        self.current_epoch = 0
    
    def set_epoch(self, epoch: int):
        """Update current epoch for weight scheduling"""
        self.current_epoch = epoch
    
    def get_weight_strength(self) -> float:
        """Compute current weight strength based on epoch"""
        if self.current_epoch >= self.unweighting_epochs:
            return self.final_weight_strength
        
        # Linear interpolation from 1.0 to final_weight_strength
        progress = self.current_epoch / self.unweighting_epochs
        strength = 1.0 - progress * (1.0 - self.final_weight_strength)
        return strength
    
    def forward(self,
                predictions: torch.Tensor,
                targets: torch.Tensor,
                sample_weights: Optional[torch.Tensor] = None,
                is_synthetic: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with epoch-dependent weight strength.
        """
        if sample_weights is not None:
            # Scale weights toward 1.0 based on current epoch
            strength = self.get_weight_strength()
            adjusted_weights = 1.0 + strength * (sample_weights - 1.0)
        else:
            adjusted_weights = None
        
        return self.base_loss(predictions, targets, adjusted_weights, is_synthetic)


class CombinedLoss(nn.Module):
    """
    Combine multiple loss functions with configurable weights.
    
    Example: CE loss + KL divergence for knowledge distillation
    """
    
    def __init__(self, losses: Dict[str, nn.Module], loss_weights: Dict[str, float]):
        """
        Args:
            losses: Dict of {name: loss_module}
            loss_weights: Dict of {name: weight}
        """
        super().__init__()
        self.losses = nn.ModuleDict(losses)
        self.loss_weights = loss_weights
    
    def forward(self, *args, **kwargs) -> Dict[str, torch.Tensor]:
        """
        Compute all losses and return weighted sum + individual components.
        
        Returns:
            Dict with 'total' and individual loss values
        """
        loss_dict = {}
        total_loss = 0.0
        
        for name, loss_fn in self.losses.items():
            loss_value = loss_fn(*args, **kwargs)
            weight = self.loss_weights.get(name, 1.0)
            
            loss_dict[name] = loss_value
            total_loss += weight * loss_value
        
        loss_dict['total'] = total_loss
        return loss_dict


def get_weighted_loss(loss_type: str = 'cross_entropy', **kwargs) -> nn.Module:
    """
    Factory function to create weighted loss functions.
    
    Args:
        loss_type: 'cross_entropy', 'focal', 'gradual_unweighting'
        **kwargs: Loss-specific parameters
    
    Returns:
        loss_fn: PyTorch loss module
    """
    if loss_type == 'cross_entropy':
        return WeightedCrossEntropyLoss(
            weight_clip_max=kwargs.get('weight_clip_max', 5.0),
            weight_clip_min=kwargs.get('weight_clip_min', 0.2),
            temperature=kwargs.get('temperature', 1.0),
            use_smoothing=kwargs.get('use_smoothing', True)
        )
    
    elif loss_type == 'focal':
        return FocalLoss(
            alpha=kwargs.get('alpha', 0.25),
            gamma=kwargs.get('gamma', 2.0),
            weight_clip_max=kwargs.get('weight_clip_max', 5.0),
            weight_clip_min=kwargs.get('weight_clip_min', 0.2)
        )
    
    elif loss_type == 'gradual_unweighting':
        base_loss = WeightedCrossEntropyLoss(
            weight_clip_max=kwargs.get('weight_clip_max', 5.0),
            weight_clip_min=kwargs.get('weight_clip_min', 0.2)
        )
        return GradualUnweightingLoss(
            base_loss=base_loss,
            unweighting_epochs=kwargs.get('unweighting_epochs', 100),
            final_weight_strength=kwargs.get('final_weight_strength', 0.1)
        )
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
