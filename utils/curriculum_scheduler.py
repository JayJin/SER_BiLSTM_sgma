"""
Curriculum Learning Scheduler

Implements progressive data scheduling for curriculum learning:
- Stage-based curriculum: Gradually introduce harder (less similar) synthetic data
- Supports both scheduled shard addition and smooth probability-based sampling
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


class CurriculumScheduler:
    """
    Manages the curriculum learning schedule for training.
    
    Training is divided into stages, where each stage introduces
    progressively harder synthetic data shards.
    """
    
    def __init__(self,
                 num_stages: int = 5,
                 num_shards: int = 20,
                 total_epochs: int = 200,
                 warmup_original_only: bool = True,
                 schedule_type: str = 'linear'):
        """
        Args:
            num_stages: Number of curriculum stages
            num_shards: Total number of synthetic data shards
            total_epochs: Total training epochs
            warmup_original_only: If True, stage 1 uses only original data
            schedule_type: 'linear', 'exponential', or 'custom'
        """
        self.num_stages = num_stages
        self.num_shards = num_shards
        self.total_epochs = total_epochs
        self.warmup_original_only = warmup_original_only
        self.schedule_type = schedule_type
        
        # Compute stage boundaries (epochs)
        self.stage_boundaries = self._compute_stage_boundaries()
        
        # Compute which shards are active in each stage
        self.stage_to_shards = self._compute_stage_shards()
        
        print(f"\n[CurriculumScheduler] Initialized:")
        print(f"  Total epochs: {total_epochs}")
        print(f"  Stages: {num_stages}")
        print(f"  Shards: {num_shards}")
        print(f"  Schedule type: {schedule_type}")
        self._print_schedule()
    
    def _compute_stage_boundaries(self) -> List[int]:
        """Compute epoch boundaries for each stage"""
        if self.schedule_type == 'linear':
            # Equal-length stages
            stage_length = self.total_epochs // self.num_stages
            boundaries = [i * stage_length for i in range(self.num_stages + 1)]
            boundaries[-1] = self.total_epochs
        
        elif self.schedule_type == 'exponential':
            # Shorter early stages, longer later stages
            ratios = np.exp(np.linspace(0, 1, self.num_stages + 1))
            ratios = ratios / ratios[-1]  # Normalize to [0, 1]
            boundaries = (ratios * self.total_epochs).astype(int).tolist()
        
        else:
            # Default to linear
            stage_length = self.total_epochs // self.num_stages
            boundaries = [i * stage_length for i in range(self.num_stages + 1)]
            boundaries[-1] = self.total_epochs
        
        return boundaries
    
    def _compute_stage_shards(self) -> Dict[int, List[int]]:
        """
        Compute which shards are active in each stage.
        
        Stage 0 (warmup): Only original data
        Stage 1: Original + easiest shards (0-4)
        Stage 2: Original + shards 0-9
        ...
        Last stage: All shards
        """
        stage_to_shards = {}
        
        if self.warmup_original_only:
            # Stage 0: original only
            stage_to_shards[0] = []
            start_stage = 1
        else:
            start_stage = 0
        
        # Distribute shards across remaining stages
        for stage in range(start_stage, self.num_stages):
            if stage == self.num_stages - 1:
                # Last stage: all shards
                stage_to_shards[stage] = list(range(self.num_shards))
            else:
                # Progressive addition
                num_shards_active = int((stage - start_stage + 1) / (self.num_stages - start_stage) * self.num_shards)
                stage_to_shards[stage] = list(range(num_shards_active))
        
        return stage_to_shards
    
    def get_current_stage(self, epoch: int) -> int:
        """Get current curriculum stage for given epoch"""
        for stage in range(self.num_stages):
            if self.stage_boundaries[stage] <= epoch < self.stage_boundaries[stage + 1]:
                return stage
        return self.num_stages - 1
    
    def get_active_shards(self, epoch: int) -> List[int]:
        """Get list of active shard indices for current epoch"""
        stage = self.get_current_stage(epoch)
        return self.stage_to_shards.get(stage, list(range(self.num_shards)))
    
    def should_use_original_only(self, epoch: int) -> bool:
        """Check if current epoch should use original data only"""
        if not self.warmup_original_only:
            return False
        stage = self.get_current_stage(epoch)
        return stage == 0
    
    def get_stage_info(self, epoch: int) -> Dict:
        """Get detailed info about current curriculum stage"""
        stage = self.get_current_stage(epoch)
        active_shards = self.get_active_shards(epoch)
        
        return {
            'epoch': epoch,
            'stage': stage,
            'stage_epoch_start': self.stage_boundaries[stage],
            'stage_epoch_end': self.stage_boundaries[stage + 1],
            'active_shards': active_shards,
            'num_active_shards': len(active_shards),
            'original_only': self.should_use_original_only(epoch)
        }
    
    def _print_schedule(self):
        """Print curriculum schedule summary"""
        print("\n  Curriculum Schedule:")
        print("  " + "="*60)
        for stage in range(self.num_stages):
            epoch_start = self.stage_boundaries[stage]
            epoch_end = self.stage_boundaries[stage + 1] - 1
            active_shards = self.stage_to_shards.get(stage, [])
            
            if stage == 0 and self.warmup_original_only:
                print(f"  Stage {stage}: Epochs {epoch_start:3d}-{epoch_end:3d} | Original data only")
            elif len(active_shards) == 0:
                print(f"  Stage {stage}: Epochs {epoch_start:3d}-{epoch_end:3d} | Original data only")
            elif len(active_shards) == self.num_shards:
                print(f"  Stage {stage}: Epochs {epoch_start:3d}-{epoch_end:3d} | All data (Original + All shards)")
            else:
                print(f"  Stage {stage}: Epochs {epoch_start:3d}-{epoch_end:3d} | Original + Shards 0-{max(active_shards)}")
        print("  " + "="*60)


class ProbabilisticCurriculumScheduler(CurriculumScheduler):
    """
    Smooth curriculum using probabilistic sampling instead of hard shard boundaries.
    
    Instead of discrete stages, this gradually increases the probability of sampling
    from harder shards over time.
    """
    
    def __init__(self, *args, temperature: float = 2.0, **kwargs):
        """
        Args:
            temperature: Controls sampling smoothness (higher = smoother transition)
        """
        super().__init__(*args, **kwargs)
        self.temperature = temperature
    
    def get_shard_sampling_probs(self, epoch: int) -> np.ndarray:
        """
        Get sampling probability for each shard at current epoch.
        
        Early epochs: High probability for easy shards (low indices)
        Later epochs: Uniform probability across all shards
        
        Returns:
            probs: (num_shards,) probability distribution
        """
        # Progress from 0 to 1 over training
        progress = epoch / self.total_epochs
        
        # Create difficulty scores (shard 0 = easiest, last = hardest)
        difficulties = np.arange(self.num_shards) / (self.num_shards - 1)
        
        # Compute weights using temperature-scaled sigmoid
        # Early: low weights for hard shards
        # Late: uniform weights
        weights = 1.0 / (1.0 + np.exp(self.temperature * (difficulties - progress)))
        
        # Normalize to probabilities
        probs = weights / weights.sum()
        
        return probs
    
    def sample_shard(self, epoch: int) -> int:
        """Sample a single shard index based on current curriculum"""
        probs = self.get_shard_sampling_probs(epoch)
        return np.random.choice(self.num_shards, p=probs)


class AdaptiveCurriculumScheduler(CurriculumScheduler):
    """
    Adaptive curriculum that adjusts based on validation performance.
    
    If validation performance stagnates, moves faster through curriculum.
    If performance degrades, slows down or reverts to easier data.
    """
    
    def __init__(self, *args, 
                 patience: int = 5,
                 min_improvement: float = 0.001,
                 **kwargs):
        """
        Args:
            patience: Epochs to wait before adjusting curriculum
            min_improvement: Minimum validation improvement to consider progress
        """
        super().__init__(*args, **kwargs)
        self.patience = patience
        self.min_improvement = min_improvement
        
        # Tracking
        self.val_history = []
        self.best_val_score = 0.0
        self.epochs_no_improvement = 0
        self.forced_stage = None  # Override stage if needed
    
    def update_validation_score(self, epoch: int, val_score: float):
        """Update with latest validation score and adjust curriculum if needed"""
        self.val_history.append((epoch, val_score))
        
        # Check for improvement
        if val_score > self.best_val_score + self.min_improvement:
            self.best_val_score = val_score
            self.epochs_no_improvement = 0
        else:
            self.epochs_no_improvement += 1
        
        # Adaptive logic
        current_stage = super().get_current_stage(epoch)
        
        if self.epochs_no_improvement >= self.patience:
            # Stagnation: Try moving to next stage early (if not already at last stage)
            if current_stage < self.num_stages - 1:
                self.forced_stage = current_stage + 1
                print(f"\n[AdaptiveCurriculum] Validation stagnated for {self.patience} epochs.")
                print(f"  Advancing to stage {self.forced_stage} early (epoch {epoch})")
                self.epochs_no_improvement = 0
    
    def get_current_stage(self, epoch: int) -> int:
        """Get current stage with adaptive override"""
        if self.forced_stage is not None:
            return self.forced_stage
        return super().get_current_stage(epoch)
