"""
Curriculum Data Loader

Loads data according to curriculum schedule:
- Original data always included
- Synthetic data shards added progressively
- Supports both hard shard boundaries and probabilistic sampling
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from typing import Dict, List, Optional, Tuple
import random


class CurriculumDataset(Dataset):
    """
    Dataset that supports curriculum learning with sharded synthetic data.
    """
    
    def __init__(self,
                 original_samples: List[Dict],
                 original_features: np.ndarray,
                 synthetic_shards: List[List[Dict]],  # List of shard lists
                 synthetic_features_shards: List[np.ndarray],  # List of shard feature arrays
                 similarity_scores: Optional[np.ndarray] = None,
                 shap_loader=None,
                 emotion_to_id: Dict = None):
        """
        Args:
            original_samples: List of original data sample dicts
            original_features: (N_orig, seq_len, feat_dim)
            synthetic_shards: List of lists, each containing synthetic samples
            synthetic_features_shards: List of feature arrays for each shard
            similarity_scores: Optional scores for all synthetic samples (concatenated)
            shap_loader: SHAP value loader
            emotion_to_id: Emotion to ID mapping
        """
        self.original_samples = original_samples
        self.original_features = original_features
        self.synthetic_shards = synthetic_shards
        self.synthetic_features_shards = synthetic_features_shards
        self.shap_loader = shap_loader
        self.emotion_to_id = emotion_to_id or self._create_emotion_mapping()
        
        # Store similarity scores
        if similarity_scores is not None:
            self.similarity_scores = similarity_scores
        else:
            # Default: all synthetic samples have score 1.0
            total_syn = sum(len(shard) for shard in synthetic_shards)
            self.similarity_scores = np.ones(total_syn)
        
        # Current curriculum state
        self.active_shard_indices = list(range(len(synthetic_shards)))  # All active by default
        self.use_original_only = False
        
        # Build active dataset
        self._rebuild_active_dataset()
    
    def _create_emotion_mapping(self):
        """Create emotion to ID mapping from samples"""
        emotions = set()
        for sample in self.original_samples:
            emotions.add(sample['class'])
        for shard in self.synthetic_shards:
            for sample in shard:
                emotions.add(sample['class'])
        
        return {emotion: i for i, emotion in enumerate(sorted(emotions))}
    
    def set_active_shards(self, shard_indices: List[int]):
        """Set which synthetic shards are currently active"""
        self.active_shard_indices = shard_indices
        self._rebuild_active_dataset()
    
    def set_original_only(self, original_only: bool):
        """Toggle original-only mode"""
        self.use_original_only = original_only
        self._rebuild_active_dataset()
    
    def _rebuild_active_dataset(self):
        """Rebuild the active dataset based on current curriculum state"""
        # Original data always included (unless explicitly disabled)
        if self.use_original_only:
            self.active_samples = self.original_samples.copy()
            self.active_features = self.original_features.copy()
            self.active_weights = np.ones(len(self.original_samples))
            self.active_is_synthetic = np.zeros(len(self.original_samples), dtype=bool)
        else:
            # Include original data
            self.active_samples = self.original_samples.copy()
            self.active_features = self.original_features.copy()
            self.active_weights = np.ones(len(self.original_samples))
            self.active_is_synthetic = np.zeros(len(self.original_samples), dtype=bool)
            
            # Add active synthetic shards
            syn_offset = 0
            for shard_idx in sorted(self.active_shard_indices):
                if shard_idx < len(self.synthetic_shards):
                    shard_samples = self.synthetic_shards[shard_idx]
                    shard_features = self.synthetic_features_shards[shard_idx]
                    
                    # Get similarity scores for this shard
                    shard_start = sum(len(self.synthetic_shards[i]) for i in range(shard_idx))
                    shard_end = shard_start + len(shard_samples)
                    shard_weights = self.similarity_scores[shard_start:shard_end]
                    
                    self.active_samples.extend(shard_samples)
                    self.active_features = np.concatenate([self.active_features, shard_features], axis=0)
                    self.active_weights = np.concatenate([self.active_weights, shard_weights])
                    self.active_is_synthetic = np.concatenate([
                        self.active_is_synthetic,
                        np.ones(len(shard_samples), dtype=bool)
                    ])
        
        print(f"[CurriculumDataset] Active dataset rebuilt:")
        print(f"  Total samples: {len(self.active_samples)}")
        print(f"  Original: {(~self.active_is_synthetic).sum()}")
        print(f"  Synthetic: {self.active_is_synthetic.sum()}")
        if self.active_is_synthetic.any():
            syn_weights = self.active_weights[self.active_is_synthetic]
            print(f"  Synthetic weight range: [{syn_weights.min():.4f}, {syn_weights.max():.4f}]")
    
    def __len__(self):
        return len(self.active_samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.active_samples[idx]
        feature = self.active_features[idx]
        
        # Get labels
        emotion = sample['class']
        emotion_id = self.emotion_to_id[emotion]
        
        # Get SHAP values
        dataset = sample.get('dataset', 'unknown')
        if self.shap_loader:
            shap_values = self.shap_loader.get_shap_values(dataset, emotion)
        else:
            shap_values = np.zeros_like(feature)
        
        # Get similarity weight
        weight = self.active_weights[idx]
        is_synthetic = self.active_is_synthetic[idx]
        
        return {
            'feature': torch.FloatTensor(feature),
            'label': torch.LongTensor([emotion_id])[0],
            'shap_values': torch.FloatTensor(shap_values),
            'weight': torch.FloatTensor([weight])[0],
            'is_synthetic': torch.BoolTensor([is_synthetic])[0],
            'dataset': dataset,
            'emotion': emotion
        }


class BalancedCurriculumSampler(Sampler):
    """
    Balanced sampler that maintains class balance while respecting curriculum.
    
    Ensures each batch has balanced emotions even when curriculum limits
    which synthetic samples are available.
    """
    
    def __init__(self,
                 dataset: CurriculumDataset,
                 samples_per_class: int = 10,
                 num_iterations: int = 1000):
        """
        Args:
            dataset: CurriculumDataset instance
            samples_per_class: Target samples per class per iteration
            num_iterations: Number of sampling iterations per epoch
        """
        self.dataset = dataset
        self.samples_per_class = samples_per_class
        self.num_iterations = num_iterations
        
        # Build class indices
        self._build_class_indices()
    
    def _build_class_indices(self):
        """Build mapping from class to sample indices"""
        self.class_to_indices = {}
        for idx, sample in enumerate(self.dataset.active_samples):
            emotion = sample['class']
            if emotion not in self.class_to_indices:
                self.class_to_indices[emotion] = []
            self.class_to_indices[emotion].append(idx)
    
    def __iter__(self):
        """Generate balanced sample indices"""
        for _ in range(self.num_iterations):
            # Sample from each class
            batch_indices = []
            for emotion, indices in self.class_to_indices.items():
                sampled = random.choices(indices, k=self.samples_per_class)
                batch_indices.extend(sampled)
            
            # Shuffle batch
            random.shuffle(batch_indices)
            
            for idx in batch_indices:
                yield idx
    
    def __len__(self):
        return self.num_iterations * self.samples_per_class * len(self.class_to_indices)


def create_curriculum_dataloaders(
    original_samples: List[Dict],
    original_features: np.ndarray,
    synthetic_shards: List[List[Dict]],
    synthetic_features_shards: List[np.ndarray],
    similarity_scores: Optional[np.ndarray],
    shap_loader,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False
) -> Tuple[CurriculumDataset, DataLoader]:
    """
    Create curriculum-aware dataset and dataloader.
    
    Returns:
        dataset: CurriculumDataset instance
        dataloader: DataLoader with curriculum support
    """
    # Create dataset
    dataset = CurriculumDataset(
        original_samples=original_samples,
        original_features=original_features,
        synthetic_shards=synthetic_shards,
        synthetic_features_shards=synthetic_features_shards,
        similarity_scores=similarity_scores,
        shap_loader=shap_loader
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,  # Simple shuffle for now
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    return dataset, dataloader
