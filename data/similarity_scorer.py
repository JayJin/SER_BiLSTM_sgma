"""
Similarity Scorer for Instance-based Domain Adaptation

This module calculates similarity scores between synthetic and original (real) samples
to support:
1. Instance weighting (soft selection)
2. Hard filtering (hard selection)
3. Curriculum learning (progressive data scheduling)

Similarity is computed in the embedding space using a baseline model trained on original data.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import json


class SimilarityScorer:
    """
    Compute similarity scores between synthetic and original samples
    using embeddings from a baseline model.
    """
    
    def __init__(self, 
                 feature_extractor: torch.nn.Module,
                 device: torch.device,
                 k_neighbors: int = 5,
                 similarity_metric: str = 'cosine'):
        """
        Args:
            feature_extractor: Pre-trained model for extracting embeddings
            device: Device to run computations
            k_neighbors: Number of nearest neighbors for averaging similarity
            similarity_metric: 'cosine' or 'euclidean'
        """
        self.feature_extractor = feature_extractor
        self.device = device
        self.k_neighbors = k_neighbors
        self.similarity_metric = similarity_metric
        
        # Cache for original embeddings
        self.original_embeddings = None
        self.original_labels = None
        
    def extract_embeddings(self, dataloader, desc: str = "Extracting embeddings") -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract embeddings from a dataloader using the feature extractor.
        
        Returns:
            embeddings: (N, embedding_dim) numpy array
            labels: (N,) numpy array of emotion labels
        """
        self.feature_extractor.eval()
        all_embeddings = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=desc):
                features = batch['feature'].to(self.device)
                labels = batch['label']
                
                # Extract embeddings (before final classification layer)
                # Assumes model has a get_embeddings() method
                if hasattr(self.feature_extractor, 'get_embeddings'):
                    embeddings = self.feature_extractor.get_embeddings(features)
                else:
                    # Fallback: use output of penultimate layer
                    embeddings = self.feature_extractor.extract_features(features)
                
                all_embeddings.append(embeddings.cpu().numpy())
                all_labels.append(labels.numpy())
        
        embeddings = np.concatenate(all_embeddings, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        
        # L2 normalize for cosine similarity
        if self.similarity_metric == 'cosine':
            embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
        
        return embeddings, labels
    
    def compute_original_embeddings(self, original_dataloader):
        """
        Cache embeddings for all original (real) samples.
        This is used as the reference distribution.
        """
        print("\n[SimilarityScorer] Computing embeddings for original data...")
        self.original_embeddings, self.original_labels = self.extract_embeddings(
            original_dataloader, 
            desc="Original data"
        )
        print(f"  Cached {len(self.original_embeddings)} original embeddings")
        print(f"  Embedding dim: {self.original_embeddings.shape[1]}")
    
    def compute_similarity_scores(self, synthetic_embeddings: np.ndarray, 
                                  synthetic_labels: np.ndarray) -> np.ndarray:
        """
        Compute similarity score for each synthetic sample.
        
        Score = average similarity to k-nearest original samples (within same emotion class)
        
        Args:
            synthetic_embeddings: (N_syn, embedding_dim)
            synthetic_labels: (N_syn,)
        
        Returns:
            scores: (N_syn,) similarity scores in [0, 1]
        """
        if self.original_embeddings is None:
            raise ValueError("Original embeddings not computed. Call compute_original_embeddings() first.")
        
        scores = np.zeros(len(synthetic_embeddings))
        
        print("\n[SimilarityScorer] Computing similarity scores...")
        for i in tqdm(range(len(synthetic_embeddings)), desc="Synthetic samples"):
            syn_emb = synthetic_embeddings[i]
            syn_label = synthetic_labels[i]
            
            # Filter original samples with same emotion label
            mask = (self.original_labels == syn_label)
            if not mask.any():
                # No original samples with this emotion, use all
                mask = np.ones(len(self.original_labels), dtype=bool)
            
            orig_emb_filtered = self.original_embeddings[mask]
            
            # Compute similarity to all filtered original samples
            if self.similarity_metric == 'cosine':
                # Cosine similarity (already normalized)
                similarities = np.dot(orig_emb_filtered, syn_emb)
            else:
                # Euclidean distance -> similarity
                distances = np.linalg.norm(orig_emb_filtered - syn_emb, axis=1)
                similarities = 1.0 / (1.0 + distances)
            
            # Average of k-nearest neighbors
            k = min(self.k_neighbors, len(similarities))
            top_k_sim = np.partition(similarities, -k)[-k:]
            scores[i] = np.mean(top_k_sim)
        
        print(f"  Similarity score range: [{scores.min():.4f}, {scores.max():.4f}]")
        print(f"  Mean: {scores.mean():.4f}, Std: {scores.std():.4f}")
        
        return scores
    
    def rank_and_shard(self, samples: List[Dict], 
                      synthetic_embeddings: np.ndarray,
                      synthetic_labels: np.ndarray,
                      num_shards: int = 20) -> Tuple[List[List[Dict]], np.ndarray]:
        """
        Rank synthetic samples by similarity and split into shards for curriculum learning.
        
        Args:
            samples: List of sample dictionaries
            synthetic_embeddings: Embeddings of synthetic samples
            synthetic_labels: Labels of synthetic samples
            num_shards: Number of shards to split data into
        
        Returns:
            shards: List of shard lists, where shard[0] contains most similar samples
            scores: Similarity scores for all samples
        """
        # Compute similarity scores
        scores = self.compute_similarity_scores(synthetic_embeddings, synthetic_labels)
        
        # Sort by descending similarity
        sorted_indices = np.argsort(scores)[::-1]
        
        # Split into shards
        shard_size = len(samples) // num_shards
        shards = []
        
        for i in range(num_shards):
            start_idx = i * shard_size
            end_idx = (i + 1) * shard_size if i < num_shards - 1 else len(samples)
            
            shard_indices = sorted_indices[start_idx:end_idx]
            shard_samples = [samples[idx] for idx in shard_indices]
            shards.append(shard_samples)
        
        print(f"\n[SimilarityScorer] Created {num_shards} shards:")
        for i, shard in enumerate(shards):
            shard_scores = scores[[samples.index(s) for s in shard]]
            print(f"  Shard {i+1:2d}: {len(shard):5d} samples, "
                  f"similarity [{shard_scores.min():.4f}, {shard_scores.max():.4f}]")
        
        return shards, scores
    
    def apply_hard_selection(self, samples: List[Dict],
                            scores: np.ndarray,
                            top_percent: float = 50.0) -> List[Dict]:
        """
        Hard selection: Keep only top N% of synthetic samples by similarity.
        
        Args:
            samples: List of sample dictionaries
            scores: Similarity scores for each sample
            top_percent: Percentage of samples to keep (0-100)
        
        Returns:
            filtered_samples: List of selected samples
        """
        n_keep = int(len(samples) * top_percent / 100.0)
        sorted_indices = np.argsort(scores)[::-1]
        top_indices = sorted_indices[:n_keep]
        
        filtered_samples = [samples[idx] for idx in sorted(top_indices)]
        
        print(f"\n[SimilarityScorer] Hard selection applied:")
        print(f"  Original: {len(samples)} samples")
        print(f"  Filtered: {len(filtered_samples)} samples ({top_percent}%)")
        print(f"  Score threshold: {scores[sorted_indices[n_keep-1]]:.4f}")
        
        return filtered_samples
    
    def save_scores(self, samples: List[Dict], scores: np.ndarray, save_path: str):
        """Save similarity scores to file for later use"""
        score_data = []
        for sample, score in zip(samples, scores):
            score_data.append({
                'uid': sample.get('uid', 'unknown'),
                'dataset': sample.get('dataset', 'unknown'),
                'emotion': sample.get('class', 'unknown'),
                'similarity_score': float(score)
            })
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(score_data, f, indent=2)
        
        print(f"  Saved similarity scores to: {save_path}")
    
    @staticmethod
    def load_scores(load_path: str) -> Dict[str, float]:
        """Load pre-computed similarity scores"""
        with open(load_path, 'r') as f:
            score_data = json.load(f)
        
        # Create uid -> score mapping
        score_dict = {item['uid']: item['similarity_score'] for item in score_data}
        
        print(f"[SimilarityScorer] Loaded {len(score_dict)} pre-computed scores from: {load_path}")
        return score_dict


def compute_density_ratio_weights(original_embeddings: np.ndarray,
                                  synthetic_embeddings: np.ndarray,
                                  bandwidth: float = 0.5) -> np.ndarray:
    """
    Estimate density ratio w(x) = p_real(x) / p_synthetic(x) using kernel density estimation.
    
    This is a more sophisticated alternative to k-NN similarity.
    
    Args:
        original_embeddings: (N_real, dim)
        synthetic_embeddings: (N_syn, dim)
        bandwidth: Gaussian kernel bandwidth
    
    Returns:
        weights: (N_syn,) density ratio estimates
    """
    from sklearn.neighbors import KernelDensity
    
    print("\n[DensityRatio] Computing density ratio weights...")
    
    # Fit KDE on original data
    kde_real = KernelDensity(bandwidth=bandwidth, kernel='gaussian')
    kde_real.fit(original_embeddings)
    
    # Fit KDE on synthetic data
    kde_syn = KernelDensity(bandwidth=bandwidth, kernel='gaussian')
    kde_syn.fit(synthetic_embeddings)
    
    # Compute log densities
    log_density_real = kde_real.score_samples(synthetic_embeddings)
    log_density_syn = kde_syn.score_samples(synthetic_embeddings)
    
    # Density ratio
    weights = np.exp(log_density_real - log_density_syn)
    
    # Clip extreme values for stability
    weights = np.clip(weights, 0.1, 10.0)
    
    print(f"  Weight range: [{weights.min():.4f}, {weights.max():.4f}]")
    print(f"  Mean: {weights.mean():.4f}, Std: {weights.std():.4f}")
    
    return weights
