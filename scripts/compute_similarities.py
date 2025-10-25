"""
Compute similarity scores between synthetic and original samples

Usage:
    python scripts/compute_similarities.py --test_case E-04 --baseline_model path/to/model.pth
"""

import os
import sys
import argparse
import torch
import json
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.configs import get_config
from data.data_loader import FeatureLoader, DatasetMixer, SHAPValueLoader, create_dataloaders
from data.similarity_scorer import SimilarityScorer
from models.bilstm_mha_shap import create_model


def load_baseline_model(model_path: str, config, device):
    """Load pre-trained baseline model"""
    print(f"\n[Loading Baseline Model]")
    print(f"  Path: {model_path}")
    
    # Create model
    model = create_model(config)
    
    # Load weights
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    print(f"  ✓ Model loaded successfully")
    return model


def prepare_dataloaders(test_case: str, config):
    """Prepare separate original and synthetic dataloaders"""
    print(f"\n[Preparing Dataloaders for {test_case}]")
    
    # Load test config
    with open(config.data.test_config_path, 'r') as f:
        all_test_configs = json.load(f)
    
    if test_case not in all_test_configs:
        raise ValueError(f"Test case {test_case} not found")
    
    test_config = all_test_configs[test_case]
    
    # Load SHAP values
    shap_loader = SHAPValueLoader(config.data.shap_csv_path)
    
    # Create feature loader and mixer
    feature_loader = FeatureLoader(config.data.feature_base_path)
    mixer = DatasetMixer(feature_loader, config.training.random_seed)
    
    # Load original data
    real_dataset, real_ratio = test_config['real']
    original_data = feature_loader.load_dataset_split(real_dataset, 'train', is_synthetic=False)
    original_samples = original_data['samples']
    original_features = original_data['features']
    
    print(f"  Original data: {len(original_samples)} samples from {real_dataset}")
    
    # Load synthetic data
    syn_data = test_config['syn']
    all_syn_samples = []
    all_syn_features = []
    
    if isinstance(syn_data[0], str):
        # Single synthetic dataset
        syn_dataset, syn_ratio = syn_data
        syn_loaded = feature_loader.load_dataset_split(syn_dataset, 'train', is_synthetic=True)
        syn_samples, syn_features = feature_loader.sample_balanced_data(
            syn_loaded, syn_ratio, config.training.random_seed
        )
        all_syn_samples.extend(syn_samples)
        all_syn_features.append(syn_features)
        print(f"  Synthetic data: {len(syn_samples)} samples from {syn_dataset}")
    else:
        # Multiple synthetic datasets
        for syn_dataset, syn_ratio in syn_data:
            syn_loaded = feature_loader.load_dataset_split(syn_dataset, 'train', is_synthetic=True)
            syn_samples, syn_features = feature_loader.sample_balanced_data(
                syn_loaded, syn_ratio, config.training.random_seed
            )
            all_syn_samples.extend(syn_samples)
            all_syn_features.append(syn_features)
            print(f"  Synthetic data: {len(syn_samples)} samples from {syn_dataset}")
    
    # Concatenate synthetic features
    if len(all_syn_features) > 0:
        # Normalize to same sequence length
        MAX_SEQ_LEN = 500
        normalized_syn_features = []
        for feat in all_syn_features:
            if feat.ndim == 2:
                feat = np.expand_dims(feat, axis=1)
            current_len = feat.shape[1]
            if current_len > MAX_SEQ_LEN:
                feat = feat[:, :MAX_SEQ_LEN, :]
            elif current_len < MAX_SEQ_LEN:
                pad_width = ((0, 0), (0, MAX_SEQ_LEN - current_len), (0, 0))
                feat = np.pad(feat, pad_width, mode='constant', constant_values=0)
            normalized_syn_features.append(feat)
        
        synthetic_features = np.concatenate(normalized_syn_features, axis=0)
    else:
        synthetic_features = np.array([])
    
    print(f"\n  Total synthetic samples: {len(all_syn_samples)}")
    print(f"  Original features shape: {original_features.shape}")
    print(f"  Synthetic features shape: {synthetic_features.shape}")
    
    return {
        'original_samples': original_samples,
        'original_features': original_features,
        'synthetic_samples': all_syn_samples,
        'synthetic_features': synthetic_features,
        'shap_loader': shap_loader
    }


def main():
    parser = argparse.ArgumentParser(description="Compute similarity scores for curriculum learning")
    parser.add_argument('--test_case', type=str, required=True, help='Test case ID (e.g., E-04)')
    parser.add_argument('--baseline_model', type=str, required=True, help='Path to baseline model')
    parser.add_argument('--num_shards', type=int, default=20, help='Number of shards to create')
    parser.add_argument('--k_neighbors', type=int, default=5, help='Number of nearest neighbors')
    parser.add_argument('--similarity_metric', type=str, default='cosine', choices=['cosine', 'euclidean'])
    parser.add_argument('--output', type=str, default=None, help='Output path for similarity scores')
    parser.add_argument('--version', type=str, default='v1.3', help='Model version')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load config
    config = get_config(args.version, 'hybrid_explainable_ser')
    
    # Load baseline model
    baseline_model = load_baseline_model(args.baseline_model, config, device)
    
    # Prepare data
    data = prepare_dataloaders(args.test_case, config)
    
    # Create similarity scorer
    print(f"\n[Creating Similarity Scorer]")
    print(f"  k_neighbors: {args.k_neighbors}")
    print(f"  similarity_metric: {args.similarity_metric}")
    
    scorer = SimilarityScorer(
        feature_extractor=baseline_model,
        device=device,
        k_neighbors=args.k_neighbors,
        similarity_metric=args.similarity_metric
    )
    
    # Create simple dataloaders for embedding extraction
    from torch.utils.data import TensorDataset, DataLoader
    
    # Original dataloader
    original_tensor = torch.FloatTensor(data['original_features'])
    original_labels = torch.LongTensor([
        config.data.emotion_to_id.get(s['class'], 0) for s in data['original_samples']
    ])
    original_dataset = TensorDataset(original_tensor, original_labels)
    original_loader = DataLoader(original_dataset, batch_size=32, shuffle=False)
    
    # Convert to format expected by extract_embeddings
    class SimpleDataLoader:
        def __init__(self, features, labels):
            self.features = features
            self.labels = labels
            self.batch_size = 32
        
        def __iter__(self):
            for i in range(0, len(self.features), self.batch_size):
                end_idx = min(i + self.batch_size, len(self.features))
                yield {
                    'feature': torch.FloatTensor(self.features[i:end_idx]),
                    'label': torch.LongTensor(self.labels[i:end_idx])
                }
    
    # Compute original embeddings
    original_labels_np = np.array([
        list(config.data.emotion_to_id.values())[0] if s['class'] not in config.data.emotion_to_id 
        else config.data.emotion_to_id[s['class']] 
        for s in data['original_samples']
    ])
    
    original_loader_simple = SimpleDataLoader(data['original_features'], original_labels_np)
    scorer.compute_original_embeddings(original_loader_simple)
    
    # Extract synthetic embeddings
    synthetic_labels_np = np.array([
        list(config.data.emotion_to_id.values())[0] if s['class'] not in config.data.emotion_to_id
        else config.data.emotion_to_id[s['class']]
        for s in data['synthetic_samples']
    ])
    
    synthetic_loader_simple = SimpleDataLoader(data['synthetic_features'], synthetic_labels_np)
    synthetic_embeddings, synthetic_labels = scorer.extract_embeddings(
        synthetic_loader_simple, 
        desc="Synthetic data"
    )
    
    # Rank and shard
    shards, scores = scorer.rank_and_shard(
        data['synthetic_samples'],
        synthetic_embeddings,
        synthetic_labels,
        num_shards=args.num_shards
    )
    
    # Save similarity scores
    output_path = args.output or f"data/similarity_scores_{args.test_case}.json"
    scorer.save_scores(data['synthetic_samples'], scores, output_path)
    
    # Save shard information
    shard_info_path = output_path.replace('.json', '_shards.json')
    shard_info = {
        'test_case': args.test_case,
        'num_shards': args.num_shards,
        'total_synthetic_samples': len(data['synthetic_samples']),
        'shards': []
    }
    
    for i, shard in enumerate(shards):
        shard_scores = scores[[data['synthetic_samples'].index(s) for s in shard]]
        shard_info['shards'].append({
            'shard_id': i,
            'num_samples': len(shard),
            'score_min': float(shard_scores.min()),
            'score_max': float(shard_scores.max()),
            'score_mean': float(shard_scores.mean())
        })
    
    with open(shard_info_path, 'w') as f:
        json.dump(shard_info, f, indent=2)
    
    print(f"\n[Similarity Computation Complete]")
    print(f"  ✓ Scores saved to: {output_path}")
    print(f"  ✓ Shard info saved to: {shard_info_path}")
    print(f"\nNext step:")
    print(f"  python main_curriculum.py --test_case {args.test_case} --similarity_scores {output_path}")


if __name__ == '__main__':
    main()
