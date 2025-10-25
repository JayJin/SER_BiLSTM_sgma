"""
Compute Similarity Scores for All Synthetic Data

This script:
1. Loads a baseline model trained on original data
2. Extracts embeddings for all original and synthetic samples
3. Computes similarity scores for each synthetic sample
4. Saves scores to CSV file

Usage:
    python scripts/compute_similarity_scores.py \
        --baseline_model logs/hybrid_explainable_ser_v1.3_O-01/best_model.pth \
        --test_case E-06 \
        --output data/similarity_scores/scores_E-06.csv \
        --k_neighbors 5
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.configs import get_config
from data.data_loader import FeatureLoader, create_dataloaders
from data.similarity_scorer import SimilarityScorer
from models.bilstm_mha_shap import create_model
from utils.logger import setup_logger


def load_baseline_model(model_path: str, config, device):
    """Load baseline model for feature extraction"""
    print(f"\n[1/5] Loading baseline model from: {model_path}")
    
    # Create model
    model = create_model(config).to(device)
    
    # Load checkpoint
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    # Load state dict
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    print(f"  ✓ Model loaded successfully")
    print(f"  - Architecture: {config.model.model_variant}")
    print(f"  - Version: {config.model.version}")
    
    return model


def create_original_dataloader(config, test_config):
    """Create dataloader for original data only"""
    print("\n[2/5] Creating original data loader...")
    
    # Modify test_config to use only original data
    original_only_config = {
        'real': test_config['real'],
        'syn': ('none', 0.0),  # No synthetic data
        'lang': test_config.get('lang', 'en')
    }
    
    from data.data_loader import SHAPValueLoader
    shap_loader = SHAPValueLoader(config.data.shap_csv_path)
    
    train_loader, val_loader, test_loader = create_dataloaders(
        original_only_config, 
        config, 
        shap_loader,
        batch_size=32,
        num_workers=4
    )
    
    print(f"  ✓ Original data loaded")
    print(f"  - Train samples: {len(train_loader.dataset)}")
    print(f"  - Val samples: {len(val_loader.dataset)}")
    print(f"  - Test samples: {len(test_loader.dataset)}")
    
    return train_loader


def create_synthetic_dataloader(config, test_config):
    """Create dataloader for synthetic data only"""
    print("\n[3/5] Creating synthetic data loader...")
    
    # Modify test_config to use only synthetic data
    synthetic_only_config = {
        'real': (test_config['real'][0], 0.0),  # No original data
        'syn': test_config['syn'],
        'lang': test_config.get('lang', 'en')
    }
    
    from data.data_loader import SHAPValueLoader
    shap_loader = SHAPValueLoader(config.data.shap_csv_path)
    
    train_loader, val_loader, test_loader = create_dataloaders(
        synthetic_only_config, 
        config, 
        shap_loader,
        batch_size=32,
        num_workers=4
    )
    
    print(f"  ✓ Synthetic data loaded")
    print(f"  - Train samples: {len(train_loader.dataset)}")
    
    return train_loader


def compute_and_save_scores(scorer: SimilarityScorer,
                            original_loader,
                            synthetic_loader,
                            output_path: str):
    """Compute similarity scores and save to file"""
    print("\n[4/5] Computing similarity scores...")
    
    # Compute original embeddings (cache)
    scorer.compute_original_embeddings(original_loader)
    
    # Extract synthetic embeddings
    print("\n  Extracting synthetic embeddings...")
    syn_embeddings, syn_labels = scorer.extract_embeddings(
        synthetic_loader, 
        desc="Synthetic data"
    )
    
    # Compute similarity scores
    scores = scorer.compute_similarity_scores(syn_embeddings, syn_labels)
    
    # Get sample metadata from dataset
    syn_dataset = synthetic_loader.dataset
    samples = syn_dataset.samples
    
    # Create DataFrame
    df = pd.DataFrame({
        'uid': [s.get('uid', s.get('file_path', f'sample_{i}')) for i, s in enumerate(samples)],
        'file_path': [s.get('file_path', '') for s in samples],
        'emotion': [s.get('class', '') for s in samples],
        'dataset': [s.get('dataset', '') for s in samples],
        'similarity_score': scores
    })
    
    # Save to CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"\n  ✓ Similarity scores saved to: {output_path}")
    print(f"  - Total synthetic samples: {len(df)}")
    print(f"  - Score range: [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"  - Score mean: {scores.mean():.4f} ± {scores.std():.4f}")
    
    # Distribution percentiles
    print(f"\n  Score distribution:")
    for p in [10, 25, 50, 75, 90]:
        print(f"    {p}th percentile: {np.percentile(scores, p):.4f}")
    
    return df


def visualize_scores(df: pd.DataFrame, output_dir: str):
    """Create visualizations of similarity scores"""
    print("\n[5/5] Creating visualizations...")
    
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        sns.set_style('whitegrid')
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Histogram
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(df['similarity_score'], bins=50, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Similarity Score')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Similarity Scores')
        ax.axvline(df['similarity_score'].mean(), color='red', linestyle='--', 
                   label=f'Mean: {df["similarity_score"].mean():.3f}')
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'score_distribution.png'), dpi=150)
        plt.close()
        
        # 2. Boxplot by emotion
        if 'emotion' in df.columns:
            fig, ax = plt.subplots(figsize=(12, 6))
            df.boxplot(column='similarity_score', by='emotion', ax=ax)
            ax.set_xlabel('Emotion')
            ax.set_ylabel('Similarity Score')
            ax.set_title('Similarity Scores by Emotion')
            plt.suptitle('')  # Remove default title
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'score_by_emotion.png'), dpi=150)
            plt.close()
        
        # 3. Cumulative distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        sorted_scores = np.sort(df['similarity_score'])
        cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
        ax.plot(sorted_scores, cumulative)
        ax.set_xlabel('Similarity Score')
        ax.set_ylabel('Cumulative Probability')
        ax.set_title('Cumulative Distribution of Similarity Scores')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'score_cumulative.png'), dpi=150)
        plt.close()
        
        print(f"  ✓ Visualizations saved to: {output_dir}")
        
    except ImportError:
        print("  ⚠ matplotlib/seaborn not available, skipping visualizations")


def main():
    parser = argparse.ArgumentParser(description="Compute similarity scores for synthetic data")
    parser.add_argument('--baseline_model', type=str, required=True,
                       help='Path to baseline model checkpoint')
    parser.add_argument('--test_case', type=str, required=True,
                       help='Test case ID (e.g., E-06)')
    parser.add_argument('--output', type=str, 
                       default='data/similarity_scores/scores.csv',
                       help='Output CSV file path')
    parser.add_argument('--k_neighbors', type=int, default=5,
                       help='Number of nearest neighbors for averaging')
    parser.add_argument('--similarity_metric', type=str, default='cosine',
                       choices=['cosine', 'euclidean'],
                       help='Similarity metric')
    parser.add_argument('--visualize', action='store_true',
                       help='Create visualizations')
    parser.add_argument('--version', type=str, default='v1.3',
                       help='Model version')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("Similarity Score Computation")
    print("=" * 80)
    print(f"Baseline model: {args.baseline_model}")
    print(f"Test case: {args.test_case}")
    print(f"k-neighbors: {args.k_neighbors}")
    print(f"Similarity metric: {args.similarity_metric}")
    print(f"Output: {args.output}")
    print("=" * 80)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load config
    config = get_config(
        test_case=args.test_case,
        version=args.version,
        model_variant='hybrid_explainable_ser'
    )
    
    # Load test config
    with open(config.data.test_config_path, 'r') as f:
        all_test_configs = json.load(f)
    
    if args.test_case not in all_test_configs:
        raise ValueError(f"Test case {args.test_case} not found")
    
    test_config = all_test_configs[args.test_case]
    
    # Load baseline model
    model = load_baseline_model(args.baseline_model, config, device)
    
    # Create similarity scorer
    scorer = SimilarityScorer(
        feature_extractor=model,
        device=device,
        k_neighbors=args.k_neighbors,
        similarity_metric=args.similarity_metric
    )
    
    # Create dataloaders
    original_loader = create_original_dataloader(config, test_config)
    synthetic_loader = create_synthetic_dataloader(config, test_config)
    
    # Compute and save scores
    df = compute_and_save_scores(scorer, original_loader, synthetic_loader, args.output)
    
    # Visualizations
    if args.visualize:
        viz_dir = os.path.dirname(args.output)
        visualize_scores(df, viz_dir)
    
    print("\n" + "=" * 80)
    print("✓ Similarity score computation completed successfully!")
    print("=" * 80)


if __name__ == '__main__':
    main()
