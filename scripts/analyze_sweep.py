#!/usr/bin/env python3
"""
Analyze Wandb Sweep Results
Extract and visualize best hyperparameters from sweep
"""
import wandb
import pandas as pd
import argparse
from typing import Dict, List


def get_sweep_results(entity: str, project: str, sweep_id: str) -> pd.DataFrame:
    """Fetch sweep results from wandb API"""
    api = wandb.Api()
    sweep = api.sweep(f"{entity}/{project}/{sweep_id}")
    
    runs = []
    for run in sweep.runs:
        if run.state == "finished":
            config = {k: v for k, v in run.config.items() if not k.startswith('_')}
            summary = run.summary._json_dict
            
            runs.append({
                'run_id': run.id,
                'run_name': run.name,
                'state': run.state,
                'val_f1': summary.get('val_f1', 0),
                'val_loss': summary.get('val_loss', float('inf')),
                'test_f1': summary.get('test_f1', 0),
                'test_acc': summary.get('test_accuracy', 0),
                **config
            })
    
    return pd.DataFrame(runs)


def analyze_best_runs(df: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """Analyze top-k performing runs"""
    # Sort by validation F1 score
    df_sorted = df.sort_values('val_f1', ascending=False)
    
    print("\n" + "="*80)
    print(f"TOP {top_k} RUNS BY VALIDATION F1 SCORE")
    print("="*80)
    
    top_runs = df_sorted.head(top_k)
    
    for idx, (_, row) in enumerate(top_runs.iterrows(), 1):
        print(f"\n{idx}. Run: {row['run_name']} (ID: {row['run_id']})")
        print(f"   Val F1: {row['val_f1']:.4f} | Val Loss: {row['val_loss']:.4f}")
        print(f"   Test F1: {row['test_f1']:.4f} | Test Acc: {row['test_acc']:.4f}")
        print(f"   ---")
        print(f"   learning_rate: {row.get('learning_rate', 'N/A')}")
        print(f"   batch_size: {row.get('batch_size', 'N/A')}")
        print(f"   hidden_dim: {row.get('hidden_dim', 'N/A')}")
        print(f"   num_lstm_layers: {row.get('num_lstm_layers', 'N/A')}")
        print(f"   num_attention_heads: {row.get('num_attention_heads', 'N/A')}")
        print(f"   lstm_dropout: {row.get('lstm_dropout', 'N/A')}")
        print(f"   attention_dropout: {row.get('attention_dropout', 'N/A')}")
        print(f"   fc_dropout: {row.get('fc_dropout', 'N/A')}")
        print(f"   shap_alpha: {row.get('shap_alpha', 'N/A')}")
        print(f"   lambda_dist: {row.get('lambda_dist', 'N/A')}")
        print(f"   lambda_range: {row.get('lambda_range', 'N/A')}")
    
    return top_runs


def get_best_config(df: pd.DataFrame) -> Dict:
    """Extract best configuration"""
    best_run = df.loc[df['val_f1'].idxmax()]
    
    config = {
        'learning_rate': best_run.get('learning_rate'),
        'batch_size': int(best_run.get('batch_size', 32)),
        'hidden_dim': int(best_run.get('hidden_dim', 256)),
        'num_lstm_layers': int(best_run.get('num_lstm_layers', 2)),
        'num_attention_heads': int(best_run.get('num_attention_heads', 8)),
        'lstm_dropout': best_run.get('lstm_dropout'),
        'attention_dropout': best_run.get('attention_dropout'),
        'fc_dropout': best_run.get('fc_dropout'),
        'weight_decay': best_run.get('weight_decay'),
        'shap_alpha': best_run.get('shap_alpha'),
        'lambda_dist': best_run.get('lambda_dist'),
        'lambda_range': best_run.get('lambda_range'),
        'optimizer': best_run.get('optimizer', 'adam'),
        'scheduler': best_run.get('scheduler', 'reduce_on_plateau'),
    }
    
    print("\n" + "="*80)
    print("BEST CONFIGURATION (Highest Val F1)")
    print("="*80)
    print(f"Val F1: {best_run['val_f1']:.4f}")
    print(f"Test F1: {best_run['test_f1']:.4f}")
    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    return config


def analyze_parameter_importance(df: pd.DataFrame):
    """Analyze parameter importance using correlation"""
    param_cols = ['learning_rate', 'batch_size', 'hidden_dim', 'num_lstm_layers',
                  'num_attention_heads', 'lstm_dropout', 'attention_dropout',
                  'fc_dropout', 'weight_decay', 'shap_alpha', 'lambda_dist',
                  'lambda_range']
    
    available_cols = [col for col in param_cols if col in df.columns]
    
    if len(available_cols) == 0:
        print("\nNo parameter columns found for correlation analysis")
        return
    
    correlations = df[available_cols + ['val_f1']].corr()['val_f1'].drop('val_f1')
    correlations = correlations.abs().sort_values(ascending=False)
    
    print("\n" + "="*80)
    print("PARAMETER IMPORTANCE (Correlation with Val F1)")
    print("="*80)
    for param, corr in correlations.items():
        print(f"  {param:25s}: {corr:.4f}")


def get_current_entity() -> str:
    """Get current wandb entity"""
    try:
        import wandb
        api = wandb.Api()
        user = api.viewer
        if hasattr(user, 'username'):
            return user.username
        elif hasattr(user, 'email'):
            return user.email
        else:
            return str(user).strip('<>')
    except Exception as e:
        print(f"Warning: Could not auto-detect entity: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Analyze Wandb Sweep Results")
    parser.add_argument("--entity", type=str, default=None,
                       help="Wandb entity (username or team). Auto-detected if not provided.")
    parser.add_argument("--project", type=str, default="SER_BiLSTM_SHAP",
                       help="Wandb project name")
    parser.add_argument("--sweep_id", type=str, required=True,
                       help="Sweep ID")
    parser.add_argument("--top_k", type=int, default=10,
                       help="Number of top runs to display")
    parser.add_argument("--export_csv", type=str, default=None,
                       help="Export results to CSV file")
    
    args = parser.parse_args()
    
    # Auto-detect entity if not provided
    if args.entity is None:
        args.entity = get_current_entity()
        if args.entity is None:
            print("ERROR: Could not auto-detect entity. Please provide --entity argument.")
            return
        print(f"Auto-detected entity: {args.entity}\n")
    
    print(f"Fetching sweep results from {args.entity}/{args.project}/{args.sweep_id}")
    
    # Fetch results
    df = get_sweep_results(args.entity, args.project, args.sweep_id)
    
    if len(df) == 0:
        print("No finished runs found in sweep")
        return
    
    print(f"\nTotal finished runs: {len(df)}")
    
    # Analyze top runs
    top_runs = analyze_best_runs(df, args.top_k)
    
    # Get best config
    best_config = get_best_config(df)
    
    # Parameter importance
    analyze_parameter_importance(df)
    
    # Export to CSV
    if args.export_csv:
        df.to_csv(args.export_csv, index=False)
        print(f"\n✓ Results exported to: {args.export_csv}")
    
    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80)


if __name__ == "__main__":
    main()
