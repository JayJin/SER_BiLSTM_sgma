"""
Main training script for SHAP-based SER model
"""
import os
import sys
import json
import torch
import random
import numpy as np
from typing import Dict, Optional
import wandb

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from configs.configs import get_config, ExperimentConfig
from data.data_loader import SHAPValueLoader, create_dataloaders
from models.bilstm_mha_shap import create_model
from utils.training_utils import (
    EarlyStopping, get_optimizer, get_scheduler, get_criterion,
    train_one_epoch, validate, test
)
from utils.logger import ExperimentLogger


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_and_evaluate(test_case: str, test_config: Dict, config, 
                      shap_loader: SHAPValueLoader, device):
    """Train and evaluate model for a single test case"""
    
    # Apply E-72 specific optimizations if needed
    from configs.e72_optimized_config import apply_e72_optimization
    e72_settings = None
    if test_case == 'E-72':
        config, e72_settings = apply_e72_optimization(config, test_case)
    
    # Quick test mode override
    import os
    if os.environ.get('QUICK_TEST') == 'True':
        config.training.num_epochs = int(os.environ.get('QUICK_TEST_EPOCHS', '2'))
        config.training.early_stopping = False
        print(f"[QUICK TEST MODE] Running {config.training.num_epochs} epochs only")
    
    # Create logger
    with ExperimentLogger(config, test_case) as logger:
        logger.log_config(test_config)
        
        # Determine if chunked loading should be used based on data ratio
        total_ratio = test_config['real'][1]
        syn_data = test_config['syn']
        if isinstance(syn_data[0], str):
            total_ratio += syn_data[1]
        else:
            for _, ratio in syn_data:
                total_ratio += ratio
        
        # Use E-72 optimized settings if available, otherwise use ratio-based decision
        if e72_settings is not None:
            use_chunked = e72_settings['use_chunked']
            chunk_size = e72_settings['chunk_size']
            num_workers = e72_settings['num_workers']
            pin_memory = e72_settings['pin_memory']
        else:
            # MEMORY OPTIMIZATION: Apply for total_ratio >= 2.0
            # - Disable multi-processing (num_workers=0) to avoid CUDA context issues
            # - Reduce batch size for large datasets
            # NOTE: Chunked loading disabled for ratio >= 4.0 as it doesn't actually save memory
            #       (loads full dataset then chunks it, causing hangs on large datasets)
            if total_ratio >= 4.0:
                # Very large datasets - disable chunked loading, use minimal batch size
                use_chunked = False
                chunk_size = 1000  # Not used but set for consistency
                num_workers = 0
                pin_memory = False
                config.training.batch_size = 4
                logger.log(f"\n[EXTREME MEMORY OPTIMIZATION ENABLED]")
                logger.log(f"  Reason: total_ratio={total_ratio:.1f} >= 4.0")
                logger.log(f"  Settings: chunked=False (to avoid hang), batch_size=4, num_workers=0")
            elif total_ratio >= 2.0:
                # Large datasets - use chunked loading
                use_chunked = True
                chunk_size = 500  # Smaller chunks for memory efficiency
                num_workers = 0   # Disable multi-processing to fix CUDA context issues
                pin_memory = False
                logger.log(f"\n[AUTO MEMORY OPTIMIZATION ENABLED]")
                logger.log(f"  Reason: total_ratio={total_ratio:.1f} >= 2.0")
                logger.log(f"  Settings: chunked=True, chunk_size={chunk_size}, num_workers=0")
                
                # Reduce batch size for datasets approaching 4.0
                if total_ratio >= 3.0:
                    original_batch_size = config.training.batch_size
                    config.training.batch_size = max(4, config.training.batch_size // 2)
                    logger.log(f"  Batch size reduced: {original_batch_size} -> {config.training.batch_size}")
            else:
                use_chunked = False
                chunk_size = 1000
                num_workers = 4
                pin_memory = True
        
        if use_chunked:
            logger.log(f"\n[CHUNKED LOADING ENABLED]")
            logger.log(f"  Total data ratio: {total_ratio:.1f}x")
            logger.log(f"  Chunk size: {chunk_size} samples")
            logger.log(f"  Num workers: {num_workers}")
            logger.log(f"  This will reduce memory usage but may slow down data loading")
        
        # Create dataloaders (with initial batch size)
        logger.log("\nLoading datasets...")
        train_loader, val_loader, test_loader = create_dataloaders(
            test_config, config, shap_loader, 
            batch_size=config.training.batch_size,
            use_chunked=use_chunked,
            chunk_size=chunk_size,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
        dataset_size = len(train_loader.dataset)
        logger.log(f"  Train samples: {dataset_size}")
        logger.log(f"  Val samples: {len(val_loader.dataset)}")
        logger.log(f"  Test samples: {len(test_loader.dataset)}")
        
        # Memory optimization based on dataset size
        from configs.memory_optimized_configs import get_memory_optimized_config, estimate_memory_usage
        original_batch_size = config.training.batch_size
        config = get_memory_optimized_config(config, dataset_size)
        
        if config.training.batch_size != original_batch_size:
            logger.log(f"\n[MEMORY OPTIMIZATION]")
            logger.log(f"  Dataset size: {dataset_size} samples")
            logger.log(f"  Batch size: {original_batch_size} -> {config.training.batch_size}")
            logger.log(f"  SHAP interval: {config.training.shap_interval}")
            
            # Recreate dataloaders with optimized batch size
            train_loader, val_loader, test_loader = create_dataloaders(
                test_config, config, shap_loader, 
                batch_size=config.training.batch_size,
                use_chunked=use_chunked,
                chunk_size=chunk_size,
                num_workers=num_workers,
                pin_memory=pin_memory
            )
        
        # Estimate memory usage
        mem_est = estimate_memory_usage(config, dataset_size)
        logger.log(f"\nEstimated GPU Memory Usage:")
        logger.log(f"  Model: {mem_est['model']:.0f} MB")
        logger.log(f"  Batch: {mem_est['batch']:.0f} MB")
        logger.log(f"  Activations: {mem_est['activation']:.0f} MB")
        logger.log(f"  Total: {mem_est['total']:.0f} MB (~{mem_est['total']/1024:.1f} GB)")
        logger.log("")
        
        # Create model
        logger.log("Creating model...")
        model = create_model(config).to(device)
        logger.log(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        logger.log("")
        
        # Create optimizer, scheduler, criterion
        optimizer = get_optimizer(model, config)
        scheduler = get_scheduler(optimizer, config)
        criterion = get_criterion(config, device)
        
        # Early stopping
        early_stopping = EarlyStopping(
            patience=config.training.patience,
            min_delta=config.training.min_delta,
            mode='min'
        )
        
        # Training loop
        logger.log("Starting training...")
        logger.log("-" * 80)
        
        best_model_state = None
        global_step = 0
        
        for epoch in range(1, config.training.num_epochs + 1):
            # Train with intermittent SHAP calculation
            train_loss, train_f1, global_step = train_one_epoch(
                model, train_loader, optimizer, criterion, device, config,
                shap_loader=shap_loader, global_step=global_step
            )
            
            # Validate
            val_loss, val_f1 = validate(
                model, val_loader, criterion, device, config
            )
            
            # Check if best model
            is_best = early_stopping(val_loss, epoch)
            if is_best:
                best_model_state = model.state_dict().copy()
            
            # Log epoch
            logger.log_epoch(
                epoch, config.training.num_epochs,
                train_loss, train_f1, val_loss, val_f1,
                early_stopping.counter, config.training.patience,
                is_best
            )
            
            # Scheduler step
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()
            
            # Early stopping check
            if early_stopping.early_stop:
                logger.log(f"\nEarly stopping triggered at epoch {epoch}")
                logger.log(f"Best epoch: {early_stopping.best_epoch}")
                break
        
        logger.log("-" * 80)
        logger.log("Training completed!")
        logger.log("")
        
        # Load best model for testing
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        # Test with explainability verification
        logger.log("Evaluating on test set...")
        test_results = test(model, test_loader, device, config, shap_loader=shap_loader)
        logger.log_test_results(test_results)
        
        return test_results


def apply_sweep_config(config: ExperimentConfig, sweep_config: Optional[Dict] = None):
    """Apply wandb sweep parameters to config"""
    if sweep_config is None:
        return config
    
    # Training parameters
    if 'learning_rate' in sweep_config:
        config.training.learning_rate = sweep_config['learning_rate']
    if 'batch_size' in sweep_config:
        config.training.batch_size = sweep_config['batch_size']
    if 'weight_decay' in sweep_config:
        config.training.weight_decay = sweep_config['weight_decay']
    if 'optimizer' in sweep_config:
        config.training.optimizer = sweep_config['optimizer']
    if 'scheduler' in sweep_config:
        config.training.scheduler = sweep_config['scheduler']
    
    # Model parameters
    if 'hidden_dim' in sweep_config:
        config.model.hidden_dim = sweep_config['hidden_dim']
    if 'num_lstm_layers' in sweep_config:
        config.model.num_lstm_layers = sweep_config['num_lstm_layers']
    if 'num_attention_heads' in sweep_config:
        config.model.num_attention_heads = sweep_config['num_attention_heads']
    if 'lstm_dropout' in sweep_config:
        config.model.lstm_dropout = sweep_config['lstm_dropout']
    if 'attention_dropout' in sweep_config:
        config.model.attention_dropout = sweep_config['attention_dropout']
    if 'fc_dropout' in sweep_config:
        config.model.fc_dropout = sweep_config['fc_dropout']
    
    # SHAP parameters
    if 'shap_alpha' in sweep_config:
        config.model.shap_alpha = sweep_config['shap_alpha']
    if 'lambda_dist' in sweep_config:
        config.training.lambda_dist = sweep_config['lambda_dist']
    if 'lambda_range' in sweep_config:
        config.training.lambda_range = sweep_config['lambda_range']
    
    return config


def main(test_case: str, version: str = "v1.0", 
         model_variant: str = "hybrid_explainable_ser",
         sweep_config: Optional[Dict] = None):
    """Main entry point"""
    
    # Get configuration
    config = get_config(version, model_variant)
    
    # Apply sweep parameters
    if sweep_config is not None:
        config = apply_sweep_config(config, sweep_config)
    
    # Set seed
    set_seed(config.training.random_seed)
    
    # Device
    device = torch.device(config.training.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load SHAP values
    print("Loading SHAP values...")
    shap_loader = SHAPValueLoader(config.data.shap_csv_path)
    
    # Load test configuration
    print(f"Loading test configuration for {test_case}...")
    with open(config.data.test_config_path, 'r') as f:
        all_test_configs = json.load(f)
    
    if test_case not in all_test_configs:
        raise ValueError(f"Test case {test_case} not found in test_configs.json")
    
    test_config = all_test_configs[test_case]
    
    # Train and evaluate
    print(f"\nStarting experiment: {test_case}")
    print("="*80)
    
    test_results = train_and_evaluate(
        test_case, test_config, config, shap_loader, device
    )
    
    print("="*80)
    print(f"Experiment completed: {test_case}")
    print(f"Test F1 Score: {test_results['f1_weighted']:.4f}")
    print("="*80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train SHAP-based SER model")
    parser.add_argument("--test_case", "--test-case", type=str, required=True,
                       help="Test case ID (e.g., O-01, E-01)")
    parser.add_argument("--version", type=str, default="v1.3",
                       help="Model version")
    parser.add_argument("--model_variant", "--model-variant", type=str, 
                       default="hybrid_explainable_ser", help="Model variant")
    
    # Sweep parameters (optional)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--num_lstm_layers", type=int, default=None)
    parser.add_argument("--num_attention_heads", type=int, default=None)
    parser.add_argument("--lstm_dropout", type=float, default=None)
    parser.add_argument("--attention_dropout", type=float, default=None)
    parser.add_argument("--fc_dropout", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--shap_alpha", type=float, default=None)
    parser.add_argument("--lambda_dist", type=float, default=None)
    parser.add_argument("--lambda_range", type=float, default=None)
    parser.add_argument("--optimizer", type=str, default=None)
    parser.add_argument("--scheduler", type=str, default=None)
    
    args = parser.parse_args()
    
    # Build sweep config from args
    sweep_config = {}
    for key in ['learning_rate', 'batch_size', 'hidden_dim', 'num_lstm_layers',
                'num_attention_heads', 'lstm_dropout', 'attention_dropout',
                'fc_dropout', 'weight_decay', 'shap_alpha', 'lambda_dist',
                'lambda_range', 'optimizer', 'scheduler']:
        if getattr(args, key) is not None:
            sweep_config[key] = getattr(args, key)
    
    # Run with or without sweep config
    if sweep_config:
        main(args.test_case, args.version, args.model_variant, sweep_config)
    else:
        main(args.test_case, args.version, args.model_variant)
