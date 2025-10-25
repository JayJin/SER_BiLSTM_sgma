"""
Logging utilities
"""
import os
import logging
from datetime import datetime
from typing import Dict, Optional
import wandb


class ExperimentLogger:
    """Unified logger for file and wandb"""
    
    def __init__(self, config, test_case: str, log_dir: Optional[str] = None):
        self.config = config
        self.test_case = test_case
        self.use_wandb = config.log.use_wandb
        
        # Setup file logger
        if log_dir is None:
            log_dir = os.path.join(
                config.log.log_base_dir,
                f"{config.model.model_variant}_{config.model.version}"
            )
        os.makedirs(log_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"{config.model.model_variant}_{config.model.version}_{test_case}_{timestamp}.log"
        self.log_path = os.path.join(log_dir, log_file)
        
        # File logger
        self.file_logger = logging.getLogger(f"exp_{test_case}_{timestamp}")
        self.file_logger.setLevel(logging.INFO)
        
        # Remove existing handlers
        if self.file_logger.handlers:
            self.file_logger.handlers.clear()
        
        fh = logging.FileHandler(self.log_path)
        fh.setLevel(logging.INFO)
        formatter = logging.Formatter('%(message)s')
        fh.setFormatter(formatter)
        self.file_logger.addHandler(fh)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(formatter)
        self.file_logger.addHandler(ch)
        
        # Wandb initialization
        if self.use_wandb:
            # Use separate project for v1.3
            wandb_project = config.log.wandb_project
            if config.model.version == "v1.3":
                wandb_project = "SER_BiLSTM_SHAP_v1.3"
            
            wandb.init(
                project=wandb_project,
                entity=config.log.wandb_entity,
                name=f"{config.model.model_variant}_{config.model.version}_{test_case}",
                config=config.to_dict(),
                tags=[test_case, config.model.version, config.model.model_variant]
            )
    
    def log(self, message: str):
        """Log message to file and console"""
        self.file_logger.info(message)
    
    def log_epoch(self, epoch: int, max_epoch: int, train_loss: float, 
                 train_f1: float, val_loss: float, val_f1: float,
                 patience_counter: int, max_patience: int, is_best: bool):
        """Log epoch results"""
        best_marker = "★" if is_best else ""
        
        message = (
            f"[{epoch}/{max_epoch}]Epoch - "
            f"Train loss: {train_loss:.4f} | Train f1: {train_f1:.4f} | "
            f"Val loss: {val_loss:.4f} | Val f1: {val_f1:.4f} | "
            f"Patience {patience_counter}/{max_patience} | "
            f"Best Model {best_marker}"
        )
        
        self.log(message)
        
        # Wandb logging
        if self.use_wandb:
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_f1': train_f1,
                'val_loss': val_loss,
                'val_f1': val_f1,
                'patience': patience_counter,
                'is_best': int(is_best)
            }, step=epoch)
    
    def log_test_results(self, test_results: Dict):
        """Log test results including explainability verification"""
        self.log("\n" + "="*80)
        self.log("TEST RESULTS")
        self.log("="*80)
        
        self.log(f"\nTest F1 Score (Weighted): {test_results['f1_weighted']:.4f}")
        
        # Confusion matrix
        from utils.training_utils import format_confusion_matrix
        emotion_names = [self.config.data.id_to_emotion[i] 
                        for i in range(self.config.model.num_classes)]
        cm_str = format_confusion_matrix(test_results['confusion_matrix'], emotion_names)
        self.log(cm_str)
        
        # Classification report
        self.log("\nClassification Report:")
        self.log(test_results['classification_report'])
        
        # Explainability verification
        if 'explainability_kl_divs' in test_results:
            self.log("\n" + "-"*80)
            self.log("EXPLAINABILITY VERIFICATION (KL Divergence)")
            self.log("-"*80)
            self.log("Lower KL divergence = Better alignment with target SHAP distribution")
            kl_divs = test_results['explainability_kl_divs']
            for emotion, kl_div in sorted(kl_divs.items()):
                self.log(f"  {emotion:8s}: {kl_div:.4f}")
            
            avg_kl = sum(kl_divs.values()) / len(kl_divs) if kl_divs else 0.0
            self.log(f"\n  Average KL Divergence: {avg_kl:.4f}")
        
        # Wandb logging
        if self.use_wandb:
            from sklearn.metrics import accuracy_score, precision_score, recall_score
            
            # Calculate additional metrics
            accuracy = accuracy_score(test_results['labels'], test_results['predictions'])
            precision = precision_score(test_results['labels'], test_results['predictions'], 
                                       average='weighted', zero_division=0)
            recall = recall_score(test_results['labels'], test_results['predictions'], 
                                 average='weighted', zero_division=0)
            
            log_dict = {
                'test_f1': test_results['f1_weighted'],
                'test_accuracy': accuracy,
                'test_precision': precision,
                'test_recall': recall
            }
            
            # Per-class metrics
            from sklearn.metrics import f1_score, precision_score, recall_score
            per_class_f1 = f1_score(test_results['labels'], test_results['predictions'], 
                                   average=None, zero_division=0)
            per_class_precision = precision_score(test_results['labels'], test_results['predictions'], 
                                                 average=None, zero_division=0)
            per_class_recall = recall_score(test_results['labels'], test_results['predictions'], 
                                           average=None, zero_division=0)
            
            for i, emotion in enumerate(emotion_names):
                log_dict[f'test_f1_{emotion}'] = per_class_f1[i]
                log_dict[f'test_precision_{emotion}'] = per_class_precision[i]
                log_dict[f'test_recall_{emotion}'] = per_class_recall[i]
            
            # Explainability metrics
            if 'explainability_kl_divs' in test_results:
                log_dict.update({
                    f'kl_div_{emotion}': kl for emotion, kl in test_results['explainability_kl_divs'].items()
                })
                if test_results['explainability_kl_divs']:
                    log_dict['avg_kl_div'] = sum(test_results['explainability_kl_divs'].values()) / len(test_results['explainability_kl_divs'])
            
            wandb.log(log_dict)
            
            # Log confusion matrix to wandb
            wandb.log({
                "test_confusion_matrix": wandb.plot.confusion_matrix(
                    probs=None,
                    y_true=test_results['labels'],
                    preds=test_results['predictions'],
                    class_names=emotion_names
                )
            })
    
    def log_config(self, test_config: Dict):
        """Log test configuration"""
        self.log("="*80)
        self.log(f"EXPERIMENT: {self.test_case}")
        self.log("="*80)
        self.log(f"Model: {self.config.model.model_variant}")
        self.log(f"Version: {self.config.model.version}")
        self.log(f"\nTest Configuration:")
        self.log(f"  Real: {test_config['real']}")
        self.log(f"  Synthetic: {test_config['syn']}")
        self.log(f"  Language: {test_config['lang']}")
        self.log(f"  Description: {test_config.get('description', 'N/A')}")
        self.log(f"\nModel Configuration:")
        self.log(f"  Input dim: {self.config.model.input_dim}")
        self.log(f"  Hidden dim: {self.config.model.hidden_dim}")
        self.log(f"  LSTM layers: {self.config.model.num_lstm_layers}")
        self.log(f"  Attention heads: {self.config.model.num_attention_heads}")
        self.log(f"  SHAP alpha: {self.config.model.shap_alpha}")
        self.log(f"  LSTM dropout: {self.config.model.lstm_dropout}")
        self.log(f"  Attention dropout: {self.config.model.attention_dropout}")
        self.log(f"  FC dropout: {self.config.model.fc_dropout}")
        self.log(f"\nTraining Configuration:")
        self.log(f"  Epochs: {self.config.training.num_epochs}")
        self.log(f"  Batch size: {self.config.training.batch_size}")
        self.log(f"  Learning rate: {self.config.training.learning_rate}")
        self.log(f"  Lambda dist: {self.config.training.lambda_dist}")
        self.log(f"  Lambda range: {self.config.training.lambda_range}")
        self.log(f"  SHAP interval: {self.config.training.shap_interval}")
        self.log(f"  Early stopping patience: {self.config.training.patience}")
        self.log("="*80)
        self.log("")
    
    def finish(self):
        """Finish logging"""
        self.log(f"\nLog saved to: {self.log_path}")
        
        if self.use_wandb:
            wandb.finish()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finish()


if __name__ == "__main__":
    print("Logger utilities loaded successfully")
