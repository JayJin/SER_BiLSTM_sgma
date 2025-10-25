"""
Configuration settings for SHAP-based SER model training
"""
import os
from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # Version
    version: str = "v1.0"
    model_variant: str = "hybrid_explainable_ser"
    
    # Model architecture
    input_dim: int = 39  # MFCC 13 + delta 13 + delta2 13
    hidden_dim: int = 256
    num_lstm_layers: int = 2
    num_attention_heads: int = 8
    attention_dropout: float = 0.12  # Optimized from sweep
    lstm_dropout: float = 0.26  # Optimized from sweep
    fc_dropout: float = 0.35  # Optimized from sweep
    
    # Output
    num_classes: int = 6  # disgust, neutral, sad, angry, happy, fear
    
    # Knowledge-Infused Attention parameters
    shap_alpha: float = 0.91  # Optimized from sweep
    
    # Feature ranges (클래스 조건부)
    # Format: {'emotion_name': {feature_idx: [min_val, max_val]}}
    feature_ranges: Dict = field(default_factory=dict)  # 실험 시 설정


@dataclass
class TrainingConfig:
    """Training hyperparameters"""
    # Basic training
    batch_size: int = 32
    num_epochs: int = 200
    learning_rate: float = 0.00046  # Optimized from sweep
    weight_decay: float = 0.00005  # Optimized from sweep
    
    # Optimization
    optimizer: str = "adamw"  # adam, sgd, adamw
    scheduler: str = "reduce_on_plateau"  # reduce_on_plateau, cosine, step
    scheduler_patience: int = 10
    scheduler_factor: float = 0.5
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 50
    min_delta: float = 0.0001
    
    # Loss function
    loss_function: str = "cross_entropy"  # cross_entropy, focal_loss
    use_class_weights: bool = True  # 클래스 불균형 처리
    
    # Composite Loss weights
    lambda_dist: float = 0.93  # Optimized from sweep
    lambda_range: float = 0.0028  # Optimized from sweep
    
    # SHAP calculation interval
    shap_interval: int = 100  # DeepSHAP 계산 주기 (배치 단위) - Increased to reduce memory usage
    background_samples: int = 32  # DeepSHAP background 샘플 수 - Reduced for memory
    
    # Random seed
    random_seed: int = 42
    
    # Device
    device: str = "cuda"  # cuda, cpu


@dataclass
class DataConfig:
    """Data configuration"""
    # Feature path
    feature_base_path: str = "/workspace/feature_exports/mfcc39new-global"
    real_path: str = os.path.join(feature_base_path, "real")
    synthetic_path: str = os.path.join(feature_base_path, "synthetic")
    
    # SHAP value path
    shap_csv_path: str = "/workspace/SER_BiLSTM_sgma/shap_by_emotion.csv"
    
    # Test configs
    test_config_path: str = "/workspace/SER_BiLSTM_sgma/configs/test_configs.json"
    
    # Temporary feature storage
    temp_feature_path: str = "/workspace/SER_BiLSTM_sgma/temp_features"
    
    # Data split ratios (already split in feature folder)
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    
    # Emotion mapping
    emotion_to_id: Dict[str, int] = field(default_factory=lambda: {
        'disgust': 0,
        'neutral': 1,
        'sad': 2,
        'angry': 3,
        'happy': 4,
        'fear': 5
    })
    
    id_to_emotion: Dict[int, str] = field(default_factory=lambda: {
        0: 'disgust',
        1: 'neutral',
        2: 'sad',
        3: 'angry',
        4: 'happy',
        5: 'fear'
    })


@dataclass
class LogConfig:
    """Logging configuration"""
    # Log directory
    log_base_dir: str = "/workspace/SER_BiLSTM_sgma/logs"
    
    # Log format
    log_format: str = "[{epoch}/{max_epoch}]Epoch - Train loss: {train_loss:.4f} | Train f1: {train_f1:.4f} | Val loss: {val_loss:.4f} | Val f1: {val_f1:.4f} | Patience {patience}/{max_patience} | {best_model}"
    
    # Wandb
    use_wandb: bool = True
    wandb_project: str = "SER_BiLSTM_SHAP"
    wandb_entity: str = None  # Set your wandb entity
    
    # Save models
    save_best_model: bool = False  # 학습 완료 후 모델 삭제
    model_save_dir: str = "/workspace/SER_BiLSTM_sgma/checkpoints"


@dataclass
class ExperimentConfig:
    """Complete experiment configuration"""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    log: LogConfig = field(default_factory=LogConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for wandb"""
        return {
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'data': {k: v for k, v in self.data.__dict__.items() 
                    if not isinstance(v, dict)},
            'log': self.log.__dict__
        }


def get_config(version: str = "v1.0", model_variant: str = "hybrid_explainable_ser") -> ExperimentConfig:
    """
    Get configuration for specific version
    
    Versions:
        v1.0: Baseline - Knowledge-Infused Attention only
        v1.1: + Distributional Matching Loss (KL Divergence)
        v1.2: + Feature Range Loss
        v1.3: Full hybrid (all components)
    """
    config = ExperimentConfig()
    config.model.version = version
    config.model.model_variant = model_variant
    
    # Version-specific configurations
    if version == "v1.0":
        # Baseline: Knowledge-Infused Attention only
        config.model.shap_alpha = 0.91  # Optimized
        config.training.lambda_dist = 0.0  # No dist loss
        config.training.lambda_range = 0.0  # No range loss
        config.training.shap_interval = 0  # No SHAP calculation
    
    elif version == "v1.1":
        # + Distributional Matching Loss
        config.model.shap_alpha = 0.91  # Optimized
        config.training.lambda_dist = 0.93  # Optimized
        config.training.lambda_range = 0.0
        config.training.shap_interval = 100  # Reduced for memory
        config.training.background_samples = 32  # Reduced for memory
    
    elif version == "v1.2":
        # + Feature Range Loss
        config.model.shap_alpha = 0.91  # Optimized
        config.training.lambda_dist = 0.0
        config.training.lambda_range = 0.0028  # Optimized
        config.training.shap_interval = 0
        
        # Define feature ranges for top-k important features per emotion
        # Example: top-3 features for each emotion
        config.model.feature_ranges = {
            'disgust': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
            'neutral': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
            'sad': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
            'angry': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
            'happy': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
            'fear': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
        }
    
    elif version == "v1.3":
        # Full hybrid: All components (Optimized parameters from sweep)
        config.model.shap_alpha = 0.91  # Optimized
        config.training.lambda_dist = 0.93  # Optimized
        config.training.lambda_range = 0.0028  # Optimized
        config.training.shap_interval = 100  # Reduced for memory efficiency
        config.training.background_samples = 32  # Reduced for memory efficiency
        
        # Define feature ranges
        config.model.feature_ranges = {
            'disgust': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
            'neutral': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
            'sad': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
            'angry': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
            'happy': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
            'fear': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
        }
    
    return config


if __name__ == "__main__":
    # Test configuration
    config = get_config("v1.0")
    print("Model Config:", config.model)
    print("\nTraining Config:", config.training)
    print("\nData Config:", config.data)
    print("\nLog Config:", config.log)
