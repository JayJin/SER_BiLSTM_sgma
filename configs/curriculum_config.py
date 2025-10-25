"""
Configuration for Curriculum Learning and Instance Weighting

This config extends the base configuration with curriculum-specific settings.
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class CurriculumConfig:
    """Curriculum learning configuration"""
    
    # Enable/disable curriculum learning
    enabled: bool = True
    
    # Curriculum schedule
    num_stages: int = 5  # Number of curriculum stages
    num_shards: int = 20  # Number of synthetic data shards
    schedule_type: str = 'linear'  # 'linear', 'exponential', 'adaptive'
    warmup_original_only: bool = True  # Stage 0 uses only original data
    
    # For adaptive curriculum
    adaptive_patience: int = 5
    adaptive_min_improvement: float = 0.001
    
    # For probabilistic curriculum
    probabilistic: bool = False  # Use smooth probabilistic sampling instead of hard stages
    temperature: float = 2.0  # Temperature for probabilistic sampling


@dataclass
class InstanceWeightingConfig:
    """Instance weighting configuration"""
    
    # Enable/disable instance weighting
    enabled: bool = True
    
    # Similarity computation
    k_neighbors: int = 5  # Number of nearest neighbors for similarity
    similarity_metric: str = 'cosine'  # 'cosine' or 'euclidean'
    
    # Weight processing
    weight_clip_max: float = 5.0  # Maximum weight (prevent over-emphasis)
    weight_clip_min: float = 0.2  # Minimum weight (prevent ignoring)
    temperature: float = 1.0  # Temperature for weight smoothing
    use_smoothing: bool = True  # Apply temperature smoothing
    
    # Hard selection (filtering)
    hard_selection: bool = False  # Enable hard filtering
    hard_selection_top_percent: float = 50.0  # Keep top N% of synthetic data
    
    # Gradual unweighting
    gradual_unweighting: bool = False  # Gradually reduce weight importance
    unweighting_epochs: int = 100
    final_weight_strength: float = 0.1


@dataclass
class DataPreprocessingConfig:
    """Data preprocessing for artifact removal"""
    
    # Low-pass filter for synthetic data
    apply_lowpass_filter: bool = False
    lowpass_cutoff_freq: float = 4000.0  # Hz
    lowpass_order: int = 5  # Filter order
    
    # Spectral artifact removal
    remove_artifacts: bool = False
    artifact_freq_ranges: List[tuple] = field(default_factory=list)  # [(low, high), ...]


@dataclass
class ExperimentConfig:
    """Extended experiment configuration with curriculum settings"""
    
    # Base settings (from original config)
    experiment_name: str = "curriculum_learning_v1.0"
    version: str = "v1.0_curriculum"
    
    # Curriculum settings
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    
    # Instance weighting settings
    instance_weighting: InstanceWeightingConfig = field(default_factory=InstanceWeightingConfig)
    
    # Data preprocessing
    data_preprocessing: DataPreprocessingConfig = field(default_factory=DataPreprocessingConfig)
    
    # Training settings
    num_epochs: int = 200
    batch_size: int = 32
    learning_rate: float = 0.0001
    
    # Baseline model for similarity computation
    baseline_model_path: Optional[str] = None  # Path to original-only trained model
    compute_similarities: bool = True  # Compute similarities if not cached
    similarity_cache_path: str = "data/similarity_scores.json"
    
    # Loss function
    loss_type: str = 'cross_entropy'  # 'cross_entropy', 'focal', 'gradual_unweighting'
    
    # Logging
    log_curriculum_transitions: bool = True
    save_curriculum_stats: bool = True


# Predefined configurations for different experiments

def get_baseline_curriculum_config() -> ExperimentConfig:
    """
    Baseline curriculum configuration:
    - 5 stages, linear schedule
    - Moderate instance weighting
    - No hard filtering
    """
    config = ExperimentConfig(
        experiment_name="baseline_curriculum",
        version="v1.0_baseline"
    )
    
    config.curriculum.num_stages = 5
    config.curriculum.schedule_type = 'linear'
    config.curriculum.warmup_original_only = True
    
    config.instance_weighting.enabled = True
    config.instance_weighting.weight_clip_max = 5.0
    config.instance_weighting.weight_clip_min = 0.2
    
    return config


def get_aggressive_filtering_config() -> ExperimentConfig:
    """
    Aggressive filtering configuration:
    - Hard selection: keep only top 30% of synthetic data
    - Strong instance weighting on remaining data
    """
    config = ExperimentConfig(
        experiment_name="aggressive_filtering",
        version="v1.0_aggressive"
    )
    
    config.curriculum.enabled = False  # No curriculum, just filtering
    
    config.instance_weighting.enabled = True
    config.instance_weighting.hard_selection = True
    config.instance_weighting.hard_selection_top_percent = 30.0
    config.instance_weighting.weight_clip_max = 10.0
    
    return config


def get_gradual_adaptation_config() -> ExperimentConfig:
    """
    Gradual adaptation configuration:
    - Long curriculum (10 stages)
    - Gradual unweighting over training
    - Adaptive curriculum based on validation
    """
    config = ExperimentConfig(
        experiment_name="gradual_adaptation",
        version="v1.0_gradual"
    )
    
    config.curriculum.num_stages = 10
    config.curriculum.schedule_type = 'adaptive'
    config.curriculum.adaptive_patience = 5
    
    config.instance_weighting.enabled = True
    config.instance_weighting.gradual_unweighting = True
    config.instance_weighting.unweighting_epochs = 150
    
    config.loss_type = 'gradual_unweighting'
    
    return config


def get_probabilistic_curriculum_config() -> ExperimentConfig:
    """
    Probabilistic curriculum configuration:
    - Smooth probabilistic sampling (no hard stages)
    - Temperature-based progression
    """
    config = ExperimentConfig(
        experiment_name="probabilistic_curriculum",
        version="v1.0_probabilistic"
    )
    
    config.curriculum.probabilistic = True
    config.curriculum.temperature = 2.0
    
    config.instance_weighting.enabled = True
    config.instance_weighting.use_smoothing = True
    config.instance_weighting.temperature = 1.5
    
    return config


def get_no_curriculum_baseline() -> ExperimentConfig:
    """
    No curriculum baseline (for comparison):
    - All data used from start
    - No instance weighting
    """
    config = ExperimentConfig(
        experiment_name="no_curriculum_baseline",
        version="v1.0_no_curriculum"
    )
    
    config.curriculum.enabled = False
    config.instance_weighting.enabled = False
    
    return config


# Mapping of config names to factory functions
CONFIG_PRESETS = {
    'baseline': get_baseline_curriculum_config,
    'aggressive': get_aggressive_filtering_config,
    'gradual': get_gradual_adaptation_config,
    'probabilistic': get_probabilistic_curriculum_config,
    'no_curriculum': get_no_curriculum_baseline,
}


def get_curriculum_config(preset: str = 'baseline') -> ExperimentConfig:
    """
    Get a predefined curriculum configuration.
    
    Args:
        preset: One of 'baseline', 'aggressive', 'gradual', 'probabilistic', 'no_curriculum'
    
    Returns:
        ExperimentConfig instance
    """
    if preset not in CONFIG_PRESETS:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(CONFIG_PRESETS.keys())}")
    
    return CONFIG_PRESETS[preset]()
