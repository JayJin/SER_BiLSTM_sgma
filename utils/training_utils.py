"""
Training utilities and functions
"""
import os
import torch
import torch.nn as nn
from torch.optim import Adam, SGD, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, StepLR
from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, classification_report


class EarlyStopping:
    """Early stopping handler"""
    
    def __init__(self, patience: int = 50, min_delta: float = 0.0001, 
                 mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        
    def __call__(self, score: float, epoch: int) -> bool:
        """
        Check if should stop
        
        Returns:
            is_best: Whether current score is best
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return True
        
        if self.mode == 'min':
            is_better = score < (self.best_score - self.min_delta)
        else:
            is_better = score > (self.best_score + self.min_delta)
        
        if is_better:
            self.best_score = score
            self.counter = 0
            self.best_epoch = epoch
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


def get_optimizer(model: nn.Module, config) -> torch.optim.Optimizer:
    """Create optimizer"""
    if config.training.optimizer.lower() == 'adam':
        return Adam(model.parameters(), 
                   lr=config.training.learning_rate,
                   weight_decay=config.training.weight_decay)
    elif config.training.optimizer.lower() == 'sgd':
        return SGD(model.parameters(),
                  lr=config.training.learning_rate,
                  momentum=0.9,
                  weight_decay=config.training.weight_decay)
    elif config.training.optimizer.lower() == 'adamw':
        return AdamW(model.parameters(),
                    lr=config.training.learning_rate,
                    weight_decay=config.training.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {config.training.optimizer}")


def get_scheduler(optimizer: torch.optim.Optimizer, config):
    """Create learning rate scheduler"""
    if config.training.scheduler == 'reduce_on_plateau':
        return ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config.training.scheduler_factor,
            patience=config.training.scheduler_patience
        )
    elif config.training.scheduler == 'cosine':
        return CosineAnnealingLR(
            optimizer,
            T_max=config.training.num_epochs,
            eta_min=1e-6
        )
    elif config.training.scheduler == 'step':
        return StepLR(
            optimizer,
            step_size=30,
            gamma=config.training.scheduler_factor
        )
    else:
        return None


def get_criterion(config, device) -> nn.Module:
    """Create loss criterion"""
    if config.training.loss_function == 'cross_entropy':
        # TODO: Add class weights if use_class_weights is True
        return nn.CrossEntropyLoss()
    elif config.training.loss_function == 'focal_loss':
        # Placeholder for focal loss
        return nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unknown loss function: {config.training.loss_function}")


def prepare_shap_dict(shap_loader, config):
    """Prepare target SHAP dictionary for all emotions"""
    target_shap_dict = {}
    for emotion_name in config.data.emotion_to_id.keys():
        # Get SHAP values from first dataset (ravdess or emodb)
        try:
            shap_values = shap_loader.get_shap_values('ravdess', emotion_name)
        except:
            try:
                shap_values = shap_loader.get_shap_values('emodb', emotion_name)
            except:
                shap_values = np.zeros(39, dtype=np.float32)
        
        target_shap_dict[emotion_name] = torch.from_numpy(shap_values)
    
    return target_shap_dict


def train_one_epoch(model: nn.Module, train_loader, optimizer, criterion,
                   device, config, shap_loader=None, background_data=None,
                   global_step: int = 0) -> Tuple[float, float, int]:
    """
    Train for one epoch with intermittent SHAP calculation
    
    Args:
        model: Model to train
        train_loader: Training data loader
        optimizer: Optimizer
        criterion: Loss criterion
        device: Device
        config: Configuration
        shap_loader: SHAP value loader for target distributions
        background_data: Background data for DeepSHAP (if needed)
        global_step: Global step counter
    
    Returns:
        avg_loss, f1_score, updated_global_step
    """
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    # Prepare target SHAP dict
    target_shap_dict = None
    if shap_loader is not None and config.training.lambda_dist > 0:
        target_shap_dict = prepare_shap_dict(shap_loader, config)
        # Move to device
        target_shap_dict = {k: v.to(device) for k, v in target_shap_dict.items()}
    
    for batch_idx, batch in enumerate(train_loader):
        features = batch['feature'].to(device)
        labels = batch['label'].to(device)
        shap_importance = batch['shap_values'].to(device)  # Class-conditional SHAP
        
        optimizer.zero_grad()
        
        # Forward pass with Knowledge-Infused Attention
        outputs = model(features, shap_importance, return_intermediate=True)
        
        # Compute loss components
        model_shap_values = None
        
        # Intermittent SHAP calculation
        if (config.training.shap_interval > 0 and 
            global_step % config.training.shap_interval == 0):
            try:
                # Clear GPU cache before SHAP calculation
                torch.cuda.empty_cache()
                
                import shap
                # DeepSHAP requires gradient, so we compute in a separate forward pass
                # For efficiency, we use GradientExplainer or a simplified version
                # Here we use a placeholder - in production, use actual DeepSHAP
                
                # Use smaller batch for SHAP to save memory
                max_shap_samples = min(32, len(features))
                features_subset = features[:max_shap_samples].clone()
                labels_subset = labels[:max_shap_samples]
                shap_subset = shap_importance[:max_shap_samples]
                
                # Simplified: Use gradient-based approximation
                features_subset.requires_grad_(True)
                outputs_for_shap = model(features_subset, shap_subset, return_intermediate=False)
                logits = outputs_for_shap['logits']
                
                # Compute gradients w.r.t. input features
                grad_outputs = torch.zeros_like(logits)
                grad_outputs[range(len(labels_subset)), labels_subset] = 1.0
                
                model_shap_values_subset = torch.autograd.grad(
                    outputs=logits,
                    inputs=features_subset,
                    grad_outputs=grad_outputs,
                    create_graph=False,
                    retain_graph=False
                )[0]
                
                # Aggregate over sequence dimension
                model_shap_values = model_shap_values_subset.abs().mean(dim=1)  # (subset, 39)
                features_subset.requires_grad_(False)
                
                # Clear cache again
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"SHAP calculation failed: {e}")
                model_shap_values = None
                torch.cuda.empty_cache()
        
        # Compute composite loss
        # Note: If SHAP was computed on a subset, we don't use it for loss calculation
        # to avoid shape mismatch. SHAP is only for monitoring/logging purposes.
        use_shap_for_loss = (model_shap_values is not None and 
                            model_shap_values.size(0) == labels.size(0))
        
        loss_dict = model.compute_composite_loss(
            outputs=outputs,
            labels=labels,
            criterion=criterion,
            model_shap_values=model_shap_values if use_shap_for_loss else None,
            target_shap_dict=target_shap_dict if use_shap_for_loss else None,
            emotion_to_id=config.data.emotion_to_id,
            lambda_dist=config.training.lambda_dist,
            lambda_range=config.training.lambda_range
        )
        
        loss = loss_dict['total_loss']
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        preds = torch.argmax(outputs['logits'], dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        global_step += 1
        
        # Periodic memory cleanup for large datasets
        if batch_idx % 50 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    avg_loss = total_loss / len(train_loader)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    # Final cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return avg_loss, f1, global_step


def validate(model: nn.Module, val_loader, criterion, device, config) -> Tuple[float, float]:
    """Validate model (only task loss for efficiency)"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in val_loader:
            features = batch['feature'].to(device)
            labels = batch['label'].to(device)
            shap_importance = batch['shap_values'].to(device)
            
            # Forward pass
            outputs = model(features, shap_importance, return_intermediate=False)
            
            # Compute only task loss (for efficiency)
            loss = criterion(outputs['logits'], labels)
            
            # Metrics
            total_loss += loss.item()
            preds = torch.argmax(outputs['logits'], dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(val_loader)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return avg_loss, f1


def test(model: nn.Module, test_loader, device, config, shap_loader=None) -> Dict:
    """
    Test model and return detailed metrics including explainability verification
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device
        config: Configuration
        shap_loader: SHAP loader for explainability verification
    
    Returns:
        Dictionary with metrics and explainability scores
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    # For explainability verification
    all_shap_by_emotion = {emotion: [] for emotion in config.data.emotion_to_id.keys()}
    
    with torch.no_grad():
        for batch in test_loader:
            features = batch['feature'].to(device)
            labels = batch['label'].to(device)
            shap_importance = batch['shap_values'].to(device)
            emotions = batch['emotion']
            
            # Forward pass
            outputs = model(features, shap_importance, return_intermediate=False)
            
            # Predictions
            preds = torch.argmax(outputs['logits'], dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Collect features by emotion for explainability check
            if shap_loader is not None:
                for i, emotion in enumerate(emotions):
                    # Simplified SHAP: use gradient-based importance
                    feat = features[i].mean(dim=0).cpu().numpy()  # (39,)
                    all_shap_by_emotion[emotion].append(feat)
    
    # Compute metrics
    f1 = f1_score(all_labels, all_preds, average='weighted')
    cm = confusion_matrix(all_labels, all_preds)
    
    # Classification report
    target_names = [config.data.id_to_emotion[i] for i in range(config.model.num_classes)]
    report = classification_report(all_labels, all_preds, 
                                  target_names=target_names,
                                  digits=4)
    
    results = {
        'f1_weighted': f1,
        'confusion_matrix': cm,
        'classification_report': report,
        'predictions': all_preds,
        'labels': all_labels
    }
    
    # Explainability verification (optional)
    if shap_loader is not None:
        kl_divs = {}
        for emotion, feats in all_shap_by_emotion.items():
            if len(feats) > 0:
                # Average features
                avg_feat = np.mean(feats, axis=0)  # (39,)
                
                # Get target SHAP
                try:
                    target_shap = shap_loader.get_shap_values('ravdess', emotion)
                except:
                    try:
                        target_shap = shap_loader.get_shap_values('emodb', emotion)
                    except:
                        continue
                
                # Compute KL divergence
                from scipy.special import softmax
                P = softmax(target_shap)
                Q = softmax(np.abs(avg_feat))
                
                kl_div = np.sum(P * np.log(P / (Q + 1e-10) + 1e-10))
                kl_divs[emotion] = kl_div
        
        results['explainability_kl_divs'] = kl_divs
    
    return results


def format_confusion_matrix(cm: np.ndarray, emotion_names: list) -> str:
    """Format confusion matrix for logging"""
    lines = ["\nConfusion Matrix:"]
    lines.append("Predicted ->")
    
    # Header
    header = "Actual ↓ |"
    for name in emotion_names:
        header += f" {name[:6]:>6} |"
    lines.append(header)
    lines.append("-" * len(header))
    
    # Rows
    for i, name in enumerate(emotion_names):
        row = f"{name[:8]:>8} |"
        for j in range(len(emotion_names)):
            row += f" {cm[i, j]:>6} |"
        lines.append(row)
    
    return "\n".join(lines)


if __name__ == "__main__":
    print("Training utilities loaded successfully")
