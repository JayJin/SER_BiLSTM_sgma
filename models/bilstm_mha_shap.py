"""
Knowledge-Infused BiLSTM + Multi-Head Attention model for Explainability-Driven SER

하이브리드 접근법:
1. 내재적 유도 (Intrinsic Guidance): Knowledge-Infused Multi-Head Attention
   - SHAP 편향 행렬을 attention score에 직접 적용
2. 외재적 강제 (Extrinsic Enforcement): 복합 손실 함수
   - 분포 정합 손실 (KL Divergence)
   - 클래스 조건부 특징 범위 손실 (Hinge Loss)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import math


class KnowledgeInfusedMultiHeadAttention(nn.Module):
    """
    SHAP 지식 주입 멀티헤드 어텐션
    
    수정된 어텐션 스코어:
    AttentionScores_infused = (Q*K^T / sqrt(d_k)) ⊙ S
    
    여기서 S는 SHAP 편향 행렬 (SHAP Bias Matrix)
    """
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1,
                 alpha: float = 0.5):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.alpha = alpha  # SHAP 편향 강도 조절 파라미터
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def _create_shap_bias_matrix(self, seq_len: int, shap_importance: torch.Tensor) -> torch.Tensor:
        """
        SHAP 편향 행렬 S 생성
        
        Args:
            seq_len: 시퀀스 길이
            shap_importance: (batch_size, 39) - 각 샘플의 SHAP 중요도
        
        Returns:
            S: (batch_size, 1, seq_len) - SHAP 편향 행렬
        """
        # 각 time step의 중요도를 39개 MFCC 특징의 평균으로 근사
        # 실제로는 seq_len 길이만큼 SHAP 중요도를 복제
        avg_shap = shap_importance.mean(dim=-1, keepdim=True)  # (batch, 1)
        
        # 1을 중심으로 조절: S = 1 + alpha * normalized_shap
        normalized_shap = (shap_importance - shap_importance.mean(dim=-1, keepdim=True)) / \
                         (shap_importance.std(dim=-1, keepdim=True) + 1e-8)
        
        # (batch, seq_len) 형태로 확장
        bias_vector = 1.0 + self.alpha * normalized_shap.mean(dim=-1, keepdim=True).expand(-1, seq_len)
        
        # (batch, 1, seq_len) 형태로 변환
        S = bias_vector.unsqueeze(1)
        
        return S
    
    def forward(self, x: torch.Tensor, 
                shap_importance: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, embed_dim)
            shap_importance: (batch, 39) - 클래스 조건부 SHAP 중요도
        
        Returns:
            output: (batch, seq_len, embed_dim)
            attention_weights: (batch, num_heads, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.size()
        
        # Q, K, V 계산
        Q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # scores: (batch, num_heads, seq_len, seq_len)
        
        # SHAP 편향 행렬 적용 (⊙ 연산)
        if shap_importance is not None:
            S = self._create_shap_bias_matrix(seq_len, shap_importance)  # (batch, 1, seq_len)
            # S를 scores의 마지막 차원에 브로드캐스트
            S = S.unsqueeze(1).expand(-1, self.num_heads, -1, -1)  # (batch, num_heads, 1, seq_len)
            scores = scores * S  # Hadamard product
        
        # Softmax
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Attention 적용
        attended = torch.matmul(attention_weights, V)
        # attended: (batch, num_heads, seq_len, head_dim)
        
        # Concatenate heads
        attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        output = self.out_proj(attended)
        
        return output, attention_weights


class DistributionalMatchingLoss(nn.Module):
    """
    분포 정합 손실 (L_dist)
    
    현재 모델의 특징 중요도 분포가 목표 SHAP 분포와 일치하도록 유도
    KL Divergence 사용: D_KL(P || Q)
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, model_shap: torch.Tensor, target_shap: torch.Tensor,
                labels: torch.Tensor, emotion_to_id: Dict) -> torch.Tensor:
        """
        Args:
            model_shap: (batch, 39) - 모델의 실시간 SHAP values
            target_shap: Dict[emotion_name -> (39,)] - 목표 SHAP 분포
            labels: (batch,) - 감정 레이블
            emotion_to_id: Dict[emotion_name -> id]
        
        Returns:
            kl_loss: KL Divergence loss
        """
        batch_size = labels.size(0)
        kl_losses = []
        
        # 클래스별로 계산
        unique_labels = labels.unique()
        
        for label_id in unique_labels:
            # 해당 클래스의 샘플 마스크
            mask = (labels == label_id)
            if mask.sum() == 0:
                continue
            
            # 해당 클래스의 모델 SHAP values
            class_model_shap = model_shap[mask].abs().mean(dim=0)  # (39,)
            
            # 목표 SHAP 분포 가져오기
            emotion_name = [k for k, v in emotion_to_id.items() if v == label_id.item()][0]
            class_target_shap = target_shap[emotion_name]  # (39,)
            
            # 확률 분포로 변환 (softmax)
            P = F.softmax(class_target_shap, dim=0)  # Target distribution
            Q = F.softmax(class_model_shap, dim=0)   # Model distribution
            
            # KL Divergence: D_KL(P || Q) = sum(P * log(P / Q))
            kl_div = F.kl_div(Q.log(), P, reduction='sum')
            kl_losses.append(kl_div)
        
        return torch.stack(kl_losses).mean() if kl_losses else torch.tensor(0.0, device=model_shap.device)


class FeatureRangeLoss(nn.Module):
    """
    클래스 조건부 특징 범위 손실 (L_range)
    
    특정 감정의 중요 특징들이 목표 범위 내에 위치하도록 유도
    Hinge 유사 손실 사용
    """
    
    def __init__(self, feature_ranges: Dict):
        """
        Args:
            feature_ranges: {
                'emotion_name': {
                    feature_idx: [min_val, max_val],
                    ...
                }
            }
        """
        super().__init__()
        self.feature_ranges = feature_ranges
    
    def forward(self, features: torch.Tensor, labels: torch.Tensor,
                emotion_to_id: Dict) -> torch.Tensor:
        """
        Args:
            features: (batch, seq_len, 39) or (batch, 39) - 입력 특징
            labels: (batch,) - 감정 레이블
            emotion_to_id: Dict[emotion_name -> id]
        
        Returns:
            range_loss: Hinge loss for out-of-range features
        """
        if features.dim() == 3:
            # 시간 축에 대해 평균
            features = features.mean(dim=1)  # (batch, 39)
        
        batch_size = features.size(0)
        penalties = []
        
        # 각 샘플에 대해
        for i in range(batch_size):
            label_id = labels[i].item()
            emotion_name = [k for k, v in emotion_to_id.items() if v == label_id][0]
            
            # 해당 감정의 특징 범위 확인
            if emotion_name not in self.feature_ranges:
                continue
            
            emotion_ranges = self.feature_ranges[emotion_name]
            
            # 각 중요 특징에 대해
            for feat_idx, (min_val, max_val) in emotion_ranges.items():
                feat_value = features[i, feat_idx]
                
                # Hinge loss: max(0, x - max_val) + max(0, min_val - x)
                penalty = torch.clamp(feat_value - max_val, min=0) + \
                         torch.clamp(min_val - feat_value, min=0)
                penalties.append(penalty)
        
        return torch.stack(penalties).mean() if penalties else torch.tensor(0.0, device=features.device)


class HybridExplainableSER(nn.Module):
    """
    하이브리드 SHAP 기반 음성 감정 인식 모델
    
    Architecture:
        Input (batch, seq_len, 39)
        ↓
        BiLSTM (2 layers, bidirectional)
        ↓
        Knowledge-Infused Multi-Head Attention (SHAP 편향 적용)
        ↓
        Layer Normalization
        ↓
        Feed-Forward Network (Linear → ReLU → Dropout → Linear)
        ↓
        Output (batch, num_classes)
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        self.input_dim = config.model.input_dim  # 39 (MFCC features)
        self.hidden_dim = config.model.hidden_dim
        self.num_classes = config.model.num_classes
        
        # BiLSTM layers
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=config.model.num_lstm_layers,
            dropout=config.model.lstm_dropout if config.model.num_lstm_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Knowledge-Infused Multi-Head Attention
        lstm_output_dim = self.hidden_dim * 2  # Bidirectional
        self.attention = KnowledgeInfusedMultiHeadAttention(
            embed_dim=lstm_output_dim,
            num_heads=config.model.num_attention_heads,
            dropout=config.model.attention_dropout,
            alpha=config.model.shap_alpha
        )
        
        # Layer Normalization
        self.layer_norm = nn.LayerNorm(lstm_output_dim)
        
        # Feed-Forward Network
        self.fc1 = nn.Linear(lstm_output_dim, self.hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(config.model.fc_dropout)
        self.fc2 = nn.Linear(self.hidden_dim, self.num_classes)
        
        # Loss functions
        self.dist_loss_fn = DistributionalMatchingLoss()
        if hasattr(config.model, 'feature_ranges') and config.model.feature_ranges:
            self.range_loss_fn = FeatureRangeLoss(config.model.feature_ranges)
        else:
            self.range_loss_fn = None
        
    def forward(self, x: torch.Tensor, 
                shap_importance: Optional[torch.Tensor] = None,
                return_intermediate: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass with Knowledge-Infused Attention
        
        Args:
            x: Input features (batch, seq_len, 39)
            shap_importance: Class-conditional SHAP importance (batch, 39)
            return_intermediate: Whether to return intermediate features
        
        Returns:
            Dictionary with logits and optional intermediate outputs
        """
        batch_size, seq_len, _ = x.shape
        
        # BiLSTM
        lstm_out, (hidden, cell) = self.lstm(x)
        # lstm_out: (batch, seq_len, hidden_dim*2)
        
        # Knowledge-Infused Multi-Head Attention
        attended, attention_weights = self.attention(lstm_out, shap_importance)
        # attended: (batch, seq_len, hidden_dim*2)
        
        # Layer Normalization
        normed = self.layer_norm(attended)
        
        # Global Average Pooling
        pooled = normed.mean(dim=1)  # (batch, hidden_dim*2)
        
        # Feed-Forward Network
        hidden = self.fc1(pooled)
        hidden = self.relu(hidden)
        hidden = self.dropout(hidden)
        logits = self.fc2(hidden)  # (batch, num_classes)
        
        # Prepare output
        output = {
            'logits': logits,
            'attention_weights': attention_weights
        }
        
        if return_intermediate:
            output['input_features'] = x
            output['lstm_output'] = lstm_out
            output['pooled_features'] = pooled
        
        return output
    
    def compute_composite_loss(self, 
                              outputs: Dict, 
                              labels: torch.Tensor,
                              criterion: nn.Module,
                              model_shap_values: Optional[torch.Tensor] = None,
                              target_shap_dict: Optional[Dict] = None,
                              emotion_to_id: Optional[Dict] = None,
                              lambda_dist: float = 0.1,
                              lambda_range: float = 0.01) -> Dict[str, torch.Tensor]:
        """
        복합 손실 함수 계산
        
        L_total = L_task + λ_dist * L_dist + λ_range * L_range
        
        Args:
            outputs: Model outputs (must include 'logits' and optionally 'input_features')
            labels: Ground truth labels (batch,)
            criterion: Cross-entropy loss function
            model_shap_values: Real-time SHAP values from DeepSHAP (batch, 39)
            target_shap_dict: Target SHAP distributions {emotion_name: tensor(39,)}
            emotion_to_id: Emotion name to ID mapping
            lambda_dist: Weight for distributional matching loss
            lambda_range: Weight for feature range loss
        
        Returns:
            Dictionary with loss components
        """
        logits = outputs['logits']
        
        # 1. Task Loss (L_task): Cross-Entropy
        task_loss = criterion(logits, labels)
        total_loss = task_loss
        
        loss_dict = {
            'task_loss': task_loss,
            'total_loss': task_loss
        }
        
        # 2. Distributional Matching Loss (L_dist): KL Divergence
        if model_shap_values is not None and target_shap_dict is not None and emotion_to_id is not None:
            dist_loss = self.dist_loss_fn(
                model_shap=model_shap_values,
                target_shap=target_shap_dict,
                labels=labels,
                emotion_to_id=emotion_to_id
            )
            total_loss = total_loss + lambda_dist * dist_loss
            loss_dict['dist_loss'] = dist_loss
        
        # 3. Feature Range Loss (L_range): Hinge Loss
        if self.range_loss_fn is not None and 'input_features' in outputs:
            range_loss = self.range_loss_fn(
                features=outputs['input_features'],
                labels=labels,
                emotion_to_id=emotion_to_id
            )
            total_loss = total_loss + lambda_range * range_loss
            loss_dict['range_loss'] = range_loss
        
        loss_dict['total_loss'] = total_loss
        return loss_dict


def create_model(config) -> HybridExplainableSER:
    """Factory function to create model"""
    return HybridExplainableSER(config)


if __name__ == "__main__":
    # Test model
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    from configs.configs import get_config
    
    config = get_config("v1.0")
    model = create_model(config)
    
    # Dummy input
    batch_size = 4
    seq_len = 100
    x = torch.randn(batch_size, seq_len, config.model.input_dim)
    shap_importance = torch.randn(batch_size, config.model.input_dim).abs()
    
    # Forward pass
    outputs = model(x, shap_importance, return_intermediate=True)
    print(f"✓ Model created successfully")
    print(f"  Logits shape: {outputs['logits'].shape}")
    print(f"  Attention weights shape: {outputs['attention_weights'].shape}")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test loss computation
    labels = torch.randint(0, config.model.num_classes, (batch_size,))
    criterion = nn.CrossEntropyLoss()
    
    loss_dict = model.compute_composite_loss(
        outputs=outputs,
        labels=labels,
        criterion=criterion,
        lambda_dist=0.1,
        lambda_range=0.01
    )
    print(f"\n✓ Loss computation successful")
    print(f"  Task loss: {loss_dict['task_loss'].item():.4f}")
    print(f"  Total loss: {loss_dict['total_loss'].item():.4f}")
