# 하이브리드 SHAP 기반 음성 감정 인식 모델 - 구현 가이드

## 1. 프로젝트 목표

본 프로젝트는 **설명 가능성 주도 학습(Explainability-Driven Learning)** 패러다임에 기반한 음성 감정 인식(SER) 모델을 구현합니다. Random Forest에서 추출한 SHAP 가치를 학습 과정에 직접 통합하여, 높은 분류 정확도와 설계 단계부터 의도된 해석 가능성을 동시에 달성합니다.

## 2. 하이브리드 아키텍처

### 2.1 두 가지 상호 보완적 전략

#### 내재적 유도 (Intrinsic Guidance)
**Knowledge-Infused Multi-Head Attention**을 통해 학습 초기부터 SHAP 가치에 기반한 중요 특징에 집중하도록 '부드러운' 귀납적 편향(inductive bias)을 제공합니다.

#### 외재적 강제 (Extrinsic Enforcement)
**복합 손실 함수**를 통해 모델이 학습한 특징 기여도 분포가 목표 SHAP 분포와 일치하도록 명시적으로 강제합니다.

## 3. 모델 아키텍처

### 3.1 전체 구조

```
Input (batch, seq_len, 39 MFCC features)
    ↓
BiLSTM (2 layers, bidirectional)
    ↓
Knowledge-Infused Multi-Head Attention
    (SHAP 편향 행렬 S 적용)
    ↓
Layer Normalization
    ↓
Feed-Forward Network
    (Linear → ReLU → Dropout → Linear)
    ↓
Output (batch, num_classes=6)
```

### 3.2 Knowledge-Infused Multi-Head Attention

#### 수정된 Attention Score 계산

```python
# 기존: AttentionScores = (Q * K^T) / sqrt(d_k)
# 수정: AttentionScores_infused = (Q * K^T / sqrt(d_k)) ⊙ S

# S는 SHAP 편향 행렬
S = 1.0 + alpha * normalized_shap_importance
```

#### SHAP 편향 행렬 S 생성

1. 현재 배치의 실제 감정 레이블을 입력받음
2. 각 샘플의 레이블에 해당하는 목표 SHAP 벡터 조회 (39개 특징)
3. 시간 스텝별 중요도를 MFCC 특징들의 평균으로 근사
4. (batch, 1, seq_len) 형태의 편향 행렬 생성

#### 구현 코드

```python
class KnowledgeInfusedMultiHeadAttention(nn.Module):
    def _create_shap_bias_matrix(self, seq_len: int, shap_importance: torch.Tensor):
        """
        Args:
            shap_importance: (batch, 39) - 클래스 조건부 SHAP 중요도
        Returns:
            S: (batch, 1, seq_len) - SHAP 편향 행렬
        """
        normalized_shap = (shap_importance - shap_importance.mean(dim=-1, keepdim=True)) / \
                         (shap_importance.std(dim=-1, keepdim=True) + 1e-8)
        
        bias_vector = 1.0 + self.alpha * normalized_shap.mean(dim=-1, keepdim=True).expand(-1, seq_len)
        S = bias_vector.unsqueeze(1)  # (batch, 1, seq_len)
        return S
    
    def forward(self, x, shap_importance):
        # Q, K, V 계산
        Q = self.q_proj(x).view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
        K = self.k_proj(x).view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
        V = self.v_proj(x).view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
        
        # Scaled dot-product attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(head_dim)
        
        # SHAP 편향 행렬 적용 (Hadamard product ⊙)
        if shap_importance is not None:
            S = self._create_shap_bias_matrix(seq_len, shap_importance)
            S = S.unsqueeze(1).expand(-1, num_heads, -1, -1)
            scores = scores * S  # ⊙ 연산
        
        # Softmax & Attention
        attention_weights = F.softmax(scores, dim=-1)
        attended = torch.matmul(attention_weights, V)
        
        return output, attention_weights
```

## 4. 복합 손실 함수

### 4.1 전체 손실 함수

```python
L_total = L_task + λ_dist * L_dist + λ_range * L_range
```

### 4.2 태스크 손실 (L_task)

**목표**: 분류 성능 극대화

```python
L_task = CrossEntropy(model_outputs, true_labels)
```

### 4.3 분포 정합 손실 (L_dist)

**목표**: 모델의 특징 중요도 분포가 목표 SHAP 분포와 일치

**함수**: Kullback-Leibler Divergence

```python
class DistributionalMatchingLoss(nn.Module):
    def forward(self, model_shap, target_shap, labels, emotion_to_id):
        # 클래스별로 계산
        for label_id in unique_labels:
            # 해당 클래스의 모델 SHAP values
            class_model_shap = model_shap[mask].abs().mean(dim=0)  # (39,)
            
            # 목표 SHAP 분포
            class_target_shap = target_shap[emotion_name]  # (39,)
            
            # 확률 분포로 변환
            P = softmax(class_target_shap)  # Target
            Q = softmax(class_model_shap)   # Model
            
            # KL Divergence
            kl_div = F.kl_div(Q.log(), P, reduction='sum')
        
        return kl_losses.mean()
```

### 4.4 클래스 조건부 특징 범위 손실 (L_range)

**목표**: 중요 특징들이 목표 범위 내에 위치

**함수**: Hinge 유사 손실

```python
class FeatureRangeLoss(nn.Module):
    def __init__(self, feature_ranges):
        """
        feature_ranges: {
            'emotion_name': {
                feature_idx: [min_val, max_val],
                ...
            }
        }
        """
        self.feature_ranges = feature_ranges
    
    def forward(self, features, labels, emotion_to_id):
        # 각 샘플에 대해
        for i in range(batch_size):
            emotion_name = emotion_from_label(labels[i])
            
            # 해당 감정의 중요 특징에 대해
            for feat_idx, (min_val, max_val) in emotion_ranges.items():
                feat_value = features[i, feat_idx]
                
                # Hinge loss
                penalty = max(0, feat_value - max_val) + max(0, min_val - feat_value)
        
        return penalties.mean()
```

## 5. 학습 프로토콜

### 5.1 간헐적 SHAP 계산

계산 효율성을 위해 SHAP 기반 정규화 손실은 `SHAP_INTERVAL` 주기마다 계산합니다.

```python
def train_one_epoch(model, train_loader, optimizer, criterion, device, config, 
                    shap_loader, global_step=0):
    
    for batch_idx, batch in enumerate(train_loader):
        features = batch['feature'].to(device)
        labels = batch['label'].to(device)
        shap_importance = batch['shap_values'].to(device)  # 클래스 조건부 SHAP
        
        optimizer.zero_grad()
        
        # 1. 순전파 (내재적 유도)
        outputs = model(features, shap_importance, return_intermediate=True)
        
        # 2. 간헐적 SHAP 계산 (외재적 강제)
        model_shap_values = None
        if global_step % config.training.shap_interval == 0:
            # Gradient-based approximation
            features.requires_grad_(True)
            outputs_for_shap = model(features, shap_importance)
            logits = outputs_for_shap['logits']
            
            # Compute gradients w.r.t. input
            grad_outputs = torch.zeros_like(logits)
            grad_outputs[range(len(labels)), labels] = 1.0
            
            model_shap_values = torch.autograd.grad(
                outputs=logits,
                inputs=features,
                grad_outputs=grad_outputs
            )[0]
            
            model_shap_values = model_shap_values.abs().mean(dim=1)  # (batch, 39)
        
        # 3. 복합 손실 계산
        loss_dict = model.compute_composite_loss(
            outputs=outputs,
            labels=labels,
            criterion=criterion,
            model_shap_values=model_shap_values,
            target_shap_dict=target_shap_dict,
            emotion_to_id=emotion_to_id,
            lambda_dist=config.training.lambda_dist,
            lambda_range=config.training.lambda_range
        )
        
        # 4. 역전파 및 최적화
        loss = loss_dict['total_loss']
        loss.backward()
        optimizer.step()
        
        global_step += 1
```

## 6. 설정 및 하이퍼파라미터

### 6.1 데이터 경로

```python
feature_base_path = "/workspace/feature_exports/mfcc39new-global"
shap_csv_path = "/workspace/SER_BiLSTM_sgma/shap_by_emotion.csv"
test_configs_path = "configs/test_configs.json"
```

### 6.2 핵심 하이퍼파라미터

```python
# Model
shap_alpha = 0.5            # SHAP 편향 강도 (0~1)
hidden_dim = 256
num_attention_heads = 8

# Training
batch_size = 32
num_epochs = 200
learning_rate = 0.001

# Composite Loss
lambda_dist = 0.1           # 분포 정합 손실 가중치
lambda_range = 0.01         # 특징 범위 손실 가중치

# SHAP Calculation
shap_interval = 20          # SHAP 계산 주기 (배치 단위)
background_samples = 100    # DeepSHAP background 샘플 수
```

### 6.3 Feature Ranges 정의

```python
feature_ranges = {
    'disgust': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
    'neutral': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
    'sad': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
    'angry': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
    'happy': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
    'fear': {0: [-1.0, 1.0], 1: [-1.0, 1.0], 2: [-1.0, 1.0]},
}
```

## 7. 모델 버전

### v1.0: Baseline
- Knowledge-Infused Attention only
- λ_dist = 0.0, λ_range = 0.0

### v1.1: + Distributional Matching
- Knowledge-Infused Attention + KL Divergence Loss
- λ_dist = 0.1, λ_range = 0.0
- shap_interval = 20

### v1.2: + Feature Range
- Knowledge-Infused Attention + Feature Range Loss
- λ_dist = 0.0, λ_range = 0.01
- Feature ranges 정의 필요

### v1.3: Full Hybrid
- 모든 컴포넌트 활성화
- λ_dist = 0.1, λ_range = 0.01
- shap_interval = 20

## 8. 실행 방법

### 8.1 단일 실험

```bash
python main.py --test-case O-01 --version v1.3
```

### 8.2 백그라운드 실행

```bash
./scripts/start_training.sh subset_baseline.txt v1.3
```

### 8.3 모니터링

```bash
python scripts/monitor.py --detail
```

## 9. 평가 기준

### 9.1 성능 지표
- Test F1 Score (Weighted)
- 클래스별 F1 Score
- Confusion Matrix

### 9.2 설명 가능성 검증

학습 완료 후 테스트 데이터셋에서 감정별 최종 SHAP 분포를 계산하고, 목표 SHAP 분포와의 KL Divergence를 측정합니다.

```
EXPLAINABILITY VERIFICATION (KL Divergence)
Lower KL divergence = Better alignment with target SHAP distribution
  disgust : 0.1234
  neutral : 0.0987
  sad     : 0.1123
  ...
  Average KL Divergence: 0.1105
```

낮은 KL Divergence 값은 설명 가능성 제약이 성공적으로 학습되었음을 정량적으로 증명합니다.

## 10. 구현 파일 구조

```
models/bilstm_mha_shap.py
├── KnowledgeInfusedMultiHeadAttention    # 내재적 유도
├── DistributionalMatchingLoss            # 분포 정합 손실
├── FeatureRangeLoss                      # 특징 범위 손실
└── HybridExplainableSER                  # 메인 모델

configs/configs.py
├── ModelConfig                            # shap_alpha, feature_ranges
├── TrainingConfig                         # lambda_dist, lambda_range, shap_interval
└── get_config()                          # 버전별 설정

utils/training_utils.py
├── train_one_epoch()                     # 간헐적 SHAP 계산 포함
├── validate()
└── test()                                # 설명 가능성 검증 포함

main.py                                   # 전체 학습 파이프라인
```

## 11. 기대 효과

1. **내재적 유도**: Attention이 자연스럽게 중요한 특징에 집중
2. **외재적 강제**: 최종 모델이 목표 SHAP 분포를 따름
3. **시너지**: 빠른 수렴 + 높은 정확도 + 해석 가능성

---

**구현 완료**: 2025-01-24  
**버전**: 1.0
