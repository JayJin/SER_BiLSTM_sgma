# SHAP-Based SER 프로젝트 설계 문서

## 1. 핵심 연구 아이디어

### 1.1 기본 가설
- **SHAP value는 feature의 실제 영향도를 반영한다**
  - Random Forest로 추출한 SHAP value는 각 feature가 감정 분류에 미치는 영향력을 나타냄
  - 이를 딥러닝 모델 학습에 활용하면 더 효과적인 학습이 가능할 것

### 1.2 세 가지 핵심 질문

#### Q1: Feature 영향도 강화의 효과
- **질문**: SHAP value가 큰 feature의 영향력을 크게 하면 도움이 될까?
- **접근**: Attention mechanism에 SHAP weight 적용
- **기대효과**: 중요한 feature에 더 집중하여 성능 향상

#### Q2: 영향도 분포 맞춤의 효과
- **질문**: 모든 feature의 영향력이 SHAP 분포를 따라가도록 하면 어떨까?
- **접근**: Feature-level weighting으로 전체 분포 조정
- **기대효과**: Feature간 상대적 중요도가 SHAP와 일치하여 robustness 향상

#### Q3: SHAP value로 직접 학습?
- **질문**: MFCC feature 대신 SHAP value로 학습하면?
- **접근**: Feature를 SHAP value로 변환 또는 loss weighting
- **기대효과**: Meta-feature로서의 SHAP 활용

### 1.3 추가 가설: Feature Range
- **가설**: 특정 감정에서 feature는 특정 range로 반응한다
- **접근**: Emotion-specific feature range loss 추가
- **기대효과**: 감정별 feature 패턴 명확화

## 2. 모델 아키텍처

### 2.1 Base Architecture
```
Input (batch, seq_len, 39)
    ↓
[Optional] Feature Weighting (SHAP)
    ↓
BiLSTM (2 layers, bidirectional)
    ↓
Multi-Head Attention (8 heads)
    + SHAP-weighted attention (optional)
    ↓
Layer Normalization
    ↓
Global Average Pooling
    ↓
FC (hidden_dim) → ReLU → Dropout
    ↓
FC (num_classes=6)
    ↓
Cross Entropy Loss
    + Range Loss (optional)
    + SHAP-weighted Loss (optional)
```

### 2.2 SHAP 통합 전략

#### Strategy 1: Attention-based (v1.0, v1.1)
```python
# Multi-head attention 내부에서 SHAP weight 적용
shap_weights_norm = softmax(shap_values)
attended = blend_factor * attended + (1-blend_factor) * (attended * shap_weights_norm)
```
- **장점**: Attention이 이미 중요도를 학습하므로 자연스러운 통합
- **단점**: SHAP의 직접적인 영향이 희석될 수 있음

#### Strategy 2: Feature-level (v1.2)
```python
# 입력 단계에서 SHAP weight 곱셈
shap_weights = sigmoid(linear(shap_values))
x_weighted = factor * (x * shap_weights) + (1-factor) * x
```
- **장점**: Feature 입력부터 영향도 반영
- **단점**: 정보 손실 가능성

#### Strategy 3: Loss-level (v1.3)
```python
# Loss에 SHAP importance 반영
shap_importance = softmax(shap_values.sum(dim=-1))
ce_loss = (ce_loss * shap_importance).mean()
```
- **장점**: 샘플 단위로 학습 강도 조절
- **단점**: Feature-level 영향도 직접 반영 어려움

#### Strategy 4: Range Loss (v1.1+)
```python
# Feature가 감정별 range에 분포하도록 유도
range_loss = mse_loss(feature_std, target_std)
total_loss = ce_loss + range_weight * range_loss
```
- **장점**: 감정별 feature 패턴 명확화
- **단점**: 구현 복잡도 증가

## 3. 데이터 파이프라인

### 3.1 Feature Loading
```
Feature Base Path
├── real/
│   ├── ravdess/train/  → feature_ravdess-train-full.{json,npy}
│   ├── emodb/train/    → feature_emodb-train-full.{json,npy}
│   └── ...
└── synthetic/
    ├── CR-EN/train/    → feature_CR-EN-train-full.{json,npy}
    ├── CE-EN/train/    → feature_CE-EN-train-full.{json,npy}
    └── ...
```

### 3.2 SHAP Value Structure
```csv
dataset,emotion,shap_mfcc_1,...,shap_mfcc_delta2_13
ravdess,disgust,0.0225,...,0.0051
ravdess,happy,0.0241,...,0.0048
emodb,angry,0.0104,...,0.0031
...
```

### 3.3 Dataset Mixing Pipeline
```
1. Load test_config (e.g., O-01)
2. For each split (train/val/test):
   a. Load real dataset features
   b. Sample with ratio (emotion & actor balanced)
   c. Load synthetic dataset features
   d. Sample with ratio (emotion & actor balanced)
   e. Concatenate and shuffle
3. Create PyTorch Dataset with SHAP values
4. Create DataLoader
```

### 3.4 Balanced Sampling
```python
# Emotion & Actor balanced sampling
for emotion in emotions:
    for actor in actors:
        samples = grouped[emotion][actor]
        n_samples = target_per_actor
        selected = random.sample(samples, n_samples)
```

## 4. 실험 설계

### 4.1 Test Cases

#### Baseline (O-series)
- **O-01**: Ravdess only (real 100%)
- **O-02**: Ravdess 75% + CR-EN 25%
- **O-03**: Ravdess 50% + CR-EN 50%

#### EmoDB Experiments (E-series)
- **E-01**: EmoDB 75% + CE-EN 25%
- **E-57**: EmoDB 25% + CE-CH 37.5% + CE-JP 37.5%
- **E-64**: EmoDB 100% + 3 syn balanced
- **E-70**: EmoDB 100% + 4 syn balanced

### 4.2 Model Versions

| Version | SHAP Method | Range Loss | Description |
|---------|-------------|------------|-------------|
| v1.0 | Attention | No | Baseline: SHAP via attention |
| v1.1 | Attention | Yes | + Feature range loss |
| v1.2 | Feature | Yes | Direct feature weighting |
| v1.3 | Loss | Yes | Loss-level weighting |

### 4.3 평가 지표
- **Primary**: Weighted F1 Score (class imbalance 고려)
- **Secondary**: 
  - Confusion Matrix (감정별 성능)
  - Per-class Precision/Recall
  - Training stability (early stopping epoch)

## 5. 학습 프로세스

### 5.1 Training Loop
```
For each epoch:
    1. Train phase:
       - Load batch (features, labels, shap_values)
       - Forward pass with SHAP
       - Compute total loss (CE + Range)
       - Backward & optimize
    
    2. Validation phase:
       - Evaluate on val set
       - Compute val loss & f1
    
    3. Early stopping check:
       - If val loss improves: save best model
       - If patience exceeded: stop
    
    4. Log epoch results
```

### 5.2 Logging Format
```
[1/200]Epoch - Train loss: 1.2345 | Train f1: 0.6543 | 
               Val loss: 1.3456 | Val f1: 0.6234 | 
               Patience 0/50 | Best Model ★
```

### 5.3 Test Evaluation
```
After training:
    1. Load best model
    2. Evaluate on test set
    3. Compute metrics:
       - F1 score
       - Confusion matrix
       - Classification report
    4. Log detailed results
```

## 6. 백그라운드 실행 시스템

### 6.1 구조
```
start_training.sh
    ↓
run_bg.py (background runner)
    ↓
For each test case:
    main.py → train → evaluate → log
    
PID tracking:
    .running_*.pid → monitor.py
```

### 6.2 PID 파일 구조
```
<PID>
subset=subset_baseline.txt
model=bilstm_mha_shap
version=v1.0
started=2025-01-24 14:30:22
current=O-02
```

### 6.3 모니터링
```bash
# 실행 중인 프로세스 확인
python scripts/monitor.py

# 상세 진행상황 (현재 epoch)
python scripts/monitor.py --detail

# 실시간 로그
tail -f logs/bilstm_mha_shap_v1.0/*.log
```

## 7. 기대 결과 및 분석

### 7.1 성공 지표
1. **SHAP 적용 효과**
   - v1.0 vs baseline (without SHAP): F1 score 향상
   
2. **최적 SHAP 방법**
   - v1.0 vs v1.1 vs v1.2 vs v1.3: 최고 성능 방법 확인
   
3. **Synthetic data 효과**
   - Real only vs Real+Syn: Generalization 향상

### 7.2 분석 방법
1. **정량 분석**
   - Test F1 score 비교
   - 감정별 F1 score 분석
   - Training curve 분석 (wandb)

2. **정성 분석**
   - Confusion matrix 패턴
   - Attention weight 시각화 (SHAP vs learned)
   - Feature importance 변화

### 7.3 Ablation Study
- SHAP factor 조정 (0.0 ~ 1.0)
- Range loss weight 조정
- Attention head 수 변화
- Hidden dimension 변화

## 8. 확장 가능성

### 8.1 추가 실험
1. **Emotion-specific SHAP**
   - 각 감정마다 다른 SHAP integration
   
2. **Dynamic SHAP weighting**
   - Epoch에 따라 SHAP 영향도 조정
   
3. **Hierarchical SHAP**
   - MFCC, delta, delta2를 계층적으로 처리

### 8.2 다른 모델 적용
- Transformer + SHAP
- CNN + SHAP
- Hybrid architecture

### 8.3 다른 Feature
- Mel-spectrogram + SHAP
- Wav2Vec2 features + SHAP
- Multi-modal features + SHAP

## 9. 구현 상세

### 9.1 Random Seed
- 모든 random operation: seed=42
- 재현성 보장: torch, numpy, random 모두 고정

### 9.2 메모리 관리
- 학습 완료 후 모델 삭제 (save_best_model=False)
- Temporary features 자동 정리
- Batch size 조정 가능

### 9.3 에러 처리
- Feature 파일 없음 → FileNotFoundError
- SHAP value 없음 → ValueError
- CUDA OOM → batch size 줄이기 권장

## 10. 참고 자료

### 10.1 SHAP 관련
- "A Unified Approach to Interpreting Model Predictions" (Lundberg & Lee, 2017)
- Random Forest로 추출한 SHAP value 활용

### 10.2 SER 관련
- BiLSTM + Attention for SER
- Multi-dataset learning for SER
- Synthetic speech for data augmentation

### 10.3 구현 참고
- Reference: `/workspace/SER_BiLSTM_SgMHA`
- Feature extraction: `/workspace/feature_exports/mfcc39new-global`

---

**설계 버전**: 1.0  
**최종 수정**: 2025-01-24
