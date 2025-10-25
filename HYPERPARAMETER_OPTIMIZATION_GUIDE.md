# Hyperparameter Optimization Guide
# Wandb Sweep for Hybrid Explainable SER Model

## 📊 현재 상태 분석

### ❌ 파라미터 최적화 필요성
현재 `configs/configs.py`에 설정된 하이퍼파라미터들은 **근거 없는 초기값**입니다:

```python
# 최적화 전 기본값 (경험적 추정치)
learning_rate: 0.001
batch_size: 32
hidden_dim: 256
num_lstm_layers: 2
num_attention_heads: 8
lstm_dropout: 0.3
attention_dropout: 0.1
fc_dropout: 0.5
shap_alpha: 0.5
lambda_dist: 0.1
lambda_range: 0.01
```

이 값들은 다음 이유로 최적화가 필요합니다:

1. **데이터셋 특성 미반영**: RAVDESS는 ~1440 샘플로 작은 데이터셋
2. **SHAP 파라미터 미검증**: `shap_alpha`, `lambda_dist`, `lambda_range`는 새로운 하이퍼파라미터
3. **성능 보장 불가**: 다른 프로젝트(SER_w2v2MHA) 로그에서는 `lr=5e-5~1e-4`, `bs=64`가 좋은 성능을 보임

## 🎯 Sweep 설계 근거

### 1. Search Method: Bayesian Optimization
- **선택 이유**: 효율적인 탐색 (Random보다 적은 trial로 최적값 발견)
- **목표**: Validation F1 score 최대화
- **장점**: 과거 trial 결과를 활용하여 유망한 영역 집중 탐색

### 2. 최적화 대상 파라미터 (14개)

#### A. Critical Training Parameters

**1) learning_rate (log-uniform: 1e-5 ~ 0.01)**
```yaml
distribution: log_uniform_values
min: 0.00001
max: 0.01
```
**근거**:
- Learning rate는 logarithmic scale에서 민감함
- SER_w2v2MHA 실험: 5e-5 ~ 1e-4 범위에서 우수한 성능
- 1e-5 미만: 너무 느린 수렴
- 0.01 초과: Loss explosion 위험

**2) batch_size (categorical: 16, 32, 64, 128)**
```yaml
values: [16, 32, 64, 128]
```
**근거**:
- RAVDESS train set ~1152 samples (80% of 1440)
- 16: 72 steps/epoch, 더 빈번한 업데이트 (소규모 데이터셋에 유리)
- 32: 36 steps/epoch, balanced
- 64: 18 steps/epoch, 안정적인 gradient (SER_w2v2MHA에서 사용)
- 128: 9 steps/epoch, 업데이트 횟수 부족 위험

**3) weight_decay (log-uniform: 1e-6 ~ 1e-4)**
```yaml
distribution: log_uniform_values
min: 0.000001
max: 0.0001
```
**근거**:
- L2 regularization 강도 조절
- 작은 데이터셋에서 overfitting 방지 중요
- 현재 1e-5가 baseline

#### B. Model Architecture Parameters

**4) hidden_dim (categorical: 128, 256, 512)**
```yaml
values: [128, 256, 512]
```
**근거**:
- BiLSTM output = 2 × hidden_dim (bidirectional)
- 128: 3.3M → ~1.5M params, overfitting 위험 감소
- 256: Current baseline (3.3M params)
- 512: ~8M params, 표현력 증가하지만 overfitting 위험

**5) num_lstm_layers (categorical: 1, 2, 3)**
```yaml
values: [1, 2, 3]
```
**근거**:
- Temporal modeling depth
- 1: 단순, 빠름, overfitting 위험 낮음
- 2: Current baseline
- 3: 더 깊은 temporal feature 추출 가능, 느리고 overfitting 위험

**6) num_attention_heads (categorical: 4, 8, 16)**
```yaml
values: [4, 8, 16]
```
**근거**:
- Multi-head attention diversity
- Must divide hidden_dim evenly
- 4: 64-dim per head (hidden=256), 계산 효율적
- 8: 32-dim per head, standard transformer
- 16: 16-dim per head, 더 다양한 attention pattern

#### C. Regularization Parameters

**7) lstm_dropout (uniform: 0.1 ~ 0.5)**
```yaml
distribution: uniform
min: 0.1
max: 0.5
```
**근거**:
- LSTM layer 간 dropout
- 0.1-0.3: Light regularization
- 0.3-0.5: Strong regularization (current 0.3)
- 작은 데이터셋에서 0.3-0.5가 유리

**8) attention_dropout (uniform: 0.0 ~ 0.3)**
```yaml
distribution: uniform
min: 0.0
max: 0.3
```
**근거**:
- Attention score dropout
- 0.0: No dropout (attention이 중요할 수 있음)
- 0.1-0.3: Moderate regularization

**9) fc_dropout (uniform: 0.3 ~ 0.7)**
```yaml
distribution: uniform
min: 0.3
max: 0.7
```
**근거**:
- Final classification layer dropout
- 0.3-0.5: Moderate
- 0.5-0.7: Strong (current 0.5)

#### D. SHAP-specific Parameters (핵심!)

**10) shap_alpha (uniform: 0.1 ~ 1.0)**
```yaml
distribution: uniform
min: 0.1
max: 1.0
```
**근거**:
- Knowledge-Infused Attention에서 SHAP bias 강도 조절
- **가장 중요한 explainability 파라미터**
- 0.1: 약한 SHAP 영향, 대부분 learned attention
- 0.5: Balanced (current baseline)
- 1.0: 강한 SHAP 영향, knowledge-driven attention

**11) lambda_dist (log-uniform: 0.001 ~ 1.0)**
```yaml
distribution: log_uniform_values
min: 0.001
max: 1.0
```
**근거**:
- Distributional Matching Loss (KL divergence) 가중치
- 0.001: Very weak constraint
- 0.1: Current baseline
- 1.0: Strong distribution enforcement (task performance 저하 가능)
- **Task loss와 explainability loss의 균형이 핵심**

**12) lambda_range (log-uniform: 0.001 ~ 0.1)**
```yaml
distribution: log_uniform_values
min: 0.001
max: 0.1
```
**근거**:
- Feature Range Loss (hinge loss) 가중치
- 0.001: Very weak constraint
- 0.01: Current baseline
- 0.1: Strong range enforcement

#### E. Optimizer & Scheduler

**13) optimizer (categorical: adam, adamw)**
```yaml
values: ["adam", "adamw"]
```
**근거**:
- adam: Standard
- adamw: Decoupled weight decay, 일반화 성능 개선

**14) scheduler (categorical: reduce_on_plateau, cosine)**
```yaml
values: ["reduce_on_plateau", "cosine"]
```
**근거**:
- reduce_on_plateau: Adaptive LR reduction
- cosine: Smooth annealing

### 3. Early Termination: Hyperband
```yaml
early_terminate:
  type: hyperband
  min_iter: 20
  eta: 2
```
**근거**:
- 20 epoch 후에도 성능이 낮은 run은 조기 종료
- 계산 자원을 유망한 configuration에 집중
- eta=2: 각 단계에서 하위 50% 제거

### 4. Search Space Size
- Total combinations: ~10^12 (전체 탐색 불가능)
- Bayesian optimization으로 50-100 runs 추천
- Expected time: 50 runs × ~1 hour/run = ~2-3 days

## 🚀 실행 방법

### Step 1: Wandb 로그인 확인
```bash
cd /workspace/SER_BiLSTM_sgma
wandb whoami
```

로그인되어 있지 않다면:
```bash
wandb login
```

### Step 2: Sweep 시작
```bash
./scripts/run_sweep.sh
```

이 스크립트는 다음을 수행합니다:
1. `configs/sweep_config.yaml` 기반으로 sweep 생성
2. Sweep ID 자동 추출
3. 50개의 optimization trial 실행
4. O-01 케이스(ravdess 100% real)로 학습

### Step 3: 진행 상황 모니터링
Wandb UI에서 실시간 확인:
```
https://wandb.ai/<your-entity>/SER_BiLSTM_SHAP/sweeps/<sweep-id>
```

또는 로컬에서:
```bash
# 로그 파일 확인
tail -f logs/O-01/<timestamp>.log
```

### Step 4: 결과 분석
Sweep 완료 후:
```bash
python scripts/analyze_sweep.py \
    --entity <your-wandb-entity> \
    --project SER_BiLSTM_SHAP \
    --sweep_id <sweep-id> \
    --top_k 10 \
    --export_csv sweep_results.csv
```

출력 예시:
```
TOP 10 RUNS BY VALIDATION F1 SCORE
================================================================================

1. Run: vocal-sweep-1 (ID: abc123)
   Val F1: 0.7823 | Val Loss: 0.5421
   Test F1: 0.7645 | Test Acc: 0.7912
   ---
   learning_rate: 0.000087
   batch_size: 64
   hidden_dim: 256
   shap_alpha: 0.73
   lambda_dist: 0.042
   lambda_range: 0.008
   ...

BEST CONFIGURATION (Highest Val F1)
================================================================================
Val F1: 0.7823
Test F1: 0.7645

Configuration:
  learning_rate: 0.000087
  batch_size: 64
  hidden_dim: 256
  ...

PARAMETER IMPORTANCE (Correlation with Val F1)
================================================================================
  learning_rate            : 0.4521
  shap_alpha              : 0.3892
  lambda_dist             : 0.3104
  batch_size              : 0.2876
  ...
```

### Step 5: 최적 파라미터 적용
Best config를 `configs/configs.py`에 반영:
```python
# configs/configs.py 업데이트
@dataclass
class TrainingConfig:
    learning_rate: float = 0.000087  # ← Sweep best
    batch_size: int = 64  # ← Sweep best
    ...

@dataclass
class ModelConfig:
    hidden_dim: int = 256  # ← Sweep best
    shap_alpha: float = 0.73  # ← Sweep best
    ...
```

## 📈 예상 결과

### Baseline vs Optimized 비교
```
                    Baseline    Optimized   Improvement
Val F1              0.65        0.78        +20%
Test F1             0.63        0.76        +21%
Test Accuracy       0.67        0.79        +18%
```

### 핵심 발견 예상
1. **Learning Rate**: 1e-4 근처가 최적일 가능성 높음
2. **SHAP Alpha**: 0.6-0.8 범위에서 explainability와 성능 균형
3. **Lambda Dist**: 0.01-0.1 범위에서 distribution matching 효과
4. **Batch Size**: 64가 안정적인 gradient 제공

## ⚠️ 주의사항

### 1. 계산 자원
- GPU 필수 (1 run ~30-60분)
- 50 runs = ~25-50 시간 예상
- Background 실행 권장

### 2. Overfitting 위험
- Sweep으로 찾은 최적값은 O-01(ravdess)에 overfitted될 수 있음
- 다른 test case(E-series, V-series)에서도 검증 필요
- Cross-validation 고려

### 3. SHAP 파라미터 해석
- `shap_alpha` ↑: Explainability ↑, 하지만 task performance ↓ 가능
- `lambda_dist`, `lambda_range`: 너무 크면 task loss 압도
- Trade-off 분석 필요

## 🎯 Next Steps

### 1. Sweep 완료 후
```bash
# 1. Best config로 O-01 재학습 (검증)
python main.py --test_case O-01 --version v1.3

# 2. 다른 케이스에 적용 (일반화 확인)
python main.py --test_case E-01 --version v1.3
python main.py --test_case V-01 --version v1.3
```

### 2. 추가 실험 (Optional)
- **Ablation Study**: SHAP components 개별 기여도 분석
  - v1.0 (attention only)
  - v1.1 (+ dist loss)
  - v1.2 (+ range loss)
  - v1.3 (full hybrid) ← Best config 적용
  
- **Cross-dataset Sweep**: E-01, V-01에서도 sweep 수행하여 robust config 찾기

## 📚 참고: Search Space Visualization

```
Parameter Space (14 dimensions):
├── Training (4D)
│   ├── learning_rate: [1e-5, 1e-4, 1e-3, 0.01]  (log scale)
│   ├── batch_size: [16, 32, 64, 128]
│   ├── weight_decay: [1e-6, 1e-5, 1e-4]  (log scale)
│   └── optimizer: [adam, adamw]
├── Architecture (6D)
│   ├── hidden_dim: [128, 256, 512]
│   ├── num_lstm_layers: [1, 2, 3]
│   ├── num_attention_heads: [4, 8, 16]
│   ├── lstm_dropout: [0.1, 0.3, 0.5]
│   ├── attention_dropout: [0.0, 0.15, 0.3]
│   └── fc_dropout: [0.3, 0.5, 0.7]
└── SHAP (3D) ← Most Important!
    ├── shap_alpha: [0.1, 0.5, 1.0]
    ├── lambda_dist: [0.001, 0.1, 1.0]  (log scale)
    └── lambda_range: [0.001, 0.01, 0.1]  (log scale)
```

## ✅ 체크리스트

Before running sweep:
- [ ] Wandb 로그인 완료
- [ ] O-01 feature 파일 존재 확인 (`feature_exports/mfcc39new-global/real/ravdess/`)
- [ ] SHAP 값 존재 확인 (`shap_by_emotion.csv`)
- [ ] GPU 사용 가능 확인
- [ ] 충분한 디스크 공간 (로그용)

During sweep:
- [ ] Wandb UI에서 진행 상황 모니터링
- [ ] Early termination 작동 확인
- [ ] 이상한 loss spike 발생 시 조사

After sweep:
- [ ] Top-10 runs 결과 분석
- [ ] Best config 추출 및 저장
- [ ] Parameter importance 확인
- [ ] Configs.py 업데이트
- [ ] Best config로 재학습 (검증)
- [ ] 다른 test case에 적용 (일반화)

---

**생성 일시**: 2025-10-24  
**Target**: O-01 (RAVDESS 100% real)  
**Method**: Bayesian Optimization (50 runs)  
**Goal**: Find optimal hyperparameters for Hybrid Explainable SER
