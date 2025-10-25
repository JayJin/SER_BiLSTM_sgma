# 🎯 파라미터 최적화 완료 - 실행 준비됨

## 현재 상태

### ❌ 최적화 필요성 확인됨
현재 `configs/configs.py`의 하이퍼파라미터는 **근거 없는 초기값**입니다.

```python
# 최적화 전 (경험적 추정치)
learning_rate: 0.001        # ← 검증 필요
batch_size: 32              # ← 검증 필요
hidden_dim: 256             # ← 검증 필요
lstm_dropout: 0.3           # ← 검증 필요
shap_alpha: 0.5             # ← SHAP 편향 강도 (핵심!)
lambda_dist: 0.1            # ← 분포 정합 가중치 (핵심!)
lambda_range: 0.01          # ← 특징 범위 가중치 (핵심!)
```

## ✅ 준비 완료

### 1. Sweep Configuration
- **파일**: `configs/sweep_config.yaml`
- **방법**: Bayesian Optimization
- **대상**: O-01 (RAVDESS 100% real)
- **파라미터**: 14개 (training 4개 + architecture 6개 + SHAP 3개 + optimizer 1개)
- **실행 횟수**: 50 runs
- **예상 시간**: 25-50 시간 (GPU)

### 2. 핵심 최적화 파라미터

#### Training Parameters
- `learning_rate`: 1e-5 ~ 0.01 (log-uniform)
- `batch_size`: 16, 32, 64, 128
- `weight_decay`: 1e-6 ~ 1e-4 (log-uniform)

#### Model Architecture
- `hidden_dim`: 128, 256, 512
- `num_lstm_layers`: 1, 2, 3
- `num_attention_heads`: 4, 8, 16
- `lstm_dropout`: 0.1 ~ 0.5
- `attention_dropout`: 0.0 ~ 0.3
- `fc_dropout`: 0.3 ~ 0.7

#### **SHAP Parameters (가장 중요!)**
- `shap_alpha`: 0.1 ~ 1.0 (SHAP bias 강도)
- `lambda_dist`: 0.001 ~ 1.0 (KL divergence 가중치)
- `lambda_range`: 0.001 ~ 0.1 (Hinge loss 가중치)

### 3. 생성된 파일
```
configs/
  └── sweep_config.yaml          # Wandb sweep 설정

scripts/
  ├── start_sweep.sh            # ✅ Sweep 시작 (권장)
  ├── run_sweep.sh              # Sweep 실행 (수동)
  └── analyze_sweep.py          # 결과 분석

HYPERPARAMETER_OPTIMIZATION_GUIDE.md  # 상세 가이드 문서
```

## 🚀 실행 방법

### Option 1: 자동 실행 (권장)

```bash
cd /workspace/SER_BiLSTM_sgma
./scripts/start_sweep.sh
```

이 스크립트는:
1. ✅ Wandb 로그인 확인
2. ✅ 데이터 파일 존재 확인
3. ✅ GPU 사용 가능 확인
4. ✅ Sweep 생성 및 실행
5. ✅ 진행 상황 모니터링 정보 제공

### Option 2: 수동 실행

```bash
cd /workspace/SER_BiLSTM_sgma

# 1. Wandb 로그인 확인
wandb whoami

# 2. Sweep 생성
wandb sweep --project SER_BiLSTM_SHAP configs/sweep_config.yaml

# 3. Sweep 실행 (출력된 sweep ID 사용)
wandb agent --count 50 <your-entity>/SER_BiLSTM_SHAP/<sweep-id>
```

## 📊 모니터링

### Wandb UI (실시간)
```
https://wandb.ai/<your-entity>/SER_BiLSTM_SHAP/sweeps/<sweep-id>
```

### 로컬 로그
```bash
# 최신 로그 확인
tail -f logs/O-01/*.log

# 모든 실행 로그
ls -lh logs/O-01/
```

## 📈 결과 분석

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
1. Run: vocal-sweep-1
   Val F1: 0.7823 | Val Loss: 0.5421
   Test F1: 0.7645 | Test Acc: 0.7912
   ---
   learning_rate: 0.000087
   batch_size: 64
   shap_alpha: 0.73          ← SHAP 편향 강도
   lambda_dist: 0.042        ← 분포 정합 가중치
   lambda_range: 0.008       ← 특징 범위 가중치
   ...

BEST CONFIGURATION
================================================================================
Val F1: 0.7823
Test F1: 0.7645

PARAMETER IMPORTANCE (Correlation with Val F1)
================================================================================
  learning_rate     : 0.4521
  shap_alpha        : 0.3892  ← SHAP 파라미터 중요!
  lambda_dist       : 0.3104  ← 분포 정합 중요!
  batch_size        : 0.2876
  ...
```

## 🎯 최적화 후 적용

### Step 1: Best Config 추출
`analyze_sweep.py` 출력에서 best configuration 복사

### Step 2: configs.py 업데이트
```python
# configs/configs.py

@dataclass
class TrainingConfig:
    learning_rate: float = 0.000087  # ← Sweep best
    batch_size: int = 64  # ← Sweep best
    weight_decay: float = 5.2e-6  # ← Sweep best
    
    lambda_dist: float = 0.042  # ← Sweep best (SHAP)
    lambda_range: float = 0.008  # ← Sweep best (SHAP)
    ...

@dataclass
class ModelConfig:
    hidden_dim: int = 256  # ← Sweep best
    num_lstm_layers: int = 2  # ← Sweep best
    num_attention_heads: int = 8  # ← Sweep best
    
    lstm_dropout: float = 0.35  # ← Sweep best
    attention_dropout: float = 0.12  # ← Sweep best
    fc_dropout: float = 0.48  # ← Sweep best
    
    shap_alpha: float = 0.73  # ← Sweep best (SHAP)
    ...
```

### Step 3: 최적 Config 검증
```bash
# O-01으로 재학습 (검증)
python main.py --test_case O-01 --version v1.3

# 다른 케이스에 적용 (일반화 확인)
python main.py --test_case E-01 --version v1.3
python main.py --test_case V-01 --version v1.3
```

## 📚 상세 문서

전체 최적화 근거 및 설계 내용은 다음 문서 참조:
```
HYPERPARAMETER_OPTIMIZATION_GUIDE.md
```

내용:
- ✅ 각 파라미터 선택 근거
- ✅ Search space 설계 이유
- ✅ 예상 결과 및 해석
- ✅ 주의사항 및 Best Practices
- ✅ Cross-dataset 일반화 전략

## ⚠️ 중요 사항

### 1. 계산 자원
- GPU 필수 (CPU는 매우 느림)
- 50 runs × ~30-60분/run = **25-50 시간**
- Background 실행 권장

### 2. SHAP 파라미터 해석
- `shap_alpha` ↑: Explainability ↑, 하지만 task performance 저하 가능
- `lambda_dist`, `lambda_range`: 너무 크면 task loss 압도
- **Trade-off 분석 필수**

### 3. Overfitting 위험
- Sweep 결과는 O-01에 최적화됨
- 다른 test case에서도 검증 필요
- E-series, V-series, R-series로 일반화 확인

## ✅ 체크리스트

실행 전:
- [ ] Wandb 로그인 완료 (`wandb whoami`)
- [ ] O-01 feature 파일 존재
- [ ] SHAP 값 파일 존재 (`shap_by_emotion.csv`)
- [ ] GPU 사용 가능
- [ ] 충분한 디스크 공간

실행 중:
- [ ] Wandb UI에서 진행 상황 모니터링
- [ ] Early termination 작동 확인
- [ ] 이상한 loss spike 없는지 확인

완료 후:
- [ ] Top-10 runs 분석
- [ ] Best config 추출
- [ ] Parameter importance 확인
- [ ] configs.py 업데이트
- [ ] Best config로 재학습 (검증)
- [ ] 다른 test case에 적용

---

**상태**: ✅ 실행 준비 완료  
**다음 단계**: `./scripts/start_sweep.sh` 실행  
**예상 소요 시간**: 25-50 시간 (GPU)
