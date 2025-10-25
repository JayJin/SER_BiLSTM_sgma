# 🔧 Sweep 실패 원인 및 해결

## 발견된 문제들

### 1. ❌ Logger 설정 오류
**위치**: `utils/logger.py` line 165-166

**에러**:
```python
AttributeError: 'ModelConfig' object has no attribute 'use_shap_weighting'
```

**원인**: 
- 구버전 코드가 남아있음
- `use_shap_weighting`, `shap_weight_method` 속성이 더 이상 존재하지 않음
- 새로운 hybrid 모델은 `shap_alpha`, `lambda_dist`, `lambda_range` 사용

**해결**:
```python
# 수정 전 (에러)
self.log(f"  SHAP weighting: {self.config.model.use_shap_weighting}")
self.log(f"  SHAP method: {self.config.model.shap_weight_method}")

# 수정 후 (정상)
self.log(f"  SHAP alpha: {self.config.model.shap_alpha}")
self.log(f"  Lambda dist: {self.config.training.lambda_dist}")
self.log(f"  Lambda range: {self.config.training.lambda_range}")
```

### 2. ❌ Scheduler 파라미터 오류
**위치**: `utils/training_utils.py` line 77-83

**에러**:
```python
TypeError: ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'
```

**원인**:
- PyTorch 최신 버전에서 `verbose` 파라미터가 제거됨
- 또는 deprecation warning이 error로 처리됨

**해결**:
```python
# 수정 전 (에러)
return ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=config.training.scheduler_factor,
    patience=config.training.scheduler_patience,
    verbose=True  # ← 이 줄 제거
)

# 수정 후 (정상)
return ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=config.training.scheduler_factor,
    patience=config.training.scheduler_patience
)
```

### 3. ⚠️ SHAP 모듈 누락 (경고만, 학습은 가능)
**에러**:
```
SHAP calculation failed: No module named 'shap'
```

**영향**:
- 학습은 정상적으로 진행됨
- 하지만 intermittent SHAP calculation이 작동하지 않음
- `lambda_dist` 손실 계산에 영향

**해결**:
```bash
pip install shap
```

## 수정 완료 상태

### ✅ 수정된 파일

1. **`/workspace/SER_BiLSTM_sgma/utils/logger.py`**
   - Line 160-172 수정
   - Hybrid 모델 파라미터로 업데이트

2. **`/workspace/SER_BiLSTM_sgma/utils/training_utils.py`**
   - Line 77-83 수정
   - `verbose` 파라미터 제거

3. **SHAP 패키지 설치**
   - `pip install shap` 완료

## 테스트 결과

### ✅ 단일 실행 테스트 성공
```bash
$ python main.py --test_case O-01 --version v1.3

[1/200]Epoch - Train loss: 2.3093 | Train f1: 0.1999 | Val loss: 1.7181 | Val f1: 0.1087
[2/200]Epoch - Train loss: 2.1761 | Train f1: 0.2569 | Val loss: 1.5872 | Val f1: 0.2604
[3/200]Epoch - Train loss: 2.0910 | Train f1: 0.3051 | Val loss: 1.5832 | Val f1: 0.2222
...
[25/200]Epoch - Train loss: 0.8974 | Train f1: 0.8602 | Val loss: 0.8591 | Val f1: 0.7462
```
**→ 정상 학습 확인!**

### ✅ Sweep 생성 테스트 성공
```bash
$ wandb sweep --project SER_BiLSTM_SHAP_TEST configs/sweep_config_test.yaml

wandb: Creating sweep with ID: r5etrvvw
wandb: View sweep at: https://wandb.ai/.../sweeps/r5etrvvw
```
**→ Sweep 생성 성공!**

## 이제 실행 가능

### Option 1: 테스트 Sweep (빠른 검증)
```bash
cd /workspace/SER_BiLSTM_sgma

# 테스트 sweep agent 실행 (3-4 runs)
wandb agent jvidorca-sungkyunkwan-university/SER_BiLSTM_SHAP_TEST/r5etrvvw --count 4
```

**테스트 설정**:
- Learning rate: [0.0001, 0.001]
- Batch size: [32, 64]
- Hidden dim: [128, 256]
- **총 4 조합 테스트** (~2-4시간)

### Option 2: 전체 Sweep (본격 최적화)
```bash
cd /workspace/SER_BiLSTM_sgma

# 전체 sweep 실행
./scripts/start_sweep.sh
```

**전체 설정**:
- 14개 하이퍼파라미터
- Bayesian optimization
- 50 runs (~25-50시간)

## 학습 진행 상황

현재 O-01 테스트에서:
- **Epoch 25**: Val F1 = 0.7462 (74.62%)
- **Train F1**: 0.8602 (86.02%)
- 학습이 정상적으로 수렴 중

## 다음 단계

1. **테스트 Sweep 실행** (권장)
   ```bash
   wandb agent jvidorca-sungkyunkwan-university/SER_BiLSTM_SHAP_TEST/r5etrvvw --count 4
   ```
   - 2-4시간 소요
   - 시스템 정상 작동 확인

2. **결과 확인 후 전체 Sweep**
   ```bash
   ./scripts/start_sweep.sh
   ```
   - 25-50시간 소요
   - 최적 하이퍼파라미터 탐색

## 요약

| 문제 | 상태 | 해결 방법 |
|------|------|----------|
| Logger 속성 에러 | ✅ 해결 | `use_shap_weighting` → `shap_alpha` |
| Scheduler verbose 에러 | ✅ 해결 | `verbose=True` 제거 |
| SHAP 모듈 누락 | ✅ 해결 | `pip install shap` |
| 학습 진행 | ✅ 정상 | Val F1 = 74.62% @ epoch 25 |
| Sweep 생성 | ✅ 성공 | Test sweep ID: r5etrvvw |

---

**모든 문제 해결 완료!** 🎉

이제 정상적으로 sweep을 실행할 수 있습니다.
