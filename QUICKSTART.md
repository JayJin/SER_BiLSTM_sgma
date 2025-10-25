# Quick Start Guide

## 🚀 빠른 시작

### 1. 단일 실험 실행
```bash
cd /workspace/SER_BiLSTM_sgma
python main.py --test-case O-01 --version v1.0
```

### 2. 백그라운드 실행 (추천)
```bash
# 실행
./scripts/start_training.sh subset_baseline.txt v1.0

# 모니터링
python scripts/monitor.py --detail

# 종료
kill <PID>
```

## 📊 주요 파일

- **configs/configs.py**: 모델/학습 설정
- **configs/test_configs.json**: 데이터셋 조합
- **configs/subset_*.txt**: 실험 그룹
- **main.py**: 단일 실험 실행
- **scripts/run_bg.py**: 백그라운드 실행
- **scripts/monitor.py**: 진행상황 확인

## 🔬 SHAP 통합 방법

| Version | Method | Description |
|---------|--------|-------------|
| v1.0 | Attention | SHAP로 attention weight 조정 |
| v1.1 | Attention + Range | + Feature range loss |
| v1.2 | Feature | 입력에 SHAP 직접 곱셈 |
| v1.3 | Loss | Loss에 SHAP weight 적용 |

## 📝 로그 확인

```bash
# 로그 위치
logs/bilstm_mha_shap_v1.0/

# 실시간 확인
tail -f logs/bilstm_mha_shap_v1.0/*.log
```

## 🎯 실험 설계 예시

### Test Case 추가
`configs/test_configs.json`:
```json
{
  "NEW-01": {
    "real": ["ravdess", 0.8],
    "syn": ["CR-EN", 0.2],
    "lang": "en",
    "description": "New experiment"
  }
}
```

### Subset 생성
`configs/subset_custom.txt`:
```
O-01
O-02
NEW-01
```

### 실행
```bash
./scripts/start_training.sh subset_custom.txt v1.1
```

## ⚙️ 주요 하이퍼파라미터

`configs/configs.py`:
```python
# Model
hidden_dim = 256
num_attention_heads = 8
shap_influence_factor = 1.0  # SHAP 영향도

# Training
batch_size = 32
num_epochs = 200
learning_rate = 0.001
patience = 50  # Early stopping
```

## 🔍 결과 분석

1. **로그 파일**: Test F1 Score, Confusion Matrix
2. **Wandb**: Training curves, 실험 비교
3. **모니터링**: 실시간 진행상황

## 📞 문제 해결

### CUDA Out of Memory
→ `configs.py`에서 `batch_size` 줄이기

### Feature 파일 없음
→ Feature 경로 확인 (`feature_base_path`)

### Wandb 로그인 필요
→ `wandb login` 또는 `use_wandb=False`

---

**자세한 내용**: README.md, DESIGN_DOCUMENT.md 참조
