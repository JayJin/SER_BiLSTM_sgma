# SHAP-Based Speech Emotion Recognition (SER)

SHAP value를 활용하여 감정 인식 모델의 feature 영향도를 학습에 반영하는 BiLSTM + Multi-Head Attention 기반 SER 시스템입니다.

## 📋 프로젝트 개요

본 프로젝트는 미리 분석된 SHAP value를 활용하여:
1. **Feature 영향도 학습**: SHAP value가 높은 feature의 영향력을 크게 반영
2. **감정별 Feature Range 학습**: 특정 감정에서 feature가 특정 range로 반응하도록 유도
3. **다양한 SHAP 통합 방법**: Attention, Feature weighting, Loss weighting 등 다양한 방법 실험

## 🏗️ 프로젝트 구조

```
SER_BiLSTM_sgma/
├── configs/
│   ├── configs.py              # 모델 및 학습 설정
│   ├── test_configs.json       # 데이터셋 조합 설정
│   ├── subset_baseline.txt     # 실험 subset 정의
│   └── subset_emodb.txt
├── data/
│   └── data_loader.py          # 데이터 로딩 및 SHAP value 관리
├── models/
│   └── bilstm_mha_shap.py      # SHAP 기반 BiLSTM+MHA 모델
├── utils/
│   ├── training_utils.py       # 학습 유틸리티
│   └── logger.py               # 로깅 (파일 + wandb)
├── scripts/
│   ├── run_bg.py               # 백그라운드 실행 스크립트
│   ├── monitor.py              # 진행상황 모니터링
│   └── start_training.sh       # 실행 쉘 스크립트
├── logs/                       # 로그 파일 저장
├── temp_features/              # 임시 조합 feature 저장
├── main.py                     # 메인 학습 스크립트
├── requirements.txt
└── README.md
```

## 🚀 시작하기

### 1. 환경 설정

```bash
cd /workspace/SER_BiLSTM_sgma

# 가상환경 생성 (선택사항)
python -m venv venv
source venv/bin/activate

# 패키지 설치
pip install -r requirements.txt
```

### 2. 데이터 준비

Feature는 이미 추출되어 있어야 합니다:
- Real data: `/workspace/feature_exports/mfcc39new-global/real/`
- Synthetic data: `/workspace/feature_exports/mfcc39new-global/synthetic/`
- SHAP values: `/workspace/SER_BiLSTM_sgma/shap_by_emotion.csv`

## 📊 실험 설정

### Test Configuration (`configs/test_configs.json`)

각 test case는 real/synthetic 데이터의 조합 비율을 정의합니다:

```json
{
  "O-01": {
    "real": ["ravdess", 1.0],
    "syn": ["CR-EN", 0.0],
    "lang": "en",
    "description": "Ravdess only baseline"
  },
  "E-01": {
    "real": ["emodb", 0.75],
    "syn": ["CE-EN", 0.25],
    "lang": "en",
    "description": "EmoDB 75% + CE-EN 25%"
  }
}
```

### Model Version (`configs/configs.py`)

다양한 SHAP 통합 방법을 버전으로 관리:

- **v1.0**: SHAP weighting via attention (baseline)
- **v1.1**: SHAP weighting + feature range loss
- **v1.2**: Direct feature multiplication with SHAP
- **v1.3**: SHAP-weighted loss

## 🎯 실행 방법

### 단일 Test Case 실행

```bash
python main.py --test-case O-01 --version v1.0 --model-variant bilstm_mha_shap
```

### 백그라운드로 Multiple Test Cases 실행

```bash
# 방법 1: 쉘 스크립트 사용
./scripts/start_training.sh subset_baseline.txt v1.0 bilstm_mha_shap

# 방법 2: 직접 nohup 실행
nohup python scripts/run_bg.py \
  --subsets subset_baseline.txt \
  --model-variant bilstm_mha_shap \
  --version v1.0 \
  > run_bg_baseline.log 2>&1 &

# PID 확인
echo $!
```

### 진행상황 모니터링

```bash
# 실행 중인 프로세스 확인
python scripts/monitor.py

# 상세 진행상황 확인 (현재 epoch 등)
python scripts/monitor.py --detail

# 로그 파일 직접 확인
tail -f logs/bilstm_mha_shap_v1.0/bilstm_mha_shap_v1.0_O-01_*.log
```

### 프로세스 종료

```bash
# PID로 종료
kill <PID>

# 모든 관련 프로세스 종료
pkill -f "run_bg.py"
```

## 📝 로그 형식

### Epoch 로그

```
[1/200]Epoch - Train loss: 1.2345 | Train f1: 0.6543 | Val loss: 1.3456 | Val f1: 0.6234 | Patience 0/50 | Best Model ★
[2/200]Epoch - Train loss: 1.1234 | Train f1: 0.6789 | Val loss: 1.2987 | Val f1: 0.6456 | Patience 0/50 | Best Model ★
```

### Test 결과

```
================================================================================
TEST RESULTS
================================================================================

Test F1 Score (Weighted): 0.7654

Confusion Matrix:
Predicted ->
Actual ↓ | disgust | neutral |  sad   | angry  | happy  |  fear  |
-----------------------------------------------------------------------
 disgust |    45   |    2    |   1    |   0    |   1    |   1    |
 neutral |    1    |   48    |   0    |   0    |   1    |   0    |
     sad |    0    |    1    |   47   |   1    |   0    |   1    |
...

Classification Report:
              precision    recall  f1-score   support
     disgust     0.9565    0.9000    0.9275        50
     neutral     0.9412    0.9600    0.9505        50
         sad     0.9583    0.9400    0.9491        50
...
```

## 🔬 SHAP 통합 방법

### 1. Attention-based SHAP Weighting (v1.0)
- Multi-head attention의 weight를 SHAP value로 조정
- Learnable blending parameter로 SHAP와 learned attention 혼합

### 2. Feature-level SHAP Weighting (v1.2)
- 입력 feature에 직접 SHAP value 곱셈
- Feature의 중요도를 입력 단계에서 반영

### 3. Loss-level SHAP Weighting (v1.3)
- Loss function에 SHAP importance 반영
- 중요한 샘플에 더 큰 loss weight 부여

### 4. Feature Range Loss (v1.1+)
- 감정별로 feature가 특정 range에 분포하도록 유도
- Auxiliary loss로 추가

## 📊 Wandb 연동

학습 과정은 자동으로 Wandb에 기록됩니다:

```python
# configs/configs.py에서 설정
use_wandb: bool = True
wandb_project: str = "SER_BiLSTM_SHAP"
wandb_entity: str = None  # 본인의 wandb entity 설정
```

기록되는 정보:
- Epoch별 train/val loss, f1 score
- Test 결과 및 confusion matrix
- 모델 configuration
- Attention weights (선택적)

## 🎛️ 주요 하이퍼파라미터

`configs/configs.py`에서 수정 가능:

```python
# Model
hidden_dim: int = 256
num_lstm_layers: int = 2
num_attention_heads: int = 8

# Training
batch_size: int = 32
num_epochs: int = 200
learning_rate: float = 0.001
patience: int = 50  # Early stopping

# SHAP
shap_influence_factor: float = 1.0  # SHAP 영향도 (0~1)
range_loss_weight: float = 0.1      # Range loss 가중치
```

## 🔍 실험 결과 분석

### 로그 파일 위치

```
logs/
└── bilstm_mha_shap_v1.0/
    ├── bilstm_mha_shap_v1.0_O-01_20250124_143022.log
    ├── bilstm_mha_shap_v1.0_O-02_20250124_154533.log
    └── ...
```

### 결과 비교

1. Wandb dashboard에서 실험 비교
2. 로그 파일에서 Test F1 Score 추출
3. Confusion matrix로 감정별 성능 분석

## 🛠️ 커스터마이징

### 새로운 SHAP 통합 방법 추가

1. `configs/configs.py`에 새 버전 추가:
```python
elif version == "v1.4":
    config.model.shap_weight_method = "custom"
    # ... 설정
```

2. `models/bilstm_mha_shap.py`에 구현 추가

### 새로운 데이터셋 조합 추가

`configs/test_configs.json`에 추가:
```json
{
  "NEW-01": {
    "real": ["dataset_name", 0.8],
    "syn": ["syn_dataset", 0.2],
    "lang": "en",
    "description": "Custom experiment"
  }
}
```

## 📞 문제 해결

### CUDA Out of Memory
```python
# configs/configs.py
batch_size: int = 16  # 줄이기
```

### Feature 파일을 찾을 수 없음
- Feature 경로 확인: `configs/configs.py`의 `feature_base_path`
- 데이터셋 이름 대소문자 확인

### Wandb 로그인 오류
```bash
wandb login
# 또는 configs.py에서
use_wandb: bool = False
```

## 📚 참고사항

- **Random Seed**: 재현성을 위해 모든 random operation에 seed=42 사용
- **Balanced Sampling**: Emotion과 Actor를 고려한 balanced sampling
- **Model Deletion**: 학습 완료 후 모델은 자동 삭제 (save_best_model=False)
- **Temporary Features**: 조합된 feature는 temp_features에 임시 저장

## 🔄 워크플로우

1. Test case 정의 (`test_configs.json`)
2. Subset 생성 (`subset_*.txt`)
3. 백그라운드 실행 (`start_training.sh`)
4. 진행상황 모니터링 (`monitor.py`)
5. 결과 분석 (로그 파일 + Wandb)

## 📄 라이센스

연구용 프로젝트

---

**Author**: Your Name  
**Last Updated**: 2025-01-24
