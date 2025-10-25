# E-72 메모리 및 속도 최적화 가이드

## 문제 분석

### E-72 구성
- Real: emodb 100%
- Synthetic: CE-EN 75% + CE-KO 75% + CE-CH 75% + CE-JP 75%
- **총 데이터 비율: 400%** → 약 13,000+ 샘플

### 병목 지점
1. **데이터 로딩**: 5개 데이터셋을 개별적으로 로드
2. **패딩/Truncation**: 서로 다른 시퀀스 길이를 통일 (최대 ~900 → 메모리 폭발)
3. **Concatenation**: 13,000+ 샘플을 하나의 큰 numpy 배열로 합치기

### 메모리 사용량 추정
- 1개 샘플: (900 seq_len, 39 features) × 4 bytes = 140KB
- 13,000 샘플: 140KB × 13,000 = **1.8GB** (features만)
- 패딩 후: 더 커질 수 있음

## 해결 방법

### 방법 1: 시퀀스 길이 제한 (현재 적용)
```python
MAX_SEQ_LEN = 500  # 900 → 500으로 제한
```
**효과**: 메모리 44% 감소, 처리 속도 향상

### 방법 2: 데이터 비율 감소
E-72처럼 큰 데이터셋의 경우 각 synthetic 비율을 줄임:
```python
# Before: [['CE-EN', 0.75], ['CE-KO', 0.75], ['CE-CH', 0.75], ['CE-JP', 0.75]]
# After:  [['CE-EN', 0.5], ['CE-KO', 0.5], ['CE-CH', 0.5], ['CE-JP', 0.5]]
```
**효과**: 데이터 33% 감소 → 약 8,700 샘플

### 방법 3: Batch Size 자동 조정 (이미 구현됨)
```python
# configs/memory_optimized_configs.py
if dataset_size >= 10000:
    config.training.batch_size = 8  # 32 → 8
    config.training.shap_interval = 0  # SHAP 비활성화
```

### 방법 4: Lazy Loading (미래 개선)
필요할 때만 데이터를 로드하는 PyTorch Dataset 구현

## 권장 설정

### E-72와 같은 대규모 데이터셋
```python
# 1. 시퀀스 길이 제한
MAX_SEQ_LEN = 500

# 2. Batch size 감소
batch_size = 8

# 3. SHAP 비활성화 (학습 중)
shap_interval = 0

# 4. Gradient accumulation으로 effective batch size 유지
gradient_accumulation_steps = 4  # effective = 8 × 4 = 32
```

## 실행 예상 시간

### 데이터 로딩
- emodb: ~5초
- CE-EN: ~10초
- CE-KO: ~10초
- CE-CH: ~10초
- CE-JP: ~10초
- Padding/Concat: ~30초
- **총: 약 75초**

### 학습 (1 epoch)
- 13,000 samples ÷ 8 batch = 1,625 iterations
- ~1초/iteration → **약 27분/epoch**

### 전체 학습 (200 epochs with early stopping)
- 예상 50 epochs 수렴
- **약 22시간**

## 대안: E-72 제외

E-72는 극단적인 케이스로, 실제 응용에서는 거의 사용되지 않을 수 있습니다.

### 제안
1. **Baseline subset**: O-01, O-04, O-05만 실행
2. **RAVDESS subset**: R-01 ~ R-30 (일부만)
3. **EmoDb subset**: E-01 ~ E-30 (일부만), **E-72 제외**

이렇게 하면 합리적인 시간 내에 모든 실험 완료 가능.
