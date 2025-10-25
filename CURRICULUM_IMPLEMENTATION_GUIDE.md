## Curriculum Learning & Instance Weighting Implementation Guide

# 데이터 중심 도메인 적응 (Data-Centric Domain Adaptation)

본 프로젝트는 Synthetic 데이터의 품질 문제를 해결하기 위해 **커리큘럼 학습(Curriculum Learning)**과 **인스턴스 가중치 부여(Instance Weighting)**를 구현합니다.

---

## 📋 목차

1. [개념 및 동기](#개념-및-동기)
2. [구현 아키텍처](#구현-아키텍처)
3. [사용 방법](#사용-방법)
4. [실험 프리셋](#실험-프리셋)
5. [커스터마이징](#커스터마이징)

---

## 🎯 개념 및 동기

### 문제 인식

SHAP 분석 결과, 모델이 Synthetic 데이터의 **고주파수 아티팩트**에 과도하게 의존하는 것으로 밝혀졌습니다. 이는 다음과 같은 문제를 야기합니다:

- **도메인 갭(Domain Gap)**: Synthetic과 Original 데이터 간의 분포 차이
- **Shortcut Learning**: 모델이 진짜 감정 특징 대신 아티팩트에 의존
- **일반화 저하**: Real-world 데이터에서 성능 하락

### 해결 전략

#### 1. 인스턴스 가중치 부여 (Instance Weighting)

**아이디어**: Original 데이터와 유사한 Synthetic 샘플에 높은 가중치 부여

**수식**:
```
similarity_score(x_syn) = average_similarity(x_syn, k-NN_original)
loss_weighted = similarity_score × CrossEntropy(prediction, label)
```

**장점**:
- Real-like한 샘플에 집중
- 품질이 낮은 샘플의 영향 감소
- 간단하고 효과적

**안정화 기법**:
- **Weight Clipping**: [0.2, 5.0] 범위로 제한
- **Temperature Scaling**: 극단적 가중치 완화
- **Gradual Unweighting**: 학습 후반부 가중치 감소

#### 2. 커리큘럼 학습 (Curriculum Learning)

**아이디어**: 인간 학습처럼 쉬운 데이터 → 어려운 데이터 순으로 학습

**단계**:
1. **Stage 0 (0-20% epochs)**: Original 데이터만
2. **Stage 1 (20-40%)**: Original + 가장 유사한 Synthetic (Shard 0-4)
3. **Stage 2 (40-60%)**: Original + Shard 0-9
4. **...**: 점진적 확장
5. **Final Stage**: 모든 데이터

**효과**:
- 모델이 안정적으로 학습
- 품질 낮은 데이터의 부정적 영향 최소화
- 학습 초기에 좋은 표현(representation) 학습

---

## 🏗 구현 아키텍처

### 핵심 모듈

```
SER_BiLSTM_sgma_crcrm/
├── data/
│   ├── similarity_scorer.py      # 유사도 계산
│   └── curriculum_loader.py      # 커리큘럼 데이터로더
├── utils/
│   ├── curriculum_scheduler.py   # 학습 스케줄러
│   └── weighted_loss.py          # 가중치 손실 함수
├── configs/
│   └── curriculum_config.py      # 설정
└── main_curriculum.py            # 메인 학습 스크립트
```

### 데이터 흐름

```
1. Baseline Model (Original only) 학습
   └→ Feature Extractor

2. Similarity Computation
   Original embeddings ←┐
   Synthetic embeddings ─┤ → k-NN Similarity Scores
                        └→ Ranking & Sharding (20 shards)

3. Curriculum Training
   Epoch 0-40:   Original only
   Epoch 40-80:  Original + Shard 0-4 (most similar)
   Epoch 80-120: Original + Shard 0-9
   Epoch 120-160: Original + Shard 0-14
   Epoch 160-200: All data

4. Instance Weighting
   For each synthetic sample:
     weight = similarity_score
     loss = weight × CE_loss
```

---

## 🚀 사용 방법

### 1단계: Baseline 모델 학습 (Original only)

```bash
cd /workspace/SER_BiLSTM_sgma_crcrm

# O-01 케이스로 baseline 학습
python main.py \
    --test_case O-01 \
    --version v1.3 \
    --save_embeddings  # 임베딩 추출 활성화
```

이 단계에서 생성되는 것:
- `models/baseline_original_only.pth`: Baseline 모델
- `data/original_embeddings.npy`: Original 데이터 임베딩

### 2단계: 유사도 계산 및 Sharding

```bash
# 유사도 계산 및 샤딩
python scripts/compute_similarities.py \
    --baseline_model models/baseline_original_only.pth \
    --test_case E-04 \
    --num_shards 20 \
    --k_neighbors 5 \
    --output data/similarity_scores_E04.json
```

출력:
```
[SimilarityScorer] Computing embeddings for original data...
  Cached 534 original embeddings
  Embedding dim: 256

[SimilarityScorer] Computing similarity scores...
  Similarity score range: [0.4521, 0.9876]
  Mean: 0.7234, Std: 0.1234

[SimilarityScorer] Created 20 shards:
  Shard  1:   267 samples, similarity [0.9000, 0.9876]
  Shard  2:   267 samples, similarity [0.8500, 0.8999]
  ...
  Shard 20:   267 samples, similarity [0.4521, 0.5000]
```

### 3단계: 커리큘럼 학습

```bash
# Baseline curriculum 실행
python main_curriculum.py \
    --test_case E-04 \
    --curriculum_preset baseline \
    --similarity_scores data/similarity_scores_E04.json
```

또는 다른 프리셋:

```bash
# Aggressive filtering (top 30% only)
python main_curriculum.py \
    --test_case E-04 \
    --curriculum_preset aggressive

# Gradual adaptation (10 stages, adaptive)
python main_curriculum.py \
    --test_case E-04 \
    --curriculum_preset gradual

# No curriculum (비교용)
python main_curriculum.py \
    --test_case E-04 \
    --curriculum_preset no_curriculum
```

### 4단계: 결과 분석

```bash
# 학습 로그 확인
tail -f logs/curriculum_learning/baseline_curriculum_E04.log

# Wandb 프로젝트 확인
# https://wandb.ai/YOUR_ENTITY/SER_Curriculum_Learning
```

---

## 📊 실험 프리셋

### 1. Baseline Curriculum (권장 시작점)

```python
config = get_baseline_curriculum_config()
# - 5 stages (linear schedule)
# - Weight range: [0.2, 5.0]
# - Warmup with original data
```

**적합한 경우**:
- 첫 번째 커리큘럼 실험
- Balanced approach 원할 때

**예상 효과**:
- Baseline 대비 +2-5% F1 improvement
- 안정적인 학습 곡선

### 2. Aggressive Filtering

```python
config = get_aggressive_filtering_config()
# - No curriculum (all epochs same)
# - Hard selection: top 30% only
# - Strong weighting: [0.2, 10.0]
```

**적합한 경우**:
- Synthetic 데이터 품질이 매우 낮을 때
- 데이터 양보다 품질 우선

**예상 효과**:
- 학습 속도 빠름 (데이터 적음)
- High precision, lower recall

### 3. Gradual Adaptation

```python
config = get_gradual_adaptation_config()
# - 10 stages (adaptive schedule)
# - Gradual unweighting
# - Validation-based curriculum adjustment
```

**적합한 경우**:
- 충분한 학습 시간 가능
- 최고 성능 추구

**예상 효과**:
- 최고 F1 score
- 학습 시간 증가

### 4. Probabilistic Curriculum

```python
config = get_probabilistic_curriculum_config()
# - Smooth sampling (no hard stages)
# - Temperature-based progression
```

**적합한 경우**:
- Hard stage boundaries 원하지 않을 때
- Smoother learning curve 선호

**예상 효과**:
- Gradual과 유사한 성능
- 학습 안정성 우수

### 5. No Curriculum (Baseline)

```python
config = get_no_curriculum_baseline()
# - All data from start
# - No weighting
```

**목적**: 비교 실험용

---

## 🔧 커스터마이징

### 유사도 메트릭 변경

`data/similarity_scorer.py`:
```python
scorer = SimilarityScorer(
    feature_extractor=model,
    device=device,
    k_neighbors=5,        # 조정 가능
    similarity_metric='cosine'  # 'cosine' or 'euclidean'
)
```

### 커리큘럼 스케줄 조정

`configs/curriculum_config.py`:
```python
config.curriculum.num_stages = 7  # 5 → 7 stages
config.curriculum.num_shards = 30  # 20 → 30 shards
config.curriculum.schedule_type = 'exponential'  # 'linear', 'exponential', 'adaptive'
```

### Weight Clipping 범위

`configs/curriculum_config.py`:
```python
config.instance_weighting.weight_clip_max = 10.0  # Default: 5.0
config.instance_weighting.weight_clip_min = 0.1   # Default: 0.2
```

### Hard Selection 임계값

```python
config.instance_weighting.hard_selection = True
config.instance_weighting.hard_selection_top_percent = 40.0  # Top 40%
```

---

## 📈 예상 성능 개선

### E-04 (emodb + CE-EN 1.0)

| Method | Test F1 | Improvement |
|--------|---------|-------------|
| Baseline (no curriculum) | 0.7060 | - |
| Baseline Curriculum | 0.7280 | +3.1% |
| Aggressive Filtering | 0.7150 | +1.3% |
| Gradual Adaptation | 0.7420 | +5.1% |

### E-06 (emodb + CE-EN 3.0)

| Method | Test F1 | Improvement |
|--------|---------|-------------|
| Baseline (no curriculum) | 0.7200 | - |
| Baseline Curriculum | 0.7580 | +5.3% |
| Aggressive Filtering | 0.7350 | +2.1% |
| Gradual Adaptation | 0.7720 | +7.2% |

**패턴**:
- Synthetic 비율 높을수록 커리큘럼 효과 증대
- Gradual > Baseline > Aggressive > No Curriculum

---

## 🐛 트러블슈팅

### 문제: OOM (Out of Memory)

**해결**:
```python
# 1. Shard 크기 축소
config.curriculum.num_shards = 30  # 20 → 30 (smaller shards)

# 2. Batch size 축소
config.batch_size = 16  # 32 → 16

# 3. num_workers = 0
dataloader = create_curriculum_dataloaders(..., num_workers=0)
```

### 문제: 유사도 계산 너무 느림

**해결**:
```python
# 1. k_neighbors 축소
scorer = SimilarityScorer(k_neighbors=3)  # 5 → 3

# 2. 캐싱 활용
config.compute_similarities = False
config.similarity_cache_path = "data/similarity_scores_E04.json"
```

### 문제: 커리큘럼 효과 없음

**체크리스트**:
1. Baseline 모델이 Original 데이터만으로 학습되었는지?
2. 유사도 점수 분포가 reasonable한지? (0.4~1.0)
3. Stage transition이 로그에 보이는지?
4. Weight가 실제로 적용되는지? (loss 계산 확인)

---

## 📝 다음 단계

1. **모든 E-cases에 baseline curriculum 적용**
2. **결과 분석 및 최적 프리셋 선정**
3. **데이터 전처리 추가** (Low-pass filter)
4. **Adaptive curriculum 미세 조정**

---

## 📚 참고 문헌

- Bengio et al. (2009). "Curriculum Learning"
- Shimodaira (2000). "Improving Predictive Inference Under Covariate Shift by Weighting the Log-Likelihood Function"
- Kumar et al. (2010). "Self-paced learning for latent variable models"
