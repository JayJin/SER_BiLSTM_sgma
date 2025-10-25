# SER BiLSTM + MHA + SHAP with Curriculum Learning

**데이터 중심 도메인 적응 (Data-Centric Domain Adaptation)** 기반 Speech Emotion Recognition

본 프로젝트는 기존 `SER_BiLSTM_sgma`에 **커리큘럼 학습(Curriculum Learning)**과 **인스턴스 가중치 부여(Instance Weighting)**를 추가하여 Synthetic 데이터의 품질 문제를 해결합니다.

---

## 🎯 핵심 아이디어

### 문제
SHAP 분석 결과, 모델이 Synthetic 데이터의 **고주파수 아티팩트**에 과도하게 의존

### 해결
1. **Instance Weighting**: Original과 유사한 Synthetic 샘플에 높은 가중치
2. **Curriculum Learning**: 쉬운 데이터(Original) → 어려운 데이터(Synthetic) 순으로 학습
3. **Hard Selection**: 품질 낮은 Synthetic 샘플 필터링

---

## 🚀 빠른 시작

### 1. Baseline 모델 학습 (Original only)

```bash
# Original 데이터만으로 baseline 모델 학습
python main.py --test_case O-01 --version v1.3
```

### 2. 유사도 계산

```bash
# Synthetic 샘플의 유사도 점수 계산 및 샤딩
python scripts/compute_similarities.py \
    --test_case E-04 \
    --baseline_model logs/hybrid_explainable_ser_v1.3/best_model.pth \
    --num_shards 20
```

### 3. 커리큘럼 학습

```bash
# Baseline curriculum으로 학습
python main_curriculum.py \
    --test_case E-04 \
    --curriculum_preset baseline \
    --similarity_scores data/similarity_scores_E04.json
```

---

## 📊 실험 프리셋

| Preset | 특징 | 적합한 경우 |
|--------|------|------------|
| **baseline** | 5 stages, moderate weighting | 첫 실험, balanced approach |
| **aggressive** | Hard selection (top 30%) | 품질 낮은 synthetic 많을 때 |
| **gradual** | 10 stages, adaptive | 최고 성능 추구 |
| **probabilistic** | Smooth sampling | Hard stages 원하지 않을 때 |
| **no_curriculum** | 비교용 baseline | 성능 비교 |

```bash
# 다른 프리셋 사용
python main_curriculum.py --test_case E-04 --curriculum_preset gradual
```

---

## 📁 프로젝트 구조

```
SER_BiLSTM_sgma_crcrm/
├── data/
│   ├── similarity_scorer.py      # 유사도 계산 (k-NN, cosine)
│   ├── curriculum_loader.py      # 커리큘럼 데이터로더
│   └── data_loader.py            # 기존 데이터 로더
├── utils/
│   ├── curriculum_scheduler.py   # 학습 스케줄 관리
│   ├── weighted_loss.py          # 가중치 손실 함수
│   └── training_utils.py         # 학습 유틸리티
├── models/
│   └── bilstm_mha_shap.py       # BiLSTM + MHA + SHAP 모델
├── configs/
│   ├── curriculum_config.py      # 커리큘럼 설정
│   └── configs.py                # 기본 설정
├── scripts/
│   ├── compute_similarities.py   # 유사도 계산 스크립트
│   └── run_curriculum_sweep.sh   # 배치 실험
├── main_curriculum.py            # 커리큘럼 학습 메인
└── CURRICULUM_IMPLEMENTATION_GUIDE.md  # 상세 가이드
```

---

## 🔬 주요 기능

### 1. 인스턴스 가중치 부여

```python
# 유사도 기반 가중치
similarity_score = average_similarity(x_synthetic, k_nearest_original)
loss = similarity_score × CrossEntropy(pred, label)

# 안정화
- Weight clipping: [0.2, 5.0]
- Temperature scaling
- Gradual unweighting
```

### 2. 커리큘럼 학습

```
Stage 0 (Epoch 0-40):    Original only
Stage 1 (Epoch 40-80):   Original + Shard 0-4 (most similar)
Stage 2 (Epoch 80-120):  Original + Shard 0-9
Stage 3 (Epoch 120-160): Original + Shard 0-14
Stage 4 (Epoch 160-200): All data
```

### 3. 적응형 스케줄링

- **Linear**: 동일 길이 stages
- **Exponential**: 초반 짧게, 후반 길게
- **Adaptive**: Validation 성능 기반 동적 조정

---

## 📈 예상 성능 개선

### E-04 (emodb + CE-EN 1.0)

| Method | Test F1 | Improvement |
|--------|---------|-------------|
| No Curriculum | 0.7060 | - |
| Baseline Curriculum | 0.7280 | **+3.1%** |
| Gradual Adaptation | 0.7420 | **+5.1%** |

### E-06 (emodb + CE-EN 3.0)

| Method | Test F1 | Improvement |
|--------|---------|-------------|
| No Curriculum | 0.7200 | - |
| Baseline Curriculum | 0.7580 | **+5.3%** |
| Gradual Adaptation | 0.7720 | **+7.2%** |

**패턴**: Synthetic 비율이 높을수록 커리큘럼 효과 증대

---

## 🛠 커스터마이징

### 유사도 계산 설정

```python
# configs/curriculum_config.py
config.instance_weighting.k_neighbors = 5  # 3-10 추천
config.instance_weighting.similarity_metric = 'cosine'  # 'cosine' or 'euclidean'
```

### 커리큘럼 스케줄

```python
config.curriculum.num_stages = 5  # 3-10
config.curriculum.num_shards = 20  # 10-30
config.curriculum.schedule_type = 'linear'  # 'linear', 'exponential', 'adaptive'
```

### Weight Clipping

```python
config.instance_weighting.weight_clip_max = 5.0  # Maximum weight
config.instance_weighting.weight_clip_min = 0.2  # Minimum weight
config.instance_weighting.temperature = 1.0      # Smoothing temperature
```

---

## 📝 실험 워크플로우

### Phase 1: Baseline 학습 (O-01 only)

```bash
# Original 데이터만 학습
python main.py --test_case O-01 --version v1.3
```

### Phase 2: 모든 E-cases 유사도 계산

```bash
# 실패한 케이스들에 대해 유사도 계산
for case in E-04 E-05 E-06 E-09 E-10 E-11 E-12 E-16 E-17 E-18; do
    python scripts/compute_similarities.py \
        --test_case $case \
        --baseline_model logs/hybrid_explainable_ser_v1.3/O-01_best_model.pth \
        --num_shards 20
done
```

### Phase 3: 커리큘럼 학습 실행

```bash
# Baseline curriculum으로 실행
./scripts/run_curriculum_sweep.sh baseline

# 결과 비교
./scripts/run_curriculum_sweep.sh no_curriculum  # 비교용
```

### Phase 4: 결과 분석

```bash
# Wandb에서 확인
# https://wandb.ai/YOUR_ENTITY/SER_Curriculum_Learning

# 로컬 로그 분석
python scripts/analyze_curriculum_results.py
```

---

## 🔍 트러블슈팅

### OOM (Out of Memory)

```python
# 1. Shard 크기 축소
config.curriculum.num_shards = 30  # 더 작은 shards

# 2. Batch size 축소
config.batch_size = 16

# 3. num_workers = 0
num_workers = 0  # Multi-processing 비활성화
```

### 유사도 계산 느림

```python
# k_neighbors 축소
config.instance_weighting.k_neighbors = 3

# 캐싱 활용
config.similarity_cache_path = "data/similarity_scores_cached.json"
```

### 커리큘럼 효과 없음

**체크리스트**:
1. ✓ Baseline 모델이 Original only로 학습되었는지?
2. ✓ 유사도 점수가 reasonable한지? (0.4~1.0)
3. ✓ Stage transition이 로그에 나타나는지?
4. ✓ Weight가 실제 적용되는지?

---

## 📚 참고 문서

- [상세 구현 가이드](CURRICULUM_IMPLEMENTATION_GUIDE.md)
- [원본 프로젝트](../SER_BiLSTM_sgma/)
- [SHAP 분석 결과](../SER_BiLSTM_sgma/SHAP_ANALYSIS.md)

---

## 🎓 이론적 배경

### Instance-based Domain Adaptation

**Density Ratio Weighting**:
```
w(x) = p_real(x) / p_synthetic(x)
```

k-NN으로 근사:
```
similarity(x_syn) = mean(cosine_sim(x_syn, k_nearest_real))
```

### Curriculum Learning

**Self-paced Learning**:
- Easy examples → Hard examples
- Data quality-based curriculum

**Adaptive Curriculum**:
- Validation performance 기반 조정
- Stagnation 시 early progression

---

## 📄 License

MIT License (원본 프로젝트 동일)

---

## 🤝 Contributing

1. Baseline curriculum 실험 결과 공유
2. 새로운 프리셋 제안
3. 버그 리포트 및 수정

---

## 📧 Contact

문의사항은 Issue tracker를 통해 남겨주세요.

---

## 🎯 Next Steps

1. ✅ 커리큘럼 학습 구현
2. ⏳ E-04~E-48 케이스 실험
3. ⏳ 최적 프리셋 선정
4. ⏳ Low-pass filter 추가
5. ⏳ R-cases 적용
