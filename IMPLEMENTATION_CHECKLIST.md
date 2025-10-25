# Curriculum Learning + Instance Weighting 구현 체크리스트

## 프로젝트 개요
- **목표**: Original(Real) 데이터와 Synthetic(증강) 데이터 간의 Domain Shift 완화
- **방법**: Instance Weighting + Curriculum Learning
- **기대 효과**: 모델 일반화 성능 및 학습 안정성 향상

---

## Phase 1: 사전 준비 및 유사도 점수 계산

### 1-1. 베이스라인 모델 로드
- [ ] **파일**: `scripts/prepare_baseline_model.py`
- [ ] **기능**: Original 데이터로만 학습된 모델 로드
- [ ] **구현 세부사항**:
  - [ ] 베이스라인 모델 경로 설정 (config)
  - [ ] 체크포인트 로드 함수 구현
  - [ ] Feature extractor 분리 (분류 레이어 제외)
  - [ ] GPU/CPU 디바이스 설정
- [ ] **검증**: 모델이 정상 로드되고 임베딩 추출 가능한지 확인

### 1-2. 피처 임베딩 추출
- [x] **파일**: `data/similarity_scorer.py` (기존)
- [x] **기능**: 모든 Original 및 Synthetic 데이터의 임베딩 추출
- [ ] **추가 구현 필요**:
  - [ ] 배치 처리 최적화 (메모리 효율성)
  - [ ] 임베딩 캐싱 메커니즘
  - [ ] 진행 상황 로깅
- [x] **검증**: `extract_embeddings()` 메서드 존재 확인

### 1-3. 유사도 점수 계산 로직
- [x] **파일**: `data/similarity_scorer.py::compute_similarity_scores()`
- [x] **기능**: Synthetic 샘플 각각에 대해 k-NN 기반 유사도 계산
- [ ] **추가 구현 필요**:
  - [ ] Emotion class별 필터링 옵션
  - [ ] 다양한 유사도 메트릭 (cosine, euclidean, mahalanobis)
  - [ ] 정규화 옵션
- [x] **구현 완료**: k-NN cosine similarity 기본 구현됨

### 1-4. 전체 Synthetic 데이터 점수 계산 및 저장
- [ ] **파일**: `scripts/compute_similarity_scores.py` (생성 필요)
- [ ] **기능**: 모든 Synthetic 데이터에 대한 점수 계산 및 저장
- [ ] **구현 세부사항**:
  - [ ] Original 데이터 로더 생성
  - [ ] Synthetic 데이터 로더 생성
  - [ ] 점수 계산 실행
  - [ ] CSV/PKL 형식으로 저장 (파일 경로, uid, similarity_score)
  - [ ] 점수 분포 시각화 (히스토그램)
- [ ] **출력 파일**: `data/similarity_scores/scores_{dataset}_{date}.csv`

---

## Phase 2: 커리큘럼 학습을 위한 데이터 로더 수정

### 2-1. 데이터 그룹화 및 순위화
- [x] **파일**: `data/similarity_scorer.py::rank_and_shard()`
- [x] **기능**: Synthetic 데이터를 similarity_score로 정렬 및 그룹화
- [ ] **추가 검증 필요**:
  - [ ] 정렬 순서 확인 (내림차순)
  - [ ] Original/Synthetic 구분 메타데이터 확인

### 2-2. 확률적 분할(Sharding) 구현
- [x] **파일**: `data/similarity_scorer.py::rank_and_shard()`
- [x] **기능**: Synthetic 데이터를 N개 샤드로 균등 분할
- [ ] **추가 구현 필요**:
  - [ ] 샤드 개수 하이퍼파라미터 추가 (config)
  - [ ] 샤드별 통계 출력 (샘플 수, 평균 점수)
  - [ ] 샤드 정보 저장 (재현성)

### 2-3. 단계별 제시(Scheduled Presentation) 로직
- [x] **파일**: `data/curriculum_loader.py::CurriculumScheduler`
- [ ] **추가 구현 필요**:
  - [ ] `configs/curriculum_config.yaml` 생성
  - [ ] Schedule 정의 예시:
    ```yaml
    curriculum:
      enabled: true
      num_shards: 20
      schedule:
        - epoch_range: [1, 20]
          active_shards: []  # Original only
        - epoch_range: [21, 40]
          active_shards: [0, 1, 2, 3, 4]  # Add easiest 5 shards
        - epoch_range: [41, 60]
          active_shards: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        - epoch_range: [61, 100]
          active_shards: "all"  # All shards
    ```
  - [ ] Schedule parser 구현
  - [ ] Epoch별 active shard 계산 함수

### 2-4. 데이터 로더/샘플러 수정
- [x] **파일**: `data/curriculum_loader.py::CurriculumDataset`
- [x] **기능**: Epoch별로 active shard만 사용
- [ ] **통합 필요**:
  - [ ] `main.py`에서 curriculum loader 사용
  - [ ] Epoch 시작 시 `set_active_shards()` 호출
  - [ ] 로깅: 현재 epoch의 활성 샤드 및 데이터 크기

---

## Phase 3: 인스턴스 가중치 부여를 위한 학습 루프 수정

### 3-1. 샘플 유형 식별
- [x] **파일**: `data/curriculum_loader.py::CurriculumDataset.__getitem__()`
- [x] **기능**: 배치에 `is_synthetic` 메타데이터 포함
- [ ] **추가 검증**:
  - [ ] 배치 출력 확인 (`is_synthetic` 키 존재)
  - [ ] Original/Synthetic 비율 로깅

### 3-2. 가중치 스무딩 (Temperature Scaling)
- [ ] **파일**: `utils/instance_weighting.py` (생성 필요)
- [ ] **기능**: similarity_score에 temperature scaling 적용
- [ ] **구현**:
  ```python
  def smooth_weights(scores, temperature=1.0):
      """
      Apply temperature scaling to similarity scores.
      Higher temperature -> more uniform weights
      Lower temperature -> more peaked weights
      """
      return scores ** (1.0 / temperature)
  ```
- [ ] **하이퍼파라미터**: `instance_weighting.temperature` (기본값: 1.0)

### 3-3. 가중치 클리핑 (Weight Clipping)
- [ ] **파일**: `utils/instance_weighting.py`
- [ ] **기능**: 가중치 상한선 적용
- [ ] **구현**:
  ```python
  def clip_weights(weights, max_clip=2.0):
      """
      Clip weights to prevent excessive influence.
      """
      return np.minimum(weights, max_clip)
  ```
- [ ] **하이퍼파라미터**: `instance_weighting.clip_max` (기본값: 2.0)

### 3-4. 손실 함수 수정
- [ ] **파일**: `utils/training_utils.py::train_one_epoch()` 수정
- [ ] **구현 세부사항**:
  - [ ] Per-instance loss 계산 (`reduction='none'`)
  - [ ] Original 샘플: weight = 1.0
  - [ ] Synthetic 샘플: weight = smoothed & clipped similarity_score
  - [ ] Weighted loss 계산:
    ```python
    weights = batch['weights']  # From curriculum dataset
    per_sample_loss = criterion(outputs, labels)  # reduction='none'
    weighted_loss = (per_sample_loss * weights).mean()
    ```
  - [ ] 로깅: 평균 가중치, Original/Synthetic 손실 분리

---

## Phase 4: 전처리 및 구성(Configuration)

### 4-1. 신규 하이퍼파라미터 추가
- [ ] **파일**: `configs/curriculum_config.yaml` (생성)
- [ ] **파라미터 목록**:
  ```yaml
  # Phase 1: Similarity scoring
  similarity:
    k_neighbors: 5
    metric: "cosine"  # cosine, euclidean
    
  # Phase 2: Curriculum learning
  curriculum:
    enabled: true
    num_shards: 20
    schedule:
      - {epoch_range: [1, 20], active_shards: []}
      - {epoch_range: [21, 40], active_shards: [0, 1, 2, 3, 4]}
      - {epoch_range: [41, 60], active_shards: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}
      - {epoch_range: [61, 100], active_shards: "all"}
  
  # Phase 3: Instance weighting
  instance_weighting:
    enabled: true
    temperature: 1.0
    clip_max: 2.0
  
  # Phase 4: Preprocessing
  preprocessing:
    low_pass_filter:
      enabled: false
      cutoff_freq: 4000  # Hz
      apply_to_synthetic_only: true
  ```

### 4-2. 저역 통과 필터 (Low-pass Filter)
- [ ] **파일**: `utils/audio_preprocessing.py` (생성 필요)
- [ ] **기능**: Synthetic 오디오에 선택적으로 저역 통과 필터 적용
- [ ] **구현**:
  ```python
  from scipy.signal import butter, filtfilt
  
  def low_pass_filter(audio, sr=16000, cutoff=4000, order=5):
      """Apply low-pass filter to remove high-frequency artifacts"""
      nyquist = 0.5 * sr
      normal_cutoff = cutoff / nyquist
      b, a = butter(order, normal_cutoff, btype='low', analog=False)
      return filtfilt(b, a, audio)
  ```
- [ ] **통합**: Feature extraction 전에 선택적으로 적용
- [ ] **제어**: `configs/curriculum_config.yaml::preprocessing.low_pass_filter.enabled`

---

## 통합 워크플로우

### Step 1: 베이스라인 모델 학습
```bash
# Original 데이터만 사용한 베이스라인 모델 학습
python main.py --test_case O-01 --version v1.3
# → 모델 저장: logs/hybrid_explainable_ser_v1.3/best_model.pth
```

### Step 2: 유사도 점수 계산
```bash
# 모든 Synthetic 데이터에 대한 유사도 점수 계산
python scripts/compute_similarity_scores.py \
    --baseline_model logs/hybrid_explainable_ser_v1.3_O-01/best_model.pth \
    --output data/similarity_scores/scores_v1.3.csv
```

### Step 3: Curriculum Learning으로 재학습
```bash
# Curriculum + Instance Weighting 적용한 학습
python main.py \
    --test_case E-06 \
    --version v1.3_curriculum \
    --curriculum_config configs/curriculum_config.yaml \
    --similarity_scores data/similarity_scores/scores_v1.3.csv
```

### Step 4: 결과 비교
```bash
# 베이스라인 vs Curriculum 성능 비교
python scripts/compare_results.py \
    --baseline logs/hybrid_explainable_ser_v1.3_E-06/ \
    --curriculum logs/hybrid_explainable_ser_v1.3_curriculum_E-06/
```

---

## 파일 구조 (최종)

```
SER_BiLSTM_sgma_crcrm/
├── configs/
│   ├── configs.py                      # 기존 config
│   ├── curriculum_config.yaml          # [NEW] Curriculum 설정
│   └── test_configs.json              # 기존 test 설정
│
├── data/
│   ├── data_loader.py                 # 기존 데이터 로더
│   ├── similarity_scorer.py           # [ENHANCED] 유사도 계산
│   ├── curriculum_loader.py           # [ENHANCED] Curriculum 데이터셋
│   └── similarity_scores/             # [NEW] 계산된 유사도 점수
│       └── scores_v1.3.csv
│
├── utils/
│   ├── training_utils.py              # [MODIFY] 가중치 적용 학습 루프
│   ├── instance_weighting.py          # [NEW] 가중치 스무딩/클리핑
│   └── audio_preprocessing.py         # [NEW] 저역 통과 필터
│
├── scripts/
│   ├── prepare_baseline_model.py      # [NEW] 베이스라인 모델 준비
│   ├── compute_similarity_scores.py   # [NEW] 유사도 점수 계산
│   ├── compare_results.py             # [NEW] 결과 비교
│   └── quick_start.sh                 # [NEW] 전체 워크플로우 실행
│
├── main.py                            # [MODIFY] Curriculum 모드 추가
└── README_CURRICULUM.md               # [ENHANCE] 상세 사용법
```

---

## 진행 상황 요약

### ✅ 완료됨
- Phase 1: 유사도 점수 계산 로직 (similarity_scorer.py)
- Phase 2: 데이터 샤딩 및 Curriculum 데이터셋 (curriculum_loader.py)
- Phase 3: 샘플 유형 식별 (is_synthetic 메타데이터)

### 🔄 부분 완료 (보완 필요)
- Phase 1-4: 전체 워크플로우 스크립트
- Phase 2-3: Config 파일 통합
- Phase 3-2, 3-3: 가중치 스무딩/클리핑 유틸리티
- Phase 3-4: 학습 루프 가중치 적용

### ❌ 미구현
- Phase 4-1: curriculum_config.yaml 생성
- Phase 4-2: 저역 통과 필터 구현
- 통합 스크립트 (compute_similarity_scores.py, compare_results.py)
- main.py에 curriculum 모드 통합

---

## 다음 단계 (우선순위)

1. **[HIGH]** `configs/curriculum_config.yaml` 생성
2. **[HIGH]** `utils/instance_weighting.py` 구현
3. **[HIGH]** `utils/training_utils.py` 수정 (가중치 적용)
4. **[MEDIUM]** `scripts/compute_similarity_scores.py` 생성
5. **[MEDIUM]** `main.py` curriculum 모드 추가
6. **[LOW]** `utils/audio_preprocessing.py` 구현 (선택적)
7. **[LOW]** `scripts/compare_results.py` 구현

---

## 검증 계획

### Unit Tests
- [ ] `test_similarity_scorer.py`: 유사도 계산 정확성
- [ ] `test_curriculum_loader.py`: 샤드 전환 동작
- [ ] `test_instance_weighting.py`: 가중치 계산

### Integration Tests
- [ ] E-06 케이스로 전체 파이프라인 실행
- [ ] Baseline vs Curriculum 성능 비교 (F1 score)
- [ ] 학습 곡선 안정성 비교

### Ablation Study
- [ ] Curriculum only (no instance weighting)
- [ ] Instance weighting only (no curriculum)
- [ ] Full method (curriculum + instance weighting)

---

**작성일**: 2025-10-25  
**마지막 업데이트**: 2025-10-25
