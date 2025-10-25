# Curriculum Learning Test - 실행 상태

## 실행 정보

**시작 시간**: 2025-10-25 12:38 UTC  
**Wandb 프로젝트**: `SER_BiLSTM_Curriculum_Test`  
**상태**: 실행 중 ✓

---

## 테스트 케이스 (총 13개)

### Baseline Cases (200 epochs)
1. **O-01** - RAVDESS Original only
2. **O-04** - EmoDb Original only  
3. **O-05** - SAVEE Original only

### EmoDb Cases (10 epochs)
4. **E-01** - EmoDb 0.75x + CE-EN 0.25x (ratio=1.0)
5. **E-04** - EmoDb 1.0x + CE-EN 1.0x (ratio=2.0) **→ 메모리 최적화 활성화**
6. **E-25** - EmoDb 0.75x + Multi Synthetic 4lang (ratio=1.0)
7. **E-30** - EmoDb 1.0x + Multi Synthetic 2lang 3.0x (ratio=4.0) **→ 메모리 최적화 활성화**
8. **E-61** - EmoDb 0.75x + Multi Synthetic 3lang (ratio=1.0)
9. **E-67** - EmoDb 0.75x + Multi Synthetic 4lang Max (ratio=1.0)

### RAVDESS Cases (10 epochs)
10. **R-01** - RAVDESS 0.75x + CR-EN 0.25x (ratio=1.0)
11. **R-25** - RAVDESS 0.75x + Multi Synthetic 2lang (ratio=1.0)
12. **R-61** - RAVDESS 0.75x + Multi Synthetic 3lang (ratio=1.0)
13. **R-67** - RAVDESS 0.75x + Multi Synthetic 4lang (ratio=1.0)

---

## 검증 항목

### ✅ 메모리 최적화 테스트
- **E-04** (ratio=2.0): 
  - Chunked loading 활성화
  - num_workers=0 (CUDA context 문제 방지)
  - batch_size 자동 축소
  
- **E-30** (ratio=4.0):
  - Chunked loading 활성화
  - num_workers=0
  - batch_size=4 (최소값)

### ✅ Shape 처리 테스트
- 다중 Synthetic 데이터셋 동시 사용 (E-25, E-30, E-61, E-67, R-25, R-61, R-67)
- 다양한 언어 조합 (EN, KO, CH, JP)
- Feature concatenation 및 padding 정상 동작 확인

### ✅ 안정성 테스트
- 장시간 학습 (O-cases: 200 epochs)
- GPU 메모리 leak 확인
- CUDA out of memory 에러 방지

---

## 현재 진행 상황

```
[2025-10-25 12:40] O-01 실행 중 (47/200 epochs)
- Train F1: 1.0000
- Val F1: 0.8454
- GPU: 11.7% (2871/24564 MB)
- 상태: 정상 ✓
```

---

## 모니터링 명령어

```bash
# 실시간 모니터링
./scripts/monitor_curriculum_test.sh

# 자동 갱신 모니터링
watch -n 10 ./scripts/monitor_curriculum_test.sh

# 상태 파일 확인
cat logs/curriculum_test/test_status.txt

# 최신 로그 확인
tail -f logs/curriculum_test/v1.3_test_*.log
```

---

## 기대 결과

### 성공 조건
1. ✅ 모든 13개 케이스 정상 완료
2. ✅ Memory error 0건
3. ✅ Shape error 0건
4. ✅ CUDA context error 0건

### 메모리 최적화 검증
- E-04, E-30에서 자동 메모리 최적화 로그 확인
- GPU 메모리 사용량 < 12GB 유지
- Chunked loading으로 안정적 학습

### Shape 처리 검증
- 다중 데이터셋 concatenation 정상
- Padding/truncation 정상
- Feature dimension 일관성 유지

---

## 이전 환경과의 차이점

### SER_BiLSTM_sgma (기존)
- ❌ E-41, E-42, E-47, E-48 등 21개 케이스 실패
- ❌ KeyError: 'dataset' 발생
- ❌ CUDA context 경고
- ❌ 수동 메모리 최적화 필요

### SER_BiLSTM_sgma_crcrm (현재)
- ✅ 자동 메모리 최적화 (ratio >= 2.0)
- ✅ Dataset 키 fallback 추가
- ✅ num_workers=0으로 CUDA 문제 해결
- ✅ Curriculum learning 구조 준비
- ✅ Instance weighting 유틸리티 구현

---

## 예상 완료 시간

- **O-cases** (200 epochs × 3): ~2시간
- **E-cases** (10 epochs × 6): ~30분
- **R-cases** (10 epochs × 4): ~20분
- **총**: ~3시간

---

## Wandb 대시보드

프로젝트: https://wandb.ai/jvidorca-sungkyunkwan-university/SER_BiLSTM_Curriculum_Test

확인 사항:
- Train/Val loss 곡선
- F1 score 추이
- GPU 메모리 사용량
- Epoch duration

---

**작성 시간**: 2025-10-25 12:40 UTC  
**상태**: O-01 실행 중 (47/200 epochs)  
**다음 케이스**: O-04 → O-05 → E-01 → ... → R-67
