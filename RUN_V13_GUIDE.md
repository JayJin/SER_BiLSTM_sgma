# 🚀 v1.3 전용 실험 실행 가이드

## ✅ 변경사항

### 기존
- 모든 버전(v1.0, v1.1, v1.2, v1.3) 동시 실행
- Wandb 프로젝트: SER_BiLSTM_SHAP (모든 버전 공유)

### 변경 후
- **v1.3만 실행**
- **Wandb 프로젝트: SER_BiLSTM_SHAP_v1.3** (v1.3 전용)

---

## 🚀 실행 방법

### 1. 백그라운드로 v1.3 실험 시작

```bash
cd /workspace/SER_BiLSTM_sgma
nohup ./scripts/run_v13_only.sh > logs/subset_experiments_v13/nohup.out 2>&1 &
echo "v1.3 실험 시작! PID: $!"
```

**실행 순서:**
- ✅ **baseline** (3 케이스: O-01, O-04, O-05)
- ✅ **emodb** (72 케이스: E-01 ~ E-72)
- ✅ **ravdess** (72 케이스: R-01 ~ R-72)
- **총 147개 실험 (v1.3만), 예상 시간: ~73시간 (약 3일)**

---

## 📊 모니터링

### 실시간 상태 확인
```bash
watch -n 10 ./scripts/monitor_v13.sh
```

### 진행 로그 추적
```bash
tail -f logs/subset_experiments_v13/current_status_v13.txt
```

### GPU 모니터링
```bash
watch -n 5 nvidia-smi
```

### 한 번만 확인
```bash
./scripts/monitor_v13.sh
```

---

## 🛑 중단/종료

```bash
pkill -9 -f "run_v13_only.sh"
pkill -9 -f "main.py --test_case"
```

---

## 📈 진행 상황 확인

```bash
# 성공/실패 통계
echo "성공: $(grep -c '✓.*completed' logs/subset_experiments_v13/current_status_v13.txt 2>/dev/null || echo 0)"
echo "타임아웃: $(grep -c 'TIMEOUT' logs/subset_experiments_v13/current_status_v13.txt 2>/dev/null || echo 0)"
echo "실패: $(grep -c 'FAILED' logs/subset_experiments_v13/current_status_v13.txt 2>/dev/null || echo 0)"

# 현재 실행 중인 실험
tail -n 1 logs/subset_experiments_v13/current_status_v13.txt

# 프로세스 확인
ps aux | grep -E "run_v13_only|main.py" | grep -v grep
```

---

## 🔗 Wandb 대시보드

**v1.3 전용 프로젝트:**
```
https://wandb.ai/jvidorca-sungkyunkwan-university/SER_BiLSTM_SHAP_v1.3
```

---

## 📁 로그 위치

```
logs/subset_experiments_v13/          # v1.3 실험 로그
logs/hybrid_explainable_ser_v1.3/     # v1.3 상세 로그
wandb/                                # Wandb 로컬 데이터
```

---

## 💡 주요 특징

✅ **v1.3만 실행** - 다른 버전 제외
✅ **별도 Wandb 프로젝트** - v1.3 결과만 모임
✅ **전체 테스트 케이스** - baseline + emodb + ravdess (147개)
✅ **자동 최적화** - E-72 등 대용량 데이터셋 자동 최적화

---

## 🎯 Quick Reference

```bash
# 실행
nohup ./scripts/run_v13_only.sh > logs/subset_experiments_v13/nohup.out 2>&1 &

# 모니터링
watch -n 10 ./scripts/monitor_v13.sh

# 로그
tail -f logs/subset_experiments_v13/current_status_v13.txt

# 중단
pkill -9 -f "run_v13_only"

# GPU
watch -n 5 nvidia-smi
```

---

## 📊 예상 결과

**총 실험 수: 147개**
- baseline: 3개
- emodb: 72개 (E-72 포함, 자동 최적화 적용)
- ravdess: 72개

**예상 시간:**
- baseline: ~30분
- emodb: ~36시간 (E-72는 ~1.7시간)
- ravdess: ~36시간
- **총: ~73시간 (약 3일)**

---

## ✨ 시작하기

```bash
cd /workspace/SER_BiLSTM_sgma
nohup ./scripts/run_v13_only.sh > logs/subset_experiments_v13/nohup.out 2>&1 &
```

그리고 별도 터미널에서:
```bash
watch -n 10 ./scripts/monitor_v13.sh
```

**v1.3 실험 준비 완료!** 🎉
