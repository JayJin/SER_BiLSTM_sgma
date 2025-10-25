# 🚀 빠른 실행 가이드

## 1️⃣ 백그라운드 실행

```bash
cd /workspace/SER_BiLSTM_sgma
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &
echo "실험 시작! PID: $!"
```

**실행 순서:**
- baseline (3 케이스 × 4 버전) → ~1시간
- emodb (72 케이스 × 4 버전) → ~144시간
- ravdess (72 케이스 × 4 버전) → ~72시간
- **총 예상: ~217시간 (약 9일)**

---

## 2️⃣ 모니터링

### 실시간 상태 확인 (추천)
```bash
watch -n 10 ./scripts/monitor_experiments.sh
```

### 진행 상황 로그
```bash
tail -f logs/subset_experiments/current_status.txt
```

### GPU 모니터링
```bash
watch -n 5 nvidia-smi
```

---

## 3️⃣ 에러 확인

```bash
./scripts/check_errors.sh
```

---

## 4️⃣ 중단/종료

```bash
./scripts/stop_experiments.sh
```

또는 수동으로:
```bash
pkill -9 -f "run_all_subsets"
pkill -9 -f "main.py --test_case"
```

---

## 5️⃣ 유용한 명령어

### 현재 진행 상황
```bash
tail -n 1 logs/subset_experiments/current_status.txt
```

### 성공/실패 통계
```bash
grep -c "✓.*completed" logs/subset_experiments/current_status.txt  # 성공
grep -c "TIMEOUT" logs/subset_experiments/current_status.txt        # 타임아웃
grep -c "FAILED" logs/subset_experiments/current_status.txt         # 실패
```

### 프로세스 확인
```bash
ps aux | grep -E "run_all_subsets|main.py" | grep -v grep
```

### 최신 로그 확인
```bash
ls -lt logs/subset_experiments/*.log | head -5
```

---

## 📊 결과 확인

### Wandb 대시보드
```
https://wandb.ai/jvidorca-sungkyunkwan-university/SER_BiLSTM_SHAP
```

### 로그 파일 위치
```
logs/subset_experiments/          # 실험 로그
logs/hybrid_explainable_ser_*/    # 상세 로그
```

---

## ⚠️ 주의사항

1. **디스크 공간 확인**
   ```bash
   df -h
   ```

2. **GPU 상태 확인**
   ```bash
   nvidia-smi
   ```

3. **이전 프로세스 종료 확인**
   ```bash
   ps aux | grep main.py
   ```

---

## 🔄 재시작

```bash
# 1. 중단
./scripts/stop_experiments.sh

# 2. 확인
ps aux | grep main.py

# 3. 재시작
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &
```

---

**더 자세한 정보는 `BACKGROUND_EXECUTION_GUIDE.md` 참고**
