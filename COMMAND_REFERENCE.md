# 📋 백그라운드 실행 명령어 모음

## ✅ 준비 완료!

모든 스크립트가 준비되었습니다:
- ✅ `scripts/run_all_subsets_background.sh` - 메인 실행 스크립트
- ✅ `scripts/monitor_experiments.sh` - 모니터링 스크립트
- ✅ `scripts/check_errors.sh` - 에러 확인 스크립트
- ✅ `scripts/stop_experiments.sh` - 중단 스크립트

---

## 🚀 1. 백그라운드 실행

```bash
cd /workspace/SER_BiLSTM_sgma
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &
echo "실험 시작! PID: $!"
```

**실행되는 순서:**
1. **baseline** (configs/subset_baseline.txt)
   - O-01, O-04, O-05
   - 각 v1.0, v1.1, v1.2, v1.3 실행
   - 3 케이스 × 4 버전 = 12개 실험

2. **emodb** (configs/subset_emodb.txt)
   - E-01 ~ E-72
   - 각 v1.0, v1.1, v1.2, v1.3 실행
   - 72 케이스 × 4 버전 = 288개 실험

3. **ravdess** (configs/subset_ravdess.txt)
   - R-01 ~ R-72
   - 각 v1.0, v1.1, v1.2, v1.3 실행
   - 72 케이스 × 4 버전 = 288개 실험

**총 588개 실험, 예상 시간: ~217시간 (약 9일)**

---

## 📊 2. 모니터링

### 2-1. 실시간 상태 모니터링 (10초마다 자동 갱신)
```bash
watch -n 10 ./scripts/monitor_experiments.sh
```

### 2-2. 진행 상황 로그 추적
```bash
tail -f logs/subset_experiments/current_status.txt
```

### 2-3. GPU 모니터링
```bash
watch -n 5 nvidia-smi
```

### 2-4. 한 번만 확인
```bash
./scripts/monitor_experiments.sh
```

### 2-5. 현재 실행 중인 실험
```bash
tail -n 1 logs/subset_experiments/current_status.txt
```

### 2-6. 성공/실패 통계
```bash
echo "성공: $(grep -c '✓.*completed' logs/subset_experiments/current_status.txt 2>/dev/null || echo 0)"
echo "타임아웃: $(grep -c 'TIMEOUT' logs/subset_experiments/current_status.txt 2>/dev/null || echo 0)"
echo "실패: $(grep -c 'FAILED' logs/subset_experiments/current_status.txt 2>/dev/null || echo 0)"
```

---

## 🔍 3. 에러 확인

### 3-1. 전체 에러 체크
```bash
./scripts/check_errors.sh
```

### 3-2. CUDA OOM 에러만
```bash
grep -l "CUDA out of memory" logs/subset_experiments/*.log 2>/dev/null
```

### 3-3. Python 에러만
```bash
grep -l "Traceback\|Exception" logs/subset_experiments/*.log 2>/dev/null | head -5
```

### 3-4. 실패/타임아웃 목록
```bash
grep "FAILED\|TIMEOUT" logs/subset_experiments/current_status.txt
```

---

## 🛑 4. 중단/종료

### 4-1. 스크립트로 안전하게 중단
```bash
./scripts/stop_experiments.sh
```

### 4-2. 즉시 강제 종료
```bash
pkill -9 -f "run_all_subsets"
pkill -9 -f "main.py --test_case"
```

### 4-3. 프로세스 확인 후 종료
```bash
# 프로세스 확인
ps aux | grep -E "run_all_subsets|main.py" | grep -v grep

# 특정 PID 종료
kill -9 <PID>
```

---

## 🔄 5. 재시작

```bash
# 1. 완전히 중단
pkill -9 -f "run_all_subsets"
pkill -9 -f "main.py"

# 2. 프로세스 없는지 확인
ps aux | grep main.py

# 3. 재시작
cd /workspace/SER_BiLSTM_sgma
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &
```

---

## 📈 6. 로그 분석

### 6-1. 메인 로그 보기
```bash
# 실시간
tail -f logs/subset_experiments/run_all_*.log

# 전체 보기
cat logs/subset_experiments/run_all_*.log
```

### 6-2. 특정 실험 로그
```bash
# E-72 관련 모든 로그
ls -lh logs/subset_experiments/*E-72*.log

# 특정 버전
ls -lh logs/subset_experiments/v1.3_*.log

# 최신 로그 10개
ls -lt logs/subset_experiments/*.log | head -10
```

### 6-3. 로그 파일 크기
```bash
du -sh logs/subset_experiments/
```

### 6-4. 디스크 공간 확인
```bash
df -h
```

---

## 💡 7. 유용한 팁

### 7-1. 백그라운드 프로세스 확인
```bash
ps aux | grep -E "run_all_subsets|main.py" | grep -v grep
```

### 7-2. 현재 실행 중인 테스트 케이스
```bash
ps aux | grep "main.py --test_case" | grep -v grep | awk '{print $(NF-2), $(NF)}'
```

### 7-3. 로그 디렉토리 구조
```bash
tree logs/subset_experiments/ -L 1
```

### 7-4. GPU 온도 모니터링
```bash
watch -n 5 'nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits'
```

### 7-5. 시스템 리소스
```bash
# CPU/메모리
htop

# 간단히
top
```

---

## 🎯 8. 빠른 명령어 참조

```bash
# 실행
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &

# 모니터링
watch -n 10 ./scripts/monitor_experiments.sh

# 로그
tail -f logs/subset_experiments/current_status.txt

# 에러
./scripts/check_errors.sh

# 중단
./scripts/stop_experiments.sh

# GPU
watch -n 5 nvidia-smi

# 통계
grep -c "✓.*completed" logs/subset_experiments/current_status.txt
```

---

## 📞 9. 문제 해결

### GPU OOM 발생 시
```bash
# 1. 중단
./scripts/stop_experiments.sh

# 2. 문제 케이스 확인
grep "CUDA out of memory" logs/subset_experiments/*.log

# 3. 해당 케이스 제외하고 재시작
# (해당 케이스를 subset 파일에서 주석 처리)
```

### 프로세스가 안 보일 때
```bash
# nohup.out 확인
tail logs/subset_experiments/nohup.out

# 에러 확인
./scripts/check_errors.sh

# 재시작
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &
```

### 디스크 공간 부족 시
```bash
# 로그 정리
find logs/subset_experiments/ -name "*.log" -mtime +7 -delete

# wandb 캐시 정리
wandb artifact cache cleanup

# 공간 확인
df -h
```

---

## 📊 10. 결과 확인

### Wandb
```
https://wandb.ai/jvidorca-sungkyunkwan-university/SER_BiLSTM_SHAP
```

### 로그 위치
```
logs/subset_experiments/          # 실험 실행 로그
logs/hybrid_explainable_ser_*/    # 모델별 상세 로그
wandb/                            # Wandb 로컬 로그
```

### Test F1 Score 추출
```bash
grep -h "Test F1 Score" logs/hybrid_explainable_ser_*/hybrid_explainable_ser_*.log | sort
```

---

## ✨ 완료!

모든 준비가 완료되었습니다. 위의 명령어를 사용하여 실험을 실행하고 모니터링하세요!

**시작 명령어:**
```bash
cd /workspace/SER_BiLSTM_sgma
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &
echo "실험 시작! PID: $!"
```

**모니터링 명령어 (별도 터미널):**
```bash
watch -n 10 ./scripts/monitor_experiments.sh
```
