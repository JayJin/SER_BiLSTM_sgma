# 백그라운드 실험 실행 가이드

## 📋 목차
1. [실행 방법](#실행-방법)
2. [모니터링](#모니터링)
3. [중단/종료](#중단종료)
4. [에러 확인](#에러-확인)
5. [로그 분석](#로그-분석)
6. [유용한 명령어](#유용한-명령어)

---

## 🚀 실행 방법

### 전체 실험 백그라운드 실행
```bash
cd /workspace/SER_BiLSTM_sgma

# nohup으로 백그라운드 실행 (터미널 종료해도 계속 실행됨)
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &

# 실행 확인
echo "Process started with PID: $!"
```

### 실행 순서
1. **baseline** (configs/subset_baseline.txt)
   - O-01, O-02, O-03
   - 각 4개 버전 (v1.0, v1.1, v1.2, v1.3)
   - 예상 시간: ~1시간

2. **emodb** (configs/subset_emodb.txt)
   - E-01 ~ E-72 (72개 케이스)
   - 각 4개 버전
   - 예상 시간: ~144시간 (6일)

3. **ravdess** (configs/subset_ravdess.txt)
   - R-01 ~ R-72 (72개 케이스)
   - 각 4개 버전
   - 예상 시간: ~72시간 (3일)

**총 예상 시간: ~217시간 (약 9일)**

---

## 📊 모니터링

### 1. 실시간 상태 모니터링
```bash
# 모니터링 스크립트 실행 (현재 상태 한 번 확인)
./scripts/monitor_experiments.sh

# 5초마다 자동 갱신
watch -n 5 ./scripts/monitor_experiments.sh

# 10초마다 갱신 (GPU 부담 줄이기)
watch -n 10 ./scripts/monitor_experiments.sh
```

### 2. 로그 실시간 확인
```bash
# 메인 로그 실시간 추적
tail -f logs/subset_experiments/run_all_*.log

# 현재 상태 파일 실시간 추적
tail -f logs/subset_experiments/current_status.txt

# 최신 로그 10줄
tail -n 10 logs/subset_experiments/current_status.txt

# 최신 로그 50줄
tail -n 50 logs/subset_experiments/current_status.txt
```

### 3. GPU 모니터링
```bash
# GPU 상태 실시간 모니터링 (1초마다)
watch -n 1 nvidia-smi

# GPU 사용률과 메모리만 간단히 확인 (5초마다)
watch -n 5 'nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader'

# GPU 온도 모니터링
watch -n 5 'nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits'
```

### 4. 프로세스 확인
```bash
# 실험 관련 프로세스 확인
ps aux | grep -E "run_all_subsets|main.py"

# Python 프로세스만 확인
ps aux | grep python

# 프로세스 트리 확인
pstree -p | grep -A 5 run_all

# 실행 중인 실험 개수
ps aux | grep "main.py --test_case" | grep -v grep | wc -l
```

### 5. 진행 상황 요약
```bash
# 성공/실패/타임아웃 개수
grep -c "✓.*completed" logs/subset_experiments/current_status.txt
grep -c "TIMEOUT" logs/subset_experiments/current_status.txt
grep -c "FAILED" logs/subset_experiments/current_status.txt

# 현재 진행 중인 테스트 케이스
tail -n 1 logs/subset_experiments/current_status.txt
```

---

## 🛑 중단/종료

### 1. 스크립트로 중단
```bash
# 모든 실험 중단 (확인 메시지 있음)
./scripts/stop_experiments.sh
```

### 2. 수동 중단
```bash
# 모든 관련 프로세스 찾기
ps aux | grep -E "run_all_subsets|main.py --test_case"

# 특정 PID 종료 (정상 종료)
kill <PID>

# 특정 PID 강제 종료
kill -9 <PID>

# 모든 실험 관련 프로세스 강제 종료
pkill -9 -f "run_all_subsets"
pkill -9 -f "main.py --test_case"

# Python 프로세스 모두 종료 (주의!)
pkill -9 python
```

### 3. 특정 실험만 중단
```bash
# 특정 test_case 프로세스만 찾기
ps aux | grep "E-72"

# 해당 PID만 종료
kill -9 <PID>
```

### 4. 안전한 재시작
```bash
# 1. 현재 실행 중단
./scripts/stop_experiments.sh

# 2. 프로세스 완전히 종료 확인
ps aux | grep -E "run_all_subsets|main.py"

# 3. 재시작
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &
```

---

## 🔍 에러 확인

### 1. 에러 체크 스크립트
```bash
# 모든 에러 확인
./scripts/check_errors.sh

# 출력 내용:
# - CUDA OOM 에러
# - Python 예외
# - 타임아웃
# - 실패한 실험
# - 전체 요약
```

### 2. 특정 에러 검색
```bash
# CUDA OOM 에러 찾기
grep -r "CUDA out of memory" logs/subset_experiments/*.log

# Python 에러 찾기
grep -r "Traceback" logs/subset_experiments/*.log

# 특정 테스트 케이스 에러
grep -r "E-72" logs/subset_experiments/*.log | grep -i error

# 모든 에러 라인 추출
grep -r "Error\|Exception\|Failed" logs/subset_experiments/*.log | tail -20
```

### 3. 특정 실험 로그 확인
```bash
# E-72 관련 로그만 보기
ls -lh logs/subset_experiments/*E-72*.log

# 특정 버전 로그
ls -lh logs/subset_experiments/v1.3_*.log

# 최근 생성된 로그 10개
ls -lt logs/subset_experiments/*.log | head -10

# 특정 로그 내용 확인
cat logs/subset_experiments/v1.3_E-72_<timestamp>.log
```

### 4. 실패한 실험 목록
```bash
# 타임아웃된 실험
grep "TIMEOUT" logs/subset_experiments/current_status.txt

# 실패한 실험
grep "FAILED" logs/subset_experiments/current_status.txt

# 성공한 실험
grep "✓.*completed" logs/subset_experiments/current_status.txt | tail -20
```

---

## 📈 로그 분석

### 1. 실험 결과 수집
```bash
# 모든 Test F1 Score 추출
grep -h "Test F1 Score" logs/hybrid_explainable_ser_*/hybrid_explainable_ser_*.log | sort

# 특정 버전의 모든 결과
grep -h "Test F1 Score" logs/hybrid_explainable_ser_v1.3/*.log

# E-72의 모든 버전 결과
grep -h "Test F1 Score" logs/hybrid_explainable_ser_*/*E-72*.log
```

### 2. 실행 시간 분석
```bash
# 각 로그 파일의 시작/종료 시간
for log in logs/subset_experiments/v1.3_E-*.log; do
    echo "=== $(basename $log) ==="
    head -n 1 "$log"
    tail -n 1 "$log"
    echo ""
done
```

### 3. 로그 파일 크기 확인
```bash
# 로그 디렉토리 전체 크기
du -sh logs/subset_experiments/

# 큰 로그 파일 찾기 (상위 10개)
du -h logs/subset_experiments/*.log | sort -rh | head -10

# 빈 로그 파일 찾기
find logs/subset_experiments/ -name "*.log" -size 0
```

### 4. Wandb 결과 확인
```bash
# Wandb 로그 확인
ls -lh wandb/

# 최근 wandb run
ls -lt wandb/ | head -10

# Wandb 프로젝트 URL
echo "https://wandb.ai/jvidorca-sungkyunkwan-university/SER_BiLSTM_SHAP"
```

---

## 💡 유용한 명령어

### 시스템 리소스 모니터링
```bash
# CPU/메모리 사용률 (실시간)
htop

# 디스크 사용량
df -h

# 특정 디렉토리 용량
du -sh logs/

# 메모리 상태
free -h

# 시스템 부하
uptime
```

### 로그 정리
```bash
# 오래된 로그 삭제 (7일 이상)
find logs/subset_experiments/ -name "*.log" -mtime +7 -delete

# 빈 로그 파일 삭제
find logs/subset_experiments/ -name "*.log" -size 0 -delete

# 로그 압축
tar -czf logs_backup_$(date +%Y%m%d).tar.gz logs/subset_experiments/

# 로그 디렉토리 초기화 (주의!)
# rm -rf logs/subset_experiments/*.log
```

### 결과 백업
```bash
# 전체 로그 백업
cp -r logs/subset_experiments/ logs/backup_$(date +%Y%m%d_%H%M%S)/

# 특정 결과만 백업
mkdir -p results/
cp logs/hybrid_explainable_ser_*/*_E-72_*.log results/

# 원격으로 전송 (예시)
# scp -r logs/subset_experiments/ user@remote:/path/to/backup/
```

### 실험 재개 (실패한 케이스만)
```bash
# 실패한 테스트 케이스 목록 추출
grep "FAILED\|TIMEOUT" logs/subset_experiments/current_status.txt | \
    awk '{print $NF}' | sort -u > failed_cases.txt

# 수동으로 재실행
while read case; do
    python main.py --test_case "$case" --version v1.3
done < failed_cases.txt
```

---

## 📝 상태 체크 체크리스트

### 실행 전
- [ ] GPU 사용 가능한지 확인: `nvidia-smi`
- [ ] 디스크 공간 충분한지 확인: `df -h`
- [ ] 이전 실험 프로세스 없는지 확인: `ps aux | grep main.py`
- [ ] 로그 디렉토리 존재 확인: `ls logs/subset_experiments/`

### 실행 중
- [ ] 프로세스 실행 중인지 확인: `ps aux | grep run_all_subsets`
- [ ] GPU 정상 작동: `nvidia-smi`
- [ ] 로그 증가하는지 확인: `ls -lh logs/subset_experiments/`
- [ ] 에러 없는지 주기적 확인: `./scripts/check_errors.sh`

### 완료 후
- [ ] 모든 실험 완료 확인: `grep "ALL EXPERIMENTS COMPLETED" logs/subset_experiments/run_all_*.log`
- [ ] 결과 요약 확인: `./scripts/check_errors.sh`
- [ ] Wandb 결과 확인
- [ ] 로그 백업

---

## 🎯 Quick Reference

```bash
# 실행
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &

# 모니터링
watch -n 10 ./scripts/monitor_experiments.sh

# 로그 확인
tail -f logs/subset_experiments/current_status.txt

# 에러 체크
./scripts/check_errors.sh

# 중단
./scripts/stop_experiments.sh

# GPU 모니터링
watch -n 5 nvidia-smi
```

---

## 📞 문제 해결

### 실험이 멈춘 것 같을 때
1. GPU 확인: `nvidia-smi`
2. 프로세스 확인: `ps aux | grep main.py`
3. 로그 마지막 줄: `tail logs/subset_experiments/current_status.txt`
4. 에러 확인: `./scripts/check_errors.sh`

### OOM 에러 발생 시
1. 현재 실험 중단: `./scripts/stop_experiments.sh`
2. 문제 케이스 확인: `grep "CUDA out of memory" logs/subset_experiments/*.log`
3. 해당 케이스 스킵하고 재시작

### 디스크 공간 부족 시
1. 로그 파일 정리: `find logs/ -name "*.log" -mtime +7 -delete`
2. Wandb 캐시 정리: `wandb artifact cache cleanup`
3. 불필요한 체크포인트 삭제

---

**실행 예시:**
```bash
# 1. 백그라운드 실행
cd /workspace/SER_BiLSTM_sgma
nohup ./scripts/run_all_subsets_background.sh > logs/subset_experiments/nohup.out 2>&1 &
echo "실험 시작됨! PID: $!"

# 2. 모니터링 (별도 터미널)
watch -n 10 ./scripts/monitor_experiments.sh

# 3. 로그 추적 (별도 터미널)
tail -f logs/subset_experiments/current_status.txt
```
