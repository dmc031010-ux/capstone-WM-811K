#!/usr/bin/env bash
# k13.10 검증 (debate/k13.10-verify) 의 남은 5% 실행을 하나씩 순서대로 돌린다.
# 라벨 seed 0 고정, 학습 seed 0·1·2, FT 배치 256, seed 별 SSL 인덱스 = S 의 ssl_subset_random.npy.
U="C:/Users/annan/OneDrive/바탕 화면/umm"
C="C:/Users/annan/wafer_cache"
HB="C:/Users/annan/umm_hb"
Q="$U/runs/k13verify_queue.log"
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }

# 1) 이미 돌고 있는 K10 seed 0 이 끝날 때까지 기다림
while [ ! -f "$U/results/k13verify/k13_10_lab0_s0_eval.json" ]; do
  if grep -q "Traceback" "$U/runs/k13verify_K10_s0.log" 2>/dev/null; then log "K10 s0 실패 -> 큐 중단"; exit 1; fi
  sleep 120
done
log "K10 s0 완료"

run_k13() {  # $1=mode $2=short $3=slug $4=seed
  local out="$U/results/k13verify/${3}_lab0_s${4}_eval.json"
  if [ -f "$out" ]; then log "$2 s$4 이미 있음, 건너뜀"; return 0; fi
  log "$2 s$4 시작"
  ( cd "$HB" && python -u scripts/run_k13_ssl.py --mode "$1" --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
      --runs "$U/runs" --seed "$4" --label_seed 0 \
      --ssl_subset "$C/ver3/runs/resnet18/p0.05/seed$4/ssl_subset_random.npy" \
      --enc_path "$C/ver3/runs/resnet18/p0.05/seed$4/${3}_lab0_e50.pt" \
      --ssl_epochs 50 --ft_epochs 30 --ft_dir_suffix _lab0 --out "$out" ) > "$U/runs/k13verify_${2}_s$4.log" 2>&1
  local rc=$?; log "$2 s$4 끝 exit=$rc"; return $rc
}
run_s() {  # $1=seed  (ver3 SimCLR, wafixmatch CLI 는 split_seed 0 으로 라벨 고정)
  local done="$U/runs/resnet18/p0.05/seed$1/ver3_ssl50_ft30/metrics.json"
  if [ -f "$done" ]; then log "S s$1 이미 있음, 건너뜀"; return 0; fi
  log "S s$1 시작"
  ( cd "$U" && python -u "$HB/wafixmatch.py" run --method ver3 --seed "$1" --cache "$C" --runs runs ) \
      > "$U/runs/k13verify_S_s$1.log" 2>&1
  local rc=$?; log "S s$1 끝 exit=$rc"; return $rc
}

run_k13 synth_hn_scanline_simclr K10 k13_10 1 || exit 1
run_k13 synth_hn_scanline_simclr K10 k13_10 2 || exit 1
run_k13 synth_hn K4 k13_4 0 || exit 1
run_k13 synth_hn K4 k13_4 1 || exit 1
run_k13 synth_hn K4 k13_4 2 || exit 1
run_s 1 || exit 1
run_s 2 || exit 1
log "5% 실행 전부 완료 (1% 는 5% 판정 뒤 사용자 확인 후)"
