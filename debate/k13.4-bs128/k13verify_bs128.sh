#!/usr/bin/env bash
# debate/k13.4-bs128: K4 인코더 재사용, FT 라벨 배치 128 (lr 0.001 고정), seed 0/1/2. 라벨 = labeled_subset(0.05, 0).
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; HB="C:/Users/annan/umm_hb"
Q="$U/runs/k13verify_bs128_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
# 1% 큐 끝날 때까지 대기 (GPU 하나씩)
until grep -q "1% 실행 전부 완료" "$U/runs/k13verify_1pct_queue.log" 2>/dev/null; do
  if grep -qE "exit=[1-9]|중단|실패" "$U/runs/k13verify_1pct_queue.log" 2>/dev/null; then
    log "1% 큐 실패 -> 중단"; exit 1; fi
  sleep 60
done
log "1% 완료 확인, 배치 128 시작"
for s in 0 1 2; do
  enc="$C/ver3/runs/resnet18/p0.05/seed$s/k13_4_lab0_e50.pt"; sub="$C/ver3/runs/resnet18/p0.05/seed$s/ssl_subset_random.npy"
  out="$U/results/k13verify/k13_4_lab0_bs128_s${s}_eval.json"; ftd="$U/runs/resnet18/p0.05/seed$s/k13.4_ssl50_ft30_lab0_bs128"
  # 사전 확인: 입력 경로가 K4_256 기록과 같고, 출력이 비어 있음
  python -X utf8 -c "
import json,sys; d=json.load(open(r'$U/results/k13verify/k13_4_lab0_s${s}_eval.json',encoding='utf-8'))
sys.exit(0 if d['enc_path']==r'$enc' and d['ssl_subset']==r'$sub' and d['label_seed']==0 else 1)" || { log "s$s 입력 경로 불일치 -> 중단"; exit 1; }
  [ -f "$enc" ] && [ -f "$sub" ] || { log "s$s 입력 파일 없음 -> 중단"; exit 1; }
  if [ -f "$out" ]; then log "s$s 이미 있음, 건너뜀"; continue; fi
  [ -e "$ftd" ] && { log "s$s FT 폴더가 이미 있음 (부분 결과 가능) -> 중단"; exit 1; }
  log "K4_128 s$s 시작"
  ( cd "$HB" && python -u scripts/run_k13_ssl.py --mode synth_hn --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
      --runs "$U/runs" --seed $s --label_seed 0 --ssl_subset "$sub" --enc_path "$enc" \
      --ssl_epochs 50 --ft_epochs 30 --ft_batch_size 128 --ft_dir_suffix _lab0_bs128 --out "$out" ) > "$U/runs/k13verify_bs128_K4_s$s.log" 2>&1
  rc=$?; log "K4_128 s$s 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
  grep -q "Reusing existing SSL encoder" "$U/runs/k13verify_bs128_K4_s$s.log" || { log "s$s 인코더 재사용 확인 실패"; exit 1; }
  python -X utf8 -c "
import json,sys; m=json.load(open(r'$ftd/metrics.json',encoding='utf-8')); e=[r['epoch'] for r in m['history']]
ok = m['args']['batch_size']==128 and m['n_labeled']==6919 and max(e)==90
print('check', m['args']['batch_size'], m['n_labeled'], max(e)); sys.exit(0 if ok else 1)" >> "$Q" || { log "s$s 사후 확인 실패"; exit 1; }
done
log "배치 128 전부 완료"
