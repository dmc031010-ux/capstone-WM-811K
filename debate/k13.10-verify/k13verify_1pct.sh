#!/usr/bin/env bash
# k13.10-verify Q3: 1% 라벨, K4 vs S, 5% SSL 인코더 재사용 (FT 만). 라벨 = labeled_subset(0.01, 0) 고정.
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; HB="C:/Users/annan/umm_hb"
Q="$U/runs/k13verify_1pct_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
for s in 0 1 2; do
  out="$U/results/k13verify/k13_4_lab0_p0.01_s${s}_eval.json"
  if [ ! -f "$out" ]; then
    log "K4 1% s$s 시작"
    ( cd "$HB" && python -u scripts/run_k13_ssl.py --mode synth_hn --frac 0.01 --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
        --runs "$U/runs" --seed $s --label_seed 0 \
        --ssl_subset "$C/ver3/runs/resnet18/p0.05/seed$s/ssl_subset_random.npy" \
        --enc_path "$C/ver3/runs/resnet18/p0.05/seed$s/k13_4_lab0_e50.pt" \
        --ssl_epochs 50 --ft_epochs 30 --ft_dir_suffix _lab0_enc5pct --out "$out" ) > "$U/runs/k13verify_1pct_K4_s$s.log" 2>&1
    rc=$?; log "K4 1% s$s 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
    grep -q "Reusing existing SSL encoder" "$U/runs/k13verify_1pct_K4_s$s.log" || { log "K4 1% s$s 인코더 재사용 확인 실패"; exit 1; }
  fi
  # S: wafixmatch CLI 는 cache/ver3/runs/resnet18/p0.01/seedN/ 에서 인코더·서브셋을 찾으므로 5% 것을 복사 (원본 유지)
  d1="$C/ver3/runs/resnet18/p0.01/seed$s"; d5="$C/ver3/runs/resnet18/p0.05/seed$s"
  mkdir -p "$d1"; [ -f "$d1/simclr_random_cut_e50.pt" ] || cp "$d5/simclr_random_cut_e50.pt" "$d1/"
  [ -f "$d1/ssl_subset_random.npy" ] || cp "$d5/ssl_subset_random.npy" "$d1/"
  if [ ! -f "$U/runs/resnet18/p0.01/seed$s/ver3_ssl50_ft30/metrics.json" ]; then
    log "S 1% s$s 시작 (5% 인코더 복사본)"
    ( cd "$U" && python -u "$HB/wafixmatch.py" run --method ver3 --frac 0.01 --seed $s --cache "$C" --runs runs ) > "$U/runs/k13verify_1pct_S_s$s.log" 2>&1
    rc=$?; log "S 1% s$s 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
    grep -qE "^ssl epoch=" "$U/runs/k13verify_1pct_S_s$s.log" && { log "S 1% s$s 가 SSL 을 다시 돌림 -> 중단"; exit 1; }
  fi
done
log "1% 실행 전부 완료"
