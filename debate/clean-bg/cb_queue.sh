#!/usr/bin/env bash
# debate/clean-bg: KB (k13.4 + clean_bg) seed 0 SSL + 기존 경로 FT (참고) → 판정용 공통 FT. 로그에 test 줄 남기지 않음.
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; WB="C:/Users/annan/umm_cleanbg"; W6="C:/Users/annan/umm_m6"
OUT="$U/runs/clean_bg"; Q="$U/runs/clean_bg_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
D="$C/ver3/runs/resnet18/p0.05/seed0"; ENC="$D/k13_4_cleanbg_lab0_e50.pt"; ZP="$C/ver3/clean_bg/z_seed0_subset.npz"; SUB="$D/ssl_subset_random.npy"
FTD="$U/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30_cleanbg_lab0"; FULL="$OUT/k13_4_cleanbg_lab0_s0_full_eval.json"; FT="$OUT/KB_e_lab0_s0_eval.json"
ac_wait() { until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
  [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=; }
# 사전 확인
for f in "$ENC" "$ENC.ckpt" "$FULL" "$FT" "$FTD"; do [ -e "$f" ] && { log "이미 있음: $f -> 중단"; exit 1; }; done
for f in "$ZP" "$SUB"; do [ -f "$f" ] || { log "입력 없음: $f -> 중단"; exit 1; }; done
mkdir -p "$OUT"
ac_wait; log "KB SSL+기존FT 시작"
( cd "$WB" && python -X utf8 -u scripts/run_k13_ssl.py --mode synth_hn --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
    --runs "$U/runs" --seed 0 --label_seed 0 --ssl_subset "$SUB" --enc_path "$ENC" --clean_bg --clean_bg_z "$ZP" \
    --ssl_epochs 50 --ft_epochs 30 --ft_dir_suffix _cleanbg_lab0 --out "$FULL" ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$U/runs/clean_bg_KB_ssl_s0.log"
rc=${PIPESTATUS[0]}; log "KB SSL+기존FT 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
grep -q "clean_bg ON: .*eligible=22024/100000" "$U/runs/clean_bg_KB_ssl_s0.log" || { log "clean_bg ON 기록 없음 -> 중단"; exit 1; }
grep -q -- "--- Resuming" "$U/runs/clean_bg_KB_ssl_s0.log" && log "재개 기록: $(grep -- '--- Resuming' "$U/runs/clean_bg_KB_ssl_s0.log")"
grep -q "ep 50/50" "$U/runs/clean_bg_KB_ssl_s0.log" || { log "SSL epoch 50 기록 없음 -> 중단"; exit 1; }
python -X utf8 -c "
import json,sys; d=json.load(open(r'$FULL',encoding='utf-8')); s=d['ssl_stats']
r=s['clean_bg_shuffled']/s['clean_bg_seen']; print('check full', d['clean_bg'], d['label_seed'], s['epoch'], s['clean_bg_seen'], round(r,4))
sys.exit(0 if d['clean_bg'] and d['label_seed']==0 and s['epoch']==50 and 0.20<r<0.24 else 1)" >> "$Q" || { log "SSL 사후 확인 실패"; exit 1; }
ac_wait; log "KB 판정용 FT 시작"
( cd "$W6" && python -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" --enc_path "$ENC" \
    --frac 0.05 --seed 0 --label_seed 0 --ft_epochs 90 --tag KB_e_lab0 --out "$FT" ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$U/runs/clean_bg_KB_e_s0.log"
rc=${PIPESTATUS[0]}; log "KB 판정용 FT 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
grep -q "missing=2, unexpected=0" "$U/runs/clean_bg_KB_e_s0.log" || { log "로드 키 확인 실패"; exit 1; }
python -X utf8 -c "
import json,sys,os; d=json.load(open(r'$FT',encoding='utf-8')); e=[h['epoch'] for h in d['ft']['history']]; N=lambda v: os.path.normcase(os.path.normpath(v))
ok=d['n_labeled']==6919 and d['label_seed']==0 and e==list(range(1,91)) and N(d['enc_ckpt'])==N(r'$ENC')
print('check ft', d['n_labeled'], d['label_seed'], min(e), max(e), len(e)); sys.exit(0 if ok else 1)" >> "$Q" || { log "FT 사후 확인 실패"; exit 1; }
log "clean-bg 전부 완료"
