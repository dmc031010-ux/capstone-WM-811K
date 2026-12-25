#!/usr/bin/env bash
# debate/y13: HF seed 0 SSL (+val 진단) → 판정용 공통 FT → 앙상블 (val). 로그에 test 줄 남기지 않음.
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; WH="C:/Users/annan/umm_hf"; W6="C:/Users/annan/umm_m6"
OUT="$U/runs/y13"; Q="$U/runs/y13_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
D="$C/ver3/runs/resnet18/p0.05/seed0"; ENC="$D/y13_hf_lab0_e50.pt"; FULLPT="$D/y13_hf_lab0_e50_full.pt"; SUB="$D/ssl_subset_random.npy"
SSLJ="$OUT/y13_hf_lab0_s0_ssl.json"; FT="$OUT/y13_HF_e_lab0_s0_eval.json"; ENS="$OUT/y13_ensemble_val.json"
LS="$U/runs/y13_HF_ssl_s0.log"; LF="$U/runs/y13_HF_e_s0.log"
ac_wait() { until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
  [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=; }
for f in "$ENC" "$ENC.ckpt" "$FULLPT" "$SSLJ" "$FT" "$ENS"; do [ -e "$f" ] && { log "이미 있음: $f -> 중단"; exit 1; }; done
for f in "$SUB" "$C/wm811k_shapes_dies.npy"; do [ -f "$f" ] || { log "입력 없음: $f -> 중단"; exit 1; }; done
mkdir -p "$OUT"
ac_wait; log "y13 SSL 시작"
( cd "$WH" && python -X utf8 -u scripts/hidden_fail.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" --ssl_subset "$SUB" \
    --enc_path "$ENC" --seed 0 --out "$SSLJ" ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LS"
rc=${PIPESTATUS[0]}; log "y13 SSL 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
grep -q -- "--- Resuming" "$LS" && log "재개 기록: $(grep -- '--- Resuming' "$LS")"
grep -q "ep 50/50" "$LS" || { log "SSL epoch 50 기록 없음 -> 중단"; exit 1; }
python -X utf8 -c "
import json,sys; d=json.load(open(r'$SSLJ',encoding='utf-8')); s=d['ssl_last']
print('check ssl', s['epoch'], s['loss'], s['rel'], s['keep_frac'], 'resumed', d['resumed_from'], 'hist', len(d['ssl_history']))
sys.exit(0 if s['epoch']==50 and s['rel']<0 and len(d['ssl_history'])==50 else 1)" >> "$Q" || { log "SSL 사후 확인 실패"; exit 1; }
ac_wait; log "y13 판정용 FT 시작"
( cd "$W6" && python -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" --enc_path "$ENC" \
    --frac 0.05 --seed 0 --label_seed 0 --ft_epochs 90 --tag y13_HF_e_lab0 --out "$FT" ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LF"
rc=${PIPESTATUS[0]}; log "y13 판정용 FT 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
grep -q "missing=2, unexpected=0" "$LF" || { log "로드 키 확인 실패"; exit 1; }
python -X utf8 -c "
import json,sys,os; d=json.load(open(r'$FT',encoding='utf-8')); e=[h['epoch'] for h in d['ft']['history']]; N=lambda v: os.path.normcase(os.path.normpath(v))
ok=d['n_labeled']==6919 and d['label_seed']==0 and e==list(range(1,91)) and N(d['enc_ckpt'])==N(r'$ENC')
print('check ft', d['n_labeled'], d['label_seed'], min(e), max(e), len(e)); sys.exit(0 if ok else 1)" >> "$Q" || { log "FT 사후 확인 실패"; exit 1; }
log "y13 앙상블 (val) 시작"
python -X utf8 "$U/debate/y13/y13_ensemble.py" 2>&1 | grep -v -iE "test|tst|prepare" > "$U/runs/y13_ensemble.log"
rc=${PIPESTATUS[0]}; log "y13 앙상블 끝 exit=$rc"
log "y13 전부 완료"
