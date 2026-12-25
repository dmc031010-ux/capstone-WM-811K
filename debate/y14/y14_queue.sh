#!/usr/bin/env bash
# debate/y14: k13.4 + --die_sep seed 0 SSL → 판정용 공통 FT → val 구간 분석 → 배경 바꾸기 시험 (진단). 로그에 test 줄 남기지 않음.
# SSL_ONLY=1 (03 C2, 사용자 결정): SSL 뒤 frozen probe·기존 경로 FT 생략. 0 이면 y12 처럼 모두 실행.
SSL_ONLY=${SSL_ONLY:-1}
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; WY="C:/Users/annan/umm_y14"; W6="C:/Users/annan/umm_m6"
OUT="$U/runs/y14"; Q="$U/runs/y14_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
D="$C/ver3/runs/resnet18/p0.05/seed0"; ENC="$D/y14_diesep_lab0_e50.pt"; ZP="$C/ver3/clean_bg/z_seed0_subset.npz"; SUB="$D/ssl_subset_random.npy"
FTD="$U/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30_y14_diesep_lab0"; FULL="$OUT/y14_diesep_lab0_s0_full_eval.json"; FT="$OUT/y14_e_lab0_s0_eval.json"
LS="$U/runs/y14_ssl_s0.log"; LF="$U/runs/y14_e_s0.log"
ac_wait() { until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
  [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=; }
for f in "$ENC" "$ENC.ckpt" "$FULL" "$FT" "$FTD"; do [ -e "$f" ] && { log "이미 있음: $f -> 중단"; exit 1; }; done
for f in "$ZP" "$SUB"; do [ -f "$f" ] || { log "입력 없음: $f -> 중단"; exit 1; }; done
# 03 C1: 판정용 FT 코드 = K4 기준값을 만든 코드 (해시 고정)
H1=$(sha256sum "$W6/scripts/m6v_ft_only.py" | cut -c1-64); H2=$(sha256sum "$W6/scripts/eval_ver3_ft.py" | cut -c1-64)
[ "$H1" = "6948fa3036cd7cd32a2393fe00033ba8514e5e5831e2845d77f7cabd81f11c7d" ] && [ "$H2" = "219aee2a3850ef78881f78cf477584fa4447e178f8648c8e2933f029d1cacd11" ] \
  || { log "FT 코드 해시 불일치 -> 중단 ($H1 $H2)"; exit 1; }
mkdir -p "$OUT"; log "SSL_ONLY=$SSL_ONLY, FT 코드 해시 확인"
EXTRA=""; [ "$SSL_ONLY" = "1" ] && EXTRA="--ssl_only"
ac_wait; log "y14 SSL 시작"
( cd "$WY" && python -X utf8 -u scripts/run_k13_ssl.py --mode synth_hn --die_sep --die_sep_z "$ZP" --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
    --runs "$U/runs" --seed 0 --label_seed 0 --ssl_subset "$SUB" --enc_path "$ENC" \
    --ssl_epochs 50 --ft_epochs 30 --ft_dir_suffix _y14_diesep_lab0 --out "$FULL" $EXTRA ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LS"
rc=${PIPESTATUS[0]}; log "y14 SSL 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
grep -q "die_sep ON: .*z>3 in subset=22024/100000" "$LS" || { log "die_sep ON 기록 없음 -> 중단"; exit 1; }
grep -q -- "--- Resuming" "$LS" && log "재개 기록: $(grep -- '--- Resuming' "$LS")"
grep -q "ep 50/50" "$LS" || { log "SSL epoch 50 기록 없음 -> 중단"; exit 1; }
python -X utf8 -c "
import json,sys; d=json.load(open(r'$FULL',encoding='utf-8')); s=d['ssl_stats']
print('check full', d['die_sep'], d['label_seed'], s['epoch'], s.get('die_sep_loss'), s.get('die_sep_used'), s.get('die_sep_excluded_z'))
sys.exit(0 if d['die_sep'] and d['label_seed']==0 and s['epoch']==50 else 1)" >> "$Q" || { log "SSL 사후 확인 실패"; exit 1; }
ac_wait; log "y14 판정용 FT 시작"
( cd "$W6" && python -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" --enc_path "$ENC" \
    --frac 0.05 --seed 0 --label_seed 0 --ft_epochs 90 --tag y14_e_lab0 --out "$FT" ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LF"
rc=${PIPESTATUS[0]}; log "y14 판정용 FT 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
grep -q "missing=2, unexpected=0" "$LF" || { log "로드 키 확인 실패"; exit 1; }
python -X utf8 -c "
import json,sys,os; d=json.load(open(r'$FT',encoding='utf-8')); e=[h['epoch'] for h in d['ft']['history']]; N=lambda v: os.path.normcase(os.path.normpath(v))
ok=d['n_labeled']==6919 and d['label_seed']==0 and e==list(range(1,91)) and N(d['enc_ckpt'])==N(r'$ENC')
print('check ft', d['n_labeled'], d['label_seed'], min(e), max(e), len(e)); sys.exit(0 if ok else 1)" >> "$Q" || { log "FT 사후 확인 실패"; exit 1; }
log "y14 val 구간 분석 시작"
python -X utf8 "$U/debate/y14/y14_val_breakdown.py" 2>&1 | grep -v -iE "test|tst|prepare" > "$U/runs/y14_val_breakdown.log"; log "val 구간 분석 끝 exit=${PIPESTATUS[0]}"
log "y14 배경 바꾸기 시험 시작"
python -X utf8 "$U/debate/y14/bg2_y14.py" 2>&1 | grep -v -iE "test|tst|prepare" > "$U/runs/y14_bg2.log"; log "배경 시험 끝 exit=${PIPESTATUS[0]}"
log "y14 전부 완료"
