#!/usr/bin/env bash
# debate/y15: k13.4 + --hide_fail seed 0 SSL (--ssl_only) → 판정용 공통 FT → val 구간 분석. 로그에 test 줄 남기지 않음.
# y14_queue.sh 를 바탕으로 함. 02 C1: 모든 경로를 명시하고, 시작 전 입력 존재·산출물 부재, 끝난 뒤 SSL·FT 사후 확인.
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; WY="C:/Users/annan/umm_y15"; W6="C:/Users/annan/umm_m6"
OUT="$U/runs/y15"; Q="$U/runs/y15_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
D="$C/ver3/runs/resnet18/p0.05/seed0"; ENC="$D/y15_hidesynth_lab0_e50.pt"; SUB="$D/ssl_subset_random.npy"; DIES="$C/wm811k_shapes_dies.npy"
FULL="$OUT/y15_hidesynth_lab0_s0_full_eval.json"; FT="$OUT/y15_e_lab0_s0_eval.json"
LS="$U/runs/y15_ssl_s0.log"; LF="$U/runs/y15_e_s0.log"
ac_wait() { until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
  [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=; }
for f in "$ENC" "$ENC.ckpt" "$ENC.tmp" "$FULL" "$FT" "$LS" "$LF"; do [ -e "$f" ] && { log "이미 있음: $f -> 중단"; exit 1; }; done
for f in "$SUB" "$DIES"; do [ -f "$f" ] || { log "입력 없음: $f -> 중단"; exit 1; }; done
# 판정용 FT 코드 = K4 기준값을 만든 코드 (해시 고정, y14 와 같음)
H1=$(sha256sum "$W6/scripts/m6v_ft_only.py" | cut -c1-64); H2=$(sha256sum "$W6/scripts/eval_ver3_ft.py" | cut -c1-64)
[ "$H1" = "6948fa3036cd7cd32a2393fe00033ba8514e5e5831e2845d77f7cabd81f11c7d" ] && [ "$H2" = "219aee2a3850ef78881f78cf477584fa4447e178f8648c8e2933f029d1cacd11" ] \
  || { log "FT 코드 해시 불일치 -> 중단 ($H1 $H2)"; exit 1; }
# y15 SSL 코드 고정 (사전 검사 때와 같은 파일)
H3=$(sha256sum "$WY/scripts/run_k13_ssl.py" | cut -c1-64); H4=$(sha256sum "$WY/scripts/hidden_fail.py" | cut -c1-64)
[ "$H3" = "dee79e356a4eb1c8b2962e575442fd21db5f1b2f86d2ca996c380adbb558a9f6" ] && [ "$H4" = "32a19517c5baa957889090d2bae7e7ef7278dcfa28d683264e50b58cca185bad" ] \
  || { log "SSL 코드 해시 불일치 -> 중단 ($H3 $H4)"; exit 1; }
mkdir -p "$OUT"; log "코드 해시 확인 (FT 2개, SSL 2개)"
ac_wait; log "y15 SSL 시작"
( cd "$WY" && python -X utf8 -u scripts/run_k13_ssl.py --mode synth_hn --hide_fail --cache "$C" --dies "$DIES" \
    --runs "$U/runs" --seed 0 --label_seed 0 --ssl_subset "$SUB" --enc_path "$ENC" --batch_size 128 \
    --ssl_epochs 50 --ft_epochs 30 --ft_dir_suffix _y15_hidesynth_lab0 --out "$FULL" --ssl_only ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LS"
rc=${PIPESTATUS[0]}; log "y15 SSL 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
grep -q "hide_fail ON: weight=0.2 wafer_frac=0.5 min_hidden_chips=2" "$LS" || { log "hide_fail ON 기록 없음 -> 중단"; exit 1; }
grep -q "Phase 1 SSL" "$LS" || { log "새 SSL 기록 없음 (재사용?) -> 중단"; exit 1; }
grep -q -- "--- Resuming" "$LS" && log "재개 기록: $(grep -- '--- Resuming' "$LS")"
grep -q "ep 50/50" "$LS" || { log "SSL epoch 50 기록 없음 -> 중단"; exit 1; }
python -X utf8 -c "
import json,sys,os; d=json.load(open(r'$FULL',encoding='utf-8')); s=d['ssl_stats']; N=lambda v: os.path.normcase(os.path.normpath(v))
print('check full', d['hide_fail'], d['label_seed'], s['epoch'], s.get('hf_loss'), s.get('hf_rel'), s.get('hf_used'), s.get('hf_hidden_wafers'))
ok=d['hide_fail'] and d['ssl_only'] and d['label_seed']==0 and s['epoch']==50 and s.get('hf_used',0)>0 and N(d['enc_path'])==N(r'$ENC') and N(d['ssl_subset'])==N(r'$SUB')
sys.exit(0 if ok else 1)" >> "$Q" || { log "SSL 사후 확인 실패"; exit 1; }
[ -f "$ENC" ] && [ ! -e "$ENC.ckpt" ] || { log "인코더 파일 상태 이상 -> 중단"; exit 1; }
ac_wait; log "y15 판정용 FT 시작"
( cd "$W6" && python -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$DIES" --enc_path "$ENC" \
    --frac 0.05 --seed 0 --label_seed 0 --ft_epochs 90 --tag y15_e_lab0 --out "$FT" ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LF"
rc=${PIPESTATUS[0]}; log "y15 판정용 FT 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
grep -q "missing=2, unexpected=0" "$LF" || { log "로드 키 확인 실패"; exit 1; }
python -X utf8 -c "
import json,sys,os; d=json.load(open(r'$FT',encoding='utf-8')); e=[h['epoch'] for h in d['ft']['history']]; N=lambda v: os.path.normcase(os.path.normpath(v))
ok=d['n_labeled']==6919 and d['label_seed']==0 and e==list(range(1,91)) and N(d['enc_ckpt'])==N(r'$ENC')
print('check ft', d['n_labeled'], d['label_seed'], min(e), max(e), len(e)); sys.exit(0 if ok else 1)" >> "$Q" || { log "FT 사후 확인 실패"; exit 1; }
log "y15 val 구간 분석 시작"
python -X utf8 "$U/debate/y15/y15_val_breakdown.py" 2>&1 | grep -v -iE "test|tst|prepare" > "$U/runs/y15_val_breakdown.log"; log "val 구간 분석 끝 exit=${PIPESTATUS[0]}"
log "y15 전부 완료"
