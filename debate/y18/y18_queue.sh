#!/usr/bin/env bash
# debate/y18: K4 + 웨이퍼 숫자 MLP, warmcos 공통 FT. A s0-2 → 판정 (--gate) → 통과면 B s0-2. test 계산 없음, 로그에 test 줄 없음.
# SMOKE=1 (02 C5): 실제 CLI 로 A·B 를 1 epoch 씩 임시 폴더에 돌리고 끝 (runs/y18 에 쓰지 않음).
# y17_queue.sh 바탕: 코드 해시·입력·출력 부재 확인, 작업마다 충전기 대기, exit code, 사후 확인.
SMOKE=${SMOKE:-0}
# 재개 (05 기록): A_SEEDS = 이번에 돌릴 A seed (기본 0 1 2), R2 = 로그 이름에 _r2 를 붙일 "arm seed" 목록 (끊긴 로그를 지우지 않음)
A_SEEDS=${A_SEEDS:-"0 1 2"}; R2=${R2:-""}
logname() { case " $R2 " in *" $1$2 "*) echo "$U/runs/y18_${1}_s${2}_r2.log";; *) echo "$U/runs/y18_${1}_s${2}.log";; esac; }
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; R="$C/ver3/runs/resnet18/p0.05"; WY="C:/Users/annan/umm_y18"
PY="C:/Users/annan/AppData/Local/Programs/Python/Python311/python"; DIES="$C/wm811k_shapes_dies.npy"; SIGF="$U/runs/y18/sig7_lab0_p0.05.npz"
if [ "$SMOKE" = "1" ]; then OUT="${SMOKE_DIR:?}"; Q="$OUT/smoke_queue.log"; EP=1; else OUT="$U/runs/y18"; Q="$U/runs/y18_queue.log"; EP=90; fi
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
ac_wait() { until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
  [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=; }
hchk() { [ "$(sha256sum "$1" | cut -c1-64)" = "$2" ] || { log "해시 불일치: $1 -> 중단"; exit 1; }; }
mkdir -p "$OUT"
hchk "$WY/scripts/eval_ver3_ft.py" 6a443f3c6b9d5385efca967688a6a09624382044bf2a5ad83c906c4a819f8e95
hchk "$WY/scripts/m6v_ft_only.py" a4794849c795f669224b01f5e10c072b7f1bf397e568e48629dcc6066480249e
hchk "$U/debate/y18/y18_sig.py" d750f1d353af351609853321ebc69085e5e4d3dec89abb4f09ae21872cae83d3
hchk "$SIGF" 78b2bc0ec24d61f21be511d5d6bb22bbd2a0fba3a1a84b84418b32334015f068
SIGSHA=78b2bc0ec24d61f21be511d5d6bb22bbd2a0fba3a1a84b84418b32334015f068
for s in 0 1 2; do
  for f in "$R/seed$s/k13_4_lab0_e50.pt" "$U/runs/y16/K4_wc_lab0_s${s}_eval.json"; do [ -f "$f" ] || { log "입력 없음: $f -> 중단"; exit 1; }; done
  for a in A B; do
    [ "$a" = "A" ] && case " $A_SEEDS " in *" $s "*) ;; *) [ -f "$OUT/A_wc_lab0_s${s}_eval.json" ] || { log "A s$s 결과 없음 (건너뛸 수 없음) -> 중단"; exit 1; }; continue;; esac
    for f in "$OUT/${a}_wc_lab0_s${s}_eval.json" "$(logname $a $s)"; do
    [ "$SMOKE" = "1" ] && f="${f/$U\/runs\/y18_/$OUT/log_}"; [ -e "$f" ] && { log "이미 있음: $f -> 중단"; exit 1; }; done; done
done
log "해시 (코드 2·숫자 스크립트·숫자 파일)·입력·출력 부재 확인 SMOKE=$SMOKE EP=$EP A_SEEDS=$A_SEEDS R2=$R2"

ft() {  # $1=arm $2=seed
  local A=$1 S=$2 E="$R/seed$2/k13_4_lab0_e50.pt" ZC="" ZJ="[]"
  [ "$A" = "B" ] && { ZC="--sig_zero_cols 0,1,2,4,5"; ZJ="[0,1,2,4,5]"; }
  local FT="$OUT/${A}_wc_lab0_s${S}_eval.json" LF="$(logname $A $S)"; [ "$SMOKE" = "1" ] && LF="$OUT/log_${A}_s${S}.log"
  ac_wait; log "$A s$S FT 시작"
  ( cd "$WY" && "$PY" -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$DIES" --enc_path "$E" --frac 0.05 --seed "$S" --label_seed 0 \
      --ft_epochs $EP --tag "y18${A}_wc_lab0" --out "$FT" --schedule warmcos --no_test --save_extra \
      --sig_feats "$SIGF" --sig_cols 0,1,2,3,4,5,6 $ZC ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LF"
  local rc=${PIPESTATUS[0]}; log "$A s$S 끝 exit=$rc"; [ $rc -ne 0 ] && { log "$A s$S 로그 끝: $(tail -3 "$LF" | tr '\n' ' ')"; exit 1; }
  grep -q "missing=2, unexpected=0" "$LF" || { log "$A s$S 로드 키 확인 실패"; exit 1; }
  grep -q "sig MLP on: k=7 hidden=32" "$LF" || { log "$A s$S sig MLP 기록 없음"; exit 1; }
  "$PY" -X utf8 -c "
import json,sys,os; d=json.load(open(r'$FT',encoding='utf-8')); f=d['ft']; e=[h['epoch'] for h in f['history']]; N=lambda v: os.path.normcase(os.path.normpath(v))
lr=[h.get('lr_end') for h in f['history']]; g=d['sig']; EP=$EP
k4=[h['lr_end'] for h in json.load(open(r'$U/runs/y16/K4_wc_lab0_s${S}_eval.json',encoding='utf-8'))['ft']['history']]
ok=(d['n_labeled']==6919 and d['label_seed']==0 and d['seed']==$S and e==list(range(1,EP+1)) and N(d['enc_ckpt'])==N(r'$E') and d['schedule']=='warmcos'
    and d['no_test'] and not any(k.startswith('test') for k in f) and os.path.exists(f['last_path']) and os.path.exists(f['val_probs_path'])
    and None not in lr and (EP!=90 or lr==k4) and g['sig_cols']==[0,1,2,3,4,5,6] and g['sig_zero_cols']==$ZJ and g['sig_sha256']=='$SIGSHA'
    and g['sig_init_seed']==1000+$S and f['sig']['mlp_params']==553
    and os.path.exists(f['last_path'].replace('_last.pt','_last_sigmlp.pt')) and os.path.exists(f['last_path'].replace('_last.pt','_best_sigmlp.pt')))
print('check $A s$S', d['n_labeled'], d['seed'], len(e), 'zero', g['sig_zero_cols'], 'lr==K4' if lr==k4[:len(lr)] else 'lr!=K4', 'best', f['best_epoch'])
sys.exit(0 if ok else 1)" >> "$Q" || { log "$A s$S 사후 확인 실패"; exit 1; }
}

for s in $A_SEEDS; do ft A $s; done
if [ "$SMOKE" = "1" ]; then for s in 0; do ft B $s; done; log "SMOKE 끝"; exit 0; fi
"$PY" -X utf8 "$U/debate/y18/y18_verdict.py" --gate >> "$Q" 2>&1; g=$?
if [ $g -eq 0 ]; then log "A 판정 통과 -> B 실행"; for s in 0 1 2; do ft B $s; done
elif [ $g -eq 3 ]; then log "A 판정 미달 -> B 생략"
else log "판정 입력 이상 (exit $g) -> 중단"; exit 1; fi
log "y18 전부 완료"
