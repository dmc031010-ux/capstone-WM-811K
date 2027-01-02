#!/usr/bin/env bash
# debate/y23: SA = SimCLR 인코더 + --sample_pow 0.5, 라벨 묶음 0·1·2 x seed 0·1·2, 9회. test 계산 없음. y21_queue.sh 를 옮겨 씀. FT 코드는 umm_y21 그대로.
# 02 C1: 시작할 때마다 y23_precheck.py 를 통과해야 한다. 02 C2: 회차는 exit 0·로드 로그·사후 확인이 모두 끝난 뒤 .done 을 남긴다.
# RESUME=1: .done 이 있는 회차는 건너뛴다. .done 없이 로그만 있으면 (끊김) _r2 로그로 처음부터. _r2 도 있거나 .done 없는 JSON 이 있으면 중단.
RESUME=${RESUME:-0}
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; WY="C:/Users/annan/umm_y21"
PY="C:/Users/annan/AppData/Local/Programs/Python/Python311/python"
cd "$U" || exit 1; OUT="$U/runs/y23"; Q="$U/runs/y23_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
DIES="$C/wm811k_shapes_dies.npy"; R="$C/ver3/runs/resnet18/p0.05"
ac_wait() { until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
  [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=; }
enc() { echo "$R/seed$2/simclr_random_cut_e50.pt"; }
opt() { echo "--sample_pow 0.5"; }
H1=$(sha256sum "$WY/scripts/m6v_ft_only.py" | cut -c1-64); H2=$(sha256sum "$WY/scripts/eval_ver3_ft.py" | cut -c1-64); H3=$(sha256sum "$WY/scripts/shrink_aug.py" | cut -c1-64)
[ "$H1" = "3ca658be26d4d7f48d55d6aaeff1d2b92fb9dfe480743ac7deaa470bfbf230a8" ] && [ "$H2" = "a86dc10529d293392b6833f914586dd56a284b3ac02b4bf9a0b25d364f45c6cc" ] && [ "$H3" = "08427c8d533ce8060be4c8105f3ac80351af32fa2e3c4ea4e845bff7cb161d6b" ] \
  || { log "FT 코드 해시 불일치 -> 중단 ($H1 $H2 $H3)"; exit 1; }
for L in 0 1 2; do for S in 0 1 2; do for A in SA; do
  [ -f "$(enc $A $S)" ] || { log "인코더 없음: $(enc $A $S) -> 중단"; exit 1; }
  if [ "$RESUME" != "1" ]; then for f in "$OUT/${A}_lab${L}_s${S}_eval.json" "$OUT/ver3ft_resnet18_${A}_lab${L}_s${S}_best.pt" "$U/runs/y23_${A}_lab${L}_s${S}.log"; do
    [ -e "$f" ] && { log "이미 있음: $f -> 중단"; exit 1; }; done; fi
done; done; done
grep -q '"all_ok": true' debate/y23/y23_precheck.json || { log "전체 사전 검사 미통과 -> 중단"; exit 1; }
PF="--resume"
"$PY" -X utf8 debate/y23/y23_precheck.py $PF > "debate/y23/y23_precheck${PF#--}.log" 2>&1 || { log "사전 검사 실패 -> 중단"; exit 1; }
mkdir -p "$OUT"; log "사전 검사 통과, 코드 해시·인코더·출력 확인 (작업 9개, RESUME=$RESUME)"

post() {  # $1=arm $2=L $3=seed
  "$PY" -X utf8 -c "
import json,sys,os; d=json.load(open(r'$OUT/${1}_lab${2}_s${3}_eval.json',encoding='utf-8')); f=d['ft']; e=[h['epoch'] for h in f['history']]; N=lambda v: os.path.normcase(os.path.normpath(v))
lr=[h.get('lr_end') for h in f['history']]; ref=[h['lr_end'] for h in json.load(open(r'$U/runs/y16/K4_wc_lab0_s${3}_eval.json',encoding='utf-8'))['ft']['history']]
ok=(d['n_labeled']==6919 and d['label_seed']==$2 and d['seed']==$3 and d['tag']=='${1}_lab${2}' and e==list(range(1,91)) and N(d['enc_ckpt'])==N(r'$(enc $1 $3)') and d['schedule']=='warmcos'
    and d['sample_pow']==0.5 and f['sample_pow']==0.5 and not d['shrink'] and f['shrink'] is None
    and d['no_test'] and not any(k.startswith('test') for k in f) and os.path.exists(f['last_path']) and os.path.exists(f['last_path'].replace('_last.pt','_best.pt')) and os.path.exists(f['val_probs_path']) and lr==ref)
print('check $1 lab$2 s$3', d['n_labeled'], d['label_seed'], d['seed'], len(e), 'lr==y16', lr==ref); sys.exit(0 if ok else 1)" >> "$Q" || { log "$1 lab$2 s$3 사후 확인 실패"; exit 1; }
}

# >>> prep
prep() {  # 02 C4: 끊긴 회차 처리. 남은 산출물은 지우지 않고 interrupted/ 로 옮기고 _r2 로그로 처음부터. 실패로 끝난 회차와 두 번 끊긴 회차는 중단.
  # 02 C1: 종료 코드 130·137·143 (외부 중단 신호) 은 끊김, 그 밖의 0 아닌 코드와 확인 실패는 실패로 본다.
  grep -E "$A lab$L s$S (사후 확인 실패|로드 키 확인 실패|실행 조건 불일치|끝 exit=[1-9])" "$Q" | grep -qvE "끝 exit=(130|137|143)$" && { log "$A lab$L s$S 끊김이 아니라 실패 기록 있음 -> 중단"; exit 1; }
  if [ -e "$LF" ]; then
    LF="${LF%.log}_r2.log"; [ -e "$LF" ] && { log "$A lab$L s$S 두 번 끊김 -> 중단"; exit 1; }
    for f in "$FT" "$OUT/ver3ft_resnet18_${A}_lab${L}_s${S}_"*; do [ -e "$f" ] && { mkdir -p "$OUT/interrupted"; mv -n "$f" "$OUT/interrupted/"; [ -e "$f" ] && { log "보존 이동 실패: $f -> 중단"; exit 1; }; log "보존: interrupted/$(basename "$f")"; }; done
    log "$A lab$L s$S 이전 실행 끊김 -> 새 로그로 처음부터"
  elif [ -e "$FT" ]; then log "$A lab$L s$S 로그 없는 JSON -> 중단"; exit 1; fi
}
# <<< prep

# >>> cond
cond() {  # 02 C2: 실제 실행 로그의 조건 줄 (배치, lr, wd, power, shrink, 증강, dtype) 이 대응 y21-A 와 같은지. $1 = SA 로그
  local k="$U/runs/y21_A_lab${L}_s${S}_r2.log"; [ -e "$k" ] || k="$U/runs/y21_A_lab${L}_s${S}.log"
  local x y; x=$(grep -F "=== [ver3-FT:" "$1" | sed 's/^=== \[[^]]*\] //'); y=$(grep -F "=== [ver3-FT:" "$k" | sed 's/^=== \[[^]]*\] //'); [ -n "$x" ] && [ "$x" = "$y" ]
}
# <<< cond

for L in 0 1 2; do for S in 0 1 2; do for A in SA; do
  FT="$OUT/${A}_lab${L}_s${S}_eval.json"; LF="$U/runs/y23_${A}_lab${L}_s${S}.log"
  DONE="$OUT/${A}_lab${L}_s${S}.done"
  [ -f "$DONE" ] && { log "$A lab$L s$S 이미 끝남 -> 건너뜀"; continue; }
  prep
  ac_wait; "$PY" -c "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)" || { log "CUDA 사용 불가 -> 중단"; exit 1; }
  log "$A lab$L s$S 시작"
  ( cd "$WY" && "$PY" -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$DIES" --enc_path "$(enc $A $S)" \
      --frac 0.05 --seed "$S" --label_seed "$L" --ft_epochs 90 --tag "${A}_lab${L}" --out "$FT" \
      --schedule warmcos --no_test --save_extra $(opt $A) ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LF"
  rc=${PIPESTATUS[0]}; log "$A lab$L s$S 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
  grep -q "missing=2, unexpected=0" "$LF" || { log "$A lab$L s$S 로드 키 확인 실패"; exit 1; }
  cond "$LF" || { log "$A lab$L s$S 실행 조건 불일치 (y21-A 와 다름)"; exit 1; }
  post $A $L $S
  echo "exit=0 load=ok post=ok $(date "+%m-%d %H:%M") log=$(basename "$LF")" > "$DONE"
done; done; done
log "y23 전부 완료"
