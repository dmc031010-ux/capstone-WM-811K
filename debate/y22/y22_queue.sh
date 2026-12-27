#!/usr/bin/env bash
# debate/y22: K4 인코더 + --coarsen (G), 라벨 묶음 0·1·2 x seed 0·1·2, 9회. test 계산 없음. y20_queue.sh 를 옮겨 씀.
# 02 C1: 시작할 때마다 y22_precheck.py 를 통과해야 한다. 02 C2: 회차는 exit 0·로드 로그·사후 확인이 모두 끝난 뒤 .done 을 남긴다.
# RESUME=1: .done 이 있는 회차는 건너뛴다. .done 없이 로그만 있으면 (끊김) _r2 로그로 처음부터. _r2 도 있거나 .done 없는 JSON 이 있으면 중단.
RESUME=${RESUME:-0}
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; WY="C:/Users/annan/umm_y22"
PY="C:/Users/annan/AppData/Local/Programs/Python/Python311/python"
cd "$U" || exit 1; OUT="$U/runs/y22"; Q="$U/runs/y22_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
DIES="$C/wm811k_shapes_dies.npy"; R="$C/ver3/runs/resnet18/p0.05"
ac_wait() { until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
  [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=; }
enc() { echo "$R/seed$2/k13_4_lab0_e50.pt"; }
H1=$(sha256sum "$WY/scripts/m6v_ft_only.py" | cut -c1-64); H2=$(sha256sum "$WY/scripts/eval_ver3_ft.py" | cut -c1-64); H3=$(sha256sum "$WY/scripts/coarsen_aug.py" | cut -c1-64)
[ "$H1" = "436c09945b8a9b010116265f505c95559ef2247c457d8fd622641f52fb1a2092" ] && [ "$H2" = "ad16bb8dd80452673e44c6a35f639daf6d3bcd03113a8aa75b37db687d23e2f3" ] && [ "$H3" = "e7d4fdc768cde68efb32e6560245f08471d2f9d19bc124c622dcdd917b517498" ] \
  || { log "FT 코드 해시 불일치 -> 중단 ($H1 $H2 $H3)"; exit 1; }
for L in 0 1 2; do for S in 0 1 2; do for A in G; do
  [ -f "$(enc $A $S)" ] || { log "인코더 없음: $(enc $A $S) -> 중단"; exit 1; }
  if [ "$RESUME" != "1" ]; then for f in "$OUT/${A}_lab${L}_s${S}_eval.json" "$OUT/ver3ft_resnet18_${A}_lab${L}_s${S}_best.pt" "$U/runs/y22_${A}_lab${L}_s${S}.log"; do
    [ -e "$f" ] && { log "이미 있음: $f -> 중단"; exit 1; }; done; fi
done; done; done
grep -q '"all_ok": true' debate/y22/y22_precheck.json || { log "전체 사전 검사 미통과 -> 중단"; exit 1; }
PF="--resume"
"$PY" -X utf8 debate/y22/y22_precheck.py $PF > "debate/y22/y22_precheck${PF#--}.log" 2>&1 || { log "사전 검사 실패 -> 중단"; exit 1; }
mkdir -p "$OUT"; log "사전 검사 통과, 코드 해시·인코더·출력 확인 (작업 9개, RESUME=$RESUME)"

post() {  # $1=arm $2=L $3=seed
  "$PY" -X utf8 -c "
import json,sys,os; d=json.load(open(r'$OUT/${1}_lab${2}_s${3}_eval.json',encoding='utf-8')); f=d['ft']; e=[h['epoch'] for h in f['history']]; N=lambda v: os.path.normcase(os.path.normpath(v))
lr=[h.get('lr_end') for h in f['history']]; ref=[h['lr_end'] for h in json.load(open(r'$U/runs/y16/K4_wc_lab0_s${3}_eval.json',encoding='utf-8'))['ft']['history']]
ok=(d['n_labeled']==6919 and d['label_seed']==$2 and d['seed']==$3 and d['tag']=='${1}_lab${2}' and e==list(range(1,91)) and N(d['enc_ckpt'])==N(r'$(enc $1 $3)') and d['schedule']=='warmcos'
    and d['coarsen'] is True and f['coarsen']['n_used']>0 and f['coarsen']['n_drawn']==2520*256
    and d['no_test'] and not any(k.startswith('test') for k in f) and os.path.exists(f['last_path']) and os.path.exists(f['last_path'].replace('_last.pt','_best.pt')) and os.path.exists(f['val_probs_path']) and lr==ref)
print('check $1 lab$2 s$3', d['n_labeled'], d['label_seed'], d['seed'], len(e), 'lr==y16', lr==ref); sys.exit(0 if ok else 1)" >> "$Q" || { log "$1 lab$2 s$3 사후 확인 실패"; exit 1; }
}

for L in 0 1 2; do for S in 0 1 2; do for A in G; do
  FT="$OUT/${A}_lab${L}_s${S}_eval.json"; LF="$U/runs/y22_${A}_lab${L}_s${S}.log"
  DONE="$OUT/${A}_lab${L}_s${S}.done"
  [ -f "$DONE" ] && { log "$A lab$L s$S 이미 끝남 -> 건너뜀"; continue; }
  [ -e "$FT" ] && { log "$A lab$L s$S 완료 기록 없는 JSON -> 중단"; exit 1; }
  if [ -e "$LF" ]; then LF="${LF%.log}_r2.log"; [ -e "$LF" ] && { log "$A lab$L s$S 두 번 끊김 -> 중단"; exit 1; }; log "$A lab$L s$S 이전 실행 끊김 -> 새 로그로 처음부터"; fi
  ac_wait; log "$A lab$L s$S 시작"
  ( cd "$WY" && "$PY" -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$DIES" --enc_path "$(enc $A $S)" \
      --frac 0.05 --seed "$S" --label_seed "$L" --ft_epochs 90 --tag "${A}_lab${L}" --out "$FT" \
      --schedule warmcos --no_test --save_extra --coarsen ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LF"
  rc=${PIPESTATUS[0]}; log "$A lab$L s$S 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
  grep -q "missing=2, unexpected=0" "$LF" || { log "$A lab$L s$S 로드 키 확인 실패"; exit 1; }
  post $A $L $S
  echo "exit=0 load=ok post=ok $(date "+%m-%d %H:%M") log=$(basename "$LF")" > "$DONE"
done; done; done
log "y22 전부 완료"
