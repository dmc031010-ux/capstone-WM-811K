#!/usr/bin/env bash
# debate/y16: warmcos 공통 FT 7회 (K4 s0-2, S s0-2, y14 s0), label_seed 0, 90 epoch, --no_test --save_extra. test 계산 없음.
# y14_queue.sh 바탕. 02 C1: 작업 디렉터리·인자·코드 해시 명시, 실행 전 출력 부재·인코더 존재, 실행 뒤 사후 확인.
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; WY="C:/Users/annan/umm_y16"
OUT="$U/runs/y16"; Q="$U/runs/y16_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
DIES="$C/wm811k_shapes_dies.npy"; R="$C/ver3/runs/resnet18/p0.05"
ac_wait() { until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
  [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=; }
# arm seed encoder (기존 const JSON 의 enc_ckpt 와 같음)
JOBS=("K4 0 $R/seed0/k13_4_lab0_e50.pt" "K4 1 $R/seed1/k13_4_lab0_e50.pt" "K4 2 $R/seed2/k13_4_lab0_e50.pt"
      "S 0 $R/seed0/simclr_random_cut_e50.pt" "S 1 $R/seed1/simclr_random_cut_e50.pt" "S 2 $R/seed2/simclr_random_cut_e50.pt"
      "y14 0 $R/seed0/y14_diesep_lab0_e50.pt")
H1=$(sha256sum "$WY/scripts/m6v_ft_only.py" | cut -c1-64); H2=$(sha256sum "$WY/scripts/eval_ver3_ft.py" | cut -c1-64)
[ "$H1" = "b4efe8d4de03c221d8d5df19d69845d6b30292607a9a4587d6d14112c43b11eb" ] && [ "$H2" = "ca4b69468996031574f32e40333abd525247f36cf279bd829b7616093fa3a4bd" ] \
  || { log "y16 FT 코드 해시 불일치 -> 중단 ($H1 $H2)"; exit 1; }
for j in "${JOBS[@]}"; do set -- $j; A=$1; S=$2; E=$3
  [ -f "$E" ] || { log "인코더 없음: $E -> 중단"; exit 1; }
  for f in "$OUT/${A}_wc_lab0_s${S}_eval.json" "$U/runs/y16_${A}_s${S}.log"; do [ -e "$f" ] && { log "이미 있음: $f -> 중단"; exit 1; }; done
done
mkdir -p "$OUT"; log "코드 해시·인코더·출력 부재 확인 (작업 7개)"
for j in "${JOBS[@]}"; do set -- $j; A=$1; S=$2; E=$3
  FT="$OUT/${A}_wc_lab0_s${S}_eval.json"; LF="$U/runs/y16_${A}_s${S}.log"
  ac_wait; log "$A s$S warmcos FT 시작"
  ( cd "$WY" && python -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$DIES" --enc_path "$E" \
      --frac 0.05 --seed "$S" --label_seed 0 --ft_epochs 90 --tag "${A}_wc_lab0" --out "$FT" \
      --schedule warmcos --no_test --save_extra ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LF"
  rc=${PIPESTATUS[0]}; log "$A s$S 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
  grep -q "missing=2, unexpected=0" "$LF" || { log "$A s$S 로드 키 확인 실패"; exit 1; }
  python -X utf8 -c "
import json,sys,os; d=json.load(open(r'$FT',encoding='utf-8')); f=d['ft']; e=[h['epoch'] for h in f['history']]; N=lambda v: os.path.normcase(os.path.normpath(v))
lr=[h.get('lr_end') for h in f['history']]
ok=(d['n_labeled']==6919 and d['label_seed']==0 and d['seed']==$S and e==list(range(1,91)) and N(d['enc_ckpt'])==N(r'$E') and d['schedule']=='warmcos'
    and d['no_test'] and not any(k.startswith('test') for k in f) and os.path.exists(f['last_path']) and os.path.exists(f['val_probs_path']) and None not in lr)
print('check $A s$S', d['n_labeled'], d['label_seed'], d['seed'], len(e), 'lr ep1/5/6/45/90', [round(lr[i],7) for i in (0,4,5,44,89)]); sys.exit(0 if ok else 1)" >> "$Q" \
    || { log "$A s$S 사후 확인 실패"; exit 1; }
done
log "y16 전부 완료"
