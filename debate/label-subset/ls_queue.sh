#!/usr/bin/env bash
# debate/label-subset: S·K4 기존 인코더, FT 만 (m6v_ft_only.py, 수정 없음), label_seed 1·2 × seed 0/1/2. 로그에 test 줄 남기지 않음.
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; W="C:/Users/annan/umm_m6"
OUT="$U/runs/label_subset"; mkdir -p "$OUT"
Q="$U/runs/label_subset_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
ac_wait() {
  until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
    [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=
}
# 사전 검사: 출력 없음 + manifest
for L in 1 2; do for arm in S_e K4_e; do for s in 0 1 2; do
  [ -e "$OUT/${arm}_lab${L}_s${s}_eval.json" ] && { log "출력이 이미 있음: ${arm}_lab${L}_s${s} -> 중단"; exit 1; }
done; done; done
python -X utf8 "$U/debate/label-subset/ls_precheck.py" "$OUT/inputs_manifest.json" >> "$Q" || { log "사전 검사 실패 -> 중단"; exit 1; }
for L in 1 2; do for arm in S_e K4_e; do for s in 0 1 2; do
  d="$C/ver3/runs/resnet18/p0.05/seed$s"
  [ "$arm" = S_e ] && enc="$d/simclr_random_cut_e50.pt" || enc="$d/k13_4_lab0_e50.pt"
  out="$OUT/${arm}_lab${L}_s${s}_eval.json"; lg="$U/runs/label_subset_${arm}_lab${L}_s$s.log"
  ac_wait; log "$arm L$L s$s 시작"
  ( cd "$W" && python -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
      --enc_path "$enc" --frac 0.05 --seed $s --label_seed $L --ft_epochs 90 --tag "${arm}_lab${L}" --out "$out" ) 2>&1 \
      | grep --line-buffered -v -iE "test|tst" > "$lg"
  rc=${PIPESTATUS[0]}; log "$arm L$L s$s 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
  grep -q "missing=2, unexpected=0" "$lg" || { log "$arm L$L s$s 로드 키 확인 실패"; exit 1; }
  python -X utf8 -c "
import json,sys,os; d=json.load(open(r'$out',encoding='utf-8')); e=[h['epoch'] for h in d['ft']['history']]
N=lambda v: os.path.normcase(os.path.normpath(v))
ok = d['n_labeled']==6919 and d['label_seed']==$L and e==list(range(1,91)) and N(d['enc_ckpt'])==N(r'$enc')
print('check', d['n_labeled'], d['label_seed'], min(e), max(e), len(e)); sys.exit(0 if ok else 1)" >> "$Q" || { log "$arm L$L s$s 사후 확인 실패"; exit 1; }
done; done; done
log "label-subset 전부 완료"
