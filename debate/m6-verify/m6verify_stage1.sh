#!/usr/bin/env bash
# debate/m6-verify 단계 0~1: S_e·K4_e (기존 인코더, run_ver3_ft_one FT만) → M6 × seed 0/1/2. 라벨 = labeled_subset(0.05, 0).
# 코드는 worktree umm_m6 (cf81fb0 + label_seed/ssl_subset/history/hn_view_fixed/m6v_ft_only). 로그에는 test 가 들어간 줄을 남기지 않음.
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; W="C:/Users/annan/umm_m6"
OUT="$U/runs/m6verify"; mkdir -p "$OUT"
Q="$U/runs/m6verify_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
ac_wait() {  # 충전기 연결될 때까지 대기
  until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
    [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=
}
run_filtered() {  # $1 = log, 나머지 = 명령. test 포함 줄 제거
  local lg="$1"; shift
  ( cd "$W" && "$@" ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$lg"
  return ${PIPESTATUS[0]}
}

# ---- 단계 0: S_e, K4_e ----
for arm in S_e K4_e; do
  for s in 0 1 2; do
    d="$C/ver3/runs/resnet18/p0.05/seed$s"
    [ "$arm" = S_e ] && enc="$d/simclr_random_cut_e50.pt" || enc="$d/k13_4_lab0_e50.pt"
    out="$OUT/${arm}_lab0_s${s}_eval.json"; lg="$U/runs/m6verify_${arm}_s$s.log"
    [ -f "$enc" ] || { log "$arm s$s 인코더 없음 -> 중단"; exit 1; }
    if [ -f "$out" ]; then log "$arm s$s 이미 있음, 건너뜀"; continue; fi
    ac_wait; log "$arm s$s 시작"
    run_filtered "$lg" python -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
      --enc_path "$enc" --seed $s --label_seed 0 --ft_epochs 90 --tag "${arm}_lab0" --out "$out"
    rc=$?; log "$arm s$s 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
    python -X utf8 -c "
import json,sys; d=json.load(open(r'$out',encoding='utf-8')); e=[h['epoch'] for h in d['ft']['history']]
ok = d['n_labeled']==6919 and d['label_seed']==0 and e==list(range(1,91)) and d['enc_ckpt']==r'$enc'
print('check', d['n_labeled'], d['label_seed'], min(e), max(e), len(e)); sys.exit(0 if ok else 1)" >> "$Q" || { log "$arm s$s 사후 확인 실패"; exit 1; }
  done
done

# ---- 단계 1: M6 ----
for s in 0 1 2; do
  d="$C/ver3/runs/resnet18/p0.05/seed$s"; sub="$d/ssl_subset_random.npy"
  enc="$d/m6_lab0_resnet18_e50.pt"; ck="${enc%.pt}.ckpt"
  out="$OUT/m6_lab0_s${s}_eval.json"; lg="$U/runs/m6verify_M6_s$s.log"
  [ -f "$sub" ] || { log "M6 s$s ssl_subset 없음 -> 중단"; exit 1; }
  if [ -f "$out" ]; then log "M6 s$s 이미 있음, 건너뜀"; continue; fi
  [ -f "$enc" ] && { log "M6 s$s 인코더가 이미 있음 -> 중단"; exit 1; }
  if [ -f "$ck" ]; then log "M6 s$s .ckpt 있음 (재개됨) $(ls -l --time-style=+%m-%d_%H:%M "$ck" | awk '{print $6}')"; fi
  [ -f "$lg" ] && mv "$lg" "${lg%.log}_interrupted_$(date +%m%d%H%M).log"
  ac_wait; log "M6 s$s 시작"
  run_filtered "$lg" python -X utf8 -u scripts/run_hybrid_ssl.py --mode h1 --backbone resnet18 --def_mode k13_6 \
    --hn_mode linear_sym --hn_prob 0.8 --no_cmv --lam_vicreg 1 --lam_twin 1 --lam_loc 0 --lam_cls 0 --bg_noise_max 0.04 \
    --batch_size 128 --ssl_epochs 50 --ft_epochs 90 --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
    --seed $s --label_seed 0 --ssl_subset "$sub" --tag m6_lab0 --out "$out"
  rc=$?; log "M6 s$s 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
  grep -q -- "--- Resuming" "$lg" && log "M6 s$s 로그에 재개 기록: $(grep -- '--- Resuming' "$lg")"
  grep -q "B_pair=128, steps=390" "$lg" || { log "M6 s$s 배치/step 확인 실패"; exit 1; }
  python -X utf8 -c "
import json,sys; d=json.load(open(r'$out',encoding='utf-8')); e=[h['epoch'] for h in d['ver3_ft']['history']]
exp=dict(n_labeled=6919,label_seed=0,ssl_subset=r'$sub',ssl_epochs=50,ft_epochs=90,def_mode='k13_6',hn_mode='linear_sym',
 nested_hn=False,hn_view_fixed=False,count_match_hn=False,cross_twin=False,use_cmv=False,lam_vicreg=1.0,lam_twin=1.0,lam_loc=0.0,lam_cls=0.0,
 bg_noise_max=0.04,hn_prob=0.8,enc_ckpt=r'$enc')
import os; N=lambda v: os.path.normcase(os.path.normpath(v)) if isinstance(v,str) and (':' in v) else v
bad={k:d.get(k) for k,v in exp.items() if N(d.get(k))!=N(v)}
print('check', 'bad=',bad, 'ep', min(e), max(e), len(e)); sys.exit(0 if not bad and e==list(range(1,91)) else 1)" >> "$Q" || { log "M6 s$s 사후 확인 실패"; exit 1; }
done
log "단계 1 전부 완료"
