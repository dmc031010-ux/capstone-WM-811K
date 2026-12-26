#!/usr/bin/env bash
# debate/y17: y14 (--die_sep) seed 1, 2. z 생성 → SSL (umm_y14, --ssl_only --dies "") → warmcos FT (umm_y16, --no_test). test 계산 없음, 로그에 test 줄 없음.
# y14_queue.sh / y16_queue.sh 바탕. 03: C1 --dies "", C3 재개 감지 시 중단, C4 z 제외 마스크 기록.
U="C:/Users/annan/OneDrive/바탕 화면/umm"; C="C:/Users/annan/wafer_cache"; R="$C/ver3/runs/resnet18/p0.05"
WY14="C:/Users/annan/umm_y14"; WY16="C:/Users/annan/umm_y16"; WCB="C:/Users/annan/umm_cleanbg"
OUT="$U/runs/y17"; Q="$U/runs/y17_queue.log"; log() { echo "[$(date '+%m-%d %H:%M')] $*" >> "$Q"; }
DIES="$C/wm811k_shapes_dies.npy"
ac_wait() { until powershell -NoProfile -c "Add-Type -AssemblyName System.Windows.Forms; if([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'){exit 0}else{exit 1}"; do
  [ -z "$WARNED" ] && { log "충전기 미연결 -> 대기"; WARNED=1; }; sleep 60; done; WARNED=; }
hchk() { [ "$(sha256sum "$1" | cut -c1-64)" = "$2" ] || { log "코드 해시 불일치: $1 -> 중단"; exit 1; }; }
hchk "$WY14/scripts/run_k13_ssl.py" b4d712a6991ef1643dab165abae8ce44feb12bb19421c34df210e35229d6f976
hchk "$WY16/scripts/m6v_ft_only.py" b4efe8d4de03c221d8d5df19d69845d6b30292607a9a4587d6d14112c43b11eb
hchk "$WY16/scripts/eval_ver3_ft.py" ca4b69468996031574f32e40333abd525247f36cf279bd829b7616093fa3a4bd
hchk "$WCB/scripts/clean_bg.py" 9250797ac817b2a7f75b98ec4eb97ca50fa94f719873dea778fe513968a7b40d
for s in 1 2; do
  for f in "$C/ver3/clean_bg/z_seed${s}_subset.npz" "$R/seed$s/y14_diesep_lab0_e50.pt" "$R/seed$s/y14_diesep_lab0_e50.pt.ckpt" \
           "$U/runs/resnet18/p0.05/seed$s/k13.4_ssl50_ft30_y14_diesep_lab0" "$OUT/y14_diesep_lab0_s${s}_full_eval.json" "$OUT/y14_wc_lab0_s${s}_eval.json" \
           "$U/runs/y17_z_s$s.log" "$U/runs/y17_ssl_s$s.log" "$U/runs/y17_ft_s$s.log"; do
    [ -e "$f" ] && { log "이미 있음: $f -> 중단"; exit 1; }; done
  for f in "$R/seed$s/ssl_subset_random.npy" "$U/runs/y16/K4_wc_lab0_s${s}_eval.json"; do [ -f "$f" ] || { log "입력 없음: $f -> 중단"; exit 1; }; done
done
mkdir -p "$OUT"; log "코드 해시 4개·입력·출력 부재 확인"

# 1. z 파일
for s in 1 2; do
  ZP="$C/ver3/clean_bg/z_seed${s}_subset.npz"; SUB="$R/seed$s/ssl_subset_random.npy"
  ac_wait; log "z s$s 시작"
  ( cd "$WCB" && python -X utf8 -u scripts/clean_bg.py --cache "$C" --dies "$DIES" --ssl_subset "$SUB" --out "$ZP" ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$U/runs/y17_z_s$s.log"
  rc=${PIPESTATUS[0]}; log "z s$s 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
  python -X utf8 -c "
import numpy as np,sys; z=np.load(r'$ZP'); sub=np.load(r'$SUB'); m=np.nan_to_num(z['z'],nan=-np.inf)>3.0
ok=set(z.files)=={'idx','z','nfail','h','w','big','eligible'} and np.array_equal(z['idx'],sub) and all(len(z[k])==100000 for k in z.files)
print('check z s$s', 'excl(z>3)=%d/100000 nan=%d eligible=%d big=%d'%(m.sum(),np.isnan(z['z']).sum(),z['eligible'].sum(),z['big'].sum())); sys.exit(0 if ok else 1)" >> "$Q" \
    || { log "z s$s 사후 확인 실패"; exit 1; }
done

# 2. seed 별 SSL → FT
for s in 1 2; do
  ZP="$C/ver3/clean_bg/z_seed${s}_subset.npz"; SUB="$R/seed$s/ssl_subset_random.npy"; ENC="$R/seed$s/y14_diesep_lab0_e50.pt"
  FULL="$OUT/y14_diesep_lab0_s${s}_full_eval.json"; FT="$OUT/y14_wc_lab0_s${s}_eval.json"; LS="$U/runs/y17_ssl_s$s.log"; LF="$U/runs/y17_ft_s$s.log"
  ac_wait; log "SSL s$s 시작"
  ( cd "$WY14" && python -X utf8 -u scripts/run_k13_ssl.py --mode synth_hn --die_sep --die_sep_z "$ZP" --cache "$C" --dies "" \
      --runs "$U/runs" --seed $s --label_seed 0 --ssl_subset "$SUB" --enc_path "$ENC" \
      --ssl_epochs 50 --ft_epochs 30 --ft_dir_suffix _y14_diesep_lab0 --out "$FULL" --ssl_only ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LS"
  rc=${PIPESTATUS[0]}; log "SSL s$s 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
  grep -q -- "--- Resuming" "$LS" && { log "SSL s$s 재개 기록 -> 판정 제외, 중단 ($(grep -- '--- Resuming' "$LS"))"; exit 1; }
  grep -q "die_sep ON: .*z>3 in subset=" "$LS" || { log "SSL s$s die_sep ON 기록 없음 -> 중단"; exit 1; }
  grep -q "ep 50/50" "$LS" || { log "SSL s$s epoch 50 기록 없음 -> 중단"; exit 1; }
  log "SSL s$s $(grep -o 'z>3 in subset=[0-9]*/[0-9]*' "$LS")"
  python -X utf8 -c "
import json,sys; d=json.load(open(r'$FULL',encoding='utf-8')); s=d.get('ssl_stats',{})
print('check ssl s$s', d['die_sep'], d['label_seed'], d.get('ssl_only'), s.get('epoch'), s.get('die_sep_loss'), s.get('die_sep_used'), s.get('die_sep_excluded_z'))
sys.exit(0 if d['die_sep'] and d['label_seed']==0 and d.get('ssl_only') and s.get('epoch')==50 else 1)" >> "$Q" || { log "SSL s$s 사후 확인 실패"; exit 1; }
  [ -e "$ENC.ckpt" ] && { log "SSL s$s ckpt 남아 있음 -> 중단"; exit 1; }
  ac_wait; log "FT s$s warmcos 시작"
  ( cd "$WY16" && python -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$DIES" --enc_path "$ENC" \
      --frac 0.05 --seed $s --label_seed 0 --ft_epochs 90 --tag y14_wc_lab0 --out "$FT" \
      --schedule warmcos --no_test --save_extra ) 2>&1 | grep --line-buffered -v -iE "test|tst" > "$LF"
  rc=${PIPESTATUS[0]}; log "FT s$s 끝 exit=$rc"; [ $rc -ne 0 ] && exit 1
  grep -q "missing=2, unexpected=0" "$LF" || { log "FT s$s 로드 키 확인 실패"; exit 1; }
  python -X utf8 -c "
import json,sys,os; d=json.load(open(r'$FT',encoding='utf-8')); f=d['ft']; e=[h['epoch'] for h in f['history']]; N=lambda v: os.path.normcase(os.path.normpath(v))
lr=[h.get('lr_end') for h in f['history']]
ok=(d['n_labeled']==6919 and d['label_seed']==0 and d['seed']==$s and e==list(range(1,91)) and N(d['enc_ckpt'])==N(r'$ENC') and d['schedule']=='warmcos'
    and d['no_test'] and not any(k.startswith('test') for k in f) and os.path.exists(f['last_path']) and os.path.exists(f['val_probs_path']) and None not in lr)
print('check ft s$s', d['n_labeled'], d['label_seed'], d['seed'], len(e), 'lr ep1/5/6/45/90', [round(lr[i],7) for i in (0,4,5,44,89)]); sys.exit(0 if ok else 1)" >> "$Q" \
    || { log "FT s$s 사후 확인 실패"; exit 1; }
done
log "y17 전부 완료"
