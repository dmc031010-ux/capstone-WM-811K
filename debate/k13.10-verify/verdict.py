import json,os,sys
R="runs/resnet18/p0.05"
def L(p): return json.load(open(p,encoding='utf-8'))
wf=L(f"{R}/seed0/wafixmatch/metrics.json")
MIN=['Near-full','Donut','Random','Loc']
floor={c:wf['val']['per_class_f1'][c]-0.03 for c in MIN}
print("WaFixMatch seed0 val per-class:",{c:round(wf['val']['per_class_f1'][c],4) for c in MIN+['Scratch']},"val macro",round(wf['val']['macro_f1'],4))
print("val floors:",{c:round(v,4) for c,v in floor.items()})
arms={'S':'ver3_ssl50_ft30','K4':'k13.4_ssl50_ft30_lab0','K10':'k13.10_ssl50_ft30_lab0'}
D={}
for a,d in arms.items():
  for s in (0,1,2):
    m=L(f"{R}/seed{s}/{d}/metrics.json"); h=m['history']
    late=[r['val_macro_f1'] for r in h if 61<=r['epoch']<=90]
    D[a,s]=dict(best=m['val']['macro_f1'],late=sum(late)/len(late),nlate=len(late),bep=m['best_epoch'],
      pc=m['val']['per_class_f1'],bs=m['args'].get('batch_size'),nl=m['n_labeled'],hmax=max(r['val_macro_f1'] for r in h))
for (a,s),v in D.items():
  print(f"{a:3s} s{s} best={v['best']:.4f}(hmax {v['hmax']:.4f}) ep{v['bep']} late={v['late']:.4f} n={v['nlate']} bs={v['bs']} nlab={v['nl']} Scr={v['pc']['Scratch']:.4f} "+" ".join(f"{c}={v['pc'][c]:.3f}" for c in MIN))
mean=lambda xs:sum(xs)/len(xs)
res={}
for a in ('K4','K10'):
  db=mean([D[a,s]['best']-D['S',s]['best'] for s in range(3)])
  dl=[D[a,s]['late']-D['S',s]['late'] for s in range(3)]
  ds=mean([D[a,s]['pc']['Scratch']-D['S',s]['pc']['Scratch'] for s in range(3)])
  dc={c:mean([D[a,s]['pc'][c]-D['S',s]['pc'][c] for s in range(3)]) for c in MIN}
  fl={c:[round(D[a,s]['pc'][c],3) for s in range(3) if D[a,s]['pc'][c]<floor[c]] for c in MIN}
  c1=db>=0.02; c2=all(x>0 for x in dl); c3=ds>=0.05; c4=all(v>=-0.03 for v in dc.values()) and not any(fl.values())
  res[a]=c1 and c2 and c3 and c4
  print(f"\n[Q1 {a}-S] best diff mean {db:+.4f} (>=+0.02 {c1}) | late diffs {[round(x,4) for x in dl]} (all>0 {c2}) | Scratch diff mean {ds:+.4f} (>=+0.05 {c3})")
  print(f"   class mean diffs { {c:round(v,4) for c,v in dc.items()} } floor violations {fl} -> {c4} | PASS={res[a]}")
dl=mean([D['K10',s]['late']-D['K4',s]['late'] for s in range(3)]); db=mean([D['K10',s]['best']-D['K4',s]['best'] for s in range(3)])
print(f"\n[Q2 K10-K4] late diff mean {dl:+.4f} (>=+0.005 {dl>=0.005}) best diff mean {db:+.4f} (>=0 {db>=0}) per-seed late {[round(D['K10',s]['late']-D['K4',s]['late'],4) for s in range(3)]}")
for a in arms: print(a,"mean best %.4f late %.4f Scratch %.4f"%(mean([D[a,s]['best'] for s in range(3)]),mean([D[a,s]['late'] for s in range(3)]),mean([D[a,s]['pc']['Scratch'] for s in range(3)])))
