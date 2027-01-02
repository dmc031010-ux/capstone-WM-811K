"""Gate D: same <=297 labels (33 per name, rare names have fewer, draw 0), frozen features. Encoder pretrained on 100k unlabeled vs on those wafers only. usage: few.py seeds..."""
import sys; A_=[int(v) for v in sys.argv[1:]]; sys.argv=["race.py","none","0"]; from race import *
def f(enc,k): enc.eval(); return torch.inference_mode()(lambda:np.concatenate([enc(to_input(unpack2bit(q.to(DEV)))).float().cpu().numpy() for q in packed(k).split(512)]))()
for s in A_:
    z=Pool(s); i=draw(z.u,s,33,0); o=[]
    for m in("rgv1","rgv1lab","rgv1few","simclr"):
        e,_=encoder(); e.load_state_dict(torch.load(OUT+f"wmr131k_rzp_{m}_s{s}_4000.pt",map_location="cpu",weights_only=True)["enc"]); e.to(DEV); U,E=f(e,z.Ui[i]),f(e,z.Ei); mu,sd=U.mean(0),U.std(0)+1e-6
        a,b=z.score(LogisticRegression(C=1.,max_iter=500).fit((U-mu)/sd,z.u[i]).predict((E-mu)/sd)); o.append(f"{m} {a:.1f} (Scratch {b[6]:.1f})")
    print(f"GATE D s{s} |"," | ".join(o),flush=True)
