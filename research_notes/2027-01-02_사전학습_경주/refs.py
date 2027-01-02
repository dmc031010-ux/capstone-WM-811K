"""Score stored encoders with the race protocol. usage: refs.py name=path ..."""
import sys; A_=sys.argv[1:]; sys.argv=["race.py","none","0"]; from race import *
for a in A_:
    n,p=a.split("=",1); torch.manual_seed(0); e,_=encoder(); r=e.load_state_dict({k:v for k,v in torch.load(p,map_location="cpu",weights_only=True).items() if not k.startswith("fc.")},strict=False); assert not r.missing_keys; x=score(e.to(DEV),Pool(0),0); json.dump(x,open(OUT+f"ref_{n}.json","w")); print(f"{n:9s}"," ".join(f"{k}:{x[k][0]:.1f}" for k in(1,3,11,33,"all")),f"mean4 {x['mean4']:.1f} | n=11 {x[11][1]} | all {x['all'][1]}",flush=True)
