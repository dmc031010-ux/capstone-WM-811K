"""Contact sheet: real rare classes next to wafers produced by the name moves (training split, seed-0 labels)."""
import sys
import numpy as np, torch
from PIL import Image, ImageDraw
import name_moves as N
M="F:/umm_export/umm_models/wafer_cache/"
C=["Center","Donut","Edge-Loc","Edge-Ring","Loc","Random","Scratch","Near-full","none"]
y=np.load(M+"wm811k_labels.npy"); P=np.load(M+"wm811k_96_packed.npy",mmap_mode="r")
HW=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")[:,:2]
g=np.random.default_rng(0); tr=[(lambda i:i[:int(round(.8*len(i)))])(g.permutation(np.nonzero(y==c)[0])) for c in range(9)]
g=np.random.default_rng(0); lab=[(lambda i:i[:int(round(.05*len(i)))])(g.permutation(tr[c])) for c in range(9)]
up=lambda r:np.stack([(r>>s)&3 for s in (0,2,4,6)],-1).reshape(96,96)
get=lambda ix:torch.from_numpy(np.stack([up(np.array(P[i])) for i in ix])).float()
r=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 5); torch.manual_seed(5); n=12
none=lab[8]; size=HW[none].max(1)
def near(hw,k):  # none wafers whose grid is closest to hw
    d=np.abs(np.log(HW[none]/hw)).max(1)+1e-3*r.random(len(none)); return none[np.argsort(d)[:200]][r.permutation(200)[:k]]
rows=[]
rows.append(("real Donut",get(r.permutation(lab[1])[:n])))
s=r.permutation(lab[0])[:n]; rows.append(("source Center",get(s))); c=r.permutation(none)[:n]
rows.append(("made Donut",N.center_to_donut(get(s),get(c),torch.from_numpy(HW[c]))))
rows.append(("real Scratch",get(r.permutation(lab[6])[:n])))
s=r.permutation(lab[3])[:n]; rows.append(("source Edge-Ring",get(s))); c=r.permutation(none)[:n]
rows.append(("made Scratch",N.ring_to_scratch(get(s),torch.from_numpy(HW[s]),get(c),torch.from_numpy(HW[c]))))
rows.append(("real Random",get(r.permutation(lab[5])[:n])))
c=r.permutation(none)[:n]; L=torch.stack([get(near(HW[i],32)) for i in c])
rows.append(("made Random",N.stack(L,get(c),.25,.75)))
rows.append(("real Near-full",get(r.permutation(lab[7])[:n])))
rows.append(("made Near-full",N.stack(L,get(c),.80,1.0)))
pal=np.array([[255,255,255],[214,224,236],[20,60,140]],np.uint8); z=100
im=Image.new("RGB",(110+n*z,len(rows)*z),"white"); d=ImageDraw.Draw(im)
for i,(t,x) in enumerate(rows):
    d.text((4,i*z+44),t,fill="black")
    for k,w in enumerate(x.numpy().astype(int)): im.paste(Image.fromarray(pal[w]),(110+k*z,i*z+2))
im.save("moves.png"); print("fail rate made Random",[round(float((x==2).sum()/(x>0).sum()),2) for x in rows[7][1]],"Near-full",[round(float((x==2).sum()/(x>0).sum()),2) for x in rows[9][1]])
