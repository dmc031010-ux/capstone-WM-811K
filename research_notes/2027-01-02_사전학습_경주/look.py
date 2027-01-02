import sys; sys.argv=["race.py","rg","0"]; from race import *; 
sys.path.insert(0,ROOT+"/research_notes/2027-01-01_신규_비라벨_3종"); import ssl_dierg as R, common_novel as N
z=Pool(0); k=np.concatenate([np.flatnonzero(z.u==c)[3:5] for c in(0,1,2,6)]); torch.manual_seed(0); x=unpack2bit(packed(z.Ui[k])); hw=torch.from_numpy(HW[z.Ui[k],:2].astype(np.int64)).clamp(max=96); v=N.center_grid(x,hw); st,bg=N.separate_struct(v>1.5); rows=[x[:,0]]
for s in (1.5,2.2):
    hc=torch.maximum(torch.full_like(hw,16),(hw/s).floor().long()); c,_,okc,_=R.coarsen_maps(st,bg,v>.5,hw,hc); rows.append(N.render_from_cells(c,okc,hc)[:,0])
from PIL import Image; P=np.array([255,200,0],"u1"); im=np.concatenate([np.concatenate([np.pad(P[q.numpy().astype(int)],3,constant_values=255) for q in r],1) for r in rows]); Image.fromarray(im).resize((im.shape[1]*2,im.shape[0]*2),0).save("look_rg.png"); print([NAMES[c] for c in z.u[k]],hw.tolist())
