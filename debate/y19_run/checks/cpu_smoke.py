import os, sys, json, tempfile, shutil
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(H,"repo","scripts")); sys.path.insert(0,H)
from y19_ft import *
torch.set_num_threads(4); P=Points(os.path.join(H,"runs","points_lab0_p0.05.npz"))
P.val_rows=P.val_rows[:400]; P.n_lab=256; P.lab_rows=P.lab_rows[:256]
o=os.path.join(H,"runs","cpu_smoke"); f=train(P,0,8,o,"x",torch.device("cpu"),epochs=2,batch_size=64)
m=PointNetY19(k=8); m.load_state_dict(torch.load(f["last_path"],weights_only=True)); z=np.load(f["val_probs_path"])
print("reload diff",abs(predict(m,P,P.val_rows,torch.device("cpu"))-z["last"]).max()); json.dumps(f); print([h["lr_end"] for h in f["history"]],list(f["val"]),list(f["val"]["all"]))
# verdict parser on fake 90-epoch jsons
g=dict(f); g["history"]=[dict(f["history"][0],epoch=e) for e in range(1,91)]
for s in range(3): json.dump({"ft":g},open(os.path.join(o,f"PC_wc_lab0_s{s}.json"),"w"))
