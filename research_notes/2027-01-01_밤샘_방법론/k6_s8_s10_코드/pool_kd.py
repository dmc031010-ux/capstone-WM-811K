"""Same teacher, same student recipe as tu_soft_kd; only the pool of unlabelled wafers changes. Test is never computed here (ds.test is replaced by Val and dropped from the file).
usage: pool_kd.py <pool letter> <seed> [...seeds] [--epochs N] [--steps N] [--tag x]"""
import argparse, json, os, sys, time
R="F:/umm_export/capstone-WM-811K/"; sys.path[:0]=[R+"scripts",R]
import numpy as np, torch
import run_teacher_unlabeled_ft as K
from wafer.data import WM811K, cache_paths, unpack2bit
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from peakmem import peak
class Lite(WM811K):
    """WM811K that keeps only the wafers this run needs in memory."""
    def __init__(self,cache):
        self.path,lab=cache_paths(cache,96); self.size=96; self.labels=np.load(lab); self.unlabeled=np.nonzero(self.labels<0)[0]; self.train,self.val,self.test=self._split(0)
    def keep(self,rows):
        rows=np.unique(rows); P=np.load(self.path,mmap_mode="r"); self.pos=np.full(len(P),-1); self.pos[rows]=np.arange(len(rows)); self.small=np.empty((len(rows),)+P.shape[1:],P.dtype)
        for a in range(0,len(rows),4096): self.small[a:a+4096]=P[rows[a:a+4096]]
    def fetch(self,idx,device):
        q=self.pos[np.asarray(idx)]; assert (q>=0).all(); return unpack2bit(torch.from_numpy(self.small[q]).to(device,non_blocking=True))
a=argparse.ArgumentParser(); a.add_argument("pool"); a.add_argument("seeds",nargs="+",type=int); a.add_argument("--epochs",type=int,default=60); a.add_argument("--steps",type=int,default=56); a.add_argument("--tag",default=""); a.add_argument("--cpu",action="store_true"); a=a.parse_args()
C="F:/umm_export/umm_models/wafer_cache"; dev=torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu"); pools=np.load(os.path.dirname(os.path.abspath(__file__))+"/pools.npz"); dies=np.load(K.T.DEFAULT_DIES)[:,2]
for s in a.seeds:
    t=time.time(); ds=Lite(C); lab=ds.labeled_subset(.05,seed=s); test=ds.test; ds.test=ds.val; un=lab if a.pool=="L" else pools[f"{a.pool}{s}"]; assert not np.isin(un,np.r_[ds.val,test]).any() and (a.pool=="L" or not np.isin(un,lab).any())
    if a.cpu: un=un[:2000]; ds.val=ds.test=ds.val[::40]
    ds.keep(np.r_[lab,ds.val,un]); teacher=K.wm.build_model("wmr131k_rzp",9).to(dev); print(teacher.load_state_dict(torch.load(f"{K.DEFAULT_TEACHER_ROOT}/p0.05/seed{s}/dm_b0_best.pt",map_location="cpu",weights_only=True)))
    c=K.extract_teacher_cache(teacher,ds,lab,un,dev); del teacher; name=f"pool{a.pool}{a.tag}"; out=f"{R}results/pool_kd/{name}"; print("ready in %.0fs, peak RAM %.2f GB (commit %.2f)"%(time.time()-t,*peak()),flush=True)
    K.run_student_kd("soft_kd",s,.05,a.epochs,ds,dies,lab,un,c["p_unlab"],K.make_unlab_weights_pow(c["p_unlab"],power=.35),out,f"{C}/pool_kd/{name}",dev,steps_per_ep=a.steps)
    f=f"{out}/p0.05/seed{s}/tu_soft_kd_metrics.json"; d=json.load(open(f)); d.pop("test_argmax",None); d.pop("last_test",None); d["pool"]=a.pool; d["test"]="not opened"; json.dump(d,open(f,"w"),indent=2); print("pool %s seed %d: Val %.4f (best epoch %d), last %.4f; peak RAM %.2f GB (commit %.2f); GPU peak %.2f GB"%(a.pool,s,d["val"]["all"]["macro_f1"],d["best_epoch"],d["last_val"]["all"]["macro_f1"],*peak(),torch.cuda.max_memory_allocated()/1e9 if dev.type=="cuda" else 0),flush=True)
