import pickle,numpy as np
R=[pickle.load(open(f"x2_s{s}_y5.pkl","rb")) for s in range(3)]
for K in(10,20,30):
    b=np.array([[x[2] for x in r if x[0]=="plain clusters" and x[1]==K] for r in R])
    for n in dict.fromkeys(x[0] for x in R[0]):
        v=np.array([[x[2:] for x in r if x[0]==n and x[1]==K] for r in R]); D=v[:,:,0]-b; m=v.mean((0,1)); print(f"{K} {n:36s} F1 {m[0]:.1f} sd {v[:,:,0].std():.1f} Scr {m[1]:.1f} names {m[2]:.1f} none-asked {m[3]:.1f} | gain {D.mean():+.1f} {D.mean(1).round(1)} wins {(D>0).sum()}/18")
