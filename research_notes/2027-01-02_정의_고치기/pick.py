"""Ten wafers the sentence model is unsure about, with their names. Same ten for every arm."""
from common import *
import json
res={}
for s in range(3):
    z=Pool(s); B=prob(load_free(FREE+f"free_s{s}.pt"),z.kept); j=choose(z,B,s); res[s]=dict(j=j.tolist(),wafer=z.kept[j].tolist(),truth=z.v[j].tolist(),guess=B[j].argmax(1).tolist()); print(s,[(NAMES[a],NAMES[b]) for a,b in zip(res[s]["truth"],res[s]["guess"])],flush=True)
    t=B.argmax(1); t[j]=z.v[j]; print("  free relearn with the ten corrected %.1f"%z.score(z.relearn(t))[0],"| rule only %.1f"%z.score(np.where(z.small,8,prob(load_free(FREE+f"free_s{s}.pt"),z.Ei).argmax(1)))[0],flush=True)
json.dump(res,open(OUT+"asked.json","w")); np.savez(OUT+"asked_maps.npz",**{f"{s}_{q}":cells(w) for s in res for q,w in enumerate(res[s]["wafer"])})
