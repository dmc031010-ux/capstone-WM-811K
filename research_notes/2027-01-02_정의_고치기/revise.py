"""One LLM call rewrites the drawing code. usage: revise.py <seed> <D|D0>. D: engineer's names given. D0: same ten discs, names withheld."""
import sys,json,re,io,os,base64,subprocess,tempfile,importlib.util,time; import numpy as np; from PIL import Image
s,arm=sys.argv[1],sys.argv[2]; ROOT="F:/umm_export/capstone-WM-811K"; OUT=ROOT+"/results/rule_edit/"; T=ROOT+"/research_notes/문장으로 결함 가르치기/"
spec=open(T+"prompt8.txt",encoding="utf-8").read(); code=open(T+f"code/gen8_{s}.py",encoding="utf-8").read(); a=json.load(open(OUT+"asked.json"))[s]; M=np.load(OUT+"asked_maps.npz")
P={8:"healthy disc, no pattern",6:"P1",4:"P2",2:"P3",0:"P4",1:"P5",3:"P6",5:"P7",7:"P8"}; G=np.array([255,200,0],"u1")
def png(c): r=max(1,384//max(c.shape)); b=io.BytesIO(); Image.fromarray(np.repeat(np.repeat(G[c],r,0),r,1)).save(b,"PNG"); return base64.b64encode(b.getvalue()).decode()
head="Earlier you were given this task:\n\n<task>\n"+spec+"\n</task>\n\nYou wrote this module:\n\n<module>\n"+code+"\n</module>\n\nA classifier trained only on its output was run on real discs. Below are ten real discs it was least sure about. White: outside the disc. Light grey: passed. Black: failed."
msg=[{"type":"text","text":head}]
for q in range(10):
    c=M[f"{s}_{q}"]; t=f"Disc {q+1}: R={c.shape[0]}, C={c.shape[1]}, {int((c==2).sum())} of {int((c>0).sum())} cells fail. The classifier said: {P[a['guess'][q]]}."
    if arm=="D": t+=f" The engineer says: {P[a['truth'][q]]}."
    msg+=[{"type":"text","text":t},{"type":"image","source":{"type":"base64","media_type":"image/png","data":png(c)}}]
tail={"D":"The engineer's answers show how the words are actually used. Where an answer contradicts what your module draws, or what it would call healthy, change the definition of that pattern: where it may lie, how large, dense, thin or faint it may be, and where it ends and a neighbouring pattern begins. Generalise from the answer; do not copy these discs, and keep whatever the answers do not contradict.",
"D0":"The engineer's answers are not available. Compare the discs with what your module draws and improve the definitions of the patterns: where they may lie, how large, dense, thin or faint they may be, and where one ends and a neighbouring pattern begins. Generalise; do not copy these discs, and keep whatever the discs do not contradict."}[arm]
msg.append({"type":"text","text":tail+" All requirements of the task still hold, including the speed and the signature draw(kind, R, C, rng). Before the code, list the changes in at most ten short lines. Then give the complete revised module in a single Python code block."})
t0=time.time(); cmd=["C:/Users/HoMe/.local/bin/claude.exe","-p","--safe-mode","--strict-mcp-config","--tools","","--no-session-persistence","--model","claude-opus-5-6","--system-prompt","You write careful numpy simulators.","--input-format","stream-json","--output-format","stream-json","--verbose"]
r=subprocess.run(cmd,input=json.dumps({"type":"user","message":{"role":"user","content":msg}})+"\n",capture_output=True,text=True,encoding="utf-8",timeout=1500,cwd=tempfile.mkdtemp())
res=[e for e in map(json.loads,filter(None,r.stdout.splitlines())) if e.get("type")=="result"]
if not res or res[-1].get("is_error"): sys.exit("LLM failed: "+r.stdout[-400:]+r.stderr[-400:])
x=res[-1]["result"]; open(f"llm_{arm}_{s}.txt","w",encoding="utf-8").write(x); m=re.findall(r"```(?:python)?\n(.*?)```",x,re.S)[-1]; open(f"gen_{arm}_{s}.py","w",encoding="utf-8").write(m)
sp=importlib.util.spec_from_file_location("g",f"gen_{arm}_{s}.py"); g=importlib.util.module_from_spec(sp); sp.loader.exec_module(g); rng=np.random.default_rng(0); t1=time.time(); n=0
for R,C in((15,20),(26,26),(40,33),(53,58),(96,90)):
    for k in range(1,9):
        for _ in range(20): p=g.draw(k,R,C,rng); n+=1; assert p.shape==(R,C) and np.isfinite(p).all()
print(arm,s,"ok %.0fs, %.1f ms per draw"%(time.time()-t0,(time.time()-t1)/n*1e3)); print(x.split("```")[0])
