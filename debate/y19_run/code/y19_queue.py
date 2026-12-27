"""y19 unattended queue. Waits for every other GPU training job, then mem check -> 2-epoch smoke -> seeds 0,1,2."""
import json, os, re, subprocess, sys, time
H=os.path.dirname(os.path.abspath(__file__)); PY=r"C:\Users\HoMe\miniconda3\python.exe"; RUN=os.path.join(H,"runs"); LOG=os.path.join(H,"queue.log")
NW=0x08000000; PTS=os.path.join(RUN,"points_lab0_p0.05.npz"); ST=os.path.join(H,"STATUS")
def log(s):
    with open(LOG,"a",encoding="utf-8") as f: f.write(time.strftime("[%m-%d %H:%M:%S] ")+s+"\n")
def status(s): open(ST,"w",encoding="utf-8").write(s)
def busy():
    """other training python processes, or GPU memory clearly in use; any query failure counts as busy."""
    try:
        o=subprocess.run(["powershell","-NoProfile","-Command","Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"],capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=60,creationflags=NW)
        if o.returncode: return "process query failed"
        for l in o.stdout.splitlines():
            if H.lower() in l.lower() or "mlflow" in l.lower(): continue
            if re.search(r"(run_|eval_|train|_ft|ssl|bench|tournament)\w*\.py",l): return l[:160]
        g=subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=60,creationflags=NW)
        m=int(g.stdout.split()[0]); return f"gpu mem {m}MB" if m>2000 else None
    except Exception as e: return f"query error {e!r}"
def wait(idle):
    t=None; last=None
    while True:
        if os.path.exists(os.path.join(H,"STOP")): log("STOP file -> exit"); status("STOPPED"); sys.exit(0)
        b=busy()
        if b:
            if b!=last: log("busy: "+b)
            t=None
        else:
            if t is None: t=time.time(); log("idle begins")
            if time.time()-t>=idle: return
        last=b; time.sleep(30)
def run(args,name):
    log("start "+name)
    with open(os.path.join(RUN,name+".log"),"a",encoding="utf-8") as f:
        rc=subprocess.run([PY,"-X","utf8","-u"]+args,cwd=os.path.join(H,"repo"),stdout=f,stderr=subprocess.STDOUT,creationflags=NW).returncode
    log(f"end {name} rc={rc}"); return rc
def fail(s): log("FAIL "+s); status("FAILED "+s); sys.exit(1)
def main():
    status("WAITING"); log("queue up"); wait(900); status("RUNNING")
    k=None
    for c in (16,8):
        wait(60); o=os.path.join(RUN,f"mem_k{c}.json"); rc=run([os.path.join(H,"mem.py"),str(c),o],f"mem_k{c}")
        if rc==0:
            r=json.load(open(o)); log(str(r))
            if not r["finite"]: fail("non-finite in mem check")
            if r["reserved_mb"]<=6500: k=c; break
        elif "out of memory" not in open(os.path.join(RUN,f"mem_k{c}.log"),encoding="utf-8").read().lower(): fail(f"mem_k{c} error")
    if k is None: fail("k=16 and k=8 both exceed memory")
    ft=os.path.join(H,"repo","scripts","y19_ft.py"); log(f"k={k}")
    if run([ft,"--points",PTS,"--seed","0","--k",str(k),"--epochs","2","--tag","smoke","--out",os.path.join(RUN,"smoke","smoke.json")],"smoke"): fail("smoke")
    for s in (0,1,2):
        wait(60); o=os.path.join(RUN,f"PC_wc_lab0_s{s}.json")
        if run([ft,"--points",PTS,"--seed",str(s),"--k",str(k),"--out",o],f"PC_s{s}"): fail(f"seed {s}")
        d=json.load(open(o,encoding="utf-8"))
        if len(d["ft"]["history"])!=90 or d["n_labeled"]!=6919: fail(f"seed {s} check")
        log(f"seed {s} best={d['ft']['val']['all']['macro_f1']:.4f}")
    run([os.path.join(H,"verdict.py")],"verdict"); status("DONE"); log("DONE")
if __name__=="__main__": main()
