"""Cold start, warm latency, memory. Every variant answers the same requests. Usage: bench.py <variant>... ; prints one JSON line each."""
import json, os, subprocess, sys, time, statistics as st, threading
L='/home/user/lab'; M='/home/user/models'; O=L+'/out'
W=f'{L}/target-engine/wasm32-unknown-unknown/release/laya_engine.wasm'; E=f'{L}/target-engine/release/laya'
V={'min':[f'{L}/target-min/release/laya-minimized',M+'/laya'],
   'f16':[E,M+'/laya-f16.img'],'q8':[E,M+'/laya-q8.img'],'f16-1t':[E,'-t','1',M+'/laya-f16.img'],
   'musl':[f'{L}/target-musl/x86_64-unknown-linux-musl/release/laya',M+'/laya-f16.img'],
   'wasm-relaxed':['node','hosts/node.mjs',L+'/target-relaxed/wasm32-unknown-unknown/release/laya_engine.wasm',M+'/laya-f16.img','ram'],
   'wasm-ram':['node','hosts/node.mjs',W,M+'/laya-f16.img','ram'],'wasm-stream':['node','hosts/node.mjs',W,M+'/laya-f16.img','stream']}
CLI=[f'{L}/target-baseline/release/ml-runtime','laya','The customer asks for a refund.','--json']
one=json.dumps({"state":"The customer asks for a refund.","decisions":[{"name":"refund","instructions":"Does the customer request a refund?","kind":{"type":"noul"}}]})
reqs=[json.loads(l) for l in open(O+'/requests.jsonl')]
three=json.dumps(reqs[1]); long=json.dumps({"state":"refund the invoice "*400,"decisions":json.loads(one)["decisions"]})
def status(pid):
    try: return {k:int(v.split()[0])/1024 for k,v in (l.split(':',1) for l in open(f'/proc/{pid}/status')) if k in('VmHWM','RssAnon','RssFile','VmRSS')}
    except (FileNotFoundError,ValueError,ProcessLookupError): return {}
def drop(): subprocess.run('sync; echo 3 > /proc/sys/vm/drop_caches',shell=True,check=True)
def cold(cmd,inp):
    t=time.perf_counter(); p=subprocess.run(cmd,input=inp,capture_output=True,text=True); assert p.returncode==0,p.stderr; return (time.perf_counter()-t)*1e3
class Run:
    def __init__(s,cmd):
        s.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1); s.peak={}; s.go=True
        def poll():
            while s.go:
                for k,v in status(s.p.pid).items(): s.peak[k]=max(s.peak.get(k,0),v)
                time.sleep(.005)
        s.t=threading.Thread(target=poll); s.t.start()
    def ask(s,r): t=time.perf_counter(); s.p.stdin.write(r+'\n'); s.p.stdin.flush(); s.p.stdout.readline(); return (time.perf_counter()-t)*1e3
    def end(s): now=status(s.p.pid); s.go=False; s.t.join(); s.p.stdin.close(); s.p.wait(); return now
for name in sys.argv[1:]:
    r={'variant':name}
    if name=='current':
        drop(); r['cold_disk_ms']=round(cold(CLI,'')); r['cold_cached_ms']=round(st.median(cold(CLI,'') for _ in range(3)))
        c=[L+'/target-tools/release/oracle','decide',M+'/laya']
        for k,q,n in(('short',one,12),('three',three,6),('long',long,4)):
            open(f'{O}/b.jsonl','w').write(json.dumps({'id':k,'request':json.loads(q)})+'\n'); p=Run(c+[f'{O}/b.jsonl',f'{O}/b.out',str(n)]); p.p.wait(); p.go=False; p.t.join()
            r[k+'_ms']=round(st.median(json.loads(l)['ms'] for l in list(open(f'{O}/b.out'))[1:]),1); r['peak_rss_mb']=round(max(r.get('peak_rss_mb',0),p.peak['VmHWM'])); r['peak_anon_mb']=round(max(r.get('peak_anon_mb',0),p.peak['RssAnon']))
    else:
        c=V[name]
        if 'node' in c[0]:
            t=lambda: cold(c,one)
        else: t=lambda: cold(c,one+'\n')
        drop(); r['cold_disk_ms']=round(t()); r['cold_cached_ms']=round(st.median(t() for _ in range(3)))
        if 'node' in c[0]:
            for k,q,n in(('short',one,5),('three',three,2),('long',long,2)):
                p=subprocess.run(c,input='\n'.join([q]*n),capture_output=True,text=True); j=json.loads(p.stderr); r[k+'_ms']=j['median_ms']; r['wasm_memory_mb']=max(r.get('wasm_memory_mb',0),j['wasm_memory_mb']); r['peak_rss_mb']=max(r.get('peak_rss_mb',0),j['rss_mb'])
        else:
            p=Run(c); p.ask(one)
            for k,q,n in(('short',one,12),('three',three,6),('long',long,4)): r[k+'_ms']=round(st.median(p.ask(q) for _ in range(n)),1)
            now=p.end(); r['peak_rss_mb']=round(p.peak['VmHWM']); r['peak_anon_mb']=round(p.peak['RssAnon']); r['steady_anon_mb']=round(now['RssAnon'])
    print(json.dumps(r),flush=True)
