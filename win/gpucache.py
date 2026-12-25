# Links a SYCL program like icpx does, but keeps the finished GPU code. icpx prints its own steps (-###) and they run here
# unchanged, except the one that compiles each GPU image with ocloc: an image whose SPIR-V, options and compiler are the
# same as in an earlier build is taken from the cache, byte for byte. Above that, when no file's GPU part changed at all,
# the whole finished GPU object of the earlier build is linked.
import subprocess,hashlib,pathlib,re,shutil,time,os
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
def compiler_id(ocloc):  # ocloc and the graphics compiler DLLs beside it
    h=hashlib.sha256()
    for p in sorted(pathlib.Path(ocloc).parent.glob('*')):
        if re.match(r'(ocloc|igc|igdfcl|iga|opencl-clang|vc)[^/]*\.(exe|dll)$',p.name,re.I): s=p.stat(); h.update(f'{p.name} {s.st_size} {s.st_mtime_ns}\n'.encode())
    return h.digest()
def link(args,cwd,env,cache,jobs,flags=0):
    """returns (rc, log, images, compiled)"""
    cache=pathlib.Path(cache); cache.mkdir(parents=True,exist_ok=True); log=[]; stat=[0,0]
    def run(c,**k): return subprocess.run(c,cwd=cwd,env=env,creationflags=flags,capture_output=True,text=True,errors='replace',**k)
    p=run(['icpx','-###',*args]); steps=[]
    for l in p.stderr.splitlines():
        if l.startswith(' "'): steps.append([re.sub(r'\\(["\\])',r'\1',a) for a in re.findall(r'"((?:[^"\\]|\\.)*)"',l)])
    if p.returncode or not steps or 'link' not in pathlib.Path(steps[-1][0]).name.lower(): return 1,'icpx -### gave no link steps\n'+p.stderr[-3000:],0,0
    tmp={m for s in steps for a in s for m in re.findall(r'[A-Za-z]:\\[^"=,;]*\\icpx-[0-9a-f]+(?=\\)',a)}
    if len(tmp)!=1: return 1,f'expected one temporary folder, found {tmp}',0,0
    tmp=pathlib.Path(tmp.pop()); tmp.mkdir(parents=True,exist_ok=True)
    def ocloc_step(s):
        i=s.index('--'); o=dict(a[2:].split('=',1) for a in s[1:i] if '=' in a); cmd=s[i+1:]
        if set(o)-{'in-file-list','in-replace','out-replace','out-ext','out-file-list','out-dir','out-increment','jobs'}: raise RuntimeError(f'unknown llvm-foreach options {o}')
        files=pathlib.Path(o['in-file-list']).read_text().split('\n'); files=[f for f in files if f]; base=compiler_id(cmd[0])
        fixed=[a for a in cmd[1:] if a not in (o['in-replace'],o['out-replace'])]
        def one(n):
            f=files[n]; d=pathlib.Path(f).read_bytes(); k=hashlib.sha256(base+repr(fixed).encode()+b'\0'+d).hexdigest(); c=cache/k; out=tmp/f'gpu-{n}.{o.get("out-ext","out")}'; stat[0]+=1
            if c.exists(): shutil.copyfile(c,out); os.utime(c)
            else:
                r=run([{o['in-replace']:f,o['out-replace']:str(out)}.get(a,a) for a in cmd]); log.append(r.stdout+r.stderr); stat[1]+=1
                if r.returncode or not out.exists() or not out.stat().st_size: raise RuntimeError(f'ocloc failed on {f}\n{r.stdout[-1500:]}{r.stderr[-1500:]}')
                t=c.with_suffix(f'.{os.getpid()}.tmp'); shutil.copyfile(out,t); os.replace(t,c)
            return str(out)
        with ThreadPoolExecutor(jobs) as ex:
            fu={n:ex.submit(one,n) for n in sorted(range(len(files)),key=lambda n:-os.path.getsize(files[n]))}
            outs=[fu[n].result() for n in range(len(files))]
        pathlib.Path(o['out-file-list']).write_text('\n'.join(outs)+'\n')
    def step(s):
        if 'llvm-foreach' in pathlib.Path(s[0]).name and any('ocloc' in pathlib.Path(a).name for a in s if a.endswith('.exe')): return ocloc_step(s)
        r=run(s); log.append(r.stdout+r.stderr)
        if r.returncode: raise RuntimeError(f'{pathlib.Path(s[0]).name} failed ({r.returncode})\n{r.stdout[-3000:]}{r.stderr[-3000:]}')
    # a step waits for every earlier step that names one of its temporary files
    names=[set(re.findall(re.escape(str(tmp))+r'\\[^"=,;]+',' '.join(f'"{a}"' for a in s))) for s in steps]; dep=[{j for j in range(i) if names[i]&names[j]} for i in range(len(steps))]
    dep[-1]=set(range(len(steps)-1)); done=set(); left=set(range(len(steps))); live={}
    tool=lambda i:pathlib.Path(steps[i][0]).stem.lower(); unpack={i for i in range(len(steps)) if tool(i)=='clang-offload-bundler'}; gpu=[i for i in range(len(steps)-1) if i not in unpack]
    def whole():  # the key of the finished GPU object: the GPU steps, the GPU parts they read, the compiler's files they name
        h=hashlib.sha256(compiler_id(next(a for i in gpu for a in steps[i] if pathlib.Path(a).name.lower()=='ocloc.exe'))); seen={}
        for i in gpu:
            for a in steps[i]:
                h.update(re.sub(re.escape(str(tmp))+r'\\[^"=,;]+',lambda m:f'<{seen.setdefault(m[0],len(seen))}>',a).replace(str(tmp),'<tmp>').encode()+b'\0')
                if str(tmp) not in a and os.path.isfile(a): st=os.stat(a); h.update(f'{st.st_size} {st.st_mtime_ns}'.encode())
        for n in seen:
            if os.path.isfile(n): h.update(f'<{seen[n]}>'.encode()+hashlib.sha256(pathlib.Path(n).read_bytes()).digest())
        return cache/('all-'+h.hexdigest())
    try:
        with ThreadPoolExecutor(16) as ex: list(ex.map(lambda i:step(steps[i]),sorted(unpack)))
        done|=unpack; left-=unpack; last=gpu[-1]; obj=steps[last][steps[last].index('-o')+1] if '-o' in steps[last] else None
        if tool(last)!='clang' or not obj or obj not in ' '.join(steps[-1]): raise RuntimeError('the step before the link does not make the GPU object')
        full=whole()
        if full.exists(): shutil.copyfile(full,obj); os.utime(full); done|=set(gpu); left-=set(gpu)
        with ThreadPoolExecutor(jobs) as ex:
            while left or live:
                for i in sorted(left):
                    if dep[i]<=done: live[ex.submit(step,steps[i])]=i; left.discard(i)
                for f in wait(live,return_when=FIRST_COMPLETED)[0]: i=live.pop(f); f.result(); done.add(i)
        if not full.exists(): t=full.with_suffix(f'.{os.getpid()}.tmp'); shutil.copyfile(obj,t); os.replace(t,full)
        for c in cache.iterdir():  # not used for 60 days
            if time.time()-c.stat().st_mtime>60*86400: c.unlink()
        return 0,'\n'.join(x for x in log if x.strip()),*stat
    except Exception as e: return 1,f'error: {e}\n'+'\n'.join(log)[-4000:],*stat
    finally: shutil.rmtree(tmp,ignore_errors=True)
