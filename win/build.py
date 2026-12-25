# Builds the native Windows server (or the speed probe) into build-win/.  usage: build.py [server|probe]   See win/README.md.
import subprocess,sys,pathlib,os,re,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent)); import gpucache
S=pathlib.Path(__file__).resolve().parent.parent; W=S/'win'; B=S/'build-win'; B.mkdir(exist_ok=True)
if ' ' in str(S): sys.exit('put the repository in a folder without spaces in its path')
PF=os.environ.get('ProgramFiles(x86)','C:/Program Files (x86)'); ONE=os.environ.get('BLINE_ONEAPI',PF+'\\Intel\\oneAPI\\2026.0')
VS=subprocess.run([PF+'/Microsoft Visual Studio/Installer/vswhere.exe','-latest','-products','*','-requires','Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath'],capture_output=True,text=True).stdout.strip()
for need,what in ((pathlib.Path(VS or 'missing')/'VC/Auxiliary/Build/vcvars64.bat','Visual Studio Build Tools (C++)'),(pathlib.Path(ONE)/'oneapi-vars.bat','Intel oneAPI (or set BLINE_ONEAPI)'),(W/'sdk/lib/ze_loader.lib','the Level Zero SDK in win/sdk')):
    if not need.exists(): sys.exit(f'{what} not found: {need}')
import shutil
rt=sorted(pathlib.Path(ONE).glob('lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib'))
if not rt: sys.exit('clang_rt.builtins-x86_64.lib not found in '+ONE)
shutil.copyfile(rt[-1],B/'clang_rt_builtins.lib')  # a few helpers the host objects call
bat=B/'env.bat'; bat.write_text('@echo off\nset NoDefaultCurrentDirectoryInExePath=\ncall "'+VS+'\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\ncall "'+ONE+'\\oneapi-vars.bat" intel64 >nul\nset\n')
env={}
for l in subprocess.run(['cmd','/c',str(bat)],capture_output=True,text=True).stdout.splitlines():
    if '=' in l: k,v=l.split('=',1); env[k]=v
os.environ['PATH']=env.get('PATH',env.get('Path',''))
LOW=0x4000
K='src/kernels/'
fam=lambda d,s:[K+d+'/'+x+'.cpp' for x in s.split()]
DEV=(fam('gemm','int8_gemm w4a16_gemm dense pf_dense mlp w4kn_rows lora')+fam('attention','gqa gqa_sel qsa qsa_pf2 kv_copy')+fam('linear_attention','gdn gdn_rows gdn_core8')
 +fam('moe','moe moe_rows moe_aff moe_rows_gu_split')+fam('residual','rmsnorm hc hc_fused muse_pair_norm')+fam('embed','embed_aff ple')+fam('head','head logprob')+fam('drafter','mtp dflash dspine')+fam('comm','wire')+fam('encoder','vit')
 +['src/rt/'+x+'.cpp' for x in 'l0 device fabric card'.split()]+['src/load/dense_store.cpp']
 +['src/arch/common/'+x+'.cpp' for x in 'head_cands vision lm_mat dflash'.split()]
 +['src/arch/qwen38/'+x+'.cpp' for x in 'expert_store head hc moe gdn qsa ple model drafter prefill prefix kv_spill'.split()]
 +['src/arch/muse/'+x+'.cpp' for x in 'engine_model engine_kernels kvqsa mix_kernels vision'.split()]+['src/engram_graft/graft_layer.cpp']
 +['tools/probe/dflash38.cpp','tools/probe/flags.cpp','win/main_win.cpp'])
XL=(fam('gemm','w4a16_rows onednn_pf')+fam('attention','gqa_rows gqa_staged gqa_fa gqa_seg gqa_sdpa qsa_pf qsa_pf2_xl')+fam('linear_attention','gdn_scan gdn_core16')+fam('moe','moe_rows_gu moe_aff_rows')+fam('encoder','vit_onednn')+['win/xl_shared.cpp'])
HOST=(fam('gemm','lora_ref')+fam('attention','qsa_ref')+fam('moe','moe_cpu')+fam('embed','ple_ref')+fam('encoder','vit_ref')+[K+'pack.cpp']
 +['src/model/'+x+'.cpp' for x in 'checkpoint adapter bulk_read row_reader route_counts route_record placement config registry vision kv_spill'.split()]
 +['src/arch/common/dflash_plan.cpp','src/arch/common/dspine_head.cpp']+['src/arch/qwen38/'+x+'.cpp' for x in 'arch experts ple_table mtp'.split()]
 +['src/arch/qwen35/'+x+'.cpp' for x in 'arch lora_plan trained_qsa'.split()]+['src/arch/llama/arch.cpp','src/arch/flint/arch.cpp']
 +['src/arch/muse/'+x+'.cpp' for x in 'config weights model arch'.split()]+['src/arch/'+a+'/'+x+'.cpp' for a in ('inkling2','nemotron_h','dory2','hy41') for x in 'config arch'.split()]+['src/engram_graft/'+x+'.cpp' for x in 'utf8_bridge graft_plan graft_adapter slot_tracker'.split()]+['src/arch/ds41/'+x+'.cpp' for x in 'engram_cache engram_rows loader_dequant loader_sha256'.split()]+['src/arch/deepseek41/ref_engram.cpp']+['src/arch/deepseek41/'+x+'.cpp' for x in 'arch config names layout'.split()]
 +['src/util/'+x+'.cpp' for x in 'json cards transport image image_png image_jpeg'.split()]+['win/posix_win.cpp'])
q=lambda p:str(p).replace('\\','/')
inc=f'-include {q(W/"posix_win.hpp")} -isystem {q(W/"posix")} -I{q(S/"include")} -I{q(S/"src/kernels")} -I{q(S/"src")} -I{q(S/"tools/probe")} -I{q(W)} -I{q(W/"sdk/include")}'
com=f'-std=c++20 -O3 -DNDEBUG -w -DNOMINMAX -D_USE_MATH_DEFINES -D_CRT_SECURE_NO_WARNINGS -D_CRT_DECLARE_NONSTDC_NAMES=0 {inc}'
T='-fsycl -fsycl-targets=spir64_gen'
TARGET=sys.argv[1] if len(sys.argv)>1 else 'server'
SRVDEV=['src/arch/qwen38/step_model.cpp','src/arch/qwen38/serve.cpp','src/arch/muse/serve.cpp','src/serve/backend.cpp','src/serve/registry.cpp','tools/server/main.cpp','tools/server/options.cpp']
SRVHOST=(['src/text/'+x+'.cpp' for x in 'tokenizer unicode json_constraint json_regex jinja chat_registry'.split()]+['src/text/chat/'+x+'.cpp' for x in 'nemochonk request template_qwen38 template_qwen4 template_nanbeige template_flint template_dsv41 parse_args parser_qwen3 parser_glm47 parser_dsv41 parser_muse parser_inkling formats'.split()]
 +['src/core/'+x+'.cpp' for x in 'engine sampler stub_engine batch_engine'.split()]+['src/server/'+x+'.cpp' for x in 'http server placeholder_literals responses messages'.split()]
 +['src/util/fetch.cpp','win/server/tls_win.cpp','win/server/wic.cpp','win/server/media_stub.cpp','win/server/build_rev.cpp','win/posix_net.cpp'])
DEV+=SRVDEV; HOST+=SRVHOST
out=['rule cc','  command = icpx $flags -MD -MF $out.d -c $in -o $out','  depfile = $out.d','  deps = gcc','  description = $in']
objs={}
for kind,lst,fl in (('dev',DEV,f'{com} {T}'),('xl',XL,f'{com} {T} -DXEN_BUILD_XL'),('host',HOST,f'{com} -O2 -fp-model=precise -fms-runtime-lib=dll')):
    for f in lst:
        o=f'obj/{kind}/'+f.replace('../','').replace('/','_')[:-4]+'.obj'; objs.setdefault(kind,[]).append(o)
        x=fl+(' -fp-model=precise' if f.endswith('encoder/vit.cpp') else '')
        if f in SRVDEV+SRVHOST and 'posix_net' not in f: x+=f' -include {q(W/"server/extra.hpp")}'
        if 'posix_net' in f: x='-std=c++20 -O2 -w -DNOMINMAX -fms-runtime-lib=dll'
        out+= [f'build {o}: cc {q((S/f).resolve()).replace(":","$:")}',f'  flags = {x}']
(B/'build.ninja').write_text('\n'.join(out)+'\n')
t=time.time()
r=subprocess.run(['ninja','-C',str(B),'-j','10','-k','0'],env=env,creationflags=LOW,capture_output=True,text=True,errors='replace')
L=r.stdout.splitlines(); print('compile rc',r.returncode,round(time.time()-t),'s'); 
if r.returncode:
    print('\n'.join(l[:260] for l in L if 'error' in l.lower() or 'FAILED' in l)[:9000]); sys.exit(1)
def syms(o):
    d=subprocess.run(['dumpbin','/symbols',str(B/o)],env=env,capture_output=True,text=True,errors='replace').stdout
    df,un=set(),set()
    for l in d.splitlines():
        m=re.match(r'\S+ [0-9A-F]+ (\S+)\s+\S+\s+(?:\(\))?\s*(External|WeakExternal)\s+\| (\S+)',l)
        if m: (un if m[1]=='UNDEF' else df).add(m[3])
    return df,un
from concurrent.futures import ThreadPoolExecutor
allo=objs['dev']+objs['host']+objs['xl']
with ThreadPoolExecutor(10) as ex: sy=dict(zip(allo,ex.map(syms,allo)))
own={}
for o in objs['dev']+objs['host']:
    for s in sy[o][0]: own.setdefault(s,o)
def closure(start):
    sel=list(start); have=set(sel); dd=set().union(*(sy[o][0] for o in sel)); i=0
    while i<len(sel):
        for u in sorted(sy[sel[i]][1]):  # sorted: the files' order decides how the GPU code is laid out
            if u not in dd and u in own and own[u] not in have: have.add(own[u]); sel.append(own[u]); dd|=sy[own[u]][0]
        i+=1
    return sel,dd
mains={'server':'tools_server_main','probe':'main_win'}
clo={k:closure([o for o in objs['dev'] if v in o]) for k,v in mains.items()}
exe,exed=clo[TARGET]
dll,dlld=closure(objs['xl'])
xd=set().union(*(sy[o][0] for o in objs['xl']))
und=set().union(*(sy[o][1] for e,_ in clo.values() for o in e))
und={u[6:] if u.startswith('__imp_') else u for u in und}
ex_=sorted(s for s in und if s not in exed and s in xd)
print('exe objects',len(exe),'of',len(objs['dev']+objs['host']),'| dll extra objects',[o for o in dll if '/xl/' not in o],'| exports',len(ex_))
old_def=(B/'xl.def').read_text() if (B/'xl.def').exists() else ''
(B/'xl.def').write_text('LIBRARY xenithium_kernels_xl\nEXPORTS\n'+'\n'.join('  '+s for s in ex_)+'\n')
def link(name,args,njobs):
    t=time.time(); rc,tx,n,new=gpucache.link(args,B,env,S/'build-win/gpu-cache',njobs,LOW)
    (B/f'link-{name}.log').write_text(tx,encoding='utf8')
    print('link',name,'rc',rc,round(time.time()-t),'s |',f'{new} of {n} GPU images compiled' if n else 'GPU code unchanged, reused',flush=True)
    if rc: print('\n'.join(l[:300] for l in tx.splitlines() if 'error' in l.lower() or 'unresolved' in l)[:6000]); sys.exit(1)
sd='-L'+q(W/'sdk/lib')
bk=['-Xsycl-target-backend=spir64_gen']
DLL=B/'xenithium_kernels_xl.dll'
need_dll=not DLL.exists() or (B/'xl.def').read_text()!=old_def or DLL.stat().st_mtime<max((B/o).stat().st_mtime for o in dll)
subprocess.run(['lib','/nologo','/machine:x64','/def:xl.def','/out:xl_import.lib'],cwd=B,env=env,capture_output=True)
# prelink: host symbols only (seconds), before the GPU code is compiled
_p=subprocess.run(['link','/nologo','/OUT:prelink.exe','/SUBSYSTEM:CONSOLE','/LIBPATH:'+q(ONE)+'/lib','/LIBPATH:'+q(W/'sdk/lib'),*exe,'xl_import.lib','clang_rt_builtins.lib','ze_loader.lib','sycl9.lib','sycl-devicelib-host.lib','libmmd.lib','libircmt.lib','svml_dispmd.lib','msvcrt.lib','oldnames.lib','ws2_32.lib','winmm.lib','secur32.lib','windowscodecs.lib','ole32.lib'],cwd=B,env=env,capture_output=True,text=True,errors='replace')
print('prelink rc',_p.returncode,'| relink dll',need_dll,flush=True)
if _p.returncode:
    if need_dll: (B/'xl.def').write_text(old_def)
    print('\n'.join(l[:300] for l in _p.stdout.splitlines() if 'error' in l.lower())[:6000]); sys.exit(1)
OUT={'server':'bline-server.exe','probe':'bline-probe.exe'}[TARGET]
jobs=[('exe',[*T.split(),*bk,'-device bmg',*exe,'xl_import.lib','clang_rt_builtins.lib',sd,'-lze_loader','-lws2_32','-lwinmm','-lsecur32','-lwindowscodecs','-lole32','-o',OUT],8)]
if need_dll: jobs.append(('dll',['-shared',*T.split(),*bk,'-device bmg -options -doubleGRF',*dll,'-ldnnl',sd,'-lze_loader','-Xlinker','/DEF:xl.def','-Xlinker','/IMPLIB:xenithium_kernels_xl.lib','-o','xenithium_kernels_xl.dll'],6))
def go(j):
    try: link(*j); return 0
    except SystemExit: return 1
with ThreadPoolExecutor(2) as ex: rc=list(ex.map(go,jobs))
if len(rc)>1 and rc[1]: (B/'xl.def').write_text(old_def)
if any(rc): sys.exit(1)
print('BUILT',OUT,(B/OUT).stat().st_size)
