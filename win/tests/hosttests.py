import pathlib,subprocess,sys
ONLY=sys.argv[1:]
# Builds and runs the project's fetch, image and vision host tests on Windows (after build.py server).
__file__=str(pathlib.Path(__file__).resolve().parent)  # build.py's own settings, read from its first half
src=(pathlib.Path(__file__).parent/'build.py').read_text(encoding='utf8').split("out=['rule cc'")[0]
sys.argv=['x','server']; exec(src)
(B/'t').mkdir(exist_ok=True)
from concurrent.futures import ThreadPoolExecutor
t=(S/'tests/test_fetch.cpp').read_text(encoding='utf8'); a="if (u::tls::available(&why)) server_cases(true, dir);"; assert t.count(a)==1
(B/'t/test_fetch.cpp').write_text(t.replace(a,"why = \"needs a TLS server; https is checked against real sites\"; if (false) server_cases(true, dir);"),encoding='utf8')
fl=com.split()+['-O1','-fp-model=precise','-fms-runtime-lib=dll','-include',q(W/'server/extra.hpp'),'-D','XENITHIUM_SOURCE_DIR="'+q(S)+'"']
h=lambda *n:['obj/host/'+x+'.obj' for x in n]
U=h('src_util_fetch','win_server_tls_win','win_server_wic','win_server_media_stub','win_posix_net','win_posix_win','src_util_image','src_util_image_png','src_util_image_jpeg','src_util_json')
L=['-lws2_32','-lsecur32','-lwindowscodecs','-lole32']
J={'fetch':(B/'t/test_fetch.cpp',['-include',q(W/'tests/test_extra.hpp')],U),'image':(S/'tests/test_image.cpp',['-Dpopen=_popen','-Dpclose=_pclose'],U),
   'vision_host':(S/'tests/test_vision_host.cpp',[],U+h('src_model_vision','src_model_config','src_kernels_pack')),
   'image_prefix':(S/'tests/test_image_prefix_host.cpp',[],U+h('src_core_batch_engine','src_core_engine','src_core_sampler','src_model_kv_spill')),
   'prefix_cache_images':(S/'tests/test_prefix_cache_images.cpp',[],U+h('src_core_batch_engine','src_core_engine','src_core_sampler','src_model_kv_spill')),
   'chat_muse':(S/'tests/test_chat_muse.cpp',[],U+h(*['src_text_'+x for x in 'tokenizer unicode json_constraint json_regex jinja chat_registry'.split()],
     *['src_text_chat_'+x for x in 'nemochonk request template_qwen38 template_qwen4 template_nanbeige template_flint template_dsv41 parse_args parser_qwen3 parser_glm47 parser_dsv41 parser_muse parser_inkling formats'.split()]))}
def go(k):
    f,x,o=J[k]
    if not f.exists(): return k,'no such test: '+str(f)
    r=subprocess.run(['icpx',*fl,*x,q(f),*o,*(['-fsycl','-L'+q(W/'sdk/lib'),'-lze_loader'] if k=='vision_host' else []),'clang_rt_builtins.lib','-lucrt','-lvcruntime','-lmsvcrt','-lmsvcprt',*L,'-o',f't/{k}.exe'],cwd=B,env=env,creationflags=LOW,capture_output=True,text=True,errors='replace')
    if r.returncode: return k,'BUILD FAILED\n'+'\n'.join(l[:260] for l in (r.stdout+r.stderr).splitlines() if 'error' in l or 'unresolved' in l)[:1800]
    r=subprocess.run([str(B/f't/{k}.exe')],cwd=S,env=env,capture_output=True,text=True,errors='replace',timeout=200); return k,f'exit {r.returncode}\n'+(r.stdout+r.stderr)[-2200:]
with ThreadPoolExecutor(3) as ex:
    for k,v in ex.map(go,[k for k in J if not ONLY or k in ONLY]): print('==',k,v,flush=True)
