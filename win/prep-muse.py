# Muse-Glimmer: writes the layer norms of Meta's official INT4 checkpoint into the small base pack (embedding, lm_head, final norm).
# usage: prep-muse.py OFFICIAL_INT4_DIR BASE_DIR
import json,pathlib,struct,sys
src,dst=map(pathlib.Path,sys.argv[1:3]); wm=json.loads((src/'model.safetensors.index.json').read_text())['weight_map']; H={}; hdr={}; data=[]; at=0
for n in sorted(k for k in wm if k.startswith('model.language_model.layers.') and k.endswith('norm.weight')):
    p=src/wm[n]
    if p not in H:
        with open(p,'rb') as f: k=struct.unpack('<Q',f.read(8))[0]; H[p]=(json.loads(f.read(k)),8+k)
    t=H[p][0][n]; a,b=t['data_offsets']
    with open(p,'rb') as f: f.seek(H[p][1]+a); d=f.read(b-a)
    hdr[n]=dict(dtype=t['dtype'],shape=t['shape'],data_offsets=[at,at+len(d)]); data.append(d); at+=len(d)
assert len(hdr)==208,len(hdr)
h=json.dumps(hdr).encode(); h+=b' '*(-len(h)%8)
(dst/'layer-norms.safetensors').write_bytes(struct.pack('<Q',len(h))+h+b''.join(data)); print('208 norms,',at,'bytes')
