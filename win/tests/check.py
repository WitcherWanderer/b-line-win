# Checks the server the way chat clients and coding agents use it.  usage: check.py PORT
import http.client,json,sys,threading,time,socket
P=int(sys.argv[1]); M='Qwen4-35B-A3B-BLine-B70'; bad=0
def req(method,path,body=None,t=600):
    c=http.client.HTTPConnection('127.0.0.1',P,timeout=t); c.request(method,path,json.dumps(body) if body is not None else None,{'Content-Type':'application/json'})
    r=c.getresponse(); d=r.read().decode('utf8','replace'); c.close(); return r.status,d
def stream(body,stop=None,t=600):
    c=http.client.HTTPConnection('127.0.0.1',P,timeout=t); c.request('POST','/v1/chat/completions',json.dumps(body|{'stream':True}),{'Content-Type':'application/json'})
    r=c.getresponse(); txt=think='';calls={};fin=None;n=0;done=False
    while True:
        l=r.readline()
        if not l: break
        l=l.decode('utf8').strip()
        if l=='data: [DONE]': done=True; break
        if not l.startswith('data: '): continue
        n+=1
        for ch in json.loads(l[6:]).get('choices',[]):
            d=ch.get('delta',{}); txt+=d.get('content') or ''; think+=d.get('reasoning') or d.get('reasoning_content') or ''; fin=ch.get('finish_reason') or fin
            for x in d.get('tool_calls') or []:
                e=calls.setdefault(x['index'],{'name':'','args':''}); f=x.get('function',{}); e['name']+=f.get('name') or ''; e['args']+=f.get('arguments') or ''
        if stop and n>=stop: c.sock and c.sock.close(); c.close(); return None
    c.close(); return dict(text=txt,think=think,calls=list(calls.values()),fin=fin,done=done,n=n)
def ok(name,cond,info=''):
    global bad; bad+=not cond; print(('PASS ' if cond else 'FAIL ')+name,'|',str(info)[:230].replace('\n','\\n'),flush=True)
def msg(t,**k): return dict(model=M,messages=[{'role':'user','content':t}],temperature=0,chat_template_kwargs={'enable_thinking':False})|k
def metric(n):
    s=0
    for l in req('GET','/metrics')[1].splitlines():
        if l.startswith(n) and l[len(n):len(n)+1] in ('{',' '): s+=float(l.rsplit(' ',1)[1])
    return s
def T(name,f):
    try: f()
    except Exception as e: ok(name,False,repr(e))
s,d=req('GET','/health'); ok('health',s==200,d)
s,d=req('GET','/v1/models'); ok('model list',s==200 and M in d,d)
def t1():
    s,d=req('POST','/v1/chat/completions',msg('What is 17*23? Answer with the number only.',max_tokens=20)); j=json.loads(d); ok('plain answer',s==200 and '391' in j['choices'][0]['message']['content'],j['choices'][0]['message']['content'])
def t2():
    r=stream(msg('Reply with exactly this line: Grüße, 東京 🚀 naïve',max_tokens=60)); ok('streaming + non-English text',r['done'] and '東京' in r['text'] and '🚀' in r['text'] and 'Grüße' in r['text'],r)
def t3():
    r=stream(msg('Is 221 prime? Answer yes or no with the factors.',max_tokens=3000,chat_template_kwargs={'enable_thinking':True})); ok('thinking kept apart from the answer',len(r['think'])>20 and '13' in r['text'] and '</think>' not in r['text'],(len(r['think']),r['text']))
tools=[{'type':'function','function':{'name':'read_file','description':'Read a file','parameters':{'type':'object','properties':{'path':{'type':'string'},'limit':{'type':'integer'}},'required':['path']}}}]
def t4():
    r=stream(msg('Read the first 40 lines of src\\main.py using the tool.',tools=tools,max_tokens=200)); a=json.loads(r['calls'][0]['args']); ok('tool call (streamed)',r['calls'][0]['name']=='read_file' and 'main.py' in a['path'] and r['fin']=='tool_calls',r['calls'])
    m=msg('');m['messages']=[{'role':'user','content':'What does note.txt say? Use the tool.'},{'role':'assistant','content':'','tool_calls':[{'id':'c1','type':'function','function':{'name':'read_file','arguments':'{"path":"note.txt"}'}}]},{'role':'tool','tool_call_id':'c1','content':'The meeting moved to 15:40 on Thursday.'}]
    s,d=req('POST','/v1/chat/completions',m|{'tools':tools,'max_tokens':80}); t=json.loads(d)['choices'][0]['message']['content']; ok('answer from a tool result','15:40' in (t or ''),t)
def t5():
    sc={'type':'object','properties':{'city':{'type':'string'},'population_millions':{'type':'number'}},'required':['city','population_millions'],'additionalProperties':False}
    s,d=req('POST','/v1/chat/completions',msg('Give the capital of France and its population.',max_tokens=100,response_format={'type':'json_schema','json_schema':{'name':'x','schema':sc,'strict':True}})); t=json.loads(d)['choices'][0]['message']['content']; j=json.loads(t); ok('JSON schema output',set(j)=={'city','population_millions'},t)
def t6():
    out=[None]*6; q=[('Name the capital of '+c+'. One word.',a) for c,a in (('Japan','Tokyo'),('Italy','Rome'),('Kenya','Nairobi'),('Peru','Lima'),('Norway','Oslo'),('Egypt','Cairo'))]
    th=[threading.Thread(target=lambda i=i:out.__setitem__(i,stream(msg(q[i][0],max_tokens=20)))) for i in range(6)]; [t.start() for t in th]; [t.join(120) for t in th]
    ok('6 requests at once (4 slots)',all(o and q[i][1] in o['text'] for i,o in enumerate(out)),[o and o['text'] for o in out])
def t7():
    for _ in range(3): stream(msg('Write a 3000 word essay on rivers.',max_tokens=4000),stop=5)
    t=time.time()
    while time.time()-t<20 and metric(RUN)>0: time.sleep(.1)
    ok('leaving mid-answer frees the slot',metric(RUN)==0,f'idle after {time.time()-t:.1f} s')
def t8():
    ok('wrong model refused',req('POST','/v1/chat/completions',msg('x')|{'model':'nope'})[0]==404); s,d=req('POST','/v1/chat/completions',{'model':M}); ok('bad request refused',s==400,d)
    m=msg('');m['messages'][0]['content']=[{'type':'text','text':'what is this'},{'type':'image_url','image_url':{'url':'data:image/png;base64,iVBORw0KGgo='}}]; s,d=req('POST','/v1/chat/completions',m); ok('image refused with a clear error',400<=s<500,(s,d))
def t9():  # a conversation that grows: the second turn must reuse the first one's work
    doc='\n'.join(f'Line {i}: the {["red","blue","green"][i%3]} box number {i*7919%10007} is on shelf {i%83}.' for i in range(9000))
    doc=doc.replace('Line 4400:','Line 4400: (the secret word is marmalade-77)')
    m=msg(doc+'\n\nWhat is the secret word? Reply with it only.',max_tokens=20); t=time.time(); s,d=req('POST','/v1/chat/completions',m); a=time.time()-t; j=json.loads(d); x=j['choices'][0]['message']['content']; n=j['usage']['prompt_tokens']
    ok('long prompt, fact found','marmalade-77' in x,f'{n} tokens in {a:.1f} s = {n/a:.0f} tok/s: {x}')
    m['messages']+=[{'role':'assistant','content':x},{'role':'user','content':'Spell that word backwards? Just try.'}]; t=time.time(); s,d=req('POST','/v1/chat/completions',m); b=time.time()-t; ok('follow-up turn reuses the prompt',s==200 and b<a/3,f'{b:.2f} s against {a:.1f} s')
mt=req('GET','/metrics')[1]; RUN=next((l.split('{')[0].split(' ')[0] for l in mt.splitlines() if 'running' in l and not l.startswith('#')),'none'); print('running metric:',RUN)
for n,f in (('plain',t1),('stream',t2),('thinking',t3),('tools',t4),('schema',t5),('parallel',t6),('cancel',t7),('errors',t8),('long',t9)): T(n,f)
s,d=req('GET','/health'); ok('still healthy at the end',s==200,d)
print('ALL PASS' if not bad else f'{bad} FAILED'); sys.exit(bad>0)
