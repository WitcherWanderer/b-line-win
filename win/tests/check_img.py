# Image checks: attached files, web links, refusals.  usage: check_img.py PORT (after mkimg.ps1)
import base64,http.client,json,pathlib,sys,threading,time
P=int(sys.argv[1]); D=pathlib.Path(__file__).resolve().parents[2]/'build-win/testimg'; bad=0
def ask(text,*urls,n=200,t=120):
    c=[{'type':'image_url','image_url':{'url':u}} for u in urls]+[{'type':'text','text':text}]
    b=dict(model='Qwen4-35B-A3B-BLine-B70',messages=[{'role':'user','content':c}],temperature=0,max_tokens=n,chat_template_kwargs={'enable_thinking':False}); s=time.time()
    h=http.client.HTTPConnection('127.0.0.1',P,timeout=t); h.request('POST','/v1/chat/completions',json.dumps(b),{'Content-Type':'application/json'}); r=h.getresponse(); d=json.loads(r.read())
    return r.status,(d['choices'][0]['message']['content'] if r.status==200 else d['error']['message']),time.time()-s
def f(n,mime=None): return f"data:image/{mime or n.split('.')[-1].replace('jpg','jpeg')};base64,"+base64.b64encode((D/n).read_bytes()).decode()
def ok(name,c,r): global bad; bad+=not c; print('PASS' if c else 'FAIL',name,'|',f'{r[2]:.1f} s',r[0],r[1][:260].replace('\n',' / '),flush=True)
Q='List every shape with its colour from left to right, then give the text in the image exactly.'
for n in ('shapes.png','shapes.jpg','shapes.gif','shapes.bmp'):
    r=ask(Q,f(n)); l=r[1].lower(); i=[l.find(x) for x in ('red','blue','green')]; ok('attached '+n,r[0]==200 and -1<i[0]<i[1]<i[2] and 'circle' in l and 'triangle' in l and '58213' in l,r)
r=ask('Transcribe this table exactly.',f('table.png'),n=400); want=['120','14.75','35','62.10','219.99','17','48.35','KX-7742','14 March 2027','Gasket','Copper']; ok('small text in a table',all(x in r[1] for x in want),r); print('     missing:',[x for x in want if x not in r[1]])
r=ask('Which image is plain orange on white, the first or the second? And what order number is in the other one?',f('orange.png'),f('shapes.png')); ok('two images in one message','first' in r[1].lower() and '58213' in r[1],r)
W='https://www.gstatic.com/webp/gallery/'
for name,u in (('https link, JPEG',W+'1.jpg'),('https link, WebP',W+'1.webp'),('https link, PNG','https://www.gstatic.com/webp/gallery3/1.png'),('http link','http://www.gstatic.com/webp/gallery/2.jpg'),('https on another server (Wikimedia)','https://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png'),('link that redirects','https://commons.wikimedia.org/wiki/Special:FilePath/PNG_transparency_demonstration_1.png')):
    r=ask('Describe this image in one sentence.',u); ok(name,r[0]==200 and len(r[1])>15,r)
for name,u,w in (('this computer','http://127.0.0.1:%d/health'%P,'loopback'),('localhost by name','http://localhost/x.png','loopback'),('home network','http://192.168.1.1/x.png','private'),('expired certificate','https://expired.badssl.com/','expired'),('wrong host certificate','https://wrong.host.badssl.com/','another host'),('self-signed certificate','https://self-signed.badssl.com/','not trusted'),('missing page',W+'nope-404.jpg','404'),('web page, not an image','https://www.gstatic.com/generate_204',''),('local file','file:///C:/Windows/win.ini','file:')):
    r=ask('x',u); ok('refused: '+name,r[0]==400 and w in r[1],r)
for name,b in (('damaged PNG',(D/'shapes.png').read_bytes()[:900]),('damaged WebP',b'RIFF\x20\0\0\0WEBPVP8 '+b'\1'*30)):
    r=ask('x','data:image/png;base64,'+base64.b64encode(b).decode()); ok('refused: '+name,r[0]==400,r)
o=[None]*4; th=[threading.Thread(target=lambda i=i:o.__setitem__(i,ask(Q,f('shapes.png')) if i%2 else ask('Transcribe this table exactly.',f('table.png'),n=300))) for i in range(4)]; [t.start() for t in th]; [t.join() for t in th]
ok('4 image requests at once',all(o[i] and o[i][0]==200 and ('58213' if i%2 else '219.99') in o[i][1] for i in range(4)),o[0])
print('ALL PASS' if not bad else f'{bad} FAILED'); sys.exit(bad>0)
