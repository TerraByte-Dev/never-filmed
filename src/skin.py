# skin.py: the marble, plaster, stone, paint and lettering. Made from filtered noise and typed text, no photographs.
import numpy as np, sys, os, io, re, glob, tokenize, keyword, cv2, shapefile
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from scipy.spatial import cKDTree
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'; HERE=os.path.dirname(os.path.abspath(__file__)); S=2048
TEX=[]
def put(a): TEX.append(np.ascontiguousarray(a,'<f4'))
def fn(n,beta,lo,hi,seed,ax=1.,ay=1.):                 # noise with a chosen band of sizes; it tiles
    r=np.random.default_rng(seed); f=np.fft.rfft2(r.normal(size=(n,n))); ky=np.fft.fftfreq(n)[:,None]*n*ay; kx=np.fft.rfftfreq(n)[None]*n*ax; k=np.hypot(kx,ky); k[0,0]=1
    f*=k**(-beta/2)*np.exp(-(k/hi)**4)*(1-np.exp(-(k/lo)**4)); f[0,0]=0; a=np.fft.irfft2(f,(n,n)); return (a/a.std()).astype('f4')
def warp(a,dx,dy):
    n=a.shape[0]; y,x=np.mgrid[0:n,0:n].astype('f4'); return cv2.remap(np.pad(a,((0,n//2),(0,n//2)),'wrap').astype('f4'),(x+dx)%n,(y+dy)%n,cv2.INTER_LINEAR)
def grad(h,px): return ((np.roll(h,-1,1)-np.roll(h,1,1))/(2*px)).astype('f4'),((np.roll(h,-1,0)-np.roll(h,1,0))/(2*px)).astype('f4')
def sst(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def mix(a,b,t): return a+(b-a)*t
def col(c): return np.array(c,'f4')[None,None]
def cells(n,k,seed):                                    # cracks run along the borders of random cells
    r=np.random.default_rng(seed); p=r.random((k,2)); P=np.concatenate([p+[i,j] for i in(-1,0,1) for j in(-1,0,1)]); m=n//2; y,x=np.mgrid[0:m,0:m]; d,i=cKDTree(P).query(np.stack([(y+.5)/m,(x+.5)/m],-1).reshape(-1,2),k=2,workers=-1); e=(d[:,1]-d[:,0]).reshape(m,m).astype('f4'); return np.maximum(cv2.resize(e,(n,n),interpolation=cv2.INTER_CUBIC),0)
# 0: four plain noises for large, slow variation
put(np.stack([fn(1024,2.2,1,60,1),fn(1024,1.6,3,200,2),fn(1024,2.6,1,18,3),fn(1024,1.0,12,400,4)],-1))
# 1: white marble, 2: black marble (rgb + extra roughness). 2 m across
def marble(dark):
    s=100 if dark else 10; w1=fn(S,3.0,1,20,s)*70+fn(S,2.0,10,300,s+2)*5; w2=fn(S,3.0,1,20,s+1)*70+fn(S,2.0,10,300,s+3)*5; y,x=np.mgrid[0:S,0:S]/S; v=np.zeros((S,S),'f4'); r=np.random.default_rng(s)
    for q in range(7):                                  # long fractures, each in its own direction, thick here and hair-thin there
        a,b=[(1,1),(2,1),(1,2),(1,-1),(3,1),(2,-1),(1,3)][q]; n=np.sin(2*np.pi*(a*x+b*y+r.random())+0*x).astype('f4'); n=warp(n,w1*(1+.4*q%2),w2)/(2*np.pi*np.hypot(a,b)); th=np.exp((.55 if dark else .9)*fn(S,2.4,2,40,s+30+q)-(6.35 if dark else 4.9)-.12*q); on=sst(-.2,1.0,fn(S,2.6,1,8,s+40+q)); v=np.maximum(v,on*np.exp(-(np.abs(n)/th)**1.1)*(1-.08*q))
    for k,am,q in ((26,.8,0),(90,.55,1)):                # finer cracks between them
        e=warp(cells(S,k,s+50+q),w1*.8,w2*.8); v=np.maximum(v,am*np.exp(-(e/(.0019 if dark else .0040))**1.05)*sst(.75 if dark else .25,1.6 if dark else 1.25,fn(S,2.4,1,14,s+60+q)))
    cl=warp(fn(S,2.7,1,30,s+5),w1*1.6,w2*1.6); fine=fn(S,.6,120,900,s+6)
    if dark: c=mix(col((.0155,.0155,.0175)),col((.036,.0355,.037)),sst(-1,2.2,cl)[...,None])*(1+.10*fine[...,None]); c=mix(c,col((.60,.585,.55)),np.clip(v*.95,0,1)[...,None])
    else: v=nd.gaussian_filter(v,2.2,mode='wrap')*.8+v*.35; c=mix(col((.66,.645,.615)),col((.45,.45,.45)),(sst(.0,2.2,cl)*.75)[...,None])*(1+.018*fine[...,None]); c=mix(c,col((.27,.28,.30)),np.clip(v*.62,0,1)[...,None])
    put(np.concatenate([np.clip(c,.010,.86),(.5+.25*fn(S,1.8,2,200,s+7))[...,None]],-1))
marble(False); marble(True)
# 3,4: warm limestone. 1.6 m across
px=1.6/S; big=fn(S,2.4,1,20,30); mid=fn(S,1.8,8,150,31); fine=fn(S,.7,120,900,32); pit=fn(S,1.2,60,420,33); pits=sst(1.75,2.7,pit)*sst(-.8,1.2,fn(S,2.4,2,12,34)); streak=fn(S,2.0,1,120,35,3.2,.25)
h=(.00042*mid+.00016*fine-.0026*pits+.0009*fn(S,2.6,2,30,36)); gx,gy=grad(h,px)
c=mix(col((.56,.475,.37)),col((.66,.59,.49)),sst(-1.6,1.6,big+.5*mid)[...,None]); c=mix(c,col((.40,.345,.275)),(.42*sst(.5,2.4,streak+.4*big))[...,None]); c=c*(1+.055*fine[...,None]+.045*mid[...,None]); c=mix(c,col((.20,.165,.125)),(pits*.8)[...,None])
put(np.concatenate([np.clip(c,.03,.82),h[...,None]*1000],-1)); put(np.stack([gx,gy,np.clip(.62+.08*mid,.3,1),pits],-1))
# 5,6: old lime plaster. 3 m across
px=3.0/S; e=cells(S,34,50); wv=fn(S,2.4,3,60,51); e=warp(e,wv*14,fn(S,2.4,3,60,52)*14); cr=np.exp(-(e/.0021)**1.3)*sst(-.1,.9,fn(S,2.8,1,6,53)); e2=warp(cells(S,240,54),wv*7,-wv*6); cr2=np.exp(-(e2/.0016)**1.2)*sst(.7,1.7,fn(S,2.8,1,8,55))*.6; cr=np.maximum(cr,cr2)
tr=fn(S,2.2,3,70,56,1,.55); mid=fn(S,1.7,10,220,57); fine=fn(S,.6,150,950,58); fl=sst(1.55,1.75,fn(S,2.7,2,40,59)+.35*mid*.4)
h=.0011*tr+.00026*mid+.00015*fine-.0016*cr-.0018*nd.gaussian_filter(fl,1.2,mode='wrap'); gx,gy=grad(h,px); big=fn(S,2.8,1,10,60)
c=mix(col((.66,.575,.455)),col((.77,.71,.61)),sst(-1.5,1.5,big+.45*tr)[...,None])*(1+.045*fine[...,None]+.045*mid[...,None]); c=mix(c,col((.58,.44,.30)),(.28*sst(.4,2.2,fn(S,2.5,1,24,61)))[...,None]); c=mix(c,col((.50,.455,.39)),(fl*.75)[...,None]); c=mix(c,col((.16,.125,.095)),np.clip(cr*.8,0,1)[...,None])
put(np.concatenate([np.clip(c,.03,.85),h[...,None]*1000],-1)); put(np.stack([gx,gy,np.clip(.8+.05*mid,.3,1),fl],-1))
# 7,8: the painted sky of the ceiling. 3 m across
e=warp(cells(S,420,70),wv*5,-wv*4); cq=np.exp(-(e/.0011)**1.2)*sst(-.6,1.2,fn(S,2.6,1,10,71)); e=warp(cells(S,18,72),wv*22,tr*20); cr=np.exp(-(e/.0024)**1.2)*sst(-.2,.8,fn(S,2.8,1,5,73)); big=fn(S,2.7,1,12,74); mid=fn(S,1.8,8,160,75); br=fn(S,1.6,8,300,76,.35,2.2); fine=fn(S,.6,150,950,77); fl=sst(1.72,1.95,fn(S,2.5,2,60,78)+.32*fn(S,1.6,20,300,79))
c=mix(col((.030,.062,.185)),col((.058,.118,.300)),sst(-1.6,1.6,big+.5*mid)[...,None])*(1+.10*br[...,None]+.05*fine[...,None]); c=mix(c,col((.17,.21,.29)),(.36*sst(.6,2.4,fn(S,2.4,1,30,80)))[...,None]); c=mix(c,col((.55,.485,.385)),fl[...,None]); c=mix(c,col((.10,.09,.085)),np.clip(cr*.8+cq*.30,0,1)[...,None])
h=.0008*tr+.00016*mid-.0012*cr-.0003*cq-.0009*nd.gaussian_filter(fl,1.,mode='wrap'); gx,gy=grad(h,px); put(np.concatenate([np.clip(c,.012,.8),h[...,None]*1000],-1)); put(np.stack([gx,gy,.75+.05*mid,fl],-1))
# 9..14: carved lettering and the two globes: (height, slope x, slope y, inside)
def font(sz): return ImageFont.truetype('/usr/share/fonts/truetype/cardo/Cardo104s.ttf',sz)
def carve(lines,w,h,wm,size,track=.10,lead=1.42,depth=.006):
    im=Image.new('L',(w,h),0); d=ImageDraw.Draw(im); f=font(size); y=h/2-(len(lines)-1)*size*lead/2
    for ln in lines:
        ws=[f.getlength(ch) for ch in ln]; tot=sum(ws)+track*size*(len(ln)-1); x=w/2-tot/2
        for ch,cw in zip(ln,ws): d.text((x,y),ch,font=f,fill=255,anchor='lm'); x+=cw+track*size
        y+=size*lead
    a=np.asarray(im,'f4')/255; px=wm/w; dist=nd.distance_transform_edt(a>.5)*px; H=-np.minimum(dist*1.1,depth); H=nd.gaussian_filter(H,.8); gy,gx=np.gradient(H,px); put(np.stack([H*1000,gx,gy,nd.gaussian_filter(a,.7)],-1))
N=sum(1 for g in ('hall.py','skin.py','walk.cpp','step.py','film.py','sound.py') if os.path.exists(f'{HERE}/{g}') for _ in open(f'{HERE}/{g}'))
carve(['NOBODY HAS','EVER WALKED','HERE'],1340,780,1.34,150); carve(['THIS WALL IS','ONE LINE OF','CODE'],1340,780,1.34,142); carve(['LOOK UP','THE STARS ARE','ASTERISKS'],1340,780,1.34,136); carve(['TERRABYTE'],2600,440,2.60,268,track=.16,depth=.012)
W,H=2048,1024; im=Image.new('L',(W,H),0); d=ImageDraw.Draw(im)
for s in shapefile.Reader(shp=open(f'{HERE}/../land.shp','rb')).shapes():                # coastlines: Natural Earth, public domain
    pr=list(s.parts)+[len(s.points)]
    for a,b in zip(pr[:-1],pr[1:]): d.polygon([((x+180)/360*W,(90-y)/180*H) for x,y in s.points[a:b]],fill=255)
land=nd.gaussian_filter(np.asarray(im,'f4')/255,1.6); y,x=np.mgrid[0:H,0:W]; ln=lambda q,n,w:np.exp(-((((q*n+.5)%1)-.5)/w)**2); g=np.maximum(ln(x/W,24,.022),ln(y/H,12,.022)); hh=.004*land+.0012*land*nd.gaussian_filter(np.random.default_rng(3).normal(size=(H,W)),5,mode='wrap')*10-.0010*g*(1-land); gy,gx=np.gradient(hh,.00083); put(np.stack([hh*1000,gx,gy,land],-1))
r=np.random.default_rng(12); im=Image.new('L',(W,H),0); d=ImageDraw.Draw(im); st=np.stack([r.random(150)*W,H*np.arccos(1-2*r.random(150))/np.pi],-1); t=cKDTree(st)
for i,(sx,sy) in enumerate(st):
    q=r.choice([3,4,5,7]); 
    for j in t.query(st[i],k=3)[1][1:]: 
        if r.random()<.55: d.line([sx,sy,*st[j]],fill=120,width=3)
    d.ellipse([sx-q*1.6,sy-q*1.6,sx+q*1.6,sy+q*1.6],fill=255)
star=nd.gaussian_filter(np.asarray(im,'f4')/255,1.1); hh=.0035*star-.0010*g*(1-star); gy,gx=np.gradient(hh,.00083); put(np.stack([hh*1000,gx,gy,star],-1))
# 15,16: oak boards, roof and leaf tones share one grain. 2 m across
gr=fn(S,1.5,2,700,90,.12,6.); gr2=fn(S,2.2,1,60,91,.15,3.); c=mix(col((.115,.062,.030)),col((.235,.140,.072)),sst(-1.6,1.8,gr2+.6*gr)[...,None])*(1+.12*gr[...,None]); px=2./S; bd=((np.arange(S)/S*2/.155)%1); gap=np.exp(-((np.minimum(bd,1-bd))/.03)**2)[None].repeat(S,0); h=.0005*gr-.004*gap; gx,gy=grad(h.astype('f4'),px); put(np.concatenate([np.clip(c*(1-.8*gap[...,None]),.01,.6),h[...,None]*1000],-1)); put(np.stack([gx,gy,.55+.08*gr,gap],-1))
with open(f'{OUT}/tex.bin','wb') as f:
    np.array([len(TEX)],'<i4').tofile(f)
    for t in TEX: np.array([t.shape[1],t.shape[0],t.shape[2]],'<i4').tofile(f); t.tofile(f)
# the letters, and this film's own source as one long ribbon of text
CW,CH=40,72; at=np.zeros((96,CH,CW),'f4'); f=ImageFont.truetype('/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf' if os.path.exists('/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf') else glob.glob('/usr/share/fonts/truetype/jetbrains-mono/*Medium*')[0],60)
for i in range(1,95): im=Image.new('L',(CW,CH),0); ImageDraw.Draw(im).text((CW/2,CH*.76),chr(32+i),font=f,fill=255,anchor='ms'); at[i]=np.asarray(im,'f4')/255
txt=[];cls=[]
KW=set(keyword.kwlist)|set('float int void return if else for while struct static const inline auto bool V3 true false break continue sizeof unsigned long double char switch case'.split())
note=' /* you paused. good. now name a place. */ '
src=[open(f'{HERE}/{g}').read() for g in ('walk.cpp','hall.py','step.py','sound.py','film.py','skin.py') if os.path.exists(f'{HERE}/{g}')]
pat=re.compile(r'(//[^\n]*|#(?!include|define|pragma)[^\n]*|/\*.*?\*/)|("(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\')|(\b\d*\.?\d+(?:e-?\d+)?f?\b)|(\b[A-Za-z_]\w*\b)|(\s+)|(.)',re.S)
for k,s in enumerate(src):
    s=s.encode('ascii','ignore').decode()
    for m in pat.finditer(s):
        w=m.group(0); g=m.lastindex
        if g==5: w=' '; c=0
        elif g==1: w=re.sub(r'\s+',' ',w)+' '; c=1
        elif g==2: c=2
        elif g==3: c=3
        elif g==4: c=4 if w in KW else 0
        else: c=5
        txt.append(w); cls.append(np.full(len(w),c,'u1'))
    txt.append(note); cls.append(np.full(len(note),6,'u1'))
t=''.join(txt); a=np.frombuffer(t.encode('ascii'),'u1').astype('i4')-32; a=np.clip(a,0,94).astype('u1'); c=np.concatenate(cls)
with open(f'{OUT}/code.bin','wb') as f: np.array([CW,CH,len(a)],'<i4').tofile(f); at.astype('<f4').tofile(f); a.tofile(f); c.tofile(f)
print('textures',len(TEX),'characters of source',len(a),'lines',N)
if '-show' in sys.argv:
    sh=[np.clip(t[::4,::4,:3],0,1)**.4545 for t in (TEX[1],TEX[2],TEX[3],TEX[5],TEX[7],TEX[15])]; sh=[cv2.resize(x,(512,512)) for x in sh]; cv2.imwrite(f'{OUT}/skin.jpg',(np.concatenate([np.concatenate(sh[:3],1),np.concatenate(sh[3:],1)],0)[...,::-1]*255).astype('u1'))
    q=[cv2.resize(np.clip(.6+t[...,1]*.5-t[...,2]*.5,0,1),(700,400)) for t in TEX[9:15]]; cv2.imwrite(f'{OUT}/carve.jpg',(np.concatenate([np.concatenate(q[:3],1),np.concatenate(q[3:],1)],0)*255).astype('u1'))
