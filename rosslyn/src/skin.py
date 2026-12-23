# skin.py: sandstone, chisel marks, old oak, chipped enamel. Noise and one free font, no photographs.
import numpy as np, sys, os, io, re, glob, tokenize, keyword, cv2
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
# 0: four plain noises for large, slow variation
put(np.stack([fn(1024,2.2,1,60,1),fn(1024,1.6,3,200,2),fn(1024,2.6,1,18,3),fn(1024,1.0,12,400,4)],-1))
# 1: pale sandstone, 2.4 m across: faint beds, grains, a little iron. 2: how a chisel leaves it
w1=fn(S,3.0,1,20,10)*11; bed=warp(fn(S,1.8,2,160,11,.62,1.3),w1,w1.T); fine=fn(S,.5,150,900,12); c=mix(col((.50,.435,.350)),col((.640,.575,.480)),sst(-2.2,2.2,bed+.30*fine)[...,None])*(1+.07*fine[...,None]); c=mix(c,col((.47,.33,.215)),(.42*sst(1.1,2.7,warp(fn(S,2.3,2,40,13),w1,w1.T)))[...,None]); put(np.concatenate([np.clip(c,.02,.8),fine[...,None]],-1))
y,x=np.mgrid[0:S,0:S].astype('f4')/S; wob=fn(S,2.6,1,30,20)*.010; d=(x*34+y*47+wob*47)%1; tool=np.where(d<.8,d/.8,(1-d)/.2)*sst(-1.1,.6,fn(S,2.2,3,60,21)); pit=sst(1.3,2.6,fn(S,1.0,40,500,22)); h=.0011*tool-.0016*pit+.00030*fine+.0010*fn(S,2.4,4,60,23); gx,gy=grad(h.astype('f4'),2.4/S); put(np.stack([gx,gy,fn(S,2.0,2,90,24),pit],-1))
# 3: old oak, 2 m across
gr=fn(S,1.5,2,700,90,.12,6.); gr2=fn(S,2.2,1,60,91,.15,3.); fg=warp(fn(S,2.4,1,24,92,.5,1.6),fn(S,2.6,1,20,93)*40,fn(S,2.6,1,20,94)*40); c=mix(col((.055,.036,.022)),col((.150,.100,.060)),sst(-1.7,1.8,.8*gr2+.55*gr+.7*np.sin(fg*5))[...,None])*(1+.14*gr[...,None]); put(np.concatenate([np.clip(c,.01,.6),gr[...,None]],-1))
# 4: the sign, two plates of white enamel, .86 x .27 m each: letters, border, chips down to the iron, rust that ran
FAT=[f for f in ('/usr/share/fonts/truetype/noto/NotoSans-Black.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf') if os.path.exists(f)][0]
def lay(d,t,cx,cy,size,wide):                          # one line of letters, spread to a set width
    f=ImageFont.truetype(FAT,size); ws=[f.getlength(c) for c in t]; g=(wide-sum(ws))/max(len(t)-1,1); x=cx-wide/2
    for c,w in zip(t,ws): d.text((x,cy),c,font=f,fill=255,anchor='lm'); x+=w+g
w_,h_=2048,1286; A=Image.new('L',(w_,h_),0); D=ImageDraw.Draw(A); lay(D,'NO',w_/2,h_*.25,560,900); lay(D,'FILMING INSIDE',w_/2,h_*.75,236,1800)
for y0 in (0,h_/2): D.rounded_rectangle((34,y0+34,w_-35,y0+h_/2-35),40,outline=255,width=15)
m=nd.gaussian_filter(np.asarray(A,'f4')/255,1.1); y,x=np.mgrid[0:h_,0:w_].astype('f4'); v=y%(h_/2); e=np.minimum(np.minimum(x,w_-x),np.minimum(v,h_/2-v)); n1=cv2.resize(fn(1024,1.7,3,200,300),(w_,h_)); n2=cv2.resize(fn(1024,1.2,8,300,301),(w_,h_)); hole=np.min([np.hypot(x-cx,v-cy) for cx in (74,w_-74) for cy in (74,h_/2-74)],0)
chip=sst(.0,.12,1.05-np.minimum(e/26,hole/64)+.75*n1+.35*n2-.55); run_=sst(.2,1.6,cv2.resize(fn(1024,1.6,3,260,302,1.,.06),(w_,h_)))*np.exp(-np.maximum(v-60,0)/210)*np.exp(-np.minimum(np.abs(x-74),np.abs(x-w_+74))/90); put(np.stack([m,chip,np.clip(run_*1.5,0,1),sst(1.2,2.4,n2)*.5],-1))
# 5: what is burnt into the mallet
w_,h_=1024,512; A=Image.new('L',(w_,h_),0); lay(ImageDraw.Draw(A),'/* duck. */',w_/2,h_/2,150,860); m=nd.gaussian_filter(np.asarray(A,'f4')/255,2.); put(np.stack([m,0*m,0*m,m],-1))
with open(f'{OUT}/tex.bin','wb') as f:
    np.array([len(TEX)],'<i4').tofile(f)
    for t in TEX: np.array([t.shape[1],t.shape[0],t.shape[2]],'<i4').tofile(f); t.tofile(f)
# the letters, and this film's own source as one long ribbon of text
CW,CH=40,72; at=np.zeros((96,CH,CW),'f4'); f=ImageFont.truetype(glob.glob('/usr/share/fonts/truetype/jetbrains-mono/*Mono-Medium*')[0],60)
for i in range(1,95): im=Image.new('L',(CW,CH),0); ImageDraw.Draw(im).text((CW/2,CH*.76),chr(32+i),font=f,fill=255,anchor='ms'); at[i]=np.asarray(im,'f4')/255
txt=[];cls=[]
KW=set(keyword.kwlist)|set('float int void return if else for while struct static const inline auto bool V3 true false break continue sizeof unsigned long double char switch case'.split())
note=' /* no photos, please. */ '
src=[open(f'{HERE}/{g}').read() for g in ('rosslyn.cpp','carve.py','rosslyn.py','step.py','light.hpp','sound.py','shape.py','film.py','skin.py') if os.path.exists(f'{HERE}/{g}')]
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
print('textures',len(TEX),'characters of source',len(a))
