# skin.py: marble, boards, damask, carpet and a brass label. Made from filtered noise, drawn lines and typed text, no photographs.
import numpy as np, sys, os, re, glob, keyword, cv2
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
from scipy.spatial import cKDTree
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'; HERE=os.path.dirname(os.path.abspath(__file__)); S=2048; TEX=[]; pi=np.pi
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
def veins(k,seed,w1,w2,th,lo,hi,band=(1,14)): e=warp(cells(S,k,seed),w1,w2); return np.exp(-(e/th)**1.05)*sst(lo,hi,fn(S,2.4,*band,seed+1))
# 0: four plain noises for large, slow variation
put(np.stack([fn(1024,2.2,1,60,1),fn(1024,1.6,3,200,2),fn(1024,2.6,1,18,3),fn(1024,1.0,12,400,4)],-1))
# 1: pale marble with grey veins, 2 m across. 2: scagliola, plaster made up to look like yellow marble, 1.5 m across
w1=fn(S,3.0,1,20,10)*70+fn(S,2.0,10,300,12)*5; w2=fn(S,3.0,1,20,11)*70+fn(S,2.0,10,300,13)*5; cl_=warp(fn(S,2.7,1,30,15),w1*1.6,w2*1.6); v=np.maximum(veins(26,60,w1*.8,w2*.8,.0045,.2,1.3),.6*veins(90,61,w1*.7,w2*.7,.0034,.4,1.5)); v=nd.gaussian_filter(v,2.,mode='wrap')*.8+v*.3
c=mix(col((.68,.665,.64)),col((.47,.475,.48)),(sst(.0,2.2,cl_)*.75)[...,None])*(1+.018*fn(S,.6,120,900,16)[...,None]); c=mix(c,col((.27,.28,.30)),np.clip(v*.62,0,1)[...,None]); put(np.concatenate([np.clip(c,.01,.86),(.5+.25*fn(S,1.8,2,200,17))[...,None]],-1))
w1=fn(S,2.6,1,30,130)*60; w2=fn(S,2.6,1,30,131)*60; tone=warp(fn(S,2.2,2,60,132,1.6,.55),w1,w2); c=mix(col((.50,.345,.150)),col((.70,.545,.300)),sst(-1.5,1.6,tone)[...,None])*(1+.025*fn(S,.7,100,900,133)[...,None]); c=mix(c,col((.36,.180,.070)),(.65*sst(.6,2.1,warp(fn(S,2.4,2,60,134,1.5,.6),w1,w2)))[...,None])
v=np.maximum(veins(40,135,w1*.9,w2*.9,.0050,.0,1.1),.6*veins(180,137,w1*.6,w2*.6,.0032,.3,1.4)); v=nd.gaussian_filter(v,1.6,mode='wrap')*.7+v*.35; c=mix(c,col((.20,.095,.045)),np.clip(v*.8,0,1)[...,None]); put(np.concatenate([np.clip(c,.02,.84),(.5+.22*fn(S,1.8,2,200,139))[...,None]],-1))
# 3,4: timber grain, stained later. 2 m across
gr=fn(S,1.5,2,700,90,.12,6.); gr2=fn(S,2.2,1,60,91,.15,3.); gr,gr2=gr.T,gr2.T; fg=warp(fn(S,2.4,1,24,92,1.6,.5),fn(S,2.6,1,20,93)*40,fn(S,2.6,1,20,94)*40); c=mix(col((.085,.050,.026)),col((.250,.150,.078)),sst(-1.7,1.8,.8*gr2+.55*gr+.7*np.sin(fg*5))[...,None])*(1+.10*gr[...,None]); px=2./S; h=.0005*gr; gx,gy=grad(h.astype('f4'),px); put(np.concatenate([np.clip(c,.01,.6),h[...,None]*1000],-1)); put(np.stack([gx,gy,.55+.08*gr,0*gr],-1))
# 5: old paint and fine plaster, brushed on
n=1024; h=.00030*fn(n,1.4,6,300,198,.4,1.8)+.0010*fn(n,2.6,2,20,199); gx,gy=grad(h.astype('f4'),2./n); put(np.stack([gx,gy,fn(n,1.8,2,120,200),0*h],-1))
# 6: damask for the gallery wall, .62 x .93 m. Leaves round a flower, and in the heart of every second flower a small T
n=1024; y,x=np.mgrid[0:n,0:n]/n; M=np.zeros((n,n),'f4')
def flower(cx,cy,k):
    global M
    X=((x-cx+.5)%1-.5)*.62; Y=((y-cy+.5)%1-.5)*.93; r=np.hypot(X,Y*.86); th=np.arctan2(X,-Y); s=lambda e,w=.0022:np.clip(.5-e/w,0,1)
    pet=s(r-.112*(.66+.34*np.abs(np.cos(th*4))**.7)); hole=s(r-.071*(.7+.3*np.abs(np.cos(th*4+pi/2))**.8)); core=s(r-.040); M=np.maximum(M,np.clip(pet-hole+core*(1-(s(np.maximum(np.abs(X)-.0045,np.abs(Y)-.018))+s(np.maximum(np.abs(X)-.016,np.abs(Y+.0175)-.0042)) if k else 0)),0,1))
    for q in range(6): a=(q-2.5)*.42+0*x; ux,uy=np.sin(a),-np.cos(a); l=X*ux+Y*uy; w=X*uy-Y*ux; L=.235-.035*abs(q-2.5); f=np.clip((l-.10)/(L-.10),0,1); e=np.abs(w-.018*np.sin(f*pi)*np.sign(q-2.5))-.020*np.sin(pi*f**.8)**.9; M=np.maximum(M,s(np.where((l>.10)&(l<L),e,1.))*(1-.9*s(np.abs(w-.018*np.sin(f*pi)*np.sign(q-2.5))-.0016)))
flower(.5,.5,1); flower(0,0,0); band=np.abs(np.abs(((x+.5)%1-.5))*.62-.155-.125*np.cos(2*pi*y)); M=np.maximum(M,np.clip(.5-(band-.0065*(1.2+.5*np.sin(y*2*pi*14)))/.002,0,1)); H=nd.gaussian_filter(M,2.5,mode='wrap')*.004; gx,gy=grad(H,.62/n); put(np.stack([M,gx,gy,0*M],-1))
# 7: a needlework carpet. Red: is there a figure here. Green: which wool
n=1024; y,x=np.mgrid[0:n,0:n]/n; X=((x*4)%1-.5); Y=((y*6)%1-.5); r=np.hypot(X,Y); th=np.arctan2(Y,X); a=np.clip((.30*(.62+.38*np.abs(np.cos(th*3)))-r)*40,0,1); b=np.clip((.12-r)*40,0,1); g=np.maximum(np.clip((.035-np.abs(np.abs(X)+np.abs(Y)-.48))*60,0,1),a); e=np.minimum(np.minimum(x,1-x)*1.2,np.minimum(y,1-y)*2.); bd=np.clip((.13-e)*60,0,1); st=np.clip((.018-np.abs(e-.115))*160,0,1)+np.clip((.012-np.abs(e-.025))*160,0,1); wv=np.clip((np.sin(np.where(y*2.>e+1e-3,y*2.,x*1.2)*80)*.5+.5-np.abs(e-.07)*22)*4,0,1); g=np.where(bd>0,np.maximum(st,wv*(e<.1)),g); put(np.stack([np.clip(g,0,1)*.9,np.where(bd>0,wv,b),0*g,0*g],-1).astype('f4'))
# 8: the brass label, .92 x .13 m
def face(size,bold=False): f=[q for q in ('/usr/share/fonts/truetype/cardo/Cardo104s.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf') if os.path.exists(q)]; return ImageFont.truetype(f[0] if f else glob.glob('/usr/share/fonts/**/*Serif*.ttf',recursive=True)[0],size)
w_,h_=2048,290; im=Image.new('L',(w_,h_),0); d=ImageDraw.Draw(im); f=face(84); t='COUNCIL CHAMBER \u00b7 1831\u20131863'; ws=[f.getlength(q) for q in t]; tr=12; X0=w_/2-(sum(ws)+tr*(len(t)-1))/2; [d.text((X0+sum(ws[:i])+tr*i,h_/2+4),q,font=f,fill=255,anchor='lm') for i,q in enumerate(t)]; d.rectangle([22,22,w_-23,h_-23],outline=150,width=5); [d.ellipse([a-15,h_/2-15,a+15,h_/2+15],fill=120) for a in (62,w_-62)]; a=np.asarray(im,'f4')/255; put(np.stack([a,0*a,0*a,0*a],-1))
# 9: what else hangs in the dark: eight drawings of buildings, 4 x 2
m=512; A=np.zeros((2*m,4*m),'f4')
for k in range(8):
    im=Image.new('L',(m*2,m*2),0); d=ImageDraw.Draw(im); L=lambda *p,w=5:d.line([(a*2*m,b*2*m) for a,b in p],fill=255,width=w); C=lambda x,y,r,a=0,b=360,w=5:d.arc([(x-r)*2*m,(y-r)*2*m,(x+r)*2*m,(y+r)*2*m],a,b,fill=255,width=w); L((.06,.94),(.94,.94)); L((.06,.955),(.94,.955),w=2)
    if k in (0,5):                                      # a dome, cut open
        for r in (.30,.26,.255): C(.5,.45,r,180,360)
        [L((.5+s*q,.45),(.5+s*q,.9)) for s in (-1,1) for q in (.30,.26,.38,.42)]; L((.08,.9),(.92,.9)); L((.12,.45),(.88,.45)); L((.5,.05),(.5,.15)); C(.5,.17,.03); [C(.5+s*.17,.75,.06,180,360) for s in (-1,1)]; [L((.5,.45),(.5+.255*np.cos(q),.45-.255*np.sin(q)),w=2) for q in np.linspace(.2,pi-.2,13)]
    elif k in (1,6):                                    # a front with six columns
        L((.12,.38),(.5,.20),(.88,.38),(.12,.38)); L((.18,.36),(.5,.225),(.82,.36)); L((.10,.40),(.90,.40)); L((.10,.45),(.90,.45)); [L((q,.46),(q,.88)) for q in np.concatenate([np.array([a-.022,a+.022]) for a in np.linspace(.16,.84,6)])]; [L((.10-.02*i,.88+.02*i),(.90+.02*i,.88+.02*i)) for i in range(4)]; [L((q,.62),(q,.88),w=3) for q in (.44,.56)]
    elif k in (2,7):                                    # a plan: a round room in a square house
        d.rectangle([.12*2*m,.10*2*m,.88*2*m,.90*2*m],outline=255,width=14); C(.5,.5,.19,w=14); C(.5,.5,.15,w=3); [L((a,b),(c,e),w=12) for a,b,c,e in ((.12,.36,.36,.36),(.64,.36,.88,.36),(.12,.64,.36,.64),(.64,.64,.88,.64),(.36,.10,.36,.36),(.64,.10,.64,.36),(.36,.64,.36,.90),(.64,.64,.64,.90))]; [d.ellipse([(.5+.17*np.cos(q)-.009)*2*m,(.5+.17*np.sin(q)-.009)*2*m,(.5+.17*np.cos(q)+.009)*2*m,(.5+.17*np.sin(q)+.009)*2*m],fill=255) for q in np.linspace(0,2*pi,13)[:-1]]
    else:                                               # a bridge
        [C(q,.62,r,180,360) for q,r in ((.2,.09),(.5,.15),(.8,.09),(.2,.105),(.5,.17),(.8,.105))]; L((.04,.44),(.5,.38),(.96,.44)); L((.04,.40),(.5,.34),(.96,.40)); [L((a,.62),(a,.80)) for a in (.095,.305,.33,.67,.695,.905)]; [L((.08,.8+.02*i),(.92,.8+.02*i),w=2) for i in range(5)]
    A[k//4*m:k//4*m+m,k%4*m:k%4*m+m]=np.asarray(im.resize((m,m),Image.LANCZOS),'f4')/255
put(np.stack([A,0*A,0*A,0*A],-1))
with open(f'{OUT}/tex.bin','wb') as f:
    np.array([len(TEX)],'<i4').tofile(f)
    for t in TEX: np.array([t.shape[1],t.shape[0],t.shape[2]],'<i4').tofile(f); t.tofile(f)
# the letters, and this film's own source as one long ribbon of text
CW,CH=40,72; at=np.zeros((96,CH,CW),'f4'); f=ImageFont.truetype('/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf' if os.path.exists('/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf') else glob.glob('/usr/share/fonts/truetype/jetbrains-mono/*Medium*')[0],60)
for i in range(1,95): im=Image.new('L',(CW,CH),0); ImageDraw.Draw(im).text((CW/2,CH*.76),chr(32+i),font=f,fill=255,anchor='ms'); at[i]=np.asarray(im,'f4')/255
txt=[];cls=[]; KW=set(keyword.kwlist)|set('float int void return if else for while struct static const inline auto bool V3 true false break continue sizeof unsigned long double char switch case'.split()); note=' /* nobody has stood here since 1863. */ '
pat=re.compile(r'(//[^\n]*|#(?!include|define|pragma)[^\n]*|/\*.*?\*/)|("(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\')|(\b\d*\.?\d+(?:e-?\d+)?f?\b)|(\b[A-Za-z_]\w*\b)|(\s+)|(.)',re.S)
for s in [open(f'{HERE}/{g}').read() for g in ('draw.cpp','room.py','step.py','sound.py','film.py','skin.py') if os.path.exists(f'{HERE}/{g}')]:
    for q in pat.finditer(s.encode('ascii','ignore').decode()):
        w,g=q.group(0),q.lastindex; w=' ' if g==5 else re.sub(r'\s+',' ',w)+' ' if g==1 else w; txt.append(w); cls.append(np.full(len(w),0 if g==5 else (4 if w in KW else 0) if g==4 else 5 if g==6 else g,'u1'))
    txt.append(note); cls.append(np.full(len(note),6,'u1'))
a=np.clip(np.frombuffer(''.join(txt).encode('ascii'),'u1').astype('i4')-32,0,94).astype('u1')
with open(f'{OUT}/code.bin','wb') as f: np.array([CW,CH,len(a)],'<i4').tofile(f); at.astype('<f4').tofile(f); a.tofile(f); np.concatenate(cls).tofile(f)
print('textures',len(TEX),'characters of source',len(a))
if '-show' in sys.argv:
    q=lambda t:cv2.resize(np.clip(t,0,1),(480,480)); sh=[q(t[...,:3])**.4545 for t in (TEX[1],TEX[2],TEX[3])]+[np.repeat(q(TEX[6][...,0])[...,None],3,2),q(TEX[7][...,[0,1,2]]),np.repeat(q(TEX[9][...,0])[...,None],3,2)]; cv2.imwrite(f'{OUT}/skin.jpg',(np.concatenate([np.concatenate(sh[:3],1),np.concatenate(sh[3:],1)],0)[...,::-1]*255).astype('u1')); cv2.imwrite(f'{OUT}/plate.jpg',255-(TEX[8][...,0]*255).astype('u1'))
