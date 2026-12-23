# skin.py: rubber, oak, sandstone, and walls full of carved and painted signs. Noise and one free font, no photographs.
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
# 1: sandstone, 2.4 m across: bedding lines, grains, a few rust stains
w1=fn(S,3.0,1,20,10)*13; bed=warp(fn(S,1.5,2,160,11,.16,2.2),w1,w1.T); fine=fn(S,.5,150,900,12); c=mix(col((.45,.335,.200)),col((.56,.435,.275)),sst(-2.2,2.2,bed+.35*fine)[...,None])*(1+.10*fine[...,None]); c=mix(c,col((.40,.205,.095)),(.5*sst(1.0,2.6,warp(fn(S,2.3,2,40,13),w1,w1.T)))[...,None]); put(np.concatenate([np.clip(c,.02,.8),fine[...,None]],-1))
# 2: oak boards, 2 m across
gr=fn(S,1.5,2,700,90,.12,6.); gr2=fn(S,2.2,1,60,91,.15,3.); fg=warp(fn(S,2.4,1,24,92,.5,1.6),fn(S,2.6,1,20,93)*40,fn(S,2.6,1,20,94)*40); c=mix(col((.105,.062,.031)),col((.225,.142,.078)),sst(-1.7,1.8,.8*gr2+.55*gr+.7*np.sin(fg*5))[...,None])*(1+.10*gr[...,None]); put(np.concatenate([np.clip(c,.01,.6),gr[...,None]],-1))
# ---- signs. Every closed shape inside a sign gets its own colour, as the painters did
EG='/usr/share/fonts/truetype/noto/NotoSansEgyptianHieroglyphs-Regular.ttf'; RED,BLUE,TEAL,OCHRE,CREAM,INKY,SKIN=(.36,.070,.028),(.030,.075,.23),(.045,.235,.180),(.56,.330,.075),(.70,.590,.410),(.022,.018,.016),(.33,.125,.055)
class Wall:
    def __init__(s,w,h,W,H,base): s.w,s.h,s.W,s.H=w,h,W,H; s.kx,s.ky=W/w,H/h; s.line=np.zeros((H,W),'f4'); s.dent=np.zeros((H,W),'f4'); s.rgb=np.ones((H,W,3),'f4')*np.array(base,'f4'); s.gold=np.zeros((H,W),'f4'); s.on=np.zeros((H,W),'f4')
    def sign(s,ch,x,y,h,pal=None,seed=0,width=None,flip=False,gold=False,fat=1.):      # centred on x, standing on y (metres from the top)
        q=int(h*s.ky*1.0); f=ImageFont.truetype(EG,max(8,int(q*1.3))); b=f.getbbox(ch); g=Image.new('L',(b[2]-b[0]+16,b[3]-b[1]+16),0); ImageDraw.Draw(g).text((8-b[0],8-b[1]),ch,font=f,fill=255); k=h*s.ky/(b[3]-b[1]); 
        if width and (b[2]-b[0])*k/s.kx*(s.kx/s.ky)>width: k=width*s.ky/(b[2]-b[0])
        tw,th=max(6,int(g.width*k*s.kx/s.ky)),max(6,int(g.height*k)); a=np.asarray(g.resize((tw,th),Image.LANCZOS),'f4')/255
        if flip: a=a[:,::-1]
        free=a<.35; lab,n=nd.label(free); edge=set(np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]])); r=np.random.default_rng(seed+ord(ch[0])); area=nd.sum(free,lab,range(n+1)); big=max([area[i] for i in range(1,n+1) if i not in edge],default=1)
        x0,y0=int(x*s.kx-tw/2),int(y*s.ky-th); body=np.zeros((th,tw),bool); rgb=np.zeros((th,tw,3),'f4'); pal=pal or [RED,BLUE,TEAL,OCHRE,CREAM]
        for i in range(1,n+1):
            if i in edge: continue
            m=lab==i; body|=m; c=pal[0] if area[i]>.55*big else pal[int(r.integers(len(pal)))]; rgb[m]=c
        near=nd.distance_transform_edt(~body,return_distances=False,return_indices=True) if body.any() else None
        if near is not None: rgb=rgb[near[0],near[1]]
        full=nd.binary_dilation(body,iterations=2)|(a>.35); ys=np.arange(y0,y0+th); xs=np.arange(x0,x0+tw)%s.W; ok=(ys>=0)&(ys<s.H); I=np.ix_(ys[ok],xs); f_=nd.gaussian_filter(full[ok].astype('f4'),.7)
        s.line[I]=np.maximum(s.line[I],a[ok]*fat); d=nd.distance_transform_edt(full[ok])/s.ky; s.dent[I]=np.where(full[ok],np.minimum(s.dent[I],-.0085*np.exp(-d/(.05*h**.6))-.0015),s.dent[I]); has=body[ok]|nd.binary_dilation(body[ok],iterations=2); s.rgb[I]=np.where(has[...,None],rgb[ok],s.rgb[I]); s.on[I]=np.maximum(s.on[I],f_); s.gold[I]=np.where(has,1. if gold else 0.,s.gold[I]) if gold else s.gold[I]
    def band(s,y0,y1,c,x0=0,x1=None,gold=False): I=np.s_[int(y0*s.ky):int(y1*s.ky),int(x0*s.kx):(int(x1*s.kx) if x1 else s.W)]; s.rgb[I]=c; s.on[I]=1; s.gold[I]=1. if gold else 0.
    def rule(s,y,w=.006): s.line[int((y-w/2)*s.ky):int((y+w/2)*s.ky)+1]=1
    def post(s,x,y0,y1,w=.006): a,b=int((x-w/2)*s.kx),int((x+w/2)*s.kx)+1; s.line[int(y0*s.ky):int(y1*s.ky),np.arange(a,b)%s.W]=1
    def text(s,t,x,y0,y1,w,seed):                                           # one column of writing, top to bottom
        r=np.random.default_rng(seed); y=y0+.02
        while True:
            ch=t[int(r.integers(len(t)))]; f=ImageFont.truetype(EG,100); b=f.getbbox(ch); h=min(w*.80,w*.80*(b[3]-b[1])/max(b[2]-b[0],1)); h=max(h,w*.16)
            if y+h>y1-.01: break
            s.sign(ch,x,y+h,h,[[RED,BLUE,TEAL,OCHRE,INKY][int(r.integers(5))]],seed,width=w*.82,flip=False,fat=.8); y+=h+w*.10
    def done(s,seed,wear=1.):
        n=1024; big=cv2.resize(np.tile(fn(n,1.9,3,200,seed),(1,1)),(s.W,s.H),interpolation=cv2.INTER_CUBIC); sp=cv2.resize(fn(n,.9,30,500,seed+1),(s.W,s.H),interpolation=cv2.INTER_CUBIC); st=cv2.resize(TEX[1][...,:3],(s.W,s.H)); gone=sst(.55,1.7,big*.8+sp*.45)*wear; s.rgb=s.rgb*(1+.10*sp[...,None]+.05*big[...,None])
        c=mix(s.rgb,st*1.05,np.clip(gone+.85*(1-s.on)*0,0,1)[...,None]); ln=nd.gaussian_filter(s.line,.6); c=mix(c,col((.030,.020,.015)),(np.clip(ln,0,1)*.80*(1-.5*gone))[...,None]); H=nd.gaussian_filter(s.dent-.0030*ln+.0006*sp,.8); gx=(np.roll(H,-1,1)-np.roll(H,1,1))*s.kx/2; gy=np.gradient(H,axis=0)*s.ky
        put(np.stack([H*1000,gx,gy,ln],-1)); put(np.concatenate([np.clip(c,.008,.8),(s.gold*(gone<.4))[...,None]],-1))
LET='\U0001313F\U000130C0\U000133A1\U000130A7\U000131CB\U00013191\U000133BC\U00013254\U00013193\U000130ED\U00013153\U00013216\U0001336F\U000132AA\U0001308B\U000132F4\U000133CF\U00013171\U000131CC\U00013283\U0001313F\U000132F9\U000132BD\U000131F3\U000131A3\U00013080\U00013184\U00013143\U000130E9\U00013250\U000130BB'
GODS='\U0001305B\U0001305F\U00013062\U00013069\U00013067\U00013061\U00013073\U0001306D'; BASE=(.60,.480,.310); PAL=[CREAM,RED,BLUE,TEAL,OCHRE,SKIN]
def bands(q,y,seq,w=.022):
    for c in seq: q.band(y,y+w,c); q.rule(y,.004); y+=w
    q.rule(y,.004); return y
# 3,4: the wall, 6 x 3.6 m. Gods in a row, writing between them
q=Wall(6.,3.6,4096,2458,BASE)
q.band(0,.36,(.50,.40,.27))
for i in range(40): x=(i+.5)*.15; q.band(.02,.05,OCHRE,x-.012,x+.012); yy,xx=np.mgrid[0:int(.36*q.ky),int((x-.075)*q.kx):int((x+.075)*q.kx)]; X,Y=xx/q.kx-x,yy/q.ky; r=np.interp(Y,[.03,.09,.17,.21,.25,.33,.36],[.010,.022,.058,.030,.022,.060,.070]); k=(np.abs(X)<r); I=np.s_[0:yy.shape[0],xx[0,0]:xx[0,-1]+1]; q.rgb[I]=np.where(k[...,None],np.select([(Y<.09)[...,None],(Y<.17)[...,None],(Y<.215)[...,None],(Y<.25)[...,None]],[np.array(BLUE),np.array(TEAL),np.array(RED),np.array(OCHRE)],np.array(BLUE if i%2 else TEAL)),q.rgb[I]); q.line[I]=np.maximum(q.line[I],np.exp(-((np.abs(X)-r)/.0035)**2)); q.dent[I]=np.where(k,-.005,q.dent[I])
y=bands(q,.37,[BLUE,RED,OCHRE,TEAL,CREAM]); r=np.random.default_rng(5); x=.12
while x<5.95: ch=LET[int(r.integers(len(LET)))]; f=ImageFont.truetype(EG,100); b=f.getbbox(ch); h=min(.34,.34*(b[3]-b[1])/40); w=h*(b[2]-b[0])/(b[3]-b[1]); w=min(w,.36); q.sign(ch,x+w/2,.90 if h>.2 else .80,h,[[CREAM,BLUE,RED,TEAL][int(r.integers(4))],OCHRE,RED,BLUE],7,width=.36); x+=w+.055
y=bands(q,.935,[TEAL,RED,OCHRE,BLUE]); T0,T1=y+.03,3.02
for i,g in enumerate('\U0001305B\U0001305F\U00013062\U00013069'): q.sign(g,.75+1.5*i,T1,1.72,PAL,3+i,width=1.14)
for i in range(4):
    for j in (0,1): x=(1.5*i-.075+.15*j)%6; q.text(LET,x if x>.08 else x,T0+.0,T1-.45,.135,60+i*7+j)
    for x in (1.5*i-.15,1.5*i,1.5*i+.15): q.post(x%6,T0-.03,T1-.42,.005)
y=bands(q,3.03,[OCHRE,RED,BLUE,CREAM,TEAL]); q.band(y,3.6,(.115,.035,.020))
for i in range(80): q.post(i*.075,y,3.6,.004); q.band(y+.10,3.6,(.30,.19,.09) if i%4==1 else (.035,.075,.085) if i%4==3 else (.115,.035,.020),i*.075,(i+1)*.075-.004)
q.done(20)
# 5,6: a column unrolled, 3.456 x 4.2 m. One of the names in a ring is ours
q=Wall(3.456,4.2,2048,2048,BASE); y=bands(q,.0,[BLUE,OCHRE,RED,OCHRE,TEAL,OCHRE,BLUE],.045); q.band(y,y+.62,(.62,.47,.26))
def ring(x,y0,y1,w,t,seed):
    a=np.linspace(0,2*np.pi,200); X=(np.sign(np.cos(a))*0+np.cos(a)*w/2); Y=(y0+y1)/2+np.where(np.abs(np.sin(a))>=0,np.sin(a),0)*w/2+np.sign(np.sin(a))*((y1-y0)-w)/2; P=np.stack([(x+X)*q.kx,Y*q.ky],-1).astype('i4'); m=np.zeros((q.H,q.W),'u1'); cv2.fillPoly(m,[P],1); m=m>0; q.rgb[m]=(.70,.42,.10); q.on[m]=1; q.gold[m]=1; l=np.zeros((q.H,q.W),'u1'); cv2.polylines(l,[P],True,255,3,cv2.LINE_AA); q.line=np.maximum(q.line,l/255.); q.dent=np.where(m,-.0045,q.dent); q.band(y1+.012,y1+.030,OCHRE,x-w*.55,x+w*.55); yy=y0+w*.30
    for c in t: f=ImageFont.truetype(EG,100); b=f.getbbox(c); h=min(w*.56,w*.62*(b[3]-b[1])/(b[2]-b[0])); h=max(h,w*.17); n=len(t); yy+=h+.004; q.sign(c,x,yy,h,[BLUE,RED,TEAL],seed,width=w*.62); yy+=w*.035
NAME='\U000133CF\U0001308B\U0001308B\U000130C0\U000131CC\U000133CF'                                  # t r r b y t, the way they wrote names: no vowels
for i in range(6): x=(i+.5)*.576; ring(x,y+.05,y+.57,.20,NAME if i%2==0 else '\U000131F3\U000133CF\U000131A3',i); q.sign('\U00013193',x-.20,y+.56,.40,[TEAL,OCHRE],i,width=.13); q.sign('\U00013193',x+.20,y+.56,.40,[TEAL,OCHRE],i,width=.13,flip=True)
y=bands(q,y+.62,[RED,OCHRE,BLUE,OCHRE],.035); a0=y
for i,g in enumerate('\U0001305B\U00013067\U00013062'): q.sign(g,.576+1.152*i,a0+1.62,1.48,PAL,30+i,width=.88); [q.text(LET,(1.152*i+d)%3.456 if (1.152*i+d)%3.456>.07 else .075,a0+.03,a0+1.55,.125,90+i) for d in (0.075,)]; q.post((1.152*i+.005)%3.456,a0,a0+1.62,.005); q.post((1.152*i+.145)%3.456,a0,a0+1.62,.005)
y=bands(q,a0+1.64,[BLUE,OCHRE,RED,OCHRE],.035)
r=np.random.default_rng(9); x=.03
while x<3.40: ch=LET[int(r.integers(len(LET)))]; f=ImageFont.truetype(EG,100); b=f.getbbox(ch); h=min(.27,.27*(b[3]-b[1])/40); w=min(.28,h*(b[2]-b[0])/(b[3]-b[1])); q.sign(ch,x+w/2,y+.31 if h>.16 else y+.23,h,[[RED,BLUE,TEAL,OCHRE][int(r.integers(4))]],11,width=.28); x+=w+.04
y=bands(q,y+.34,[TEAL,OCHRE,RED],.03)
yy,xx=np.mgrid[int(y*q.ky):q.H,0:q.W]; X,Y=xx/q.kx,(yy/q.ky-y)/(4.2-y); f=(X/.216)%1-.5; f2=((X/.216)+.5)%1-.5; k1=np.abs(f)<.5*np.clip(Y*1.15,0,1)**.8; k2=np.abs(f2)<.5*np.clip(Y*1.15-.42,0,1)**.8; I=np.s_[int(y*q.ky):q.H,:]; q.rgb[I]=np.where(k1[...,None],np.where((np.abs(f)<.34*np.clip(Y*1.15,0,1)**.8)[...,None],np.array(TEAL),np.array(OCHRE)),np.where(k2[...,None],np.array(BLUE),np.array(CREAM))); q.on[I]=1; e=np.minimum(np.abs(np.abs(f)-.5*np.clip(Y*1.15,0,1)**.8),np.where(k1,9,np.abs(np.abs(f2)-.5*np.clip(Y*1.15-.42,0,1)**.8))); q.line[I]=np.maximum(q.line[I],np.exp(-(e/.018)**2))
q.done(24,.8)
# 7: the sign over the mirror, 4.7 x .80 m
FAT=[f for f in ('/usr/share/fonts/truetype/noto/NotoSans-Black.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf') if os.path.exists(f)][0]
def lay(d,t,cx,cy,size,wide):                          # one line of letters, spread to a set width
    f=ImageFont.truetype(FAT,size); ws=[f.getlength(c) for c in t]; g=(wide-sum(ws))/(len(t)-1); x=cx-wide/2
    for c,w in zip(t,ws): d.text((x,cy),c,font=f,fill=255,anchor='lm'); x+=w+g
w_,h_=4096,704; A=Image.new('L',(w_,h_),0); B=Image.new('L',(w_,h_),0); lay(ImageDraw.Draw(A),'OBJECTS IN MIRROR ARE',w_/2,190,248,3560); lay(ImageDraw.Draw(B),'STRONGER',w_/2-1010,500,248,1540); lay(ImageDraw.Draw(A),'THAN THEY APPEAR',w_/2+830,500,176,1900)
wear=sst(-2.6,-1.2,cv2.resize(fn(1024,1.4,4,300,300),(w_,h_))); a,b=(nd.gaussian_filter(np.asarray(x,'f4')/255,1.)*wear for x in (A,B)); put(np.stack([b,0*a,0*a,a],-1))
# 8: the face of a plate, .45 m: letters stand out of the rubber
n=1024; im=Image.new('L',(n,n),0)
def bow(t,R,a0,step,size,top):
    global im
    f=ImageFont.truetype(FAT,size)
    for i,c in enumerate(t):
        a=(i-(len(t)-1)/2)*step; g=Image.new('L',(220,220),0); ImageDraw.Draw(g).text((110,110),c,font=f,fill=255,anchor='mm'); g=g.rotate(-a if top else a,Image.BICUBIC); q_=np.radians(a); x=n/2+R*np.sin(q_); y=n/2+(-R if top else R)*np.cos(q_); im.paste(255,(int(x-110),int(y-110)),g)
bow('TERRABYTE',292,0,17.5,118,True); bow('45 LB',292,0,19,118,False); a=nd.gaussian_filter(np.asarray(im,'f4')/255,1.2); d=nd.distance_transform_edt(np.asarray(im)>127)*.45/n; H=nd.gaussian_filter(np.minimum(d*1.5,.0035),1.); gy,gx=np.gradient(H,.45/n); put(np.stack([H*1000,gx,gy,a],-1))
# 9: rolled paint
h=.00030*fn(n,1.4,6,300,198)+.0008*fn(n,2.6,2,20,199); gx,gy=grad(h.astype('f4'),1.5/n); put(np.stack([gx,gy,fn(n,1.8,2,120,200),0*h],-1))
# 10: two words on the foot of the statue, 1.75 x .26 m, cut in and gilded
w_,h_=2048,304; A=Image.new('L',(w_,h_),0); lay(ImageDraw.Draw(A),'LIGHT WEIGHT',w_/2,h_*.53,196,1560); m=np.asarray(A,'f4')/255; d=nd.distance_transform_edt(m>.5)*1.75/w_; H=-nd.gaussian_filter(np.minimum(d*1.1,.006),1.); gy,gx=np.gradient(H,1.75/w_); put(np.stack([H*100,gx,gy,nd.gaussian_filter(m,.8)],-1))
with open(f'{OUT}/tex.bin','wb') as f:
    np.array([len(TEX)],'<i4').tofile(f)
    for t in TEX: np.array([t.shape[1],t.shape[0],t.shape[2]],'<i4').tofile(f); t.tofile(f)
# the letters, and this film's own source as one long ribbon of text
CW,CH=40,72; at=np.zeros((96,CH,CW),'f4'); f=ImageFont.truetype(glob.glob('/usr/share/fonts/truetype/jetbrains-mono/*Mono-Medium*')[0],60)
for i in range(1,95): im=Image.new('L',(CW,CH),0); ImageDraw.Draw(im).text((CW/2,CH*.76),chr(32+i),font=f,fill=255,anchor='ms'); at[i]=np.asarray(im,'f4')/255
txt=[];cls=[]
KW=set(keyword.kwlist)|set('float int void return if else for while struct static const inline auto bool V3 true false break continue sizeof unsigned long double char switch case'.split())
note=' /* one more rep. */ '
src=[open(f'{HERE}/{g}').read() for g in ('gym.cpp','gym.py','jackal.py','step.py','light.hpp','sound.py','shape.py','film.py','skin.py') if os.path.exists(f'{HERE}/{g}')]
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
if '-show' in sys.argv:
    E=lambda t:np.clip(t[...,:3],0,1)**.4545; L=lambda t:np.clip(.55+t[...,1]*.35+t[...,2]*.35,0,1)
    for i,(p,r) in enumerate(((4,3),(6,5))): a=E(TEX[p])*L(TEX[r])[...,None]*1.5; cv2.imwrite(f'{OUT}/wall{i}.jpg',(np.clip(a,0,1)[...,::-1]*255).astype('u1'),[1,88])
    a=np.zeros((704,4096,3),'f4')+.2; a=mix(a,.85,TEX[7][...,3:]); a=mix(a,col((.1,.8,.4)),TEX[7][...,:1]); cv2.imwrite(f'{OUT}/sign.jpg',(a[...,::-1]*255).astype('u1')); cv2.imwrite(f'{OUT}/plate.jpg',(L(TEX[8])*255).astype('u1'))
