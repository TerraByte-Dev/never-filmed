# skin.py: marble, polished wood, leather, gilding and lettering. Made from filtered noise and typed text, no photographs.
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
yy,xx=np.mgrid[0:S,0:S]/S
def veins(k,seed,w1,w2,th,lo,hi,band=(1,14)): e=warp(cells(S,k,seed),w1,w2); return np.exp(-(e/th)**1.05)*sst(lo,hi,fn(S,2.4,*band,seed+1))
# 3: cream marble, honey clouds and thin brown veins. 2 m across
w1=fn(S,3.0,1,20,130)*60; w2=fn(S,3.0,1,20,131)*60; cl_=warp(fn(S,2.6,1,40,132),w1*1.5,w2*1.5); fine=fn(S,.7,100,900,133)
c=mix(col((.60,.455,.285)),col((.76,.655,.485)),sst(-1.5,1.6,cl_)[...,None])*(1+.02*fine[...,None]); c=mix(c,col((.52,.33,.145)),(.55*sst(.7,2.2,warp(fn(S,2.4,2,60,134),w1,w2)))[...,None])
v=np.maximum(veins(22,135,w1*.9,w2*.9,.0042,.1,1.2),.6*veins(110,137,w1*.6,w2*.6,.0030,.4,1.5)); v=nd.gaussian_filter(v,1.6,mode='wrap')*.7+v*.35; c=mix(c,col((.255,.155,.085)),np.clip(v*.75,0,1)[...,None]); put(np.concatenate([np.clip(c,.02,.84),(.5+.22*fn(S,1.8,2,200,139))[...,None]],-1))
# 4: red marble, flames of ox blood with pale threads. 1.7 m across
w1=fn(S,2.6,1,40,150)*50; w2=fn(S,2.6,1,40,151)*50; fl=warp(fn(S,2.0,2,120,152,.55,1.5),w1,w2); mot=warp(fn(S,1.5,8,300,153),w1*.4,w2*.4)
c=mix(col((.105,.0165,.012)),col((.335,.070,.038)),sst(-1.6,1.5,fl+.45*mot)[...,None]); c=mix(c,col((.50,.175,.085)),(.75*sst(.9,2.4,fl*.7+.7*mot))[...,None]); c=mix(c,col((.045,.012,.010)),(.8*sst(1.0,2.3,warp(fn(S,2.2,3,90,154),w1,w2)))[...,None])
v=np.maximum(veins(16,155,w1*1.2,w2*1.2,.0026,.4,1.5),.5*veins(90,157,w1*.7,w2*.7,.0017,.7,1.7)); c=mix(c,col((.62,.43,.33)),np.clip(v*.70,0,1)[...,None]); put(np.concatenate([np.clip(c,.006,.8),(.5+.2*fn(S,1.8,2,200,159))[...,None]],-1))
# 5: the streaked columns, broken white stone in a net of violet black. 1.3 m across
w1=fn(S,2.6,1,30,170)*62; w2=fn(S,2.6,1,30,171)*62; tone=warp(fn(S,2.2,2,60,172),w1,w2); c=mix(col((.60,.52,.41)),col((.80,.745,.65)),sst(-1.4,1.4,tone)[...,None]); c=mix(c,col((.50,.335,.145)),(.65*sst(.5,1.9,warp(fn(S,2.4,2,40,173),w1,w2)))[...,None])
v=np.zeros((S,S),'f4')
for k,th,lo,hi,am,s in ((14,.030,-.6,1.4,1.,174),(48,.0125,-.3,1.4,.95,176),(190,.0045,.1,1.3,.75,178)): v=np.maximum(v,am*veins(k,s,w1*(1.3 if k<20 else .8),w2*(1.3 if k<20 else .8),th,lo,hi,(1,10)))
c=mix(c,col((.42,.27,.13)),np.clip(nd.gaussian_filter(v,7,mode='wrap')*.8,0,1)[...,None]); c=mix(c,col((.050,.026,.032)),np.clip(v*1.05,0,.97)[...,None]); put(np.concatenate([np.clip(c,.012,.84),(.5+.2*fn(S,1.8,2,200,179))[...,None]],-1))
# 6,7: timber grain, stained later. 2 m across
gr=fn(S,1.5,2,700,90,.12,6.); gr2=fn(S,2.2,1,60,91,.15,3.); fg=warp(fn(S,2.4,1,24,92,.5,1.6),fn(S,2.6,1,20,93)*40,fn(S,2.6,1,20,94)*40); c=mix(col((.085,.050,.026)),col((.250,.150,.078)),sst(-1.7,1.8,.8*gr2+.55*gr+.7*np.sin(fg*5))[...,None])*(1+.10*gr[...,None]); px=2./S; h=.0005*gr; gx,gy=grad(h.astype('f4'),px); put(np.concatenate([np.clip(c,.01,.6),h[...,None]*1000],-1)); put(np.stack([gx,gy,.55+.08*gr,0*gr],-1))
# 8: the words cut over the throne, 2.10 x .28 m
def relief(a,wm,depth,grow=1.): px=wm/a.shape[1]; d=nd.distance_transform_edt(a>.5)*px; H=nd.gaussian_filter(np.minimum(d*1.1,depth)*grow,.8); gy,gx=np.gradient(H,px); return np.stack([H*1000,gx,gy,nd.gaussian_filter(a,.7)],-1)
CARDO='/usr/share/fonts/truetype/cardo/Cardo104s.ttf'; CARDO=CARDO if os.path.exists(CARDO) else glob.glob('/usr/share/fonts/**/DejaVuSerif-Bold.ttf',recursive=True)[0]
def words(t,w,h,size,track): im=Image.new('L',(w,h),0); d=ImageDraw.Draw(im); f=ImageFont.truetype(CARDO,size); ws=[f.getlength(q) for q in t]; x=w/2-(sum(ws)+track*size*(len(t)-1))/2; [d.text((x+sum(ws[:i])+track*size*i,h/2),q,font=f,fill=255,anchor='lm') for i,q in enumerate(t)]; return np.asarray(im,'f4')/255
put(relief(words('\u00b7 AVDI \u00b7 VIDE \u00b7 TACE \u00b7',2520,336,196,.08),2.10,.004,-1.))
# 9: twelve gilded signs for the sky, 4 x 3 of them
A=np.zeros((3*512,4*512),'f4'); f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',400)
for k in range(12): im=Image.new('L',(512,512),0); ImageDraw.Draw(im).text((256,262),chr(0x2648+k)+'\ufe0e' if False else chr(0x2648+k),font=f,fill=255,anchor='mm'); A[k//4*512:k//4*512+512,k%4*512:k%4*512+512]=nd.gaussian_filter(np.asarray(im,'f4')/255,2)
put(relief(np.flipud(A.reshape(3,512,4,512)[:, ::-1].reshape(3*512,4*512))[::-1],1.68,.012))
# 10: hotel carpet, .9 m repeat: an interlaced lattice. Look twice and it is squares and compasses
n=1024; im=Image.new('L',(n*2,n*2),0); d=ImageDraw.Draw(im)
def ln(p,w,v=255): d.line([(x*2*n,y*2*n) for x,y in p],fill=v,width=int(w*2*n),joint='curve')
for ox in (0,.5):
    for oy in (0,.5):
        k=(ox+oy)%1; X,Y=ox+.25,oy+.25
        if k==0: ln([(X-.12,Y+.14),(X,Y-.15),(X+.12,Y+.14)],.016); ln([(X-.15,Y-.01),(X,Y+.12),(X+.15,Y-.01)],.016,150)
        else: ln([(X-.09,Y),(X,Y-.09),(X+.09,Y),(X,Y+.09),(X-.09,Y)],.012,150); d.ellipse([(X-.025)*2*n,(Y-.025)*2*n,(X+.025)*2*n,(Y+.025)*2*n],fill=255)
for q in (0,.5,1): ln([(q,0),(q,1)],.012,90); ln([(0,q),(1,q)],.012,90)
g=np.asarray(im.resize((n,n),Image.LANCZOS),'f4')/255; tuft=fn(n,.5,60,480,190); c=mix(col((.030,.052,.050)),col((.052,.082,.076)),sst(-1.5,1.5,fn(n,2.2,2,40,191))[...,None]); c=mix(c,col((.30,.205,.085)),(g>.8)[...,None]*.9); c=mix(c,col((.155,.045,.032)),((g>.45)&(g<=.8))[...,None]*.9); c=mix(c,col((.085,.115,.100)),((g>.2)&(g<=.45))[...,None]*.9); c=c*(1+.22*tuft[...,None]); put(np.concatenate([np.clip(c,.005,.6),tuft[...,None]],-1))
# 11: leather creases, .5 m. 12: old paint and fine plaster, brushed on
n=1024; e=cells(n,900,195); h=.0010*np.clip(e*22,0,1)**.5+.0006*fn(n,2.2,2,30,196); gx,gy=grad(h.astype('f4'),.5/n); put(np.stack([gx,gy,fn(n,2.0,2,40,197),e],-1))
h=.00030*fn(n,1.4,6,300,198,.4,1.8)+.0010*fn(n,2.6,2,20,199); gx,gy=grad(h.astype('f4'),2./n); put(np.stack([gx,gy,fn(n,1.8,2,120,200),0*h],-1))
# 13: the hotel's floor plan, .50 x .66 m. One room is missing from it
w_,h_=1024,1352; im=Image.new('L',(w_,h_),0); re_=Image.new('L',(w_,h_),0); d=ImageDraw.Draw(im); e=ImageDraw.Draw(re_); f1=ImageFont.truetype(CARDO,54); f2=ImageFont.truetype(CARDO,40); f3=ImageFont.truetype(CARDO,30)
[d.text((512+(i-4)*46,58),c,font=ImageFont.truetype(CARDO,38),fill=235,anchor='mm') for i,c in enumerate('TERRABYTE')]; d.text((512,120),'FIRST FLOOR',font=f1,fill=255,anchor='mm'); d.line([(330,166),(694,166)],fill=255,width=3); x0,x1,y0,y1=130,894,230,1130
rm=[(130,230,400,430,'104'),(400,230,640,430,'106'),(640,230,894,430,'108'),(130,430,330,640,'102'),(130,640,330,880,'100'),(130,880,330,1130,'98'),(694,430,894,640,'110'),(694,640,894,880,'112'),(694,880,894,1130,'114'),(330,980,512,1130,'96'),(512,980,694,1130,'116')]
for a0,b0,a1,b1,t in rm: d.rectangle([a0,b0,a1,b1],outline=255,width=7); d.text(((a0+a1)/2,(b0+b1)/2),t,font=f2,fill=230,anchor='mm')
d.rectangle([130,230,894,1130],outline=255,width=14); d.rectangle([420,530,604,880],fill=0,outline=255,width=7)
ht=Image.new('L',(w_,h_),0); hd=ImageDraw.Draw(ht); [hd.line([(420+q*18,530),(70+q*18,880)],fill=90,width=2) for q in range(0,32)]; im.paste(ht.crop((424,534,601,877)),(424,534))
d.rectangle([330,440,420,980],fill=0); d.rectangle([604,440,694,980],fill=0); d.rectangle([330,437,694,530],fill=0); d.rectangle([330,882,694,976],fill=0); d.rectangle([416,526,608,884],outline=255,width=7)
e.ellipse([497,905,527,935],fill=255); d.text((512,962),'you are here',font=f3,fill=200,anchor='mm'); d.text((512,1200),'In case of fire use the stairs',font=f3,fill=220,anchor='mm')
put(np.stack([nd.gaussian_filter(np.asarray(im,'f4')/255,.8),nd.gaussian_filter(np.asarray(re_,'f4')/255,.8),0*np.asarray(im,'f4'),0*np.asarray(im,'f4')],-1))
with open(f'{OUT}/tex.bin','wb') as f:
    np.array([len(TEX)],'<i4').tofile(f)
    for t in TEX: np.array([t.shape[1],t.shape[0],t.shape[2]],'<i4').tofile(f); t.tofile(f)
# the letters, and this film's own source as one long ribbon of text
CW,CH=40,72; at=np.zeros((96,CH,CW),'f4'); f=ImageFont.truetype('/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf' if os.path.exists('/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf') else glob.glob('/usr/share/fonts/truetype/jetbrains-mono/*Medium*')[0],60)
for i in range(1,95): im=Image.new('L',(CW,CH),0); ImageDraw.Draw(im).text((CW/2,CH*.76),chr(32+i),font=f,fill=255,anchor='ms'); at[i]=np.asarray(im,'f4')/255
txt=[];cls=[]
KW=set(keyword.kwlist)|set('float int void return if else for while struct static const inline auto bool V3 true false break continue sizeof unsigned long double char switch case'.split())
note=' /* hear, see, keep quiet. */ '
src=[open(f'{HERE}/{g}').read() for g in ('lodge.cpp','temple.py','step.py','sound.py','film.py','skin.py') if os.path.exists(f'{HERE}/{g}')]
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
    sh=[np.clip(t[::4,::4,:3],0,1)**.4545 for t in (TEX[1],TEX[2],TEX[3],TEX[4],TEX[5],TEX[6],TEX[10])]; sh=[cv2.resize(x,(480,480)) for x in sh]; sh.append(cv2.resize(np.clip(.5+TEX[11][...,:1]*.5+0*TEX[11][...,:3],0,1),(480,480))); cv2.imwrite(f'{OUT}/skin.jpg',(np.concatenate([np.concatenate(sh[:4],1),np.concatenate(sh[4:],1)],0)[...,::-1]*255).astype('u1'))
    q=[cv2.resize(np.clip(.6+t[...,1]*.5-t[...,2]*.5,0,1),s) for t,s in ((TEX[8],(1400,188)),(TEX[9],(1400,1050)))]; cv2.imwrite(f'{OUT}/plan.jpg',(255-TEX[13][...,0]*255).astype('u1')); cv2.imwrite(f'{OUT}/carve.jpg',(np.concatenate(q,0)*255).astype('u1'))
