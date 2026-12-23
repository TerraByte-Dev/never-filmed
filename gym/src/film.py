# film.py: the phone. Lens, exposure, bloom and noise. No words on the picture: they are carved in the wall.
import numpy as np, cv2, sys, os
SUNC=np.array([1.,.81,.57],'f4')
def raw(p,W,H): return np.fromfile(p,'<f2').reshape(H,W,4).astype('f4')
def G(a,s): return cv2.GaussianBlur(a,(0,0),s,borderType=cv2.BORDER_REPLICATE)
def soft(a,s,k):                                       # a wide blur done small, so it is quick
    h,w=a.shape[:2]; b=cv2.resize(a,(max(1,w//k),max(1,h//k)),interpolation=cv2.INTER_AREA); return cv2.resize(G(b,s/k),(w,h),interpolation=cv2.INTER_LINEAR)
def tone(x):                                           # phone-like curve: open shadows, long shoulder
    x=np.maximum(x,0); a,b,c,d,e=2.45,.03,2.24,.60,.118; y=(x*(a*x+b))/(x*(c*x+d)+e); return np.clip(y,0,1)
def meter(im): 
    h,w=im.shape[:2]; s=cv2.resize(im[...,:3],(27,48),interpolation=cv2.INTER_AREA)@np.array([.2126,.7152,.0722],'f4'); y,x=np.mgrid[0:48,0:27]; k=np.exp(-((x-13)/11)**2-((y-25)/17)**2); return float(np.exp((np.log(np.minimum(s,6)+.02)*k).sum()/k.sum()))
def develop(im,ev=1.,seed=0,haze=.0022,grain=1.):         # a dot brighter than all its neighbours is noise, so it goes first
    h,w=im.shape[:2]; k=w/1080; v=im[...,3]; v=G(cv2.medianBlur(v,5) if k<.6 else soft(cv2.medianBlur(v,5),7*k,2),max(2.,5*k)); a=im[...,:3]+v[...,None]*SUNC*haze*3
    ring=np.ones((3,3),'u1'); ring[1,1]=0; a=np.minimum(a,cv2.dilate(a,ring)); a=a*ev; hot=np.minimum(np.maximum(a-.9,0),9); a=a+.055*soft(hot,14*k,4)+.040*soft(hot,55*k,8)+.022*soft(hot,190*k,16)
    y,x=np.mgrid[0:h,0:w].astype('f4'); r2=((x-w/2)**2+(y-h/2)**2)/(h/2)**2; a=a*(1-.20*np.minimum(r2,1.35)/1.3)[...,None]
    s=1+.0011*r2; M=lambda q:(((x-w/2)*q+w/2).astype('f4'),((y-h/2)*q+h/2).astype('f4')); a[...,0]=cv2.remap(a[...,0],*M(1/s),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); a[...,2]=cv2.remap(a[...,2],*M(s),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    l=a@np.array([.2126,.7152,.0722],'f4'); b=soft(np.log(np.maximum(l,1e-3)),60*k,8); a=a*np.exp(-.05*(b-np.log(.30)))[...,None]     # local tone mapping, as phones do
    p=tone(a); p=np.where(p<.0031308,12.92*p,1.055*np.power(np.maximum(p,1e-6),1/2.4)-.055); g=p@np.array([.299,.587,.114],'f4'); p=g[...,None]+(p-g[...,None])*1.10
    g2=G(g,1.4*k); p=p+(.38*np.clip(g-g2,-.10,.10))[...,None]
    r=np.random.default_rng(seed); n=G(r.standard_normal((h,w)).astype('f4'),max(.45,.75*k)); n/=n.std(); c=G(r.standard_normal((h//2,w//2,3)).astype('f4'),1.1); c/=c.std(); c=cv2.resize(c,(w,h)); am=(.0034+.0075*np.exp(-g*3.2))*grain; p=p+n[...,None]*am[...,None]+c*(am*.42)[...,None]
    return np.clip(p,0,1)
def save(p,a,q=92): cv2.imwrite(p,(a[...,::-1]*255+.5).astype('u1'),[cv2.IMWRITE_JPEG_QUALITY,q])
def exposure(ms,fps):                                  # the phone's own eye: it adapts, a little late, and it loops
    e=np.log(.19/np.array(ms)); e=np.clip(e,np.log(.62),np.log(1.75)); n=len(e); x=(np.arange(n)-n//2)/fps; k=np.exp(-.5*((x-.10)/.24)**2); k=np.roll(k/k.sum(),-(n//2)); return np.exp(np.fft.irfft(np.fft.rfft(e)*np.fft.rfft(k),n))
def one(a):
    f,W,H,e,seed=a; cv2.setNumThreads(1); return (develop(raw(f,W,H),e,seed)*255+.5).astype('u1').tobytes()
def cut(d,W,H,out,snd,fps):
    import subprocess as sp; from multiprocessing import Pool
    fs=sorted(f for f in os.listdir(d) if f.endswith('.raw')); P=Pool(4); ms=P.starmap(lens,[(f'{d}/{f}',W,H) for f in fs]); E=exposure(ms,fps)
    c=['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i','-']+(['-i',snd] if snd else [])+['-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','slow' if W>700 else 'veryfast','-crf','11' if W>700 else '20','-profile:v','high','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-g',str(fps),'-movflags','+faststart']+(['-c:a','aac','-b:a','256k','-shortest'] if snd else [])+[out]
    q=sp.Popen(c,stdin=sp.PIPE)
    for b in P.imap(one,[(f'{d}/{f}',W,H,E[i],int(f[:5])) for i,f in enumerate(fs)],2): q.stdin.write(b)
    q.stdin.close(); q.wait(); print(out,len(fs),'frames, exposure %.2f to %.2f'%(E.min(),E.max()))
def lens(p,W,H): return meter(raw(p,W,H))
if __name__=='__main__':
    if sys.argv[1]=='cut': d,W,H,out,snd,fps=sys.argv[2:8]; cut(d,int(W),int(H),out,snd if snd!='-' else None,int(fps)); sys.exit()
    d,W,H,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; ims=[]          # or: a sheet of single pictures
    for f in sorted(os.listdir(d)): a=raw(f'{d}/{f}',W,H); ims.append(develop(a,exposure([meter(a)]*3,30)[0],int(f[:5])))
    save(out,np.concatenate(ims,1))
