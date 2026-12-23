# step.py: the person holding the camera, and the clock everything else in the film runs on.
import numpy as np, sys
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'
T=18.0; FPS=30; SUB=8; F=2.0                              # two steps a second; a beat is half a second
def loopnoise(t,lo,hi,seed,fall=1.1):
    r=np.random.default_rng(seed); o=0*t; w=0
    for k in range(max(1,int(lo*T)),int(hi*T)+1): a=(k/T)**(-fall)*r.normal(); o=o+a*np.sin(2*np.pi*(k*t/T+r.random())); w+=a*a/2
    return o/np.sqrt(w)
def curve(ts,vs,t):                                    # smooth and monotone through the marks
    ts=np.array(ts,'f8');vs=np.array(vs,'f8');h=np.diff(ts);d=np.diff(vs)/h;m=np.r_[d[0],[0 if a*b<=0 else 3*(p+q)/((2*q+p)/a+(q+2*p)/b) for a,b,p,q in zip(d[:-1],d[1:],h[:-1],h[1:])],d[-1]]; i=np.clip(np.searchsorted(ts,t)-1,0,len(h)-1); x=(t-ts[i])/h[i]; return vs[i]*(1+2*x)*(1-x)**2+h[i]*m[i]*x*(1-x)**2+vs[i+1]*x*x*(3-2*x)+h[i]*m[i+1]*x*x*(x-1)
# the way: up to the bar, over it, through the glass, and down the hall to the feet of the one who holds the scale
GO=([-1.5,-1.,0.,1.,1.4,1.75,2.05,2.35,2.75,3.25,3.75,4.,4.5,5.,6.,7.,8.,9.,10.,11.,11.5,11.85,12.1,12.35,12.7,13.1,13.6,14.6,17.5],[-6.25,-5.7,-4.6,-3.5,-3.08,-2.83,-2.76,-2.80,-2.25,-1.40,-.46,0.,.75,1.36,2.45,3.55,4.66,5.76,6.84,7.72,7.99,8.08,8.07,7.88,7.42,7.04,6.90,6.88,7.00])
YAW=([-1.5,0.,1.,2.,3.,4.,4.7,5.2,5.8,6.4,7.,7.9,8.5,9.0,9.7,10.2,10.9,11.4,12.,12.5,13.3,14.4,15.2,17.5],[0,0,.5,0,-.5,0,-3,3,-2.5,1.5,0,0,-7,-7.5,7,7.5,1,1.5,3.5,1,-2,0,0,0]); PIT=([-1.5,-.5,.4,1.,1.34,1.7,2.0,2.3,2.8,3.4,4.,4.7,5.6,6.6,7.0,7.6,8.5,9.6,10.7,11.5,12.,12.4,12.9,13.4,13.9,14.8,15.5,17.5],[3,3,3.5,6,6.5,-6,-17,-15,-5,0,1,-1,1,2,3,8,4,2.5,3,3,1.5,7,24,36,39.5,38.5,24,22.35])
def when(t): t=np.asarray(t,'f8'); return np.where(t>17.1,t-T,t)
def pace(t): s=lambda q:curve(*GO,when(q)); return np.clip(np.abs(s(t+.02)-s(t-.02))/.04/1.1,0,1.2)
def body(t):
    w=when(t); y=curve(*GO,w); k=np.clip(pace(t),0,1); ph=2*np.pi*F*t; x=.016*k*np.sin(ph/2)+.012*loopnoise(t,.15,.9,1); z=1.60+.026*np.interp(y,[-2.82,-2.62,-.42,-.22],[0,1,1,0])+.05*np.exp(-((y+1.45)/.42)**2)+.035*np.exp(-((y-.05)/.35)**2)      # up on the platform, over the bar, over the sill
    return x,y,z-.0135*k*np.cos(ph)-.004*k*np.cos(2*ph+.5)+.010*loopnoise(t,.1,.7,2)-.05*np.exp(-((w-2.12)/.16)**2)
def head(t):
    w=when(t); k=np.clip(pace(t),0,1); ph=2*np.pi*F*t; u=(t*F+.0)%1; jolt=np.exp(-u*9)*np.sin(u*26)*k
    yaw=curve(*YAW,w)+.8*loopnoise(t,.1,.9,3)+.13*loopnoise(t,1,5,4)+.42*k*np.sin(ph/2+1.1); pit=curve(*PIT,w)+.65*loopnoise(t,.1,.9,5)+.12*loopnoise(t,1,6,6)+.22*jolt+.14*k*np.cos(ph); rol=.5*loopnoise(t,.1,.8,7)+.09*loopnoise(t,1,5,8)+.40*k*np.sin(ph/2+.4)
    for t0,a in ((2.,1.7),(2.30,.5),(4.,.6),(7.,.8),(12.,1.5),(15.,.5)): x=np.maximum(w-t0,0); j=a*(w>t0)*np.exp(-x*7)*np.sin(x*38); pit=pit+j; rol=rol+.5*j         # the big hits shake the hand
    rol=rol+2.0*np.exp(-((w-12.45)/.22)**2)-1.4*np.exp(-((w-12.95)/.25)**2)       # and that one pushes us back
    return yaw,pit,rol
def quat(yaw,pit,rol):
    y,p,r=(np.radians(a)/2 for a in (-yaw,pit,rol)); q=lambda w,x,y,z:np.stack([w,x,y,z],-1); o=0*y
    def mul(a,b): w,x,y,z=np.moveaxis(a,-1,0); W,X,Y,Z=np.moveaxis(b,-1,0); return np.stack([w*W-x*X-y*Y-z*Z,w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W],-1)
    return mul(mul(q(np.cos(y),o,o,np.sin(y)),q(np.cos(p),np.sin(p),o,o)),q(np.cos(r),o,np.sin(r),o))
if __name__=='__main__':
    n=int(T*FPS); i=np.arange(-SUB,(n+2)*SUB); t=i/SUB/FPS; x,y,z=body(t); q=quat(*head(t)); A=np.concatenate([np.stack([x,y,z],-1),q],-1).astype('<f4'); par=np.array([np.radians(79),.34,.22]+[0]*9,'<f4')
    with open(f'{OUT}/path.bin','wb') as f: np.array([len(A),SUB],'<i4').tofile(f); par.tofile(f); A.tofile(f)
    print('frames',n)
