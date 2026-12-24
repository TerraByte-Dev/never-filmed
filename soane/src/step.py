# step.py: the person holding the camera, and the clock everything else runs on.
import numpy as np, sys
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'
T=18.0; FPS=30; SUB=8; F=2.0; LOOP=16.74                 # two steps a second. After eighteen seconds you are where you started, one picture further on
def loopnoise(t,lo,hi,seed,fall=1.1):
    r=np.random.default_rng(seed); o=0*t; w=0
    for k in range(max(1,int(lo*T)),int(hi*T)+1): a=(k/T)**(-fall)*r.normal(); o=o+a*np.sin(2*np.pi*(k*t/T+r.random())); w+=a*a/2
    return o/np.sqrt(w)
def curve(ts,vs,t):                                    # smooth and monotone through the marks
    ts=np.array(ts,'f8');vs=np.array(vs,'f8');h=np.diff(ts);d=np.diff(vs)/h;m=np.r_[d[0],[0 if a*b<=0 else 3*(p+q)/((2*q+p)/a+(q+2*p)/b) for a,b,p,q in zip(d[:-1],d[1:],h[:-1],h[1:])],d[-1]]; i=np.clip(np.searchsorted(ts,t)-1,0,len(h)-1); x=(t-ts[i])/h[i]; return vs[i]*(1+2*x)*(1-x)**2+h[i]*m[i]*x*(1-x)**2+vs[i+1]*x*x*(3-2*x)+h[i]*m[i+1]*x*x*(x-1)
# the way: to the drawing, into it, up the room, stand still while it bursts, and on through what is left to the next picture
GO=([-1.5,-1.,0.,1.,2.,3.,4.,4.5,5.,6.,7.,8.,9.,10.,10.35,10.62,11.2,12.0,12.4,13.,14.,15.,16.,17.,18.,19.],[-6.25,-5.74,-4.70,-3.66,-2.62,-1.58,-.52,0.,.52,1.52,2.52,3.52,4.52,5.42,5.66,5.72,5.70,5.72,5.95,6.52,7.56,8.70,9.86,11.,12.04,13.08])
YAW=([-1.5,0.,1.5,3.,4.5,5.1,5.8,6.4,7.2,8.2,9.2,10.2,10.7,11.3,12.,13.,13.8,14.8,15.8,17.,18.,19.5],[0,0,0,0,0,-13,-20,-7,3,1.5,-3.5,-1,0,-4,2,9,3,-7,-1,0,0,0]); PIT=([-1.5,0.,1.5,3.,4.5,5.2,6.,6.8,7.6,8.6,9.6,10.3,10.56,10.9,11.6,12.2,13.0,13.8,14.6,15.4,16.2,17.,18.,19.5],[1.,1.,1.,1.5,2.,1.,0,5,17,24,24.5,24,31,20,14,9,20,27,22,9,2,1,1.,1.])
A=[k/2 for k in range(0,21)]+[k/2 for k in range(25,36)]   # when a foot comes down
def pace(t): s=lambda q:curve(*GO,q); return np.clip(np.abs(s(t+.02)-s(t-.02))/.04/1.04,0,1.2)
def body(t):
    y=curve(*GO,t); k=np.clip(pace(t),0,1); ph=2*np.pi*F*t; x=.016*k*np.sin(ph/2)+.012*loopnoise(t,.15,.9,1); lift=lambda c,w:np.exp(-((y-c)/w)**2)
    return x,y,1.60+.055*(lift(0.,.34)+lift(11.,.34)+lift(-5.74,.34))-.0135*k*np.cos(ph)-.004*k*np.cos(2*ph+.5)+.010*loopnoise(t,.1,.7,2)      # one step up, over the edge of the frame
def head(t):
    k=np.clip(pace(t),0,1); ph=2*np.pi*F*t; u=(t*F)%1; jolt=np.exp(-u*9)*np.sin(u*26)*k
    yaw=curve(*YAW,t)+.8*loopnoise(t,.1,.9,3)+.13*loopnoise(t,1,5,4)+.42*k*np.sin(ph/2+1.1); pit=curve(*PIT,t)+.65*loopnoise(t,.1,.9,5)+.12*loopnoise(t,1,6,6)+.22*jolt+.14*k*np.cos(ph); rol=.5*loopnoise(t,.1,.8,7)+.09*loopnoise(t,1,5,8)+.40*k*np.sin(ph/2+.4)
    for t0,a in ((2.,.25),(2.5,.25),(3.,.3),(3.5,.5),(BLOW,1.9)): x=np.maximum(t-t0,0); j=a*(t>t0)*np.exp(-x*7)*np.sin(x*38); pit=pit+j; rol=rol+.5*j         # the big hits shake the hand
    return yaw,pit,rol
BLOW=10.5
def quat(yaw,pit,rol):
    y,p,r=(np.radians(a)/2 for a in (-yaw,pit,rol)); q=lambda w,x,y,z:np.stack([w,x,y,z],-1); o=0*y
    def mul(a,b): w,x,y,z=np.moveaxis(a,-1,0); W,X,Y,Z=np.moveaxis(b,-1,0); return np.stack([w*W-x*X-y*Y-z*Z,w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W],-1)
    return mul(mul(q(np.cos(y),o,o,np.sin(y)),q(np.cos(p),np.sin(p),o,o)),q(np.cos(r),o,np.sin(r),o))
if __name__=='__main__':
    n=int(T*FPS); i=np.arange(-SUB,(n+2)*SUB); t=i/SUB/FPS; x,y,z=body(t); q=quat(*head(t)); P=np.concatenate([np.stack([x,y,z],-1),q],-1).astype('<f4'); par=np.array([np.radians(79),.34,.22]+[0]*9,'<f4')
    with open(f'{OUT}/path.bin','wb') as f: np.array([len(P),SUB],'<i4').tofile(f); par.tofile(f); P.tofile(f)
    print('frames',n,'steps',len(A))
