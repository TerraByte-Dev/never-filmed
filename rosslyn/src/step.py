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
# the way: read the sign, over the plate, down the nave to the one pillar nobody has finished. Then flat on our back
GO=([-1.5,-.9,0.,1.,2.,2.5,3.,3.5,4.,4.5,5.,6.,7.,8.,9.,10.,10.8,11.3,12.,12.2,12.45,12.65,13.2,17.5],[-3.10,-3.06,-2.86,-2.66,-2.46,-2.14,-1.50,-.74,0.,.64,1.22,2.36,3.62,5.02,6.46,7.92,8.98,9.40,9.52,9.42,8.90,8.42,8.34,8.32])
GX=([-1.5,0.,6.,7.,9.,10.5,12.,12.65,13.2,17.5],[0,0,0,.04,.50,1.18,1.42,.72,.44,.40]); GZ=([-1.5,12.03,12.18,12.38,12.65,12.74,12.86,13.,17.5],[1.60,1.60,1.50,1.08,.30,.355,.305,.31,.31])
YAW=([-1.5,0.,1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,11.,12.,12.3,12.65,13.2,17.5],[0,0,.6,-1.5,0,0,-1.2,1.,0,6,15,25.5,34,36.5,26,4,0,0]); PIT=([-1.5,-.5,.4,1.,1.43,1.75,2.05,2.4,2.8,3.4,4.,4.5,5.,5.5,6.,6.4,6.9,7.5,8.1,9.,10.,11.,11.8,12.,12.2,12.45,12.65,12.85,13.6,15.5,17.5],[2.5,2.5,2.5,2.5,1,-12,-27,-22,-4,3,10,16,22,29,36,39,30,11,4,1,0,1.5,3,3.5,20,58,87,93,97,98,98.5])
def when(t): t=np.asarray(t,'f8'); return np.where(t>17.116,t-T,t)
def pace(t): s=lambda q:curve(*GO,when(q)); return np.clip(np.abs(s(t+.02)-s(t-.02))/.04/1.15,0,1.2)*(1-np.clip((when(t)-11.9)*8,0,1))
def body(t):
    w=when(t); y=curve(*GO,w); k=np.clip(pace(t),0,1); ph=2*np.pi*F*t; lie=np.clip((w-12.6)*4,0,1)*(w>12); x=curve(*GX,w)+(.016*k*np.sin(ph/2)+.012*loopnoise(t,.15,.9,1))*(1-.7*lie); z=curve(*GZ,w)      
    return x,y,z-.0135*k*np.cos(ph)-.004*k*np.cos(2*ph+.5)+.010*loopnoise(t,.1,.7,2)*(1-.8*lie)
def head(t):
    w=when(t); k=np.clip(pace(t),0,1); ph=2*np.pi*F*t; u=(t*F+.0)%1; jolt=np.exp(-u*9)*np.sin(u*26)*k; lie=np.clip((w-12.6)*4,0,1)*(w>12); calm=1-.6*lie
    yaw=curve(*YAW,w)+(.8*loopnoise(t,.1,.9,3)+.13*loopnoise(t,1,5,4))*calm+.42*k*np.sin(ph/2+1.1); pit=curve(*PIT,w)+(.65*loopnoise(t,.1,.9,5)+.12*loopnoise(t,1,6,6))*calm+.22*jolt+.14*k*np.cos(ph); rol=(.5*loopnoise(t,.1,.8,7)+.09*loopnoise(t,1,5,8))*calm+.40*k*np.sin(ph/2+.4)
    for t0,a in ((2.,.5),(4.5,.45),(5.,.45),(5.5,.5),(6.,.6),(6.5,.6),(12.,2.6),(12.65,2.2)): x=np.maximum(w-t0,0); j=a*(w>t0)*np.exp(-x*7)*np.sin(x*38); pit=pit+j; rol=rol+.5*j         # the big hits shake the hand
    rol=rol+7*np.exp(-((w-12.22)/.16)**2)-3.0*np.exp(-((w-12.60)/.15)**2)       # and that one knocks us over
    return yaw,pit,rol
def quat(yaw,pit,rol):
    y,p,r=(np.radians(a)/2 for a in (-yaw,pit,rol)); q=lambda w,x,y,z:np.stack([w,x,y,z],-1); o=0*y
    def mul(a,b): w,x,y,z=np.moveaxis(a,-1,0); W,X,Y,Z=np.moveaxis(b,-1,0); return np.stack([w*W-x*X-y*Y-z*Z,w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W],-1)
    return mul(mul(q(np.cos(y),o,o,np.sin(y)),q(np.cos(p),np.sin(p),o,o)),q(np.cos(r),o,np.sin(r),o))
if __name__=='__main__':
    n=int(T*FPS); i=np.arange(-SUB,(n+2)*SUB); t=i/SUB/FPS; x,y,z=body(t); q=quat(*head(t)); A=np.concatenate([np.stack([x,y,z],-1),q],-1).astype('<f4'); par=np.array([np.radians(79),.34,.22]+[0]*9,'<f4')
    with open(f'{OUT}/path.bin','wb') as f: np.array([len(A),SUB],'<i4').tofile(f); par.tofile(f); A.tofile(f)
    print('frames',n)
