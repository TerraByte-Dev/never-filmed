# step.py: the person holding the camera, and the clock everything else in the film runs on.
import numpy as np, sys
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'
T=18.0; FPS=30; SUB=8; F=2.0; UP=1.24                    # two steps a second; a beat is half a second
def loopnoise(t,lo,hi,seed,fall=1.1):
    r=np.random.default_rng(seed); o=0*t; w=0
    for k in range(max(1,int(lo*T)),int(hi*T)+1): a=(k/T)**(-fall)*r.normal(); o=o+a*np.sin(2*np.pi*(k*t/T+r.random())); w+=a*a/2
    return o/np.sqrt(w)
def curve(ts,vs,t):                                    # smooth and monotone through the marks
    ts=np.array(ts,'f8');vs=np.array(vs,'f8');h=np.diff(ts);d=np.diff(vs)/h;m=np.r_[d[0],[0 if a*b<=0 else 3*(p+q)/((2*q+p)/a+(q+2*p)/b) for a,b,p,q in zip(d[:-1],d[1:],h[:-1],h[1:])],d[-1]]; i=np.clip(np.searchsorted(ts,t)-1,0,len(h)-1); x=(t-ts[i])/h[i]; return vs[i]*(1+2*x)*(1-x)**2+h[i]*m[i]*x*(1-x)**2+vs[i+1]*x*x*(3-2*x)+h[i]*m[i+1]*x*x*(x-1)
# the way: down the corridor, through the wall, round the stair, up the middle of the floor
a=np.linspace(-np.pi/2,0,200); arc=np.stack([-3+1.5*np.cos(a),2.6+1.5*np.sin(a)],-1); u=np.linspace(0,1,300)[1:,None]; p0,p1,p2,p3=np.array([[-1.5,2.6],[-1.5,4.0],[0,4.7],[0,6.2]]); bez=(1-u)**3*p0+3*(1-u)**2*u*p1+3*(1-u)*u*u*p2+u**3*p3
WAY=np.concatenate([np.stack([np.linspace(-12,-4,300),np.full(300,1.15)],-1),np.stack([np.linspace(-4,-3,60)[1:-1],1.15-.05*np.linspace(0,1,60)[1:-1]],-1),arc,bez,np.stack([np.zeros(200),np.linspace(6.2,11,201)[1:]],-1)]); SL=np.r_[0,np.cumsum(np.hypot(*np.diff(WAY,axis=0).T))]; S0=np.interp(-4.7,WAY[:300,0],SL[:300]); SL=SL-S0; sa=SL[300+58]; se=SL[300+58+199]
GO=([-1.5,-1.,0.,.75,1.25,1.75,2.5,3.25,4.,4.5,5.,5.5,6.,6.5,7.,8.,9.,10.,11.,11.5,11.85,12.1,12.3,12.6,13.,13.5,13.9,14.6,17.5],[-5.9,-5.3,-4.15,-3.25,-2.92,-2.72,-2.42,-1.35,.42,1.10,1.68,2.25,2.82,3.40,3.98,5.10,6.60,8.15,9.70,10.30,10.50,10.53,10.47,10.10,9.45,8.95,8.80,8.80,8.92])
YAW=([-1.5,2.5,3.6,4.5,5.,5.5,6.,6.5,7.,8.,9.5,11.,12.3,13.2,14.4,15.2,17.5],[90,90,92,98,79,52,30,17,13,6,0,0,2,-3,1,0,0]); PIT=([-1.5,.5,1.6,3.,3.9,4.5,5.2,6.,6.5,7.1,7.8,8.5,9.6,10.6,11.3,11.8,12.1,12.45,12.9,13.35,13.8,14.9,16.1,16.5,17.5],[1,2,3,1,-3,1,4,3,8,27,36,30,8,1,-10,-9,-12,6,44,71,83,85,17,14,14])
def ground(s): return np.interp(s,SL,WAY[:,0]),np.interp(s,SL,WAY[:,1]),UP*(1-np.clip((s-sa+.05)/(se-sa),0,1))
def when(t): t=np.asarray(t,'f8'); return np.where(t>17.1,t-T,t)
def pace(t): s=lambda q:curve(*GO,when(q)); return np.clip(np.abs(s(t+.02)-s(t-.02))/.04/1.1,0,1.2)
def body(t):
    w=when(t); s=curve(*GO,w); x,y,z=ground(s); k=np.clip(pace(t),0,1); ph=2*np.pi*F*t; side=.016*k*np.sin(ph/2)+.012*loopnoise(t,.15,.9,1); h=np.radians(curve(*YAW,w)); x=x+side*np.cos(h); y=y-side*np.sin(h); return x,y,z+1.60-.0135*k*np.cos(ph)-.004*k*np.cos(2*ph+.5)+.010*loopnoise(t,.1,.7,2)
def head(t):
    w=when(t); k=np.clip(pace(t),0,1); ph=2*np.pi*F*t; u=(t*F+.0)%1; jolt=np.exp(-u*9)*np.sin(u*26)*k
    yaw=curve(*YAW,w)+.8*loopnoise(t,.1,.9,3)+.13*loopnoise(t,1,5,4)+.42*k*np.sin(ph/2+1.1); pit=curve(*PIT,w)+.65*loopnoise(t,.1,.9,5)+.12*loopnoise(t,1,6,6)+.22*jolt+.14*k*np.cos(ph); rol=.5*loopnoise(t,.1,.8,7)+.09*loopnoise(t,1,5,8)+.40*k*np.sin(ph/2+.4)
    for t0,a in ((.75,.35),(1.25,.5),(1.75,1.1),(4.,1.3),(7.,.7),(12.,1.2),(15.,.5)): x=np.maximum(w-t0,0); j=a*(w>t0)*np.exp(-x*7)*np.sin(x*38); pit=pit+j; rol=rol+.5*j         # the big hits shake the hand
    rol=rol+2.2*np.exp(-((w-12.7)/.22)**2)-1.6*np.exp(-((w-13.2)/.25)**2)         # and that one pushes us back
    return yaw,pit,rol
def quat(yaw,pit,rol):
    y,p,r=(np.radians(a)/2 for a in (-yaw,pit,rol)); q=lambda w,x,y,z:np.stack([w,x,y,z],-1); o=0*y
    def mul(a,b): w,x,y,z=np.moveaxis(a,-1,0); W,X,Y,Z=np.moveaxis(b,-1,0); return np.stack([w*W-x*X-y*Y-z*Z,w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W],-1)
    return mul(mul(q(np.cos(y),o,o,np.sin(y)),q(np.cos(p),np.sin(p),o,o)),q(np.cos(r),o,np.sin(r),o))
if __name__=='__main__':
    n=int(T*FPS); i=np.arange(-SUB,(n+2)*SUB); t=i/SUB/FPS; x,y,z=body(t); q=quat(*head(t)); A=np.concatenate([np.stack([x,y,z],-1),q],-1).astype('<f4'); par=np.array([np.radians(79),.34,.22]+[0]*9,'<f4')
    with open(f'{OUT}/path.bin','wb') as f: np.array([len(A),SUB],'<i4').tofile(f); par.tofile(f); A.tofile(f)
    print('frames',n,'stair from %.2f to %.2f m, ends at'%(sa,se),x[-3*SUB-6],y[int(16*FPS*SUB)])
