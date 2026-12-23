# step.py: the person holding the camera. Thirty-six steps, a little sway, a few glances, and it ends where it began.
import numpy as np, sys
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'
L=28.8; T=18.0; FPS=30; SUB=8; STEPS=36; F=STEPS/T
def loopnoise(t,lo,hi,seed,fall=1.1):                  # hand tremor that repeats exactly once per loop
    r=np.random.default_rng(seed); o=0*t; w=0
    for k in range(max(1,int(lo*T)),int(hi*T)+1): a=(k/T)**(-fall)*r.normal(); o=o+a*np.sin(2*np.pi*(k*t/T+r.random())); w+=a*a/2
    return o/np.sqrt(w)
def ease(a,b,t): x=np.clip((t-a)/(b-a),0,1); return x*x*x*(x*(6*x-15)+10)
def glance(t,a,b,c,d): t=t%T; return ease(a,b,t)*(1-ease(c,d,t))
def body(t):
    ph=2*np.pi*F*t; y=.42+L*t/T-.010*np.sin(ph+.6)+.05*np.sin(2*np.pi*t/T*2+1)
    x=.055*np.sin(2*np.pi*t/T+.4)+.045*np.sin(2*np.pi*2*t/T+2.1)+.016*np.sin(ph/2)+.010*loopnoise(t,.15,.9,1)
    z=1.60-.0135*np.cos(ph)-.004*np.cos(2*ph+.5)+.010*loopnoise(t,.1,.7,2); return x,y,z
def head(t):
    ph=2*np.pi*F*t; u=(t*F+.18)%1; jolt=np.exp(-u*9)*np.sin(u*26)
    yaw=.9*loopnoise(t,.1,.9,3)+.13*loopnoise(t,1,5,4)+.42*np.sin(ph/2+1.1); pit=2.4+.75*loopnoise(t,.1,.9,5)+.12*loopnoise(t,1,6,6)+.22*jolt+.14*np.cos(ph); rol=.55*loopnoise(t,.1,.8,7)+.09*loopnoise(t,1,5,8)+.40*np.sin(ph/2+.4)
    g=glance(t,1.1,2.1,2.6,3.7); yaw=yaw+17*g; pit=pit+4*g; rol=rol+1.1*g              # out to the garden
    g=glance(t,7.1,8.2,9.2,10.4); pit=pit+16*g; yaw=yaw-4*g                             # up at the stars, once they are asterisks
    g=glance(t,11.3,12.4,13.0,14.2); yaw=yaw-33*g; pit=pit-1.5*g; rol=rol-1.2*g         # the stone on the wall that says to look up
    return yaw,pit,rol
def quat(yaw,pit,rol):
    y,p,r=(np.radians(a)/2 for a in (-yaw,pit,rol)); q=lambda w,x,y,z:np.stack([w,x,y,z],-1); o=0*y
    def mul(a,b): w,x,y,z=np.moveaxis(a,-1,0); W,X,Y,Z=np.moveaxis(b,-1,0); return np.stack([w*W-x*X-y*Y-z*Z,w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W],-1)
    return mul(mul(q(np.cos(y),o,o,np.sin(y)),q(np.cos(p),np.sin(p),o,o)),q(np.cos(r),o,np.sin(r),o))
def foot(k): t=(k+.32)/F; x,y,z=body(np.array(t)); return t,float(x)+(.085 if k%2 else -.085),float(y)+.30
DUR,CHANGE,BACK=T,foot(8)[0],foot(22)[0]              # the two footsteps that matter
if __name__=='__main__':
    n=int(T*FPS); i=np.arange(-SUB,(n+2)*SUB); t=i/SUB/FPS; x,y,z=body(t); q=quat(*head(t)); A=np.concatenate([np.stack([x,y,z],-1),q],-1).astype('<f4')
    a,b=foot(8),foot(22); par=np.array([np.radians(79),.13,.22,a[0],a[1],a[2],0,b[0],b[1],b[2],0,0],'<f4')
    with open(f'{OUT}/path.bin','wb') as f: np.array([len(A),SUB],'<i4').tofile(f); par.tofile(f); A.tofile(f)
    print('frames',n,'speed %.2f m/s'%(L/T),'the change %.2f s'%a[0],'the return %.2f s'%b[0])
