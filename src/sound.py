# sound.py: what the hall sounds like. No recordings: every step, bird and echo is made here, and the end runs into the start.
import numpy as np, sys, wave
from step import foot, STEPS, DUR, CHANGE, BACK
SR=48000; N=int(DUR*SR); t=np.arange(N)/SR; rng=np.random.default_rng(5); F=np.fft.rfftfreq(N,1/SR)
def ring(x,ir): return np.fft.irfft(np.fft.rfft(x)*np.fft.rfft(ir,N),N)                       # echo that wraps around the loop
def noise(shape): return np.fft.irfft(shape(np.maximum(F,1e-3))*np.exp(2j*np.pi*rng.random(len(F))),N)
def band(lo,hi,s=1.0): return lambda f:1/(1+(lo/f)**(4*s))/(1+(f/hi)**(4*s))
def unit(x): return x/np.sqrt(np.mean(x**2))
def put(buf,at,x,g=1.):
    i=(int(round(at*SR))+np.arange(len(x)))%N; np.add.at(buf,i,x*g)
def pan(p): a=(p+1)*np.pi/4; return np.cos(a),np.sin(a)
def smooth(a,b,x): q=np.clip((x-a)/(b-a),0,1); return q*q*(3-2*q)
def dist(a): return (t-a+DUR/2)%DUR-DUR/2                                                       # seconds since a, around the loop
inside=smooth(.10,.75,t-CHANGE)*(1-smooth(-.05,.55,t-BACK))                                      # 1 while the walls are code
# ---- the room: hard stone, open on one side
def room(seed,rt=1.55,bright=5200):
    r=np.random.default_rng(seed); n=int(2.6*SR); q=np.arange(n)/SR; o=np.zeros(n)
    for lo,hi,k in ((90,350,1.25),(350,1400,1.),(1400,bright,.62),(bright,14000,.30)):
        f=np.fft.rfftfreq(n,1/SR); x=np.fft.irfft(np.fft.rfft(r.standard_normal(n))*band(lo,hi,1.)(np.maximum(f,1e-3)),n); o+=x*np.exp(-6.9*q/(rt*k))
    o*=smooth(.004,.030,q); o/=np.sqrt((o**2).sum()); o*=.62
    for d,g in ((.0118,.34),(.0131,.30),(.0225,.27),(.0262,.18),(.0371,.17),(.0514,.12),(.0733,.09)): o[int((d+r.random()*.0012)*SR)]+=g*r.choice([-1,1])
    return o
IR=[room(21),room(22)]
# ---- feet: leather heel, then the ball of the foot, never twice the same
def tap(r,hard=1.):
    n=int(.22*SR); q=np.arange(n)/SR; f=np.fft.rfftfreq(n,1/SR); w=r.standard_normal(n)
    c=r.uniform(1500,2100); hi=np.fft.irfft(np.fft.rfft(w)*np.exp(-.5*(np.log(np.maximum(f,1)/c)/.62)**2),n); hi/=np.abs(hi).max(); hi*=np.exp(-q/.0085)*(1-np.exp(-q/.0004))
    lo=sum(g*np.sin(2*np.pi*(fr*q+4*(1-np.exp(-q/.012))*.1))*np.exp(-q/d) for fr,g,d in ((r.uniform(82,98),1.,.034),(r.uniform(170,205),.55,.021),(r.uniform(390,460),.28,.011)))
    x=1.45*hi*hard+.30*lo; toe=int(r.uniform(.082,.104)*SR); s=np.zeros(n); m=n-toe; y=r.standard_normal(m); g=np.fft.rfftfreq(m,1/SR); y=np.fft.irfft(np.fft.rfft(y)*np.exp(-.5*(np.log(np.maximum(g,1)/r.uniform(900,1300))/.8)**2),m); y/=np.abs(y).max(); s[toe:]=y*np.exp(-q[:m]/.013)*(1-np.exp(-q[:m]/.0025))*.34
    return x+s
def key(r):                                                                                     # inside the code a step lands like a key
    n=int(.16*SR); q=np.arange(n)/SR; x=np.zeros(n)
    for at,g in ((0,1.),(r.uniform(.052,.066),.42)):
        i=int(at*SR); m=n-i; p=q[:m]; f=r.uniform(.94,1.06); x[i:]+=g*(np.sin(2*np.pi*205*f*p)*np.exp(-p/.018)*.55+np.sin(2*np.pi*1180*f*p)*np.exp(-p/.0055)*.60+np.sin(2*np.pi*2650*f*p)*np.exp(-p/.0032)*.42+r.standard_normal(m)*np.exp(-p/.0020)*.55)
    return x
dry=[np.zeros(N),np.zeros(N)]; wet=np.zeros(N); keys=np.zeros(N)
for k in range(STEPS):
    a=foot(k)[0]; r=np.random.default_rng(900+k); on=np.interp(a,t,inside); g=r.uniform(.84,1.05)*(1.0 if k%2 else .93); big=1.35 if min(abs(a-CHANGE),abs(a-BACK))<.05 else 1.; x=tap(r,r.uniform(.8,1.1))*g*big*(1-.80*on); L_,R_=pan(-.13 if k%2 else .13)
    put(dry[0],a,x,L_*1.2); put(dry[1],a,x,R_*1.2); put(wet,a,x); put(keys,a,key(r),.85*on)
# ---- the garden, heard through the arches on the right
wind=unit(noise(lambda f:band(110,520,.6)(f)*f**-.35))*(1+.42*unit(noise(lambda f:(f<.42)*(f>.04)*1.)))
leaves=unit(noise(band(2100,6800,.7)))*np.clip(.5+.5*unit(noise(lambda f:(f<.6)*(f>.04)*1.)),0,3)**1.5
air=unit(noise(lambda f:band(160,2600,.35)(f)*f**-.75))
birds=np.zeros((2,N))
def chirp(r,kind):
    if kind==0: d=r.uniform(.05,.09); q=np.arange(int(d*SR))/SR; f=r.uniform(3300,4700)*(1+r.uniform(-.22,.22)*q/d+.06*np.sin(2*np.pi*r.uniform(18,34)*q)); a=np.sin(np.pi*q/d)**1.4
    elif kind==1: d=r.uniform(.10,.19); q=np.arange(int(d*SR))/SR; f=r.uniform(2300,3000)*(1+.20*np.sin(np.pi*q/d)*r.choice([-1,1])); a=np.sin(np.pi*q/d)**.8
    else: d=r.uniform(.22,.38); q=np.arange(int(d*SR))/SR; f=r.uniform(3800,4600)*(1+.085*np.sin(2*np.pi*r.uniform(26,38)*q)); a=np.sin(np.pi*q/d)*(.6+.4*np.sin(2*np.pi*r.uniform(26,38)*q)**2)
    return np.sin(2*np.pi*np.cumsum(f)/SR)*a
r=np.random.default_rng(31); at=.35
while at<DUR-.2:
    kind=r.integers(0,3); n=r.integers(2,7) if kind<2 else 1; p=r.uniform(.15,.95); far=r.uniform(.25,1.); L_,R_=pan(p); r2=np.random.default_rng(r.integers(1<<30)); same=r2.integers(1<<30)
    for i in range(n): c=chirp(np.random.default_rng(same if r.random()<.7 else same+i),kind)*far*r.uniform(.75,1.); put(birds[0],at,c,L_); put(birds[1],at,c,R_); at+=len(c)/SR+r.uniform(.035,.12)
    at+=r.exponential(.75)+.12
outside=1-inside*.965
# ---- the change: one heavy step, then a wave of keys running away down the hall
def boom(a,rev=False):
    q=np.maximum(t-a,0) if not rev else np.maximum(a-t,0); f=40+84*np.exp(-q/.13); ph=np.cumsum(f)/SR*2*np.pi if not rev else -np.cumsum(f[::-1])[::-1]/SR*2*np.pi; ph-=np.interp(a,t,ph); e=np.exp(-q/(.62 if not rev else .42))*((t>=a) if not rev else (t<=a)); x=np.sin(ph)*e*(1-np.exp(-q/.004) if not rev else 1); return .62*x+.20*np.tanh(3.2*x)*e
def patter(a,span,n,seed,back=False):
    r=np.random.default_rng(seed); o=np.zeros((2,N))
    for i in range(n):
        u=r.random()**.62; at=a+(u*span if not back else (1-u)*span); m=int(.030*SR); q=np.arange(m)/SR; f=r.uniform(900,3600)*(1-.35*u); x=(np.sin(2*np.pi*f*q)*np.exp(-q/r.uniform(.0022,.006))+r.standard_normal(m)*np.exp(-q/.0010)*.6)*(1-u)**.7*r.uniform(.3,1.); L_,R_=pan(r.uniform(-.95,.95)*(1-.5*u)); put(o[0],at,x,L_); put(o[1],at,x,R_)
    return o
def glass(a,seed,back=False):
    r=np.random.default_rng(seed); o=np.zeros((2,N))
    for i in range(46):
        f=r.choice([1174.7,1760.,2349.3,2637.,3520.,4698.6,5274.])*r.uniform(.997,1.003); u=r.random()**1.3*1.5; m=int(1.1*SR); q=np.arange(m)/SR; x=np.sin(2*np.pi*f*q)*np.exp(-q/r.uniform(.10,.38))*(1-np.exp(-q/.003))*r.uniform(.2,1.)*np.exp(-u*1.3); L_,R_=pan(r.uniform(-1,1))
        if back: x=x[::-1]; s=a-u-1.1
        else: s=a+u
        put(o[0],s,x,L_); put(o[1],s,x,R_)
    return o
pa,pb=patter(CHANGE,2.3,1500,41),patter(BACK,1.5,520,42); ga,gb=glass(CHANGE,51),glass(BACK,52,True)
# ---- inside: a quiet machine, tuned, every wave a whole number of turns per loop
def tone(f): return round(f*DUR)/DUR
pad=np.zeros((2,N))
for f,g in ((73.42,1.),(110.,.70),(146.83,.50),(220.,.26),(293.66,.20),(329.63,.13),(440.,.10),(587.33,.05)):
    for s in (0,1):
        for d in (-1,1): pad[s]+=g*np.sin(2*np.pi*tone(f+d*.09*(1+s))*t+rng.random()*6.283)*(1+.35*np.sin(2*np.pi*rng.integers(1,5)/DUR*t+rng.random()*6.283))
hum=sum(g*np.sin(2*np.pi*tone(60.*k)*t+k) for k,g in ((1,1.),(2,.55),(3,.18),(4,.2),(6,.10),(10,.05)))
fizz=unit(noise(band(5200,11500,.8)))
swell=.16+.84*inside
# ---- the mix
out=np.zeros((2,N))
for s in (0,1):
    side=(.72,1.0)[s]; rv=ring(wet,IR[s]); kv=ring(keys,IR[s])
    out[s]+=.60*dry[s]+.50*rv*(1-.45*inside)
    out[s]+=.42*keys+.30*kv
    out[s]+=outside*(.0125*side*wind+.0032*side*leaves+.0050*air)+outside*(.040*birds[s]+.034*ring(birds[s],IR[s]))
    out[s]+=.30*boom(CHANGE)+.13*boom(BACK)+.10*boom(BACK,True)
    out[s]+=.055*(pa[s]+.6*ring(pa[s],IR[s]))+.034*(pb[s]+.6*ring(pb[s],IR[s]))+.0135*(ga[s]+.9*ring(ga[s],IR[s]))+.0115*(gb[s]+.9*ring(gb[s],IR[s]))
    out[s]+=.0135*pad[s]*swell+.0065*hum*inside+.0014*fizz*inside
X=np.fft.rfft(out); X*=1/(1+(27/np.maximum(F,1e-3))**6); out=np.fft.irfft(X,N)
def loud(x):                                                                                    # rough loudness the way platforms measure it
    f=F; k=(1/(1+(60/np.maximum(f,1e-3))**4))*(1+.58*smooth(900,2600,f)); y=np.fft.irfft(np.fft.rfft(x)*k,N); b=int(.4*SR); e=np.array([(y[:,i:i+b]**2).mean(1).sum() for i in range(0,N-b,b//4)]); l=-.691+10*np.log10(e+1e-12); g=e[l>-70]; m=-.691+10*np.log10(g.mean())-10; return -.691+10*np.log10(e[(l>-70)&(l>m)].mean())
def limit(x,top=.84,win=.0035):                                                                 # hold the peaks without squashing the steps
    a=np.abs(x).max(0); n=int(win*SR); g=np.minimum(1,top/np.maximum(a,1e-9)); m=g.copy()
    for s in range(1,n+1): m=np.minimum(m,np.minimum(np.roll(g,s),np.roll(g,-s)))
    k=np.hanning(2*n+1); k/=k.sum(); K=np.zeros(N); K[:n+1]=k[n:]; K[-n:]=k[:n]; return x*np.fft.irfft(np.fft.rfft(m)*np.fft.rfft(K),N)
y=out*10**((-14.8-loud(out))/20); y=limit(y); y=limit(y*10**((-14.8-loud(y))/20))
if __name__=='__main__':
    print('steps',STEPS,'loudness %.1f'%loud(y),'peak %.2f'%np.abs(y).max(),'join %.4f'%np.abs(y[:,0]-y[:,-1]).max(),'typical step between samples %.4f'%np.abs(np.diff(y)).mean())
    d=(np.clip(y.T,-1,1)*32767).astype('<i2')
    with wave.open(sys.argv[1],'wb') as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(d.tobytes())
