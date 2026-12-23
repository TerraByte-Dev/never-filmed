# sound.py: what the hall sounds like. No recordings: every step, bird, bell and blow is made here, and the end runs into the start.
import sys, numpy as np, scipy.ndimage as nd
from scipy.io import wavfile
from step import foot, head, STEPS, DUR, CHANGE, BACK
SR=48000; N=int(DUR*SR); t=np.arange(N)/SR; pi=np.pi; R=np.random.default_rng; A=[float(foot(k)[0]) for k in range(STEPS)]
secs=lambda d:np.arange(int(d*SR))/SR; spec=lambda n:np.maximum(np.fft.rfftfreq(n,1/SR),1e-3); unit=lambda x:x/np.sqrt(np.mean(x**2)); top=lambda x:x/np.abs(x).max()
band=lambda lo,hi,s=1.:lambda f:1/(1+(lo/f)**(4*s))/(1+(f/hi)**(4*s)); bump=lambda c,w:lambda f:np.exp(-.5*(np.log(np.maximum(f,1)/c)/w)**2)
def filt(x,shape): n=x.shape[-1]; return np.fft.irfft(np.fft.rfft(x)*shape(spec(n)),n)
def noise(shape,seed,n=N): f=spec(n); return np.fft.irfft(shape(f)*np.exp(2j*pi*R(seed).random(len(f))),n)
def smooth(a,b,x): q=np.clip((x-a)/(b-a),0,1); return q*q*(3-2*q)
def near(a): return (t-a+DUR/2)%DUR-DUR/2                                    # seconds from a, around the loop
def st(x,p=0.): a=(np.clip(p,-1,1)+1)*pi/4; return np.stack([x*np.cos(a),x*np.sin(a)])*2**.5
def put(buf,at,x): buf[...,(int(round(at*SR))+np.arange(x.shape[-1]))%buf.shape[-1]]+=x
# ---- two rooms: the hall, hard stone and open on one side, and one that is far too big to be in there
def room(seed,rt,bright,size,pre,early,lows):
    r=R(seed); q=secs(size); o=sum(filt(r.standard_normal(len(q)),band(lo,hi))*np.exp(-6.9*q/(rt*k))*g for lo,hi,k,g in ((90,350,1.25,lows),(350,1400,1.,1.),(1400,bright,.62,1.),(bright,14000,.30,1.)))*smooth(pre,pre+.026,q); o*=.62/np.sqrt((o**2).sum())
    for d,g in ((.0118,.34),(.0131,.30),(.0225,.27),(.0262,.18),(.0371,.17),(.0514,.12),(.0733,.09)): o[int((d+r.random()*.0012)*SR)]+=g*r.choice([-1,1])*early
    return o
HALL=[room(s,1.55,5200,2.6,.004,1.,1.) for s in (21,22)]; VAST=[room(s,4.6,2600,7.5,.02,.25,.4) for s in (31,32)]
def wet(x,ir,n=N): return np.stack([np.fft.irfft(np.fft.rfft(x[s],n)*np.fft.rfft(ir[s],n),n) for s in (0,1)])
# ---- feet: leather heel, then the ball of the foot, never twice the same
def tap(r,hard=1.):
    q=secs(.22); n=len(q); hi=r.standard_normal(n); hi=top(filt(hi,bump(r.uniform(1500,2100),.62)))*np.exp(-q/.0085)*(1-np.exp(-q/.0004)); lo=sum(g*np.sin(2*pi*(f*q+.4*(1-np.exp(-q/.012))))*np.exp(-q/d) for f,g,d in ((r.uniform(82,98),1.,.034),(r.uniform(170,205),.55,.021),(r.uniform(390,460),.28,.011)))
    i=int(r.uniform(.082,.104)*SR); p=q[:n-i]; toe=r.standard_normal(n-i); toe=top(filt(toe,bump(r.uniform(900,1300),.8)))*np.exp(-p/.013)*(1-np.exp(-p/.0025)); return 1.45*hi*hard+.30*lo+.34*np.pad(toe,(i,0))
def key(r):                                                                  # inside the code a step lands like a key
    q=secs(.16); two=((0,1.),(r.uniform(.052,.066),.42)); return sum(g*np.pad(sum(a*np.sin(2*pi*h*f*p)*np.exp(-p/d) for h,d,a in ((205,.018,.55),(1180,.0055,.60),(2650,.0032,.42)))+r.standard_normal(len(p))*np.exp(-p/.0020)*.55,(len(q)-len(p),0)) for at,g in two for p in [q[:len(q)-int(at*SR)]] for f in [r.uniform(.94,1.06)])
def weight(r): q=secs(.6); x=np.sin(2*pi*np.cumsum(54+88*np.exp(-q/.030))/SR)*np.exp(-q/.10)*(1-np.exp(-q/.0015)); return .55*np.tanh(2.6*x)+.45*x+.42*top(filt(r.standard_normal(len(q)),band(150,620,.8)))*np.exp(-q/.040)
# ---- the blow: a drop, a blast that darkens, a snap, and then the stone cracking
def blow(seed,f0,dec,blast,sub,crack,snap):
    r=R(seed); q=secs(4.); n=len(q); e=lambda d:np.exp(-q/d); body=np.sin(2*pi*np.cumsum(46+(f0-46)*e(.075))/SR)*(.8*e(.20)+.5*e(dec))*(1-e(.0007)); low=np.sin(2*pi*np.cumsum(33+20*e(1.1))/SR)*e(dec*1.7)*(1-e(.05)); C=np.zeros(n)
    B=top(filt(r.standard_normal(n),band(90,1500,.45)))*(e(.030)+.45*e(.16)+.16*e(.75))*(1-e(.0005)); D=top(filt(r.standard_normal(n),band(60,420,.6)))*(.6*e(.35)+.3*e(1.1))*(1-e(.02)); S=top(filt(r.standard_normal(n),band(1200,10000,.7)))*(e(.006)+.12*e(.06))
    for i in range(34): a=(r.random()**1.8*.24+.004); put(C,a,r.standard_normal(960)*np.exp(-q[:960]/r.uniform(.0008,.004))*r.uniform(.2,1.)*np.exp(-a/.11))
    return np.tanh(2.*top(.6*np.tanh(4*body)+.45*body+sub*low+blast*(B+.5*D)+snap*S+crack*top(filt(C,band(500,6000,.7)))))
def grit(seed,n):                                                            # small stones coming down
    r=R(seed); p=secs(.018); o=np.zeros((2,SR*2))
    for i in range(n): a=.02+r.random()**1.6*1.5; f=np.exp(r.uniform(7.09,8.78)); x=.8*r.standard_normal(len(p))*np.exp(-p/.0009)+np.sin(2*pi*(f*p+r.random()))*np.exp(-p*pi*f/2); put(o,a,st(x*r.uniform(.1,1.)**2.2*np.exp(-a/.45),r.uniform(-.9,.9)))
    return top(o)
# ---- air in motion: one bank of noise, and a color that can follow anything
TONES=np.geomspace(60,12000,18); BANK=[unit(noise(bump(f,.20),600+i)) for i,f in enumerate(TONES)]
def moving(c,w,late): return sum(np.roll(b,int(late*SR))[:len(c)]*np.exp(-.5*(np.log(c/f)/w)**2) for f,b in zip(TONES,BANK))
def flange(x,d): i=np.arange(len(x)); return x+.8*np.interp(i-d*SR,i,x,left=0)
def halt(r):                                                                 # seven saws and thirty-four bits of metal, all slowing down together
    q=secs(3.4); fall=2.**(-(q/1.25)**1.15*1.6); cut=5200*np.exp(-q/.42)+130; turn=np.cumsum(fall)/SR; d=.0004+.0075*smooth(0,2.2,q); o=sum(st(sum(np.sin(2*pi*h*(f*turn+u))/h/(1+(h*f*fall/cut)**4) for h in range(1,34)),(v-3)/4) for v in range(7) for f,u in [(146.83*(.5 if v%3==0 else 1.)*(1+.006*(v-3)),r.random())])
    m=sum(st(np.sin(2*pi*(r.uniform(260,4200)*turn+r.random()))*np.exp(-q/r.uniform(.25,1.1))*r.uniform(.3,1.),r.uniform(-1,1)) for i in range(34)); o=top(o)*np.exp(-q/.85)+.55*top(m); return top(np.stack([flange(o[0],d),flange(o[1],d*1.13)])*smooth(0,.05,q)*(1-smooth(2.9,3.4,q)))
# ---- small things: a drum far below, a bell, a clock, a pulse, a glint of glass, a bird
def go(r): q=secs(.42); f=np.cumsum(50*(1+.25*np.exp(-q/.05)))/SR; w=filt(r.standard_normal(len(q)),band(30,700,.4)); x=filt(sum(np.sin(2*pi*h*f)/h**.9 for h in range(1,14))+2.2*w/w.std(),lambda g:1.1*bump(60,.5)(g)+.55*bump(140,.4)(g)+.39*bump(390,.24)(g)+.19*bump(800,.22)(g)); return np.tanh(1.6*top(x*smooth(0,.03,q)*np.exp(-np.maximum(q-.03,0)/.16)*(1-smooth(.32,.42,q))))
def bell(f,r):
    q=secs(8.); o=sum(a*np.exp(-q/d/r.uniform(.85,1.15))*sum(np.sin(2*pi*(f*k*(1+s*r.uniform(.0008,.0025))*q+r.random())) for s in (-1,1)) for k,a,d in ((.5,.40,4.5),(1.,.50,2.6),(1.183,.80,2.4),(1.506,.25,1.6),(2.,1.,1.7),(2.514,.63,1.),(2.662,.81,.95),(3.011,1.6,.95),(3.36,.54,.8),(4.166,1.53,.7),(4.7,.54,.6),(5.433,1.1,.52),(6.1,.43,.45),(6.796,.8,.4),(8.215,.65,.3),(9.7,.5,.25),(11.2,.43,.2),(14.5,.29,.14)))
    c=sum(np.sin(2*pi*(r.uniform(1500,9000)*q+r.random()))*np.exp(-q/r.uniform(.01,.08))*r.uniform(.2,1) for i in range(80)); return filt((top(o)+.7*top(c))*(1-np.exp(-q/.0008)),lambda f:1/(1+(f/4200)**2))
def tick(r,k): p=secs(.12); x=1.4*r.standard_normal(len(p))*np.exp(-p/.0005)+sum(a*np.sin(2*pi*h*(1.,.84)[k%2]*p+r.random()*6)*np.exp(-p/d) for h,a,d in ((2900,.9,.003),(4300,.7,.0024),(6100,.5,.0018),(1450,1.,.0066),(760,.7,.0102))); return top(x+.3*np.roll(x,432))
def pulse(): q=secs(.6); beat=lambda a,b,d:np.sin(2*pi*np.cumsum(b+(a-b)*np.exp(-q/.028))/SR)*np.exp(-q/d)*(1-np.exp(-q/.004)); x=beat(88,40,.075)+.8*np.roll(beat(112,56,.050),8880); return filt(.8*np.tanh(6*x)+.3*x,lambda f:1/(1+(f/760)**4))
def glint(seed,n,air,lo=2100.,dec=.5):
    r=R(seed); q=secs(2.); o=sum(st(np.sin(2*pi*f*p)*np.exp(-p/(dec*(lo/f)**.8*r.uniform(.5,1.5)))*(1-np.exp(-p/.0006))*r.uniform(.3,1.),r.uniform(-.9,.9)) for i in range(n) for f,p in [(lo*2**(r.random()*1.7),np.maximum(q-r.random()**1.5*.05,0))]); return .8*top(o)+air*st(top(moving(2300*np.exp(np.minimum(q,.18)/.18*1.4),.30,seed)*np.exp(-((q-.11)/.06)**2)))
def chirp(r,kind):
    d=r.uniform(*((.05,.09),(.10,.19),(.22,.38))[kind]); q=secs(d); v=np.sin(pi*q/d); w=np.sin(2*pi*r.uniform(20,36)*q); f=(r.uniform(3300,4700)*(1+r.uniform(-.22,.22)*q/d+.06*w),r.uniform(2300,3000)*(1+.20*v*r.choice([-1,1])),r.uniform(3800,4600)*(1+.085*w))[kind]; return np.sin(2*pi*np.cumsum(f)/SR)*(v**1.4,v**.8,v*(.6+.4*w*w))[kind]
# ---- the tape: wind, leaves, birds, the bell and every echo run on it. At the ninth step somebody puts a thumb on the reel
inside=smooth(.10,.75,t-CHANGE)*(1-smooth(-.05,.30,t-BACK)); rate=np.where(t<CHANGE,1.,np.where(t<BACK,np.clip(1-(t-CHANGE-.02)/.95,0,1)**1.4,smooth(-.02,.75,t-BACK)**.8)); M=int(round(rate.sum())); pos=np.cumsum(rate*M/rate.sum())-1
def played(x): i=np.floor(pos).astype(int); f=pos-i; a,b,c,d=(x[...,(i+k)%M] for k in (-1,0,1,2)); return ((-.5*a+1.5*b-1.5*c+.5*d)*f+(a-2.5*b+2*c-.5*d))*f*f+(-.5*a+.5*c)*f+b
gust=lambda hi,seed:unit(noise(lambda f:(f<hi)*(f>.04)*1.,seed,M)); wind=unit(noise(lambda f:band(110,520,.6)(f)*f**-.35,61,M))*(1+.42*gust(.42,62)); leaves=unit(noise(band(2100,6800,.7),63,M))*np.clip(.5+.5*gust(.6,64),0,3)**1.5; air=unit(noise(lambda f:band(160,2600,.35)(f)*f**-.75,65,M))
birds,tower,rooms=np.zeros((3,2,M)); r=R(31); put(tower,1.91,st(bell(196.,R(3)),.35))
for i in range(13): kind=r.integers(0,3); c=chirp(R(r.integers(99)),kind)*r.uniform(.25,1.); at,gap,p=i*.85+r.random()*.5,len(c)/SR+r.uniform(.035,.12),r.uniform(.15,.95); [put(birds,at+j*gap,st(c,p)*r.uniform(.5,.7)) for j in range(r.integers(2,7) if kind<2 else 1)]
# ---- thirty-six steps, and what each one weighs
G={k:np.zeros((2,N)) for k in 'steps weight keys blows big grit far patter menace clock pulse glint volley alarm columns braam late'.split()}; W=[1.,.34,.34,.40,.48,.60,.76,.95,1.2]+[.40]*13+[.9,.30,.62,.30,.30,.34,.55,.42,.48,.56,.66,.78,.90,1.,1.05,1.1]
def step(k): r=R(900+k); g=r.uniform(.84,1.05)*(.93,1.)[k%2]; return tap(r,r.uniform(.8,1.1))*g
for k,a in enumerate(A):
    on=np.interp(a,t,inside); x=step(k)*(1-.70*on); p=(.13,-.13)[k%2]; put(G['steps'],a,st(x,p)*.85); put(G['weight'],a,st(weight(R(700+k))*W[k],p*.4)); put(G['keys'],a,st(key(R(900+k)),p)*on); put(rooms if a<CHANGE+.1 else G['late'],a,st(x*(1+.55*W[k]))*(on<.5))
# ---- four blows: the title, time stops, time starts, the stone that says to look up
hits=[blow(3,240,.30,2.2,.25,1.,1.4),blow(1,230,.7,2.2,.45,1.2,1.2),blow(2,280,.38,1.8,.2,1.6,1.6)*(1-.88*smooth(.05,.14,secs(4.))),blow(4,230,.42,1.6,.3,.9,1.)]
for a,x,g,n in zip((A[0],CHANGE,BACK,A[24]),hits,(.74,1.,.92,.62),(60,350,280,160)): put(G['blows'],a,st(x)*g); put(G['big'],a,st(x)*g); put(G['grit'],a+.02,grit(n,n)*g)
put(rooms,CHANGE,st(hits[1])*.9); put(G['blows'],CHANGE,halt(R(5))*.55); x=st(filt(hits[1],lambda f:1/(1+(f/420)**3))); put(G['far'],CHANGE+1.80,x*.8); put(G['big'],CHANGE+1.80,x*.55)      # 1.80 s: how long it takes to reach the end of the hall
def surge(a,late,c0,c1,k):
    u=near(a)%DUR; m=1.6*np.minimum(u,1.72)+4.2*np.minimum(u,1.72)**2; e=smooth(0,.16,u)/(1+m/3.2)*(u<3.2)*np.exp(-np.maximum(u-1.72,0)/.35); c=np.clip(c0*np.exp(m*k)+c1,90,11000); d=.0004+.0065*smooth(0,1.7,u); x,y=moving(c,.55,late)*e*.7,moving(c,.55,late+4.1)*e*.7/(1+m/9); return np.stack([flange(x+y,d),flange(x-y,d*1.17)])
G['wave']=surge(CHANGE,0,5200,230,-1/7.5)+.15*surge(BACK,2.3,700,0,1/14); r=R(41); q=secs(.03)
for i in range(1500): u=r.random()**.62; x=(np.sin(2*pi*r.uniform(900,3600)*(1-.35*u)*q)*np.exp(-q/r.uniform(.0022,.006))+r.standard_normal(len(q))*np.exp(-q/.0010)*.6)*(1-u)**.7*r.uniform(.3,1.); put(G['patter'],CHANGE+.12+2.2*u,st(x,r.uniform(-.95,.95)*(1-.5*u))*.71)
# ---- the room breathes in before each one: the same blow heard backwards, then nothing at all
def inhale(a,x,span,g): y=top(wet(np.pad(st(x[:57600]),((0,0),(0,6*SR))),VAST,345600))[:,2400:int((.05+span)*SR)][:,::-1]; o=np.zeros((2,N)); put(o,a-span,y*np.linspace(0,1,y.shape[1])**1.7*g); return o
GAPS=((A[0],.18),(CHANGE,.125),(BACK,.125)); G['inhale']=sum(inhale(a-d,x,s,g) for (a,d),x,s,g in zip(GAPS,hits,(1.3,1.7,1.35),(.8,1.,.95))); swell=np.clip((t-.9)/3.13,0,1)**1.6*(t<CHANGE-.13)+np.clip((t-13.4)/4.55,0,1)**1.6
G['rumble']=st((unit(noise(lambda f:band(30,150,.7)(f)*f**-.5,71))*.32+unit(noise(lambda f:band(110,420,.7)(f)*f**-.6,72))*.16)*swell*(.75+.25*np.sin(8*pi*(t-.16))))
for i in range(72): put(G['menace'],.172+i*.25,st(go(R(300+i))*(.78,1.)[i%2]*np.interp((.22+i*.25)%DUR,t,swell)))      # go go go go
for i,(a,g) in enumerate(((2.41,.42),(2.91,.58),(3.41,.78),(3.91,1.),(9.41,.25),(9.91,.35),(10.41,.5),(10.66,.6),(10.785,.68),(10.875,.76),(10.945,.86),(11.,1.))): put(G['clock'],a,st(tick(R(80+i),i),-.35)*g)
# ---- inside: your own pulse, the bell hanging in the air where it stopped, and the stars once they are asterisks
for i,a in enumerate((5.41,6.41,7.41,8.41,9.33,10.1,10.7)): put(G['pulse'],a,st(pulse())*(.6,.8)[i>0]*(1+.02*i))
r=R(77); tone=lambda f:round(f*DUR)/DUR; G['hang']=top(np.stack([sum(g*np.sin(2*pi*tone(98.*k+d*.11*(1+s))*t+r.random()*6.283)*(1+.5*np.sin(2*pi*r.integers(2,7)/DUR*t+r.random()*6.283)) for k,g in ((.5,.9),(1.,1.),(1.183,.8),(2.,.55),(2.514,.35),(3.011,.45),(4.166,.30)) for d in (-1,1)) for s in (0,1)]))*smooth(.5,2.4,t-CHANGE)*(1-smooth(-.35,-.13,t-BACK))
put(G['glint'],A[16],glint(7,14,.3,dec=.6)); put(G['glint'],A[24]+.04,glint(8,14,.4,1700.)*.55); r=R(90); [put(G['glint'],7.35+r.random()*2.1,glint(100+i,3,0.,2600.,.35)*r.uniform(.06,.22)) for i in range(22)]
# ---- time starts: thirteen steps had no echo. They were only held back
for j in range(13): d=j/12; x=np.tanh(3.2*top(filt((step(9+j)+.25*weight(R(709+j))[:10560])*(1-smooth(.035,.07,secs(.22))),lambda f:1/(1+(f/(9000*(1-d)+1400))**2))))*(.62-.3*d); put(G['volley'],BACK+.10+.043*j+.0021*j*(j-1),st(x,(-.7,.7)[j%2]*(1-.6*d)))
r=R(55); [put(G['alarm'],BACK+.62+1.6*u**1.4,st(chirp(R(r.integers(3)),0),r.uniform(.2,1.))*(1-.7*u)*r.uniform(.5,1.)) for u in np.arange(22)/22]      # the birds are late, they had only just heard it
# ---- the head turns, the columns go by, a name comes into view, and the stone closes in overhead
vy,vp=(np.array(head(t+.002))-np.array(head(t-.002)))[:2]/.004; s=np.clip((np.hypot(vy,vp)-13)/42,0,1.2); G['turn']=st(moving(260+1500*s,.5,5.3)*s**1.35,np.clip(-vy/45,-.8,.8)); d=np.exp(-(near(16.42)/.30)**2); G['lintel']=st(moving(150+260*d,.45,15.1)*d)
for i,a in enumerate((1.97,4.26,6.51,8.71,10.97,13.26,15.51)): d=near(a); G['columns']+=st(moving(560*2.**np.clip(-d*3.2,-1.3,1.3),.5,6.7+i)*np.exp(-(d/.075)**2)*(1-.6*np.interp(a,t,inside)),np.clip(.55+d*3,0,1))
q=secs(3.); r=R(12); cut=240+3300*np.where(q<.10,np.exp(-((q-.10)/.20)**2),np.exp(-(q-.10)/.42)); x=sum(st(sum(np.sin(2*pi*h*u)/h**.9/(1+(h*g/cut)**4) for h in range(1,40)),(v-3.5)/5) for v,k in enumerate((.5,1.,1.,1.5,2.,1.,.5,3.)) for g in [73.42*k*(1+.0035*(v-3.5))] for u in [np.cumsum(g*(1-.012*np.exp(-q/.05)))/SR+r.random()])
put(G['braam'],A[28],np.tanh(1.6*top(x))*(1-np.exp(-q/.018))*np.exp(-q/.9)*(1-smooth(2.6,3.,q)))
# ---- the mix. The steps are always on top: everything else ducks for them
G['tape']=played(np.stack([s*(.0125*wind+.0032*leaves)+.0050*air for s in (.72,1.)])+.040*birds+.034*wet(birds,HALL,M)+.30*tower+.16*wet(tower,VAST,M)+.50*wet(rooms,HALL,M))*np.clip(rate*1.6,0,1)**.5; G['echo']=wet(G.pop('late'),HALL); G['vast']=wet(G.pop('big')+.12*G['volley']+.20*G['braam']+.35*G['clock'],VAST); G['volley']=G['volley']+.10*wet(G['volley'],HALL)
LEVELS=dict(steps=.60,weight=.30,keys=.36,blows=1.,grit=.16,far=.42,wave=.065,patter=.055,menace=.44,rumble=.42,inhale=.55,clock=.20,pulse=.42,hang=.075,glint=.13,volley=.80,alarm=.080,turn=.02,columns=.04,braam=.40,lintel=.05,tape=1.,echo=.50,vast=.42); u=near(16.7); door=1-.45*smooth(0,.8,u)*(1-smooth(1.35,1.6,u))
hush=np.prod([1-.98*smooth(-g-.02,-g+.012,near(a))*(near(a)<0) for a,g in GAPS],0); duck=np.prod([1-(.80 if k in (0,8,22,24) else .38)*np.exp(-u/(.30 if k in (0,8,22,24) else .085))*(u<3) for k,a in enumerate(A) for u in [near(a)%DUR]],0)
P={k:x*LEVELS[k]*hush*(1. if k in 'steps weight keys blows grit far wave vast volley'.split() else .25+.75*duck)*(door if k in 'tape echo rumble'.split() else 1.) for k,x in G.items()}
def loud(x): f=spec(N); y=np.fft.irfft(np.fft.rfft(x)*(1+.58*smooth(900,2600,f))/(1+(60/f)**4),N); e=nd.uniform_filter1d((y**2).sum(0)/2,19200,mode='wrap')[::4800]; l=10*np.log10(e+1e-12); return 10*np.log10(e[l>10*np.log10(e.mean())-10].mean())+2.32      # roughly the way the platforms measure it
def limit(x,roof): g=nd.minimum_filter1d(np.minimum(1,roof/np.maximum(np.abs(x).max(0),1e-9)),337,mode='wrap'); w=np.hanning(339)[1:-1]; return x*nd.convolve1d(g,w/w.sum(),mode='wrap')
def master(x,goal=-14.6):                                                    # lows and highs are held apart, so a deep hit never pushes a footstep down
    y=filt(x,lambda f:1/(1+(30/f)**6)); y=y*10**((goal-loud(y))/20); low=filt(y,lambda f:1/(1+(f/170)**4)); y=limit(low,.44)+limit(np.tanh((y-low)*.8)/.8,.52); return limit(y*10**((goal-loud(y))/20),.70)
y=master(sum(P.values()))
if __name__=='__main__': print('steps',STEPS,'loudness %.1f'%loud(y),'peak %.2f'%np.abs(y).max(),'join %.4f'%np.abs(y[:,0]-y[:,-1]).max()); wavfile.write(sys.argv[1],SR,(np.clip(y.T,-1,1)*32767).astype('<i2'))
