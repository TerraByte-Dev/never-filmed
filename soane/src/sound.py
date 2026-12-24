# sound.py: what a drawing of a room sounds like. No recordings: every stroke of the pen, every step, the piano and the glass are made here, and the end runs into the start.
# python3 sound.py OUT.wav
import sys, numpy as np, scipy.ndimage as nd
from scipy.io import wavfile
DUR=18.; SR=48000; N=int(DUR*SR); t=np.arange(N)/SR; pi=np.pi; R=np.random.default_rng
PAINT=(2.,2.5,3.,3.5); IN=4.5; CRACK=(9.02,9.30,9.52,9.70,9.85,9.97,10.09,10.21,10.33); HOLD=10.385; BLOW=10.5; STOP=11.05; OUT=17.0
TURN=np.array([(0,0),(4.55,0),(4.8,-14),(5.1,-14),(5.5,-6),(5.9,10),(6.4,24),(6.9,16),(7.4,2),(8.2,-4),(9.2,-1),(10.5,0),(11.2,-6),(11.7,8),(12.4,9),(13.,-1),(13.6,-8),(14.4,-10),(15.,2),(15.8,3),(16.6,1),(18.,0)]).T
A=[k/2 for k in range(21)]+[k/2 for k in range(25,36)]                         # the same clock as step.py
secs=lambda d:np.arange(int(d*SR))/SR; spec=lambda n:np.maximum(np.fft.rfftfreq(n,1/SR),1e-3); unit=lambda x:x/np.sqrt(np.mean(x**2)); top=lambda x:x/np.abs(x).max()
band=lambda lo,hi,s=1.:lambda f:1/(1+(lo/f)**(4*s))/(1+(f/hi)**(4*s)); bump=lambda c,w:lambda f:np.exp(-.5*(np.log(np.maximum(f,1)/c)/w)**2)
def filt(x,shape): n=x.shape[-1]; return np.fft.irfft(np.fft.rfft(x)*shape(spec(n)),n)
def noise(shape,seed,n=N): f=spec(n); return np.fft.irfft(shape(f)*np.exp(2j*pi*R(seed).random(len(f))),n)
def smooth(a,b,x): q=np.clip((x-a)/(b-a),0,1); return q*q*(3-2*q)
def near(a): return (t-a+DUR/2)%DUR-DUR/2                                    # seconds from a, around the loop
def st(x,p=0.): a=(np.clip(p,-1,1)+1)*pi/4; return np.stack([x*np.cos(a),x*np.sin(a)])*2**.5
def put(buf,at,x): buf[...,(int(round(at*SR))+np.arange(x.shape[-1]))%buf.shape[-1]]+=x
def struck(r,lo,hi,n,slow,fast,tilt=.6,size=.9,soft=.0004):                  # wood or iron: dozens of small notes that die at different speeds
    q=secs(size); f=np.exp(r.uniform(np.log(lo),np.log(hi),n)); d=np.maximum(fast,slow*(lo/f)**.9)*r.uniform(.6,1.4,n); g=(lo/f)**tilt*r.uniform(.25,1.,n); return top((g[:,None]*np.sin(2*pi*f[:,None]*q+r.uniform(0,.8,n)[:,None])*np.exp(-q/d[:,None])).sum(0)*(1-np.exp(-q/soft)))
def hiss(r,lo,hi,d,size=.9,rise=.0003,k=.8): q=secs(size); return top(filt(r.standard_normal(len(q)),band(lo,hi,k)))*np.exp(-q/d)*(1-np.exp(-q/rise))      # the instant of contact
def thud(r,lo,hi,d,size=.6): return hiss(r,lo,hi,d,size,.0008,1.2)
def mix(size,*parts):
    o=np.zeros(int(size*SR))
    for at,g,x in parts: i=int(at*SR); m=min(len(x),len(o)-i); o[i:i+m]+=g*x[:m]
    return o
# ---- three places: a small dark gallery, a long plastered room, and one with no walls left
def room(seed,rt,bright,size,pre,early,lows):
    r=R(seed); q=secs(size); o=sum(filt(r.standard_normal(len(q)),band(lo,hi))*np.exp(-6.9*q/(rt*k))*g for lo,hi,k,g in ((90,350,1.2,lows),(350,1400,1.,1.),(1400,bright,.66,1.),(bright,14000,.32,1.)))*smooth(pre,pre+.026,q); o*=.62/np.sqrt((o**2).sum())
    for d,g in ((.0098,.34),(.0141,.30),(.0205,.27),(.0272,.18),(.0381,.17),(.0524,.12),(.0713,.09)): o[int((d+r.random()*.0012)*SR)]+=g*r.choice([-1,1])*early
    return o
ROOMS=dict(dark=[room(s,.48,4200,1.1,.002,.9,.8) for s in (51,52)],hall=[room(s,1.75,8200,3.,.007,1.,.7) for s in (61,62)],vast=[room(s,5.2,2600,7.5,.02,.2,.4) for s in (31,32)])
def wet(x,ir,n=N): return np.stack([np.fft.irfft(np.fft.rfft(x[s],n)*np.fft.rfft(ir[s],n),n) for s in (0,1)])
G={}; SEND={k:np.zeros((2,N)) for k in ROOMS}
def play(lane,at,x,g=1.,pan=0.,**send):                                      # put a sound in the film, and into the rooms that should answer it
    y=(x if x.ndim>1 else st(x,pan))*g; put(G.setdefault(lane,np.zeros((2,N))),at,y); [put(SEND[k],at,y*v) for k,v in send.items()]
# ---- feet: leather heel, then the ball of the foot, never twice the same. Under the old room there was a kitchen, so its boards ring hollow
def tap(r,hard=1.):
    q=secs(.22); n=len(q); hi=r.standard_normal(n); hi=top(filt(hi,bump(r.uniform(1500,2100),.62)))*np.exp(-q/.0085)*(1-np.exp(-q/.0004)); lo=sum(g*np.sin(2*pi*(f*q+.4*(1-np.exp(-q/.012))))*np.exp(-q/d) for f,g,d in ((r.uniform(82,98),1.,.034),(r.uniform(170,205),.55,.021),(r.uniform(390,460),.28,.011)))
    i=int(r.uniform(.082,.104)*SR); p=q[:n-i]; toe=r.standard_normal(n-i); toe=top(filt(toe,bump(r.uniform(900,1300),.8)))*np.exp(-p/.013)*(1-np.exp(-p/.0025)); return 1.45*hi*hard+.30*lo+.34*np.pad(toe,(i,0))
def boards(r,hollow): return top(np.pad(tap(r,1.05),(0,int(.23*SR)))[:int(.45*SR)]+.24*hollow*struck(r,205,950,22,.042,.008,.55,.45,.0010)+.30*struck(r,300,2100,14,.018,.005,.5,.45,.0008))
def creak(r,d,f0,f1):                                                        # an old board gives a little
    n=int(d*SR); u=np.linspace(0,1,n); w=nd.gaussian_filter1d(r.standard_normal(n),SR*.010); f=(f0+(f1-f0)*u)*np.exp(.10*w/w.std()); ph=np.cumsum(f)/SR; x=np.diff(np.floor(ph),prepend=0); return top(filt(x*r.uniform(.5,1.,n),lambda g:bump(620,.35)(g)+.7*bump(1350,.25)(g)+.4*bump(2600,.25)(g)))*np.sin(pi*u)**1.2
def weight(r): q=secs(.6); x=np.sin(2*pi*np.cumsum(54+88*np.exp(-q/.030))/SR)*np.exp(-q/.10)*(1-np.exp(-q/.0015)); return .55*np.tanh(2.6*x)+.45*x+.42*top(filt(r.standard_normal(len(q)),band(150,620,.8)))*np.exp(-q/.040)
# ---- the pen: a steel nib dragged over heavy paper. It bites, it runs, and a fast stroke is higher than a slow one
def stroke(r,d,speed=1.,press=1.,flick=0.):
    n=int((d+.05)*SR); q=np.arange(n)/SR; u=np.clip(q/d,0,1); v=np.minimum(1,np.minimum(u,1-u)/.27)**.7*(q<d)*(.7+.3*np.sin(pi*u)); z=r.standard_normal(n); up=r.random()<.6; x,y=(top(filt(z,bump(3500*speed*k,.88))) for k in ((1.,1.5) if up else (1.5,1.))); g=nd.gaussian_filter1d(r.standard_normal(n),SR/760); g=np.exp(.36*g/g.std())
    x=(x*(1-u)+y*u)*g/g.mean()*v+.12*top(filt(r.standard_normal(n),band(120,520,.8)))*v+.22*hiss(r,900,6200,.0025,d+.05,.0002)[:n]; i=max(0,int((d-.010)*SR)); x[i:]+=.6*flick*hiss(r,2600,11000,.006,.3)[:n-i]; return top(x)*press
# ---- paint: a slap of water, then it runs and fizzes into the paper
def splash(seed,big):
    r=R(seed); q=secs(1.6); o=np.zeros((2,len(q)+SR)); b=top(filt(r.standard_normal(len(q)),band(260,5200,.6)))*(np.exp(-q/.028)+.35*np.exp(-q/.16))*(1-np.exp(-q/.0012)); put(o,0,st(b,0))
    for i in range(int(150*big)):
        a=r.random()**2.*.75; d=r.uniform(.010,.045); p=secs(d*4); f=np.exp(r.uniform(np.log(380),np.log(3200))); x=np.sin(2*pi*(f*p+f*r.uniform(.3,1.4)*p**2/(2*d*2)))*np.exp(-p/d)*np.sin(np.minimum(p/.002,1)*pi/2); put(o,.012+a,st(x*r.uniform(.08,.5)*np.exp(-a/.35),r.uniform(-.9,.9)))
    f=top(filt(r.standard_normal(len(q)),band(3200,13000,.7)))*smooth(0,.05,q)*np.exp(-q/.42)*np.clip(1+.8*nd.gaussian_filter1d(r.standard_normal(len(q)),30)*7,0,3); put(o,.03,st(.20*f,0)); return top(o)
# ---- a piano: hammers, three strings a note that never quite agree, and a wooden box round it
def string(f,d,r,hard=1.):
    q=secs(d); o=np.zeros((2,len(q))); B=.00012*(f/110)**1.1
    for c in range(3):
        g=f*(1+(c-1)*.0009+r.uniform(-.0002,.0002)); s=np.zeros(len(q))
        for k in range(1,int(min(40,9500/f))+1):
            h=k*g*np.sqrt(1+B*k*k); a=np.abs(np.sin(pi*k*.127))/k**(1.25-.45*hard)+.02/k; tau=(3.6*(110/f)**.55)/(1+.10*k**1.35); s+=a*np.sin(2*pi*h*q+r.random()*.6)*(.72*np.exp(-q/(tau*.28))+.28*np.exp(-q/tau))
        o+=st(s,(c-1)*.5)
    k=.35*hard*(110/f)**.2*top(filt(r.standard_normal(len(q)),band(180,2600,.7)))*np.exp(-q/.007)+.30*struck(r,85,700,20,.05,.01,.4,d,.001)*hard; return o/np.abs(o).max()+k*.8
def hit(at,notes,g,hard=1.,d=3.2,seed=0,**send): [play('piano',at+.0015*i,string(f,d,R(seed+i),hard),g*(130/max(f,65))**.12,(f>300)*(-.3+.6*(i%2)),**send) for i,f in enumerate(notes)]
# ---- glass, rubbed with a wet finger: one slow breath a note, almost a pure tone
def glass(f,d,r,rise=.35,fall=.5): q=secs(d); v=1+.0011*np.sin(2*pi*(r.uniform(3.6,4.6)*q+r.random())); ph=2*pi*np.cumsum(f*v)/SR; x=np.sin(ph)+.10*np.sin(2*ph+1)+.05*np.sin(2.76*ph+2)+.018*np.sin(5.4*ph); x+=.030*filt(r.standard_normal(len(q)),bump(f*2.2,.5))*4; e=smooth(0,rise,q)*(1-smooth(d-fall,d,q)); return x*e*(1+.16*np.sin(2*pi*r.uniform(.35,.8)*q+r.random()*6))
def shards(seed,n,span,lo=1500.,dec=.22,fall=1.6):                           # panes of glass, each with its own few notes
    r=R(seed); o=np.zeros((2,int((span+1.4)*SR)))
    for i in range(n): a=r.random()**fall*span; q=secs(r.uniform(.12,.8)); f=lo*2**(r.random()*2.3); x=sum(g*np.sin(2*pi*f*m*q+r.random()*6)*np.exp(-q/(dec*k*(1500/f)**.5)) for m,g,k in ((1,1.,1.),(1.58,.55,.7),(2.33,.4,.5),(3.18,.25,.35)))+.9*r.standard_normal(len(q))*np.exp(-q/.0011); put(o,a,st(x*r.uniform(.06,1.)**1.8*np.exp(-a/(span*.8)),r.uniform(-.95,.95)))
    return top(o)
def snap(r,big):                                                             # plaster giving way: one dry crack with a few splinters behind it
    o=np.zeros(int(.5*SR)); put(o,0,1.*hiss(r,700,9000,.0032,.4)); put(o,0,.8*thud(r,160,1300,.016*(1+big),.4)); put(o,.001,.5*struck(r,420,5200,18,.016,.004,.25,.4))
    for i in range(int(6+10*big)): put(o,.006+r.random()**1.5*.13,r.uniform(.06,.4)*hiss(r,1500,9500,r.uniform(.0008,.003),.2))
    return top(o)
# ---- the blow: a drop, a blast that darkens, a snap, and then something cracking
def blow(seed,f0,dec,blast,sub,crack,sn,to=46.):
    r=R(seed); q=secs(4.); n=len(q); e=lambda d:np.exp(-q/d); body=np.sin(2*pi*np.cumsum(to+(f0-to)*e(.075))/SR)*(.8*e(.20)+.5*e(dec))*(1-e(.0007)); low=np.sin(2*pi*np.cumsum(33+20*e(1.1))/SR)*e(dec*1.7)*(1-e(.05)); C=np.zeros(n)
    B=top(filt(r.standard_normal(n),band(90,1500,.45)))*(e(.030)+.45*e(.16)+.16*e(.75))*(1-e(.0005)); D=top(filt(r.standard_normal(n),band(60,420,.6)))*(.6*e(.35)+.3*e(1.1))*(1-e(.02)); S=top(filt(r.standard_normal(n),band(1200,10000,.7)))*(e(.006)+.12*e(.06))
    for i in range(34): a=(r.random()**1.8*.24+.004); put(C,a,r.standard_normal(960)*np.exp(-q[:960]/r.uniform(.0008,.004))*r.uniform(.2,1.)*np.exp(-a/.11))
    return np.tanh(2.*top(.6*np.tanh(4*body)+.45*body+sub*low+blast*(B+.5*D)+sn*S+crack*top(filt(C,band(500,6000,.7)))))
def rubble(seed,n,span):
    r=R(seed); o=np.zeros((2,int((span+.8)*SR)))
    for i in range(n): a=r.random()**1.7*span; put(o,a,st(struck(r,180,3200,9,.022,.004,.4,.25)*.8+.6*hiss(r,500,6000,.004,.25),r.uniform(-.95,.95))*r.uniform(.05,1.)**2*np.exp(-a/(span*.6)))
    return top(o)
TONES=np.geomspace(60,12000,18); BANK=[unit(noise(bump(f,.20),600+i)) for i,f in enumerate(TONES)]
def moving(c,w,late): return sum(np.roll(b,int(late*SR))[:len(c)]*np.exp(-.5*(np.log(c/f)/w)**2) for f,b in zip(TONES,BANK))      # air: one bank of noise and a color that can follow anything
def flange(x,d): i=np.arange(len(x)); return x+.8*np.interp(i-d*SR,i,x,left=0)
def halt(r,notes):                                                           # everything that was in the air slows down together until it stands
    q=secs(3.4); fall=2.**(-(q/1.15)**1.2*1.7); cut=5600*np.exp(-q/.40)+140; turn=np.cumsum(fall)/SR; d=.0004+.0075*smooth(0,2.2,q); o=sum(st(sum(np.sin(2*pi*h*(f*turn+u))/h/(1+(h*f*fall/cut)**4) for h in range(1,30)),(v-3)/4) for v in range(7) for f,u in [(notes[v%len(notes)]*(1+.005*(v-3)),r.random())])
    m=sum(st(np.sin(2*pi*(r.uniform(700,6200)*turn+r.random()))*np.exp(-q/r.uniform(.25,1.1))*r.uniform(.3,1.),r.uniform(-1,1)) for i in range(46)); o=top(o)*np.exp(-q/.85)+.8*top(m); return top(np.stack([flange(o[0],d),flange(o[1],d*1.13)])*smooth(0,.05,q)*(1-smooth(2.9,3.4,q)))
def go(r): q=secs(.42); f=np.cumsum(49*(1+.25*np.exp(-q/.05)))/SR; w=filt(r.standard_normal(len(q)),band(30,700,.4)); x=filt(sum(np.sin(2*pi*h*f)/h**.9 for h in range(1,14))+2.2*w/w.std(),lambda g:1.1*bump(60,.5)(g)+.55*bump(140,.4)(g)+.39*bump(390,.24)(g)+.19*bump(800,.22)(g)); return np.tanh(1.6*top(x*smooth(0,.03,q)*np.exp(-np.maximum(q-.03,0)/.16)*(1-smooth(.32,.42,q))))
def pulse(): q=secs(.6); beat=lambda a,b,d:np.sin(2*pi*np.cumsum(b+(a-b)*np.exp(-q/.028))/SR)*np.exp(-q/d)*(1-np.exp(-q/.004)); x=beat(88,40,.075)+.8*np.roll(beat(112,56,.050),8880); return filt(.8*np.tanh(6*x)+.3*x,lambda f:1/(1+(f/760)**4))
# ==== the film
for i,a in enumerate(A):                                                     # walking
    r=R(900+i); p=(.12,-.12)[i%2]; a+=r.uniform(-.009,.009); g=r.uniform(.88,1.05)*(.55 if 9.9<a<10.1 else .8 if 12.4<a<12.6 else .62 if a>16.9 else 1.35 if round(a*2)/2 in (4.,4.5,8.,9.,9.5) else 1.); inside=IN-.1<a<OUT-.1; froze=a>BLOW
    play('steps',a,boards(r,1. if inside else .35),g,p,**({'vast':.75,'hall':.12} if inside and froze else {'hall':.34} if inside else {'dark':.6}))
    if inside: play('weight',a,weight(R(700+i)),(.40 if froze else .07),p*.4,**({'vast':.5} if froze else {}))
for a,d,f0,f1,p in ((5.03,.30,60,95,.3),(8.02,.24,85,58,-.3)): play('creak',a,creak(R(int(a*100)),d,f0,f1),1.,p,hall=.7)
play('creak',17.24,creak(R(1724),.22,72,104),1.5,-.2,dark=.7); play('creak',.27,creak(R(27),.18,96,70),1.,.25,dark=.6)      # the gallery has a wooden floor too
# the pen. First the ruler, then the arches in one go each, and then everything at once
r=R(1863); S=[(.012,.20,1.25,.95,-.5),(.115,.17,1.45,.85,.5),(.30,.25,.80,1.,-.25),(.575,.20,.85,.95,.25),(.79,.13,1.1,.85,-.55),(.925,.12,1.15,.85,.55)]+[(1.05+i*.082+r.uniform(-.008,.008),r.uniform(.055,.085),r.uniform(.85,1.4),r.uniform(.65,.95),r.uniform(-.8,.8)) for i in range(7)]+[(1.63+i*.047,.043,(1.05,1.4)[i%2],.55+.45*(i/7),-.7+1.4*(i/7)) for i in range(8)]
for a,d,sp,pr,p in S: play('pen',a,stroke(r,d,sp,pr,d>.1),pr,p,dark=.35)
# four windows, four chords. The last one is the lantern, and it turns the whole thing to major
GM=((49.,98.,146.83,196.,233.08,392.),(38.89,77.78,155.56,196.,233.08,466.16),(43.65,87.31,174.61,220.,261.63,523.25),(49.,98.,196.,246.94,293.66,392.,493.88,587.33,783.99))
for i,a in enumerate(PAINT):
    big=(.70,.76,.84,1.)[i]; hit(a,GM[i],big,.8+.2*(i==3),2.6 if i<3 else 4.2,20+10*i,dark=.35,hall=.25+.25*i); play('paint',a+.004,splash(70+i,.7+.3*i),(.75,.8,.9,1.)[i],(-.5,.5,.0,0.)[i],dark=.4,hall=.2*i); play('blows',a,blow(11+i,(170,180,190,230)[i],(.20,.20,.22,.42)[i],1.1,.10+.08*i,.25,.45),(.42,.45,.5,.80)[i],0.,dark=.3,hall=.25*i)
play('shards',PAINT[3]+.01,shards(5,46,.9,2100.,.5),.55,0.,hall=.8)
for i,(f,p) in enumerate(((196.,-.5),(293.66,.5),(493.88,-.3),(587.33,.35),(783.99,0.),(1174.66,.6))): play('glass',PAINT[3]+.05*i,glass(f,5.6,R(40+i),.5,2.6),(.8,.8,.7,.55,.4,.22)[i],p,hall=.10)      # daylight
G['through']=st(moving(420+2600*np.exp(-(near(IN)/.22)**2),.55,3.1)*np.exp(-(near(IN)/.17)**2)+.8*moving(300+1500*np.exp(-(near(OUT)/.22)**2),.55,7.1)*np.exp(-(near(OUT)/.16)**2))      # the air changes as you go through the paper
# an ordinary morning: a fire on each side, crystal, a few birds beyond the glass
day=smooth(3.5,4.7,t)*(1-smooth(8.9,HOLD-.02,t)); r=R(7)
for i in range(150):
    a=r.uniform(3.8,10.3); p=secs(.05); x=r.standard_normal(len(p))*np.exp(-p/r.uniform(.0005,.003)); play('fire',a,x*r.uniform(.05,1.)**3,1.,np.clip(r.choice([-1,1])*.8,-1,1),hall=.25)
G['fire']=G['fire']+np.stack([unit(noise(lambda f:band(60,520,.7)(f)*f**-.5,81+s)) for s in (0,1)])*.05*(1+.5*np.sin(2*pi*3*t/DUR*7))
for i in range(15): a=r.uniform(3.9,9.4); d=r.uniform(.05,.13); q=secs(d); f=r.uniform(2700,5200); w=r.uniform(.6,1.7); x=np.sin(2*pi*np.cumsum(f*(1+.16*np.sin(2*pi*q/d*w+r.random()*6)))/SR)*np.sin(pi*q/d)**1.5; [play('birds',a+k*d*1.35,x,r.uniform(.3,1.)*.8**k,-.75,hall=.5) for k in range(r.integers(1,4))]
play('crystal',5.6,shards(15,16,2.6,2600.,.5,1.),.5,0.,hall=.9)
# but the room isn't finished. On every step the pen lights up and one more thing gets its color, and its note: up the scale, until the lantern
DONE=((5.,-.75,(98.,196.)),(5.5,-.6,(246.94,)),(6.,.15,(293.66,)),(6.5,.1,(130.81,329.63)),(7.,.55,(392.,)),(7.5,-.3,(98.,440.)),(8.,.1,(493.88,)),(8.5,0.,(49.,98.,196.,293.66,493.88,587.33,783.99)))
for i,(a,p,n) in enumerate(DONE):
    r=R(500+i); big=i==7; k=.62+.05*i; hit(a,n,.8 if big else k,.85 if big else .7,4.2 if big else 1.9,520+10*i,hall=.45 if big else .20)
    for j in range(3+(i==2)): play('pen3',a-.37+.085*j,stroke(r,r.uniform(.055,.10),r.uniform(1.1,1.7),.8+.1*j),.8,p+r.uniform(-.2,.2),hall=.12)
    play('paint2',a+.004,splash(540+i,1. if big else .55),1. if big else k,p,hall=.15)
play('crystal',6.,shards(26,60,1.1,2300.,.45,1.4),1.5,0.,hall=.22); play('blows',8.5,blow(28,190,.34,.7,.35,.1,.2),.42,0.,hall=.5)
for i,(f,p) in enumerate(((196.,-.6),(293.66,.6),(493.88,-.3),(783.99,.35),(1174.66,0.),(1567.98,.5))): play('glass',8.5+.04*i,glass(f,1.95,R(560+i),.12,.25),(.9,.9,.8,.6,.35,.2)[i],p,hall=.10)      # and there is light
# the pen comes back, and this time it is writing on the room
r=R(9)
for i,a in enumerate(CRACK):
    u=i/8; play('crack',a,snap(r,u),.35+.65*u,-.75+.75*u,hall=.8); play('pen',a,stroke(r,(.26,.20,.17,.14,.11,.11,.11,.11,.045)[i],.8+.7*u,1.,1.),.55+.5*u,-.7+.7*u,hall=.6)
for i in range(120): u=r.random()**.5; play('crack',9.1+1.27*u,snap(r,0.)*r.uniform(.03,.30)*u**1.5,1.,r.uniform(-.9,.5)*(1.1-u),hall=.6)
q=secs(HOLD-9.); u=q/q[-1]; play('strain',9.,sum(st(np.sin(2*pi*np.cumsum(f*2**(u**1.7*k)*(1+.007*np.sin(2*pi*6.1*q+f)))/SR+r.random()*6),p) for f,k,p in ((207.65,1.,-.6),(311.13,1.,.6),(415.3,1.05,0.),(622.25,.9,-.3),(1244.5,1.,.3)))*u**2.*.4,1.,hall=.7)
swell=np.clip((t-9.05)/1.3,0,1)**1.4*(t<HOLD)
for i in range(72): put(G.setdefault('menace',np.zeros((2,N))),i*.25,st(go(R(300+i))*(1.,.78)[i%2]*np.interp((i*.25+.05)%DUR,t,swell)))
G['rumble']=st((unit(noise(lambda f:band(30,150,.7)(f)*f**-.5,71))*.32+unit(noise(lambda f:band(110,420,.7)(f)*f**-.6,72))*.18)*swell)
# it all goes. Then time runs out
big=blow(2,260,.72,2.3,.5,1.2,1.,36.71); play('blows',BLOW,big,1.15,vast=.9,hall=.4); hit(BLOW,(36.71,73.42,103.83,146.83,207.65,293.66,415.3),.9,1.1,3.4,90,vast=.5); play('shards',BLOW+.004,shards(6,240,.62,1500.,.30),1.15,0.,vast=.45); play('rubble',BLOW+.02,rubble(8,170,.6),1.,0.,vast=.35); play('halt',BLOW+.03,halt(R(5),(196.,98.,246.94,293.66)),.95)
u=near(BLOW)%DUR; m=75*np.minimum(u,.55); w=smooth(0,.03,u)*np.exp(-np.maximum(u-.30,0)/.30)*(u<3.); G['wave']=st(moving(np.clip(7000*np.exp(-u/.16)+230,90,11000),.55,1.3)*w)
# what hangs there: the chord from the paint, held by a thousand bits of glass. It leans a little as you walk past
for i,(f,p) in enumerate(((98.,0.),(196.,-.6),(246.94,.6),(293.66,-.35),(392.,.4),(493.88,-.8),(587.33,.8),(987.77,-.2),(1174.66,.3))):
    for d in (-1,1): x=glass(f*(1+d*.0016*(1+.2*i)),OUT-STOP+.75,R(130+7*i+d),1.4,.55); play('frozen',STOP-.35,x*(1+.35*np.sin(2*pi*np.arange(len(x))/SR*(.13+.021*i)+i)),(.7,.9,.7,.7,.6,.45,.4,.22,.18)[i],p,vast=.06)
r=R(33)
for i in range(26): play('frozen2',r.uniform(11.5,16.7),shards(200+i,2,.05,2600.,.7,1.),r.uniform(.06,.45),0.,vast=1.)      # two pieces touch
for i in range(7): a=11.9+.72*i; play('pen2',a+r.uniform(-.08,.08),stroke(r,r.uniform(.14,.30),r.uniform(.8,1.2),.7),.5+.3*r.random(),r.uniform(-.8,.8),vast=.9)      # somewhere it is still writing
play('pulse',11.62,pulse(),.55); play('pulse',12.06,pulse(),.30)
# ---- the room breathes in before each big one, and then nothing at all
def inhale(a,x,span,g): y=top(wet(np.pad(st(x[:57600]) if x.ndim==1 else x[:,:57600],((0,0),(0,6*SR))),ROOMS['vast'],345600))[:,2400:int((.05+span)*SR)][:,::-1]; play('inhale',a-span,y*np.linspace(0,1,y.shape[1])**1.7,g)
GAPS=((PAINT[0],.05),(PAINT[3],.06),(BLOW,BLOW-HOLD)); inhale(PAINT[0]-.05,blow(3,170,.3,1.2,.2,.2,.4),.45,.45); inhale(PAINT[3]-.06,blow(3,200,.4,1.2,.2,.2,.4),.38,.7); inhale(HOLD,big,1.15,1.)
# ---- a lamp hums in the gallery, and nothing hums in 1831
lit=np.where(t<9,1-.999*smooth(3.4,4.55,t),smooth(OUT-.18,OUT+.12,t)); G['hum']=st(sum(g*np.sin(2*pi*50*h*t+h) for h,g in ((2,1.),(4,.6),(6,.35),(8,.28),(12,.2),(16,.12),(24,.07)))*lit+unit(noise(lambda f:band(110,900,.5)(f)*f**-.6,66))*lit*1.1); G['air']=np.stack([unit(noise(lambda f:band(120,2600,.4)(f)*f**-.7,65+s)) for s in (0,1)])*day
s=np.clip((np.abs(np.interp(t,*TURN))-7)/22,0,1.2); G['turn']=st(moving(260+1500*s,.5,5.3)*s**1.35)
# ---- the mix. The steps are always on top: everything else ducks for them
for k,x in SEND.items(): G[k]=wet(x,ROOMS[k])
LEVELS=dict(steps=.43,weight=.27,creak=.035,pen=.38,pen2=.055,pen3=.13,paint2=.20,piano=.40,paint=.46,blows=1.,shards=.30,glass=.020,through=.045,fire=.10,birds=.030,crystal=.05,crack=.42,strain=.10,menace=.40,rumble=.38,rubble=.30,halt=.34,wave=.05,frozen=.022,frozen2=.10,pulse=.50,inhale=.52,hum=.008,air=.005,turn=.012,dark=.46,hall=.42,vast=.40)
hush=np.prod([1-.985*smooth(-g-.02,-g+.012,near(a))*(near(a)<0) for a,g in GAPS],0); keep=1-.97*smooth(OUT-.05,OUT+.10,t); ducks=[(a,.34) for a in A]; duck=np.prod([1-d*np.exp(-u/.085)*(u<3) for a,d in ducks for u in [near(a)%DUR]],0)*np.prod([1-.75*np.exp(-u/.28)*(u<3) for a in (PAINT[3],BLOW) for u in [near(a)%DUR]],0)
P={k:x*LEVELS[k]*hush*(1. if k in 'steps weight blows piano paint paint2 pen crack shards rubble wave through dark hall vast'.split() else .25+.75*duck)*(keep if k in 'frozen frozen2 pen2 vast halt'.split() else 1.) for k,x in G.items()}
def loud(x): f=spec(N); y=np.fft.irfft(np.fft.rfft(x)*(1+.58*smooth(900,2600,f))/(1+(60/f)**4),N); e=nd.uniform_filter1d((y**2).sum(0)/2,19200,mode='wrap')[::4800]; l=10*np.log10(e+1e-12); return 10*np.log10(e[l>10*np.log10(e.mean())-10].mean())+2.32      # roughly the way the platforms measure it
def limit(x,roof): g=nd.minimum_filter1d(np.minimum(1,roof/np.maximum(np.abs(x).max(0),1e-9)),337,mode='wrap'); w=np.hanning(339)[1:-1]; return x*nd.convolve1d(g,w/w.sum(),mode='wrap')
def master(x,goal=-14.1):                                                    # lows and highs are held apart, so a deep hit never pushes a footstep down
    y=filt(x,lambda f:1/(1+(30/f)**6)); y=y*10**((goal-loud(y))/20); low=filt(y,lambda f:1/(1+(f/170)**4)); y=limit(low,.44)+limit(np.tanh((y-low)*.8)/.8,.52); return limit(y*10**((goal-loud(y))/20),.70)
if __name__=='__main__':
    y=master(sum(P.values())); print('steps',len(A),'loudness %.1f'%loud(y),'peak %.2f'%np.abs(y).max(),'join %.4f'%np.abs(y[:,0]-y[:,-1]).max()); wavfile.write(sys.argv[1],SR,(np.clip(y.T,-1,1)*32767).astype('<i2'))
    if len(sys.argv)>2: np.savez_compressed(sys.argv[2],**{k:x.astype('f4') for k,x in P.items()})
