# gym-sound.py: what the gym sounds like, and what is behind its mirror. No recordings: every step, plate, breath, fire and voice is made here, and the end runs into the start.
# python3 gym-sound.py OUT.wav      Needs nothing beside it. The film's clock is the line that starts with DROP; the walk is the line that starts with WALK. Both were read from the picture and its code
import sys, numpy as np, scipy.ndimage as nd
from scipy.io import wavfile
DUR=18.
SR=48000; N=int(DUR*SR); t=np.arange(N)/SR; pi=np.pi; R=np.random.default_rng
DROP,SLAM,POP,DARK=1.34,2.,2.96,4.; BOUNCE=(2.30,2.45,2.52); FIRES=(4.5,5.,5.5,6.); SUN=7.; EYES,SINK,WORD,HANG,PAN,BLOW=10.,10.75,11.,11.85,11.965,12.03; WAVE=13.05; OUT=(15.,15.5,16.,16.25,16.5); BLINK,OPEN=16.98,17.15; TUBES=(17.267,17.333,17.400,17.467,17.567)
WALK=np.array([(0,-4.6),(1,-3.5),(1.5,-2.99),(2.,-2.76),(2.35,-2.80),(2.75,-2.25),(3.25,-1.40),(4,0),(4.5,.75),(5,1.36),(6,2.45),(7,3.55),(8,4.66),(9,5.76),(10,6.84),(11,7.72),(11.5,7.99),(12.1,8.07),(12.35,7.88),(12.7,7.42),(13.1,7.04),(13.6,6.90),(17.1,6.98),(17.11,-5.58),(18,-4.6)]).T      # seconds, metres
BOWLS=[(s*x,y,g) for x,y,g in ((1.05,3.1,0),(1.05,5.5,1),(1.05,9.45,2),(3.,11.5,3),(.6,12.14,3)) for s in (-1,1)]                             # where the fires stand, and which pair they belong to
A=[0,.5,1.,1.5,2.5,3.,3.5]+[k/2 for k in range(8,24)]+[12.5,13.,17.5]; EASY={0:1.3,1.5:.8,3.:1.2,5.5:1.15,7.5:1.4,8.:1.15,9.:1.15,9.5:1.15,10.5:1.5,11.5:.5,12.5:1.15,13.:.95}; WOOD=(2.5,3.,3.5); stone=lambda a:3.9<a<17
secs=lambda d:np.arange(int(d*SR))/SR; spec=lambda n:np.maximum(np.fft.rfftfreq(n,1/SR),1e-3); unit=lambda x:x/np.sqrt(np.mean(x**2)); top=lambda x:x/np.abs(x).max()
band=lambda lo,hi,s=1.:lambda f:1/(1+(lo/f)**(4*s))/(1+(f/hi)**(4*s)); bump=lambda c,w:lambda f:np.exp(-.5*(np.log(np.maximum(f,1)/c)/w)**2)
def filt(x,shape): n=x.shape[-1]; return np.fft.irfft(np.fft.rfft(x)*shape(spec(n)),n)
def noise(shape,seed,n=N): f=spec(n); return np.fft.irfft(shape(f)*np.exp(2j*pi*R(seed).random(len(f))),n)
def smooth(a,b,x): q=np.clip((x-a)/(b-a),0,1); return q*q*(3-2*q)
def near(a): return (t-a+DUR/2)%DUR-DUR/2                                    # seconds from a, around the loop
def st(x,p=0.): a=(np.clip(p,-1,1)+1)*pi/4; return np.stack([x*np.cos(a),x*np.sin(a)])*2**.5
def put(buf,at,x): buf[...,(int(round(at*SR))+np.arange(x.shape[-1]))%buf.shape[-1]]+=x
def struck(r,lo,hi,n,slow,fast,tilt=.6,size=.9,soft=.0004):                  # wood or iron
    q=secs(size); f=np.exp(r.uniform(np.log(lo),np.log(hi),n)); d=np.maximum(fast,slow*(lo/f)**.9)*r.uniform(.6,1.4,n); g=(lo/f)**tilt*r.uniform(.25,1.,n); return top((g[:,None]*np.sin(2*pi*f[:,None]*q+r.uniform(0,.8,n)[:,None])*np.exp(-q/d[:,None])).sum(0)*(1-np.exp(-q/soft)))
def hiss(r,lo,hi,d,size=.9,rise=.0003,k=.8): q=secs(size); return top(filt(r.standard_normal(len(q)),band(lo,hi,k)))*np.exp(-q/d)*(1-np.exp(-q/rise))      # the instant of contact
def thud(r,lo,hi,d,size=.6): return hiss(r,lo,hi,d,size,.0008,1.2)
def mix(size,*parts):
    o=np.zeros(int(size*SR))
    for at,g,x in parts: i=int(at*SR); m=min(len(x),len(o)-i); o[i:i+m]+=g*x[:m]
    return o
# ---- four rooms: a small hard gym, the other side of the glass, his hall, and one that is far too big to be under a hotel
def room(seed,rt,bright,size,pre,early,lows):
    r=R(seed); q=secs(size); o=sum(filt(r.standard_normal(len(q)),band(lo,hi))*np.exp(-6.9*q/(rt*k))*g for lo,hi,k,g in ((90,350,1.25,lows),(350,1400,1.,1.),(1400,bright,.62,1.),(bright,14000,.30,1.)))*smooth(pre,pre+.026,q); o*=.62/np.sqrt((o**2).sum())
    for d,g in ((.0118,.34),(.0131,.30),(.0225,.27),(.0262,.18),(.0371,.17),(.0514,.12),(.0733,.09)): o[int((d+r.random()*.0012)*SR)]+=g*r.choice([-1,1])*early
    return o
def pane(seed): r=R(seed); q=secs(.5); f=np.exp(r.uniform(np.log(900),np.log(6200),26)); return top(sum(np.sin(2*pi*a*q+r.random()*6)*np.exp(-q/(.035*(1500/a)**.4))*r.uniform(.3,1.) for a in f)*smooth(.006,.011,q))*.16+room(seed+1,.26,3600,.5,.009,1.2,.3)
ROOMS=dict(gym=[room(s,.46,5200,1.1,.002,1.2,.7) for s in (51,52)],pane=[pane(s) for s in (81,85)],hall=[room(s,3.3,5600,5.,.014,.8,.75) for s in (61,62)],vast=[room(s,4.9,2600,7.5,.02,.25,.4) for s in (31,32)])
def wet(x,ir,n=N): return np.stack([np.fft.irfft(np.fft.rfft(x[s],n)*np.fft.rfft(ir[s],n),n) for s in (0,1)])
G={}; SEND={}
def lane(d,k): return d.setdefault(k,np.zeros((2,N),'f4'))
def play(name,at,x,g=1.,pan=0.,**send):                                      # put a sound in the film, and into the rooms that should answer it
    y=(x if x.ndim>1 else st(x,pan))*g; put(lane(G,name),at,y); [put(lane(SEND,(k,name)),at,y*v) for k,v in send.items()]
# ---- thirty deep men. Each one is a pulse train in a throat of his own: vowels are where the throat rings
VOWEL=dict(ah=((690,41,1.),(1120,48,.80),(2500,63,.33),(2900,73,.35),(3700,115,.13)),aw=((560,36,1.),(930,43,.75),(2450,63,.26),(2880,73,.28),(3600,115,.10)),oh=((430,29,1.),(780,38,.62),(2400,63,.18),(2850,73,.21),(3500,115,.08)),mm=((250,29,1.),(980,77,.10),(2200,115,.04),(2700,125,.03)))
SAY=dict(hah=((0,'aw'),(.05,'ah')),moa=((0,'mm'),(.05,'oh'),(.12,'aw'),(.20,'ah')),oah=((0,'oh'),(.10,'aw'),(.24,'ah')),hoh=((0,'aw'),(.08,'oh')),mm=((0,'mm'),),ah=((0,'ah'),))
def throat(v,size): return lambda f:sum(g/np.sqrt((1-(f/(c*size))**2)**2*(c*size/b)**2+(f/(c*size))**2) for c,b,g in VOWEL[v])*(f/(f+60))
def drift(r,n,s): k=int(n/(s*SR))+4; w=np.interp(np.arange(n)/(s*SR),np.arange(k),r.standard_normal(k)); return w/w.std()          # something that wanders, s seconds from one thought to the next
TAB={}
def cords(n,p):                                                              # one opening and closing of the vocal cords, with n overtones
    if (n,p) not in TAB: h=np.arange(1,n+1)[:,None]; TAB[n,p]=(h**-p*np.sin(2*pi*h*np.arange(2049)/2048)).sum(0)
    return TAB[n,p]
def nice(n):                                                                 # a length the transform likes
    from scipy.fft import next_fast_len; return next_fast_len(n,True)
def sing(notes,seed,off=0.,size=1.,rough=0.,p=1.3,scoop=.9,vib=.013,lag=.018,breath=.55):      # notes: (from, to, pitch, syllable, how hard at the start, at the end). What the singer means changes a thousand times a second, what comes out 48,000 times
    r=R(seed); a0=notes[0][0]; n=nice(int((notes[-1][1]-a0+.5)*SR)); T=np.arange(n)/SR; q=np.arange(0,n/SR+.001,.001); f=np.zeros(len(q)); e=f.copy(); h=f.copy(); V={k:f.copy() for k in VOWEL}; late=np.clip(r.normal()*lag,-2*lag,2*lag); prev=None
    for a,b,pitch,v,g0,g1 in notes:
        tied=prev is not None and abs(prev-a)<.03; prev=b; a,b=max(a-a0+late,0),b-a0+late*.6+r.normal()*.01; hard=g0>.8; i=q>=a-.02 if a>0 else q>=0; f[i]=np.log2(pitch)-(0 if tied else scoop/12*np.exp(-np.maximum(q[i]-a,0)/.035)); f-=.10*np.clip((q-b+.09)/.12,0,1)*(q<b+.05)*(b-a<.5); e=np.maximum(e,np.interp(q,(a-.015,a+(.035 if hard else .09),b-.045,b+.03),(0,1,1,0))*np.interp(q,(a,a+.09,b),(g0*(1.25 if hard else 1.),g0,g1)))
        for d,k0 in SAY[v]:
            w=np.interp(q,(a+d-.03,a+d+.04),(0,1)) if a+d>0 else 1.
            for k in V: V[k]=V[k]*(1-w)+w*(k==k0)
        if v[0]=='h': h+=np.exp(-((q-a-.004)/.032)**2)*g0                    # the breath in front of a shout
    up=lambda x:np.interp(T,q,x); f=nd.uniform_filter1d(nd.uniform_filter1d(f,30,mode='nearest'),30,mode='nearest'); f=2**up(f)*(1+.0050*drift(r,n,.11)+.0045*drift(r,n,.018)+up(vib*r.uniform(.5,1.5)*np.interp(q,(.15,.5),(0,1))*np.sin(2*pi*r.uniform(4.6,5.8)*q+r.random()*6)))*2**(off/1200)
    ph=np.cumsum(f)/SR+r.random(); y=np.interp(ph%1,np.arange(2049)/2048,cords(int(min(64,7000/f.max())),p))*(1+.10*drift(r,n,.007)); air=r.standard_normal(n); hh=up(h)*breath*r.standard_normal(n)
    if rough: y*=1+rough*np.cos(pi*np.floor(ph))                             # every second pulse is weaker: an octave below the note he sings
    y=(y+.12*air*(.25+.75*np.maximum(np.sin(2*pi*ph),0)))*up(e)+hh; F=spec(n); return np.fft.irfft(sum(np.fft.rfft(y*up(V[k]))*throat(k,size)(F) for k in V if V[k].max()>0),n)
def choir(lane,rank,notes,g,seed,**send):                                    # rank: how many men, how low, how wide
    o={}; at=notes[0][0]
    for i in range(rank['n']):
        r=R(seed*100+i); y=sing(notes,seed*100+i,r.normal()*13,r.uniform(.88,1.06)*rank.get('size',1.),rank.get('rough',0)*r.uniform(.6,1.2),rank.get('p',1.3)*r.uniform(.92,1.1),rank.get('scoop',.9),rank.get('vib',.013),rank.get('lag',.018)); o=o+st(unit(y)*r.uniform(.6,1.),(-1)**i*rank['wide']*(i+1)/rank['n']) if i else st(unit(y)*r.uniform(.6,1.),rank['wide']/rank['n'])
    play(lane,at,o,g/rank['n']**.5,**send)
# ---- feet: leather heel, then the ball of the foot, never twice the same. On rubber the click is gone, on the platform the wood answers
def tap(r,hard=1.):
    q=secs(.22); n=len(q); hi=r.standard_normal(n); hi=top(filt(hi,bump(r.uniform(1500,2100),.62)))*np.exp(-q/.0085)*(1-np.exp(-q/.0004)); lo=sum(g*np.sin(2*pi*(f*q+.4*(1-np.exp(-q/.012))))*np.exp(-q/d) for f,g,d in ((r.uniform(82,98),1.,.034),(r.uniform(170,205),.55,.021),(r.uniform(390,460),.28,.011)))
    i=int(r.uniform(.082,.104)*SR); p=q[:n-i]; toe=r.standard_normal(n-i); toe=top(filt(toe,bump(r.uniform(900,1300),.8)))*np.exp(-p/.013)*(1-np.exp(-p/.0025)); return 1.45*hi*hard+.30*lo+.34*np.pad(toe,(i,0))
def rubber(r): x=tap(r,.8); q=secs(.22); return top(filt(x,lambda f:1/(1+(f/2300)**2.6))+.22*top(filt(r.standard_normal(len(q)),band(900,4200,.7)))*np.exp(-((q-.012)/.010)**2))
def plank(r): return mix(.5,(0,1.,tap(r,.95)),(0,.62,struck(r,92,1250,20,.060,.010,.45,.45)),(.001,.30,thud(r,70,240,.045,.4)))
def squeal(r,d,f0,f1):                                                        # a sole that sticks for a moment
    n=int(d*SR); u=np.linspace(0,1,n); w=lambda s:(lambda v:v/v.std())(nd.gaussian_filter1d(r.standard_normal(n),SR*s)); f=(f0+(f1-f0)*u**.6)*np.exp(.02*w(.004)); e=np.sin(pi*u)**.6*np.clip(1+.5*w(.003),0,3); ph=2*pi*np.cumsum(f)/SR; return top(e*sum(a*np.sin(k*ph+k) for k,a in ((1,1.),(2,.5),(3,.25)))+.35*e*filt(r.standard_normal(n),band(1500,7000,.8)))
def scuff(r): q=secs(.34); x=filt(r.standard_normal(len(q)),band(420,3600,.8)); return top(x*np.sin(pi*np.clip(q/.30,0,1))**1.6*np.clip(1+.7*nd.gaussian_filter1d(r.standard_normal(len(q)),90)*12,0,3))
def weight(r): q=secs(.6); x=np.sin(2*pi*np.cumsum(54+88*np.exp(-q/.030))/SR)*np.exp(-q/.10)*(1-np.exp(-q/.0015)); return .55*np.tanh(2.6*x)+.45*x+.42*top(filt(r.standard_normal(len(q)),band(150,620,.8)))*np.exp(-q/.040)
# ---- 225 pounds. A free bar rings on notes that go with one, nine, twenty-five, forty-nine: (2n+1) squared
BEND=[26*((2*n+3)/3)**2 for n in range(1,17)]
def steelbar(r,size,dec): q=secs(size); return top(sum(np.sin(2*pi*f*k*q*(1+.0008*np.exp(-q/.1))+r.random()*6)*np.exp(-q/(dec*(140/f)**.42*r.uniform(.7,1.2)))*(140/f)**.12*r.uniform(.5,1.) for f in BEND for k in (1.,1+r.uniform(.002,.006)))*(1-np.exp(-q/.0006)))
def clank(r,hard): return top(mix(.7,(0,.8*hard,hiss(r,900,8000,.0030,.3)),(0,1.,struck(r,520,6800,18,.030,.006,.1,.6)),(0,1.*hard,thud(r,110,420,.030,.3)),(r.uniform(.020,.034),.6,struck(r,730,6800,18,.021,.006,.07,.5)),(.021,.32,hiss(r,1500,9000,.0020,.2)),(0,.25,struck(r,1900,7200,5,.16,.05,0.,.7))))      # a rubber plate with a steel heart, knocking on the sleeve
def jangle(r,n,span,size=1.2):                                               # sleeves, collars and loose plates, until they are quiet
    o=np.zeros(int(size*SR))
    for i in range(n): a=r.random()**1.9*span; put(o,a,(struck(r,600,3600,9,.020,.007,.12,.22)+.15*hiss(r,2500,9500,.0010,.22))*r.uniform(.15,1.)**1.4*np.exp(-a/(span*.55)))
    return top(o)
# ---- the blow: a drop, a blast that darkens, a snap, and then something cracking
def blow(seed,f0,dec,blast,sub,crack,snap,to=46.):
    r=R(seed); q=secs(4.); n=len(q); e=lambda d:np.exp(-q/d); body=np.sin(2*pi*np.cumsum(to+(f0-to)*e(.075))/SR)*(.8*e(.20)+.5*e(dec))*(1-e(.0007)); low=np.sin(2*pi*np.cumsum(33+20*e(1.1))/SR)*e(dec*1.7)*(1-e(.05)); C=np.zeros(n)
    B=top(filt(r.standard_normal(n),band(90,1500,.45)))*(e(.030)+.45*e(.16)+.16*e(.75))*(1-e(.0005)); D=top(filt(r.standard_normal(n),band(60,420,.6)))*(.6*e(.35)+.3*e(1.1))*(1-e(.02)); S=top(filt(r.standard_normal(n),band(1200,10000,.7)))*(e(.006)+.12*e(.06))
    for i in range(34): a=(r.random()**1.8*.24+.004); put(C,a,r.standard_normal(960)*np.exp(-q[:960]/r.uniform(.0008,.004))*r.uniform(.2,1.)*np.exp(-a/.11))
    return np.tanh(2.*top(.6*np.tanh(4*body)+.45*body+sub*low+blast*(B+.5*D)+snap*S+crack*top(filt(C,band(500,6000,.7)))))
def crash(r,lo=240,hi=3400,long=1.):                                         # what a phone speaker can play of a blow: steel folding, and the rattle in it
    q=secs(2.4); n=len(q); e=lambda s:np.exp(-q/s); g=np.zeros(n+9000)
    for a in r.random(90)**1.8*.9*long: m=int(r.uniform(.004,.03)*SR); i=int(a*SR); g[i:i+m]+=np.hanning(2*m)[m:]*r.uniform(.2,1.)*np.exp(-a/.3)
    return top(np.tanh(1.6*(unit(filt(r.standard_normal(n),band(lo,hi,.7)))*(e(.045)+.42*e(.15*long)+.13*e(.55*long))+.45*unit(filt(r.standard_normal(n),band(500,6500,.6)))*g[:n]+.6*struck(r,190,3600,70,.22,.03,.25,2.4)*e(.6))*(1-e(.0005))))
def drop(r,hard=1.): return top(np.tanh(2.2*top(mix(1.6,(0,1.,thud(r,55,210,.085,1.2)),(0,1.05*hard,thud(r,190,1250,.040,1.2)),(0,.95*hard,hiss(r,900,7500,.0065,1.2)),(0,.75,struck(r,84,1350,44,.10,.016,.42,1.2)),(.007,.5*hard,thud(r,350,2400,.014,1.2)),(.012,.30,struck(r,240,2600,30,.05,.010,.3,.9))))))      # bumper plates on oak on rubber
def dust(seed,n):                                                            # chips and grit coming down
    r=R(seed); p=secs(.018); o=np.zeros((2,SR*2))
    for i in range(n): a=.02+r.random()**1.6*1.5; f=np.exp(r.uniform(7.09,8.78)); x=.8*r.standard_normal(len(p))*np.exp(-p/.0009)+np.sin(2*pi*(f*p+r.random()))*np.exp(-p*pi*f/2); put(o,a,st(x*r.uniform(.1,1.)**2.2*np.exp(-a/.45),r.uniform(-.9,.9)))
    return top(o)
def switch(r,low=1.): return top(np.tanh(1.6*top(mix(.8,*[(a,g,hiss(r,1400,7500,.0014,.3)) for a,g in ((0,.30),(.018,.18),(.034,.22))],(.062,1.,thud(r,70*low,330*low,.040)),(.062,.95,thud(r,280*low,1500*low,.016)),(.062,.8,hiss(r,900,8000,.0035,.6)),(.062,.35,struck(r,700*low,5400,18,.012,.004,.2,.3)),(.081,.5,thud(r,300*low,2200*low,.010)),(.081,.4,hiss(r,1500,8000,.002,.6))))))
def relay(r): return top(mix(.2,(0,1.,hiss(r,1600,8000,.0012,.2)),(0,.6,struck(r,900,5200,12,.010,.003,.2,.2)),(.009,.6,hiss(r,2200,9000,.0009,.2)),(0,.4,thud(r,250,900,.006,.2))))
# ---- air in motion: one bank of noise, and a color that can follow anything
TONES=np.geomspace(60,12000,18); BANK=[unit(noise(bump(f,.20),600+i)) for i,f in enumerate(TONES)]
def moving(c,w,late): return sum(np.roll(b,int(late*SR))[:len(c)]*np.exp(-.5*(np.log(c/f)/w)**2) for f,b in zip(TONES,BANK))
def flange(x,d): i=np.arange(len(x)); return x+.8*np.interp(i-d*SR,i,x,left=0)
def surge(late,c0,c1,k,run,life,d):                                          # a ring of code running outward; run says how far it is after u seconds, life how loud it still is
    u=secs(d); m=run(u); e=smooth(0,.10,u)/(1+m/3.2)*life(u); c=np.clip(c0*np.exp(-m/k)+c1,90,11000); a=.0004+.0065*smooth(0,1.7,u); x,y=moving(c,.55,late)*e*.7,moving(c,.55,late+4.1)*e*.7/(1+m/9); return np.stack([flange(x+y,a),flange(x-y,a*1.17)])
def letters(lane,at,when,pan,g,seed,**send):                                 # each letter leaves with a click of its own
    r=R(seed); p=secs(.03); o=np.zeros((2,int((max(when)+.05)*SR)))
    for a,x in zip(when,pan): put(o,a,st((np.sin(2*pi*r.uniform(900,3600)*p)*np.exp(-p/r.uniform(.0018,.005))+.8*r.standard_normal(len(p))*np.exp(-p/.0008))*r.uniform(.15,1.)**1.5,x))
    play(lane,at,o,g,**send)
# ---- breath: noise in a throat, 450, 900, 2300 and 3300 Hz. Under it something that is not a man
def breath(r,d,out,size=1.,growl=0.):
    n=nice(int((d+.15)*SR)); q=np.arange(n)/SR; u=np.clip(q/d,0,1.3); e=np.interp(u,(0,.10,.30,.6,.9,1.1),(0,.7,1,.6,.2,0)) if out else np.interp(u,(0,.25,.7,.92,1.05),(0,.5,1.,.8,0))**1.2; e=nd.uniform_filter1d(e,1500)*np.clip(1+.12*drift(r,n,.030),.2,2); k=size*(1. if out else 1.12)
    x=unit(filt(r.standard_normal(n),lambda f:np.sqrt(sum((g/np.sqrt((1-(f/(c*k))**2)**2*(c*k/b)**2+(f/(c*k))**2))**2 for c,b,g in ((450,150,1.),(900,180,.8),(2300,225,.6),(3300,270,.4))))*(f/(f+100))/(1+(f/8000)**2)))
    if growl: ph=np.cumsum(54*size**.5*(1+.10*drift(r,n,.02)+.12*np.sin(pi*u)))/SR; x=x+growl*unit(filt(np.interp(ph%1,np.arange(2049)/2048,cords(60,1.1))*(1+.5*np.cos(pi*np.floor(ph)))*(1+.3*drift(r,n,.012)),throat('oh',size*.8)))*np.clip(1+.4*drift(r,n,.03),0,2)
    return x*e
# ---- fire: a low flutter, and crackling that is nothing but clicks, mostly tiny, now and then a big one, often two or three together
def crackling(r,n,rate):
    o=np.zeros(n); k=r.poisson(rate*n/SR); a=r.random(k); a=np.where(r.random(k)<.45,np.roll(a,1)+r.exponential(.012,k)*SR/n,a)%1; W=r.standard_normal(4096)
    for x,d,g in zip(a,r.uniform(.0002,.0022,k),np.minimum(r.random(k)**-.7,5)*(r.random(k)+.2)): i=int(x*(n-900)); m=int(d*7*SR)+8; j=int(x*9e6)%3000; o[i:i+m]+=W[j:j+m]*np.exp(-np.arange(m)/SR/d)*g
    return o
def flicker(r,n): return np.clip(1+.45*drift(r,n,.045)+.3*drift(r,n,.13),.05,3)
def catches(r,size=1.):                                                      # a bowl of oil going up: a push of air, a rush, and then it is just burning
    q=secs(1.3); n=len(q); e=lambda s:1-np.exp(-(q/s)**2); f=np.clip(1+.5*drift(r,n,.035)*np.clip(q/.12,0,1),.05,3); c=filt(crackling(r,n,80),band(500,9000,.6)); return top(unit(filt(r.standard_normal(n),band(70/size,520,.6)))*e(.055)*np.exp(-q/.22)*f+.6*unit(filt(r.standard_normal(n),band(420,3200,.6)))*e(.08)*np.exp(-q/.16)*f+1.2*np.sin(2*pi*np.cumsum(44+40*np.exp(-q/.09))/SR)*np.exp(-q/.16)*(1-np.exp(-q/.02))+.8*np.clip(c/c.std(),-9,9)*np.exp(-q/.35)*np.clip(q/.05,0,1))
def puff(r,size=1.):                                                         # a flame blown out: the breath arrives, there is a flutter, and the color drops out of it. It is loudest .18 s after it starts
    q=secs(.9); n=len(q); x=q-.18; c=np.where(x<0,2600*np.exp(3*x),300+2300*np.exp(-np.maximum(x,0)/.06))/size; k=int(r.random()*1e5); return top(sum(np.roll(b,k)[:n]*np.exp(-.5*(np.log(c/f)/.45)**2) for f,b in zip(TONES,BANK))*np.where(x<0,np.exp(x/.03),np.exp(-np.maximum(x,0)/.055))*np.interp(q,(0,.03),(0,1))*np.clip(1+.4*drift(r,n,.022),0,3))
# ---- drums as big as cars, and a gong whose top end comes late
def boom(r,f0=47.,hard=1.):
    q=secs(2.2); e=lambda d:np.exp(-q/d); ph=lambda k,b:2*pi*np.cumsum(f0*k*(1+b*e(.022)+.18*e(.13)))/SR; x=np.sin(ph(1,1.7))*(.75*e(.10)+.6*e(.42))+.55*np.sin(ph(1.59,.9)+1)*e(.24)+.42*np.sin(ph(2.14,.7)+2)*e(.17)+.30*np.sin(ph(2.65,.5))*e(.12)+.24*np.sin(ph(3.5,.4))*e(.09)
    return top(np.tanh(2.3*top(top(x)*(1-e(.0012))+.85*hard*thud(r,150,1100,.034,2.2)+.50*hard*hiss(r,700,5200,.0050,2.2)+.42*struck(r,115,1500,30,.15,.022,.7,2.2)+.30*top(filt(r.standard_normal(len(q)),band(70,480,.6)))*(e(.12)+.3*e(.5)))))
def tek(r): return top(mix(.7,(0,1.,hiss(r,900,6200,.0060,.6)),(.004,.5,hiss(r,1300,7000,.0045,.6)),(0,.8,struck(r,310,3400,26,.055,.010,.35,.6)),(.011,.35,hiss(r,1000,5000,.009,.6))))
def gong(seed,n=120):
    r=R(seed); q=secs(4.5); o=np.zeros((2,len(q)))
    for i in range(n): f=62*(7200/62)**(r.random()**.85); late=.012+.30*np.clip(np.log(f/250)/np.log(20),0,1)**1.3; d=2.6*(180/f)**.42*r.uniform(.6,1.4); o+=st(np.sin(2*pi*f*(1+.0025*np.exp(-q/.4))*q+r.random()*6.28)*(1-np.exp(-(q/late)**1.6))*np.exp(-q/d)*r.uniform(.3,1.)*(300/f)**.22*(1+.3*np.sin(2*pi*r.uniform(.8,5)*q+r.random()*6)),r.uniform(-.9,.9))
    return top(o)
def ting(r,lo,n,dec,size=1.6): q=secs(size); f=lo*np.array([1.,1.47,2.09,2.56,3.24,3.9,4.6])[:n]; return top(sum((np.sin(2*pi*a*q)+np.sin(2*pi*(a*1.0023+1.3)*q+1))*np.exp(-q/(dec*(lo/a)**.7))*g for a,g in zip(f,(1.,.75,.6,.45,.4,.3,.2)))*(1-np.exp(-q/.0004))+.5*hiss(r,3000,9500,.0010,size))
def groan(r,d,f0,f1):                                                        # iron under load: seven notes that belong to no scale, bowed, all of them giving way together
    n=nice(int(d*SR)); u=np.arange(n)/n; f=(f0+(f1-f0)*u**1.4)*(1+.010*drift(r,n,.05)+.004*drift(r,n,.006)); ph=2*pi*np.cumsum(f)/SR; x=sum(g*np.sin(k*ph+k)*np.clip(1+1.6*drift(r,n,.0015),0,4) for k,g in ((1,.5),(1.68,.9),(2.71,1.),(4.42,1.6),(6.13,1.1),(8.9,.8),(12.7,.5))); return top((unit(x)+.35*unit(filt(r.standard_normal(n),band(500,5000,.7))))*np.sin(pi*u)**.6*np.clip(1+.4*drift(r,n,.03),0,3))
def link(r): return struck(r,1100,7400,12,.055,.009,.1,.35)+.5*hiss(r,2600,9000,.0010,.35)
def heavy(r,speed):                                                          # stone turning on stone: thirty-five small catches a second
    n=len(speed); g=np.zeros(n+3000)
    for a in r.random(int(35*n/SR)): m=int(r.uniform(.003,.012)*SR); i=int(a*n); g[i:i+m]+=np.hanning(m)*r.uniform(.2,1.)
    return top(filt(r.standard_normal(n),band(260,4600,.6))*(.05+g[:n]/g.std())*speed)
def pulse(): q=secs(.6); beat=lambda a,b,d:np.sin(2*pi*np.cumsum(b+(a-b)*np.exp(-q/.028))/SR)*np.exp(-q/d)*(1-np.exp(-q/.006)); x=beat(90,40,.075)+.8*np.roll(beat(112,52,.050),10080); return filt(np.tanh(1.5*x)+.3*x+1.5*np.abs(x)*filt(R(3).standard_normal(len(q)),band(60,260)),lambda f:1/(1+(f/760)**3))
def horn(r,f0,d,n=6):                                                        # the same throats with four yards of copper in front of them. It gets brighter as they lean on it
    q=secs(d+.1); o=np.zeros((2,len(q)))
    for i in range(n): f=f0*2**(r.normal()*7/1200)*2**(-4/12*np.exp(-q/.07))*(1+.002*drift(r,len(q),.03)); ph=(np.cumsum(f)/SR+r.random())%1; e=np.interp(q,(0,.07,d*.75,d),(0,1,.8,0)); o+=st((np.interp(ph,np.arange(2049)/2048,cords(40,1.1))*e**2.5+np.interp(ph,np.arange(2049)/2048,cords(8,1.6))*e*(1-e**1.5))*r.uniform(.6,1.),(-1)**i*.5)
    return top(filt(o,lambda f:bump(420,.7)(f)+.6*bump(1100,.5)(f)))
def squeak(seed,D,hole):                                                     # a wet finger going round on glass, stroke after stroke, higher and faster as the hole grows
    r=R(seed); q=secs(D); n=len(q); h=hole(q); ph=np.cumsum(6+12*h)/SR; s=ph%1; stroke=np.minimum(s/.10,1)*np.clip((1-s)/.28,0,1)**.8; f=nd.uniform_filter1d(600*2.5**h*(1+.36*np.sin(pi*s))*np.where(np.floor(ph)%2==0,1.,.86)*(1+.012*drift(r,n,.004)+.006*drift(r,n,.0012)),240); x=filt(np.interp((np.cumsum(f)/SR)%1,np.arange(2049)/2048,cords(14,.8)),lambda g:bump(1500,.6)(g)+.8*bump(3100,.35)(g)+.35*bump(5200,.3)(g))
    return unit(x)*(.05+.95*stroke)*np.clip(1+.35*drift(r,n,.003),0,3)+.35*unit(filt(r.standard_normal(n),band(1500,7000,.7)))*stroke
def frozen(f0,v,seed,d): T=throat(v,1.); return unit(noise(lambda f:(lambda k:T(f)*np.maximum(k,1)**-1.1*np.exp(-.5*((f-k*f0)/(.009*f+.25))**2)*(k>=1)*(f<5600)/(1+(330/f)**6))(np.round(f/f0)),seed,int(d*SR)))      # a sung note that has stopped being sung
# ==== the film. First the little speaker on the gym's wall: eight notes in two seconds, over and over
D2=73.416; TUNE=(0,0,1,0,4,1,0,-2); tone=lambda s,o=1.:D2*o*2**(s/12)
def speaker():
    x=np.zeros(N); r=R(70); q=secs(.24); kick=np.tanh(3*np.sin(2*pi*np.cumsum(52+190*np.exp(-q/.016))/SR)*np.exp(-q/.085)); hat=hiss(r,6000,12000,.018,.12,.0002); clap=mix(.2,*[(a,1.,hiss(r,900,4200,.010,.18)) for a in (0,.011,.021)],(.028,.8,hiss(r,900,4200,.045,.17)))
    for bar in (16,0):
        for i,s in enumerate(TUNE):
            a=bar+i*.25; q=secs(.23); k=np.minimum(q/.004,1); f=tone(s); put(x,a,.55*np.tanh(2.2*sum(np.sin(2*pi*h*f*q)/h for h in range(1,30)))*k*np.exp(-q/.16)*(1-smooth(.19,.23,q))*(.45 if i%2==0 else 1.)); sq=lambda g:sum(np.sin(2*pi*h*g*q)/h for h in range(1,24,2)); put(x,a,.42*filt(sq(f*4)+.8*sq(f*5.98),band(700,5200,.8))*k*np.exp(-q/.060)); put(x,a,.16*hat*(1. if i%2 else .5)); put(x,a+.125,.07*hat)
            if i%2==0: put(x,a,1.*kick)
            if i in (2,6): put(x,a,.42*clap)
    x=filt(x,lambda f:band(170,3600,1.3)(f)*(1+.9*bump(430,.18)(f)+.8*bump(1250,.22)(f)+.6*bump(2700,.15)(f))); return np.tanh(2.6*x/np.abs(x).max())
on=np.zeros(N); lit=np.zeros(N)
for a,b,v in ((0,SLAM,1.),(TUBES[0],TUBES[1],.8),(TUBES[2],TUBES[3],.95),(TUBES[4],DUR,1.)): on[int(a*SR):int(b*SR)]=v
for a,b,v in ((0,2.,1.),(2.,2.067,.2),(2.067,2.133,1.1),(2.133,2.167,.35),(2.167,DARK,1.),(TUBES[0],TUBES[1],.8),(TUBES[1],TUBES[2],.03),(TUBES[2],TUBES[3],.95),(TUBES[3],TUBES[4],.10),(TUBES[4],DUR,1.)): lit[int(a*SR):int(b*SR)]=v
on,lit=(nd.uniform_filter1d(x,m,mode='wrap') for x,m in ((on,120),(lit,96)))
play('speaker',0,speaker()*on,1.,.34,gym=.5)
G['hum']=st(sum(g*np.sin(2*pi*100*h*t+h) for h,g in ((1,1.),(2,.6),(3,.35),(4,.28),(6,.2),(8,.12),(12,.07)))*lit*(1+.8*np.exp(-np.maximum(t-TUBES[4],0)/.35)*(t>TUBES[4]))+unit(noise(lambda f:band(140,1100,.5)(f)*f**-.5,66))*np.where(t<9,t<DARK,t>TUBES[4])*1.0)
for a,g in ((2.,.5),(2.067,.8),(2.133,.6),(2.167,.7),(TUBES[0],1.),(TUBES[1],.5),(TUBES[2],.8),(TUBES[3],.5),(TUBES[4],.9)): play('relays',a,relay(R(int(a*1000))),g,.12,gym=.7)
for a,g in ((TUBES[0],1.),(TUBES[2],.8),(TUBES[4],.6)): play('relays',a,ting(R(int(a*100)),3150,4,.02,.3),.35*g,-.1,gym=.5)
play('breaker',TUBES[0]-.062,switch(R(19),.8),.62,.2,gym=.8)
# ---- feet. The steps are the one thing that is always there
deep=lambda a:np.interp(a,(4,7,11),(.12,.35,1.))                             # the further in, the heavier
for i,a in enumerate(A):
    r=R(900+i); p=(.13,-.13)[i%2]; g=r.uniform(.88,1.05)*EASY.get(a,1.)
    if a in WOOD: play('steps',a,plank(r),.85*g,p,gym=.45,hall=(.05,.12,.25)[WOOD.index(a)]); play('weight',a,weight(R(700+i)),.40*g,p*.4,gym=.3)
    elif stone(a): play('steps',a,tap(r,r.uniform(.9,1.12)),1.05*g,p,hall=.7 if a>4 else 1.5,vast=.10 if a>4 else .5); play('weight',a,weight(R(700+i)),(.18+.95*deep(a) if a<BLOW else .7)*g,p*.4,hall=.45,vast=.25)
    else: play('steps',a,rubber(r),1.05*g,p,gym=.8); play('weight',a,weight(R(700+i)),.20*g,p*.4)
play('squeal',1.555,squeal(R(5),.085,1050,1420),1.,.10,gym=.7); [play('scuff',a-.10,scuff(R(720+int(a))),1.,.1,hall=1.) for a in (12.5,13.)]
# ---- the bar: down on the half, up on the one. Two ends, never at the same instant
for a,g,d in ((0.,.34,.011),(.5,1.,.017),(1.,.42,-.013),(17.5,1.,-.015)):
    for s in (-1,1): play('bar',a+s*d/2,clank(R(int(a*20)+3+s),g**.4),g*(1. if s*d<0 else .8),.55*s,gym=.6)
q=secs(1.90-DROP); u=q/q[-1]; play('fall',DROP,top(moving(230+1500*u**1.8,.45,8.1)*u**1.6*(1+.35*np.sin(2*pi*(9*q+16*q**2)))),1.,0.,gym=.4)
# ---- THE SLAM
hit=blow(21,230,.30,1.7,.30,.5,.55,43.); play('blows',SLAM,hit,.62,vast=.16,gym=.35); play('iron',SLAM,drop(R(22),1.),2.1,gym=.9,vast=.22); play('ring',SLAM+.002,steelbar(R(23),2.2,.62),1.3,-.12,gym=.6); play('ring',SLAM+.004,jangle(R(24),52,.62),1.6,.15,gym=.8); play('dust',SLAM+.02,dust(9,120),.8,gym=.4); play('crash',SLAM,crash(R(25),210,3000,.7),.40,gym=.5,vast=.1)
for k,(a,g,d) in enumerate(zip(BOUNCE,(.52,.32,.22),(.026,.019,.012))):
    for s in (-1,1): play('iron',a+(d if s>0 else 0),drop(R(30+4*k+s),.8),g*(1. if s<0 else .8),.42*s,gym=.8); play('bar',a+(d if s>0 else 0),clank(R(40+4*k+s),1.),g*1.1,.55*s,gym=.7)
    play('ring',a,steelbar(R(50+k),1.2,.4),.42*g,0.,gym=.5)
play('wave',SLAM,surge(0.,5200,240,2.6,lambda u:6.4*(1-np.exp(-1.7*u)),lambda u:np.exp(-2.6*u),2.),.75); r=R(60); letters('letters',SLAM+.03,r.random(260)**.7*.55,r.uniform(-.9,.9,260),.42,61,gym=.4)
# ---- the mirror: a wet finger on glass, faster and faster, and behind it a great deal of cold air
hole=lambda x:1.2*x+4.2*x*x; when=lambda d:(-1.2+np.sqrt(1.44+16.8*d))/8.4
x=squeak(62,POP+.02-2.06,lambda q:hole(np.maximum(q-.24,0))/hole(POP-2.30)); q=secs(POP+.02-2.06)[:len(x)]; play('finger',2.06,x*np.interp(q,(0,.05,.24,.70,.87,.90,.92),(0,.35,.45,.8,1.,.9,0)),1.,0.,gym=.35,hall=.15)
r=R(62); X,Z=r.uniform(-2.35,2.35,1700),r.uniform(-.2,2.12,1700); letters('letters',2.30,when(np.hypot(X,Z))+r.uniform(0,.05,1700),X/2.6,.36,63,gym=.25,hall=.15)
q=secs(1.75); T=2.28+q; e=np.interp(T,(2.28,2.62,2.95,3.1,3.6,3.98,4.0),(0,.30,1.,.72,.42,.40,0)); c=np.interp(T,(2.3,2.95,4.),(220,600,380)); play('air',2.28,np.stack([moving(c,.25,2.2)*e,moving(c*1.04,.25,6.1)*e]))
play('pop',POP,top(thud(R(64),42,190,.060)+.35*hiss(R(65),250,1500,.020,.6,.004)),1.,0.,vast=.2,hall=.2)
# ---- somebody throws the main switch behind us
play('breaker',DARK-.062,switch(R(20),.52),1.,0.,hall=1.,vast=.8); q=secs(.5); play('breaker',DARK,sum(g*np.sin(2*pi*np.cumsum(100*h*2**(-q/.16))/SR) for h,g in ((1,1.),(2,.7),(3,.5),(4,.4),(6,.25)))*np.exp(-q/.13)*(1-np.exp(-q/.003)),.10)
# ---- his hall. Every pair of fires is a drum, a rush of air, and one more rank of men. They sing the tune from the speaker, at half the speed and a hundred times the size
LOW=dict(n=7,wide=.5,size=1.05,rough=.22,vib=.010); MID=dict(n=6,wide=.85,vib=.012); MEN=dict(n=9,wide=.7); HIGH=dict(n=6,wide=.95,size=1.05,vib=.014)
RANKS=((LOW,1.,.62),(MID,1.4983,.36),(MEN,2.,.86),(HIGH,4.,.42)); FIVE=lambda s:s if s!=4 else 0        # the second rank keeps to the fifth, and stays on A when the tune goes up to F sharp
for i,a in enumerate(FIRES):
    for k,(rank,o,g) in enumerate(RANKS[:i+1]): choir('choir',dict(rank,scoop=3.),[(a,a+.36,tone(FIVE(TUNE[i]) if k==1 else TUNE[i],o),'hah' if k else 'oah',1.1,1.)],g*(1.9 if k==i==0 else 1.8 if k==i==1 else 1.35 if k==i else .85),200+10*i+k,hall=.6,vast=.12)
    play('drums',a,boom(R(80+i),(47.,47.,49.5,47.)[i],.9),(.80,1.,.92,1.05)[i],0.,hall=.5,vast=.25)
SONG=((0,.90,0,'oah',1.1,.9),(1.,1.39,2,'moa',.95,.9),(1.5,1.89,3,'hoh',.95,.85),(2.,2.39,4,'hah',1.1,1.),(2.5,2.88,5,'moa',1.,.85),(3.,3.42,6,'mm',.34,.30),(3.5,3.90,7,'mm',.30,.26),(4.,4.36,0,'hah',1.25,1.))      # from, to, which note of the tune, the word. Every word stops just before a foot comes down. The deepest rank only ever sings D
for k,(rank,o,g) in enumerate(RANKS): choir('choir',rank,[(SUN+a,SUN+b,tone((0,FIVE(TUNE[i]),TUNE[i],TUNE[i])[k],o),v,x,y) for a,b,i,v,x,y in SONG],g,300+k,hall=.40,vast=.10)
for a,d,g in ((SUN,1.1,1.),(9.,.62,.62)): play('horns',a,horn(R(400+int(a)),D2,d)+.55*horn(R(410+int(a)),D2*1.4983,d),g,0.,hall=.5,vast=.2)
sun=blow(4,230,.6,1.3,.35,.5,.6,36.7); play('blows',SUN,sun,.70,vast=.6,hall=.3); play('drums',SUN,boom(R(90),44.,1.),1.1,0.,hall=.6,vast=.4); play('gong',SUN,gong(7),1.,0.,hall=.45,vast=.35); play('crash',SUN,crash(R(26),200,2600,1.2),.75,hall=.3,vast=.3); play('catch',SUN,catches(R(27),2.),1.2,0.,hall=.4)
for i,(a,g) in enumerate(((7.75,.78),(8.,.92),(9.,1.05),(WORD,1.2))): play('drums',a,boom(R(100+i),47.,1.),g,0.,hall=.5,vast=.22)
for i,(a,g) in enumerate(((7.25,.5),(8.5,.62),(9.25,.62),(WORD,.8))): play('teks',a,tek(R(110+i)),g,(-1)**i*.35,hall=.9,vast=.1)
# ---- the fires themselves. Each one stands where it stands, and we walk past it
yc=np.interp(t,*WALK); FIRE=np.zeros((2,N)); CRACK=np.zeros((2,N)); q18=lambda d:(-1.6+np.sqrt(2.56+16.8*np.maximum(d,0)))/8.4; low=unit(noise(lambda f:band(60,420,.6)(f)*f**-.3,500))+.12*unit(noise(band(900,6000,.5),501))
for i,(x,y,g) in enumerate(BOWLS):
    d=np.sqrt(x*x+(y-yc)**2+.25); a=FIRES[g]; cold=12.+float(q18(np.sqrt((x-1.55)**2+(y-13.39)**2+.8)-.05)); w=np.minimum(1.25/d,1.1)*(1.4 if abs(x)==3 else 1.)*np.interp(t,(a,a+.05,a+.4,cold-.02,cold+.05),(0,1.5,1.,1.,0)); k=(np.clip(x/d,-1,1)*.85+1)*pi/4; side=np.stack([np.cos(k),np.sin(k)])*2**.5*w; r=R(520+i); FIRE+=np.roll(low,i*77777)*flicker(r,N)*side; m=slice(int(a*SR),int(cold*SR)); CRACK[:,m]+=crackling(r,m.stop-m.start,9)*side[:,m]
    play('catch',a,catches(r,1.6 if abs(x)==3 else 1.),float(np.interp(a+.1,t,w))**.6*.9,float(np.interp(a,t,x/d))*.85,hall=.4)
CRACK=filt(CRACK,band(500,9000,.6)); FIRE+=CRACK*(FIRE[:,7*SR:9*SR].std()/CRACK[:,7*SR:9*SR].std()); G['fire']=FIRE; SEND['hall','fire']=.15*FIRE
# ---- look left: iron. Look right: a feather
r=R(120); [play('scale',8.56+x,link(r),r.uniform(.3,1.),-.42+r.uniform(-.1,.1),hall=.9) for x in (0,.045,.10,.13,.22,.31,.33)]; play('scale',8.58,groan(r,.46,196,150),.8,-.40,hall=.9)
play('feather',9.74,ting(R(121),2350,6,.42),1.,.42,hall=1.1,vast=.4); q=secs(.7); play('feather',9.72,top(moving(3600*np.exp(-q/.9),.35,4.4)*np.sin(pi*np.clip(q/.66,0,1))**2*(1+.5*np.sin(2*pi*7*q))),.16,.42,hall=.4)
for a,p in ((EYES,-.14),(EYES+.075,.14)): play('eyes',a,top(ting(R(int(a*40)),3300,4,.14)+mix(1.6,(0,.9,relay(R(int(a*50)))))),1.,p,hall=.9,vast=.3)
huge=lambda s,d:breath(R(s),d,False)+.35*breath(R(s+50),d,False,.5,.5)       # a man's breath with something three times his size behind it
play('giant',EYES+.10,huge(122,.74),1.,0.,hall=.25,vast=.3)
# ---- the scale tips. A ratchet that turns faster and faster until it is a note
sink=lambda a:np.clip((a-SINK)/1.25,0,1); r=R(130)
for k in range(1,50):
    a=SINK+1.25*(k/62)**(1/2.6)
    if a<HANG-.004: u=sink(a); play('ratchet',a,mix(.12,(0,.5,struck(R(3),620+700*u,5200,9,.006,.004,.1,.12)),(0,1.2,hiss(r,1200,7000,.0012,.12)),(0,.15,thud(r,160,700,.010,.12)),(.006,.6,hiss(r,1800,8000,.0010,.1))),.35+.65*u,.10*(-1)**k,hall=.35)
q=secs(HANG-SINK-.05); u=q/q[-1]; play('scale',SINK+.05,(lambda x:x*np.linspace(0,1,len(x))**1.1)(groan(r,HANG-SINK-.05,150,330)),1.,0.,hall=.6)
for k in range(26): a=SINK+.1+(HANG-SINK-.12)*r.random()**.55; play('scale',a,link(r),r.uniform(.2,.8)*sink(a)**.4,(-1)**k*.45,hall=.6)
u=secs(HANG-11.1)/.85; play('grind',11.1,heavy(r,(16*(u*(1-u))**2)**.7),1.,0.,hall=.4,vast=.2)
# ---- the feather touches the floor. Then the floor finds out
play('pan',PAN,ting(R(140),2900,5,.10,.6),1.,.36)
truck=blow(2,300,.95,2.3,.50,1.0,.8,36.7); r=R(141); hull=np.tanh(1.8*top(struck(r,58,1500,110,.55,.050,.45,3.2,.0008))); play('blows',BLOW,truck,1.10,vast=.9,hall=.5); play('hull',BLOW,hull,1.,.10,vast=.6,hall=.5); play('drums',BLOW,boom(R(142),41.,1.),1.25,0.,vast=.5,hall=.4); play('iron',BLOW,drop(R(143),1.),1.1,.2,hall=.6); play('dust',BLOW+.02,dust(5,340),1.,vast=.2,hall=.2); play('crash',BLOW,np.stack([crash(R(28),170,3600,1.5),crash(R(29),170,3600,1.5)]),1.25,vast=.35,hall=.3)
for k,(rank,n,s,o,g) in enumerate(((LOW,4,0,1.,.6),(MID,3,0,1.4983,.5),(MEN,5,0,2.,.8),(MEN,3,4,2.,.6),(HIGH,3,0,4.,.5))): choir('x',dict(rank,lag=.004,n=n),[(1.,3.4,tone(s,o),'ah',1.,1.)],g,430+k)
q=secs(3.); men=G.pop('x')[:,int(1.06*SR):int(3.4*SR)]; pos=np.cumsum(2.**(-q**1.15*1.7)); men=np.stack([np.interp(pos,np.arange(men.shape[1]),m,right=0) for m in men]); men=top(sum(filt(men,lambda f,c=c:1/(1+(f/c)**3))*np.interp(q,(0,.35,.9),v) for c,v in ((5200,(1,0,0)),(1500,(0,1,0)),(420,(0,0,1)))))*smooth(0,.03,q)*np.exp(-q/.95)*(1-smooth(2.5,3.,q)); play('halt',BLOW+.01,men,1.,0.,vast=.4)      # thirty men, slowing down like a record
widen=lambda u:1.6*u+4.2*u*u+.9*np.minimum(u,1.5)**5; play('wave',BLOW-.03,surge(0.,5600,230,7.5,widen,lambda u:np.exp(-np.maximum(u-1.12,0)/.16),1.5)); r=R(144); U=np.linspace(0,1.5,600); letters('patter',BLOW+.05,np.interp(r.random(1500)**.55*13.5,widen(U),U),r.uniform(-.95,.95,1500),.71,145)
u=np.maximum(t-BLOW-.10,0); G['ears']=np.stack([sum(g*np.sin(2*pi*f*t+f) for f,g in ((3710.,1.),(3710.+3.1*s,.8),(6180.,.22)))*smooth(0,.10,u)*np.exp(-u/.62)*(t>BLOW)*(t<16) for s in (1,-1)])
r=R(146); [play('stars',13.12+r.random()**1.5*.5,ting(r,2400*2**(r.random()*1.3),3,.10,.8),r.uniform(.08,.5),r.uniform(-.9,.9),hall=.8) for i in range(26)]        # every star turns into an asterisk
play('pulse',14.30,pulse(),1.)
# ---- nothing moves. Five voices hang in the air, and every light that goes out takes one along
for i,(a,f,p) in enumerate(zip(OUT,(440.,369.99,293.66,220.,146.83),(0.,.45,-.45,.25,-.1))):
    T=12.7+secs(4.5); x=frozen(f,('oh','ah')[i%2],77+i,4.5)*smooth(12.78,13.53,T)*np.exp(-np.maximum(T-a,0)/.11); play('hang',12.7,x,(.8,.8,.85,.9,1.)[i],p,hall=.35,vast=.15)
    play('puffs',a-.16,puff(R(150+i),(2.2,1.6,1.1,1.,1.)[i]),(1.6,1.,.85,.8,.8)[i],p,hall=.6,vast=(.4,.1,.1,.1,.2)[i]); play('drums',a,boom(R(160+i),(42.,47.,47.,47.,44.)[i],(.6,.15,.1,.1,.1)[i]),(1.05,.55,.42,.42,.55)[i],0.,hall=.5,vast=(.6,.2,.2,.2,.4)[i])
out=blow(16,190,.42,1.1,.35,.2,.4); play('blows',OUT[0],out,.60,vast=.9,hall=.3); play('crash',OUT[0],crash(R(30),200,1800,.8),.22,hall=.3,vast=.4)
# ---- who breathes. In the gym only the mirror does; at the very end he is right beside your ear
for at,s,d,o,gr,g in ((.03,170,.40,False,.15,.62),(.50,171,.55,True,.25,1.),(1.36,172,.28,True,.35,.60),(17.10,173,.36,False,.15,.45),(17.50,174,.55,True,.25,1.)): play('breath',at,filt(breath(R(s),d,o,1.12,gr),lambda f:1/(1+(f/4500)**3)),g,0.,pane=.18)
play('close',16.53,np.stack([huge(175,.42),.8*huge(176,.42)]),1.); play('blink',BLINK,mix(.2,(0,1.,struck(R(177),1500,5600,9,.010,.003,0.,.15)),(0,.6,hiss(R(178),2200,8000,.0010,.15)),(.012,.35,struck(R(179),900,3600,6,.008,.003,0.,.1))),1.,0.,hall=.8,vast=.4); play('blink',OPEN,struck(R(180),2300,6800,7,.007,.002,0.,.12),.45,0.,pane=.8)
# ---- the room breathes in before each one, and then nothing at all
def inhale(a,x,span,g): y=top(wet(np.pad(st(x[:57600]),((0,0),(0,6*SR))),ROOMS['vast'],345600))[:,2400:int((.05+span)*SR)][:,::-1]; play('inhale',a-span,y*np.linspace(0,1,y.shape[1])**1.7,g)
GAPS=((SLAM,.10),(DARK,.035),(SUN,.11),(BLOW,BLOW-HANG),(OUT[0],.07)); inhale(SLAM-.10,hit,.45,.45); inhale(SUN-.11,sun,.9,.8); inhale(HANG,truck,.75,.9); inhale(OUT[0]-.07,out,.45,.7)
# ---- a hall that was shut for a long time is quiet, but it is there
G['still']=np.stack([unit(noise(lambda f:band(70,900,.4)(f)*f**-.7,65+s)) for s in (0,1)])*smooth(DARK,DARK+.5,t)*(t<17.05)*np.interp(t,(12.9,13.4,14.9,15.1),(1,.35,.35,1))
turn=np.interp(t,(1.35,1.6,1.9,2.1,2.4,2.6,2.8,9.1,9.35,9.6,12.25,12.7,13.3,14.85,15.15,15.45),(0,45,45,0,20,24,0,0,30,0,0,39,18,0,30,0)); s=np.clip((turn-13)/42,0,1.2); G['turn']=st(moving(260+1500*s,.5,5.3)*s**1.35)
# ---- the mix. The steps are always on top: everything else ducks for them
LEVELS=dict(speaker=.085,hum=.005,relays=.25,breaker=.70,steps=1.25,weight=.36,squeal=.06,scuff=.10,bar=.52,fall=.20,blows=1.,iron=.85,crash=.50,ring=.28,dust=.50,wave=.046,letters=.080,patter=.055,finger=.070,air=.030,pop=.42,choir=.190,horns=.36,drums=.60,teks=.36,gong=.50,fire=.029,catch=.45,scale=.26,feather=.28,eyes=.24,giant=.170,ratchet=.80,grind=.26,pan=.22,hull=.9,halt=.32,ears=.026,stars=.09,pulse=.60,hang=.028,puffs=.70,breath=.095,close=.130,blink=.34,inhale=.5,still=.006,turn=.02,gym=.75,pane=1.,hall=.7,vast=1.)
LEAD='crash speaker breaker steps weight bar fall blows iron ring dust pop drums teks gong catch eyes hull halt patter puffs close blink ratchet gym'.split()
for r in ROOMS: G[r]=wet(sum(LEVELS[k]*x for (a,k),x in SEND.items() if a==r),ROOMS[r])
hush=np.prod([1-.985*smooth(-g-.02,-g+.012,near(a))*(near(a)<0) for a,g in GAPS],0); duck=np.prod([1-(.52 if stone(a) else .22)*np.exp(-u/.085)*(u<3) for a in A for u in [near(a)%DUR]],0)*np.prod([1-.75*np.exp(-u/.30)*(u<3) for a in (SLAM,SUN,BLOW,OUT[0]) for u in [near(a)%DUR]],0)*np.prod([1-.45*np.exp(-u/.16)*(u<3) for a in (*FIRES,8.,9.,WORD) for u in [near(a)%DUR]],0)
part=np.prod([1-.82*np.exp(-((near(a)+.056)/.046)**2) for a in A if stone(a) and a>4 and a!=10.5],0)      # and the hall holds its breath for a moment before every one of them
dull=smooth(BLOW+.20,BLOW+.44,t)*(1-smooth(12.93,13.30,t))                   # ears that have just been hit: for a second everything is under water
stop=1-.93*smooth(WAVE,WAVE+.30,t)*(1-smooth(OUT[0]-.10,OUT[0]-.06,t))     # the ring of code takes the thunder with it: from here on nothing moves
gain=lambda k:LEVELS[k]*(1. if k=='pan' else hush if k in LEAD or k=='ears' else hush*(.25+.75*duck))*(part if k in ('choir','horns','hall','vast','gong','fire','crash') else 1.)*(stop if k in ('blows','hull','iron','crash','drums','halt','dust','vast') else .35+.65*stop if k=='hall' else 1.)
y=sum(G[k]*gain(k) for k in G if k not in ('pan','ears')); y=y*(1-dull)+filt(y,lambda f:1/(1+(f/600)**3))*dull*1.25+sum(G[k]*gain(k) for k in ('pan','ears'))
LOWS=.65; CLIP=.60
def loud(x): f=spec(N); y=np.fft.irfft(np.fft.rfft(x)*(1+.58*smooth(900,2600,f))/(1+(60/f)**4),N); e=nd.uniform_filter1d((y**2).sum(0)/2,19200,mode='wrap')[::4800]; l=10*np.log10(e+1e-12); return 10*np.log10(e[l>10*np.log10(e.mean())-10].mean())+2.32      # roughly the way the platforms measure it
def limit(x,roof,fine=1):                                                    # fine: also look between the samples, where a clipped wave still has peaks
    p=np.abs(x).max(0) if fine==1 else np.abs(np.fft.irfft(np.fft.rfft(x),N*fine)*fine).reshape(2,N,fine).max((0,2)); g=nd.minimum_filter1d(np.minimum(1,roof/np.maximum(p,1e-9)),337,mode='wrap'); w=np.hanning(339)[1:-1]; return x*nd.convolve1d(g,w/w.sum(),mode='wrap')
def master(x,goal=-14.6):                                                    # lows and highs are held apart, so a deep hit never pushes a footstep down
    y=filt(x,lambda f:1/(1+(30/f)**6)); y=y*10**((goal-loud(y))/20); low=filt(y,lambda f:1/(1+(f/170)**4)); y=limit(low*LOWS,.40)+limit(np.tanh((y-low)/CLIP)*CLIP,.56); return limit(y*10**((goal-loud(y))/20),.70,4)
y=master(y)
if __name__=='__main__': print('steps',len(A),'loudness %.1f'%loud(y),'peak %.2f'%np.abs(y).max(),'join %.4f'%np.abs(y[:,0]-y[:,-1]).max()); wavfile.write(sys.argv[1],SR,(np.clip(y.T,-1,1)*32767).astype('<i2'))
