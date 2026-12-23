# rosslyn-sound.py: a chapel that is an instrument, and the mallet that tunes it. No recordings: wind, iron, stone, voices and the tune are all made here, and the end runs into the start.
# python3 rosslyn-sound.py OUT.wav
import sys, numpy as np, scipy.ndimage as nd
from scipy.io import wavfile
DUR=18.; SR=48000; N=int(DUR*SR); t=np.arange(N)/SR; pi=np.pi; R=np.random.default_rng; hz=lambda m:440*2**((m-69)/12)
TAPS=(.5,1.); SCREW=1.43; CLANG=2.; DOOR=(2.30,3.45); PLATE=3.; IN=4.; CARVE=(4.5,5.,5.5,6.,6.5); SUN=7.; RISE=7.35; TURN=(11.03,11.40); DROP=11.18; STILL=11.50; BACK=(11.68,11.88); LENS=12.; FLOOR=12.65; LAST=16.25; BLACK=16.9; OUT=17.12; LAMP=17.25
A=[k/2 for k in range(5,23)]                                                 # a step on every half second, from the wet stone at 2.5 to the pillar at 11
BLOWS=list(zip((8.,8.5,9.,9.5,10.,10.5,11.),(60,65,65,65,69,67,65)))         # C F F F A G F: the pillar already knows the tune
TUNE=list(zip((13.,13.25,13.625,13.75,14.,14.25,14.625,14.75,15.,15.25,15.625,15.75,16.,LAST),(72,77,77,77,81,79,77,79,81,77,77,81,84,86)))      # and the ceiling answers, an octave up: Auld Lang Syne, first line
secs=lambda d:np.arange(int(d*SR))/SR; spec=lambda n:np.maximum(np.fft.rfftfreq(n,1/SR),1e-3); unit=lambda x:x/np.sqrt(np.mean(x**2)); top=lambda x:x/np.abs(x).max()
band=lambda lo,hi,s=1.:lambda f:1/(1+(lo/f)**(4*s))/(1+(f/hi)**(4*s)); bump=lambda c,w:lambda f:np.exp(-.5*(np.log(np.maximum(f,1)/c)/w)**2)
def filt(x,shape): n=x.shape[-1]; return np.fft.irfft(np.fft.rfft(x)*shape(spec(n)),n)
def noise(shape,seed,n=N): f=spec(n); return np.fft.irfft(shape(f)*np.exp(2j*pi*R(seed).random(len(f))),n)
def smooth(a,b,x): q=np.clip((x-a)/(b-a),0,1); return q*q*(3-2*q)
def near(a): return (t-a+DUR/2)%DUR-DUR/2                                    # seconds from a, around the loop
def st(x,p=0.): a=(np.clip(p,-1,1)+1)*pi/4; return np.stack([x*np.cos(a),x*np.sin(a)])*2**.5
def put(buf,at,x): buf[...,(int(round(at*SR))+np.arange(x.shape[-1]))%buf.shape[-1]]+=x
def struck(r,lo,hi,n,slow,fast,tilt=.6,size=.9,soft=.0004):                  # wood, iron or stone: dozens of small notes that die at different speeds
    q=secs(size); f=np.exp(r.uniform(np.log(lo),np.log(hi),n)); d=np.maximum(fast,slow*(lo/f)**.9)*r.uniform(.6,1.4,n); g=(lo/f)**tilt*r.uniform(.25,1.,n); return top((g[:,None]*np.sin(2*pi*f[:,None]*q+r.uniform(0,.8,n)[:,None])*np.exp(-q/d[:,None])).sum(0)*(1-np.exp(-q/soft)))
def hiss(r,lo,hi,d,size=.9,rise=.0003,k=.8): q=secs(size); return top(filt(r.standard_normal(len(q)),band(lo,hi,k)))*np.exp(-q/d)*(1-np.exp(-q/rise))      # the instant of contact
def thud(r,lo,hi,d,size=.6): return hiss(r,lo,hi,d,size,.0008,1.2)
def even(x): y=filt(x,lambda f:1/(1+(250/f)**8)); return x/np.sqrt(nd.uniform_filter1d(y**2,480).max())      # loud is what a phone can play: the loudest hundredth of a second above 250 Hz is 1
def crackfirst(x,d=.028,c=190.,g=1.): low=filt(np.pad(x,(4800,0)),lambda f:1/(1+(f/c)**4))[4800:]; return x-low+g*np.pad(low,(int(d*SR),0))[:len(x)]      # the crack arrives before the weight, so neither has to make room for the other
def mix(size,*parts):
    o=np.zeros(int(size*SR))
    for at,g,x in parts: i=int(at*SR); m=min(len(x),len(o)-i); o[i:i+m]+=g*x[:m]
    return o
# ---- the places: a wet yard at night, the same chapel through four inches of oak, the chapel itself, and the silence under its ceiling
def room(seed,rt,bright,size,pre,early,lows,late=()):
    r=R(seed); q=secs(size); o=sum(filt(r.standard_normal(len(q)),band(lo,hi))*np.exp(-6.9*q/(rt*k))*g for lo,hi,k,g in ((90,350,1.2,lows),(350,1400,1.,1.),(1400,bright,.66,1.),(bright,14000,.32,1.)))*smooth(pre,pre+.026,q); o*=.62/np.sqrt((o**2).sum())
    for d,g in ((.0098,.34),(.0141,.30),(.0205,.27),(.0272,.18),(.0381,.17),(.0524,.12),(.0713,.09)): o[int((d+r.random()*.0012)*SR)]+=g*r.choice([-1,1])*early
    for d,g in late: i=int((d+r.random()*.004)*SR); o[i:i+400]+=g*r.standard_normal(400)*np.exp(-np.arange(400)/90)*.2
    return o
ROOMS=dict(yard=[room(s,.34,5200,1.2,.003,.9,.7,((.112,.15),(.171,.08))) for s in (51,52)],behind=[filt(room(s,1.7,1500,2.8,.012,.8,.45),lambda f:1/(1+(f/900)**3)) for s in (71,72)],nave=[room(s,3.1,5600,4.6,.016,.75,.6) for s in (61,62)],vast=[room(s,5.2,2600,7.5,.02,.2,.4) for s in (31,32)],vault=[room(s,4.2,4200,6.,.031,.22,.3) for s in (41,42)])
def wet(x,ir,n=N): return np.stack([np.fft.irfft(np.fft.rfft(x[s],n)*np.fft.rfft(ir[s],n),n) for s in (0,1)])
LEVELS=dict(steps=.28,weight=.25,wind=.007,howl=.006,drip=.055,knock=.3,plate=.16,swing=.07,clang=.78,boom=.60,splash=.16,bolt=.3,door=.1,hinge=.07,through=.018,carve=.26,quake=.18,flakes=.14,choir=.02,rumble=.16,sun=.9,gold=.12,chorus=.10,bed=.010,sand=.05,glint=.025,tools=.08,air=.030,chop=.28,note=.085,vine=.28,wood=.075,menace=.17,lens=1.,glass=1.,heal=.012,ring=.07,ears=.016,falling=.09,back=.62,box=.043,last=.056,ticks=.05,lamp=.07,flame=.0015,inhale=.42,yard=1.,behind=1.,nave=1.,vast=1.,vault=1.)
G={}; SEND={k:np.zeros((2,N)) for k in ROOMS}
def play(lane,at,x,g=1.,pan=0.,**send):                                      # put a sound in the film, and into the rooms that should answer it
    y=(x if x.ndim>1 else st(x,pan))*g; put(G.setdefault(lane,np.zeros((2,N))),at,y); [put(SEND[k],at,y*v*LEVELS[lane]) for k,v in send.items()]
# ---- feet: leather heel, then the ball of the foot, never twice the same. Stone gives nothing back but the click and the grit
def tap(r,hard=1.):
    q=secs(.22); n=len(q); hi=r.standard_normal(n); hi=top(filt(hi,bump(r.uniform(1500,2100),.62)))*np.exp(-q/.0085)*(1-np.exp(-q/.0004)); lo=sum(g*np.sin(2*pi*(f*q+.4*(1-np.exp(-q/.012))))*np.exp(-q/d) for f,g,d in ((r.uniform(82,98),1.,.034),(r.uniform(170,205),.55,.021),(r.uniform(390,460),.28,.011)))
    i=int(r.uniform(.082,.104)*SR); p=q[:n-i]; toe=r.standard_normal(n-i); toe=top(filt(toe,bump(r.uniform(900,1300),.8)))*np.exp(-p/.013)*(1-np.exp(-p/.0025)); return 1.45*hi*hard+.30*lo+.34*np.pad(toe,(i,0))
def stone(r): return top(mix(.45,(0,1.,tap(r,1.05)),(0,.22,struck(r,260,2400,16,.016,.004,.5,.3,.0008)),(r.uniform(.03,.06),.10,hiss(r,2200,7800,.030,.2,.012))))      # dry: a little sand under the sole
def puddle(r):                                                               # the same shoe on wet stone: it slaps, and then it spatters
    o=mix(.5,(0,.9,tap(r,1.)),(.003,.60,hiss(r,700,5200,.026,.3,.004)),(.086,.45,hiss(r,1200,6500,.034,.3,.012))); [put(o,.010+r.random()**1.3*.17,hiss(r,1500,8000,r.uniform(.0015,.006),.05,.0012)*r.uniform(.1,1.)**1.5*.35) for i in range(14)]; [put(o,.012+r.random()**1.4*.16,drop(r,r.uniform(700,2200),r.uniform(.004,.011))*r.uniform(.2,1.)*.10) for i in range(10)]; return top(o)
def drop(r,f,d): p=secs(d*4); return np.sin(2*pi*(f*p+f*r.uniform(.5,1.3)*p**2/(4*d)))*np.exp(-p/d)*np.sin(np.minimum(p/.0015,1)*pi/2)
def weight(r): q=secs(.6); x=np.sin(2*pi*np.cumsum(54+88*np.exp(-q/.030))/SR)*np.exp(-q/.10)*(1-np.exp(-q/.0015)); return .55*np.tanh(2.6*x)+.45*x+.42*top(filt(r.standard_normal(len(q)),band(150,620,.8)))*np.exp(-q/.040)
# ---- the door: a mallet heard through oak, an enamel plate, old iron
def knock(r,hard): return top(filt(np.tanh((1.1+.6*hard)*top(struck(r,280,2400,70,.030,.005,.45)+.5*hiss(r,300,2400,.008)+.4*hiss(r,170,800,.022)+.45*thud(r,85,320,.040,.9))),lambda f:1/(1+(f/2600)**3)))      # a heavy wooden mallet, from the other side of the oak
def iron(r,n,slow,size,lo=380.,hi=7600.):                                    # an enamelled sheet: an edge first, then the flat of it, and then dozens of notes that do not belong together
    q=secs(size); f=np.geomspace(lo,hi,n)*np.exp(r.normal(0,.05,n)); x=sum(g*(np.sin(2*pi*a*q+p)+.8*np.sin(2*pi*a*(1+b)*q+p*2))*np.exp(-q/d) for a,g,p,b,d in zip(f,(lo/f)**.12*r.uniform(.15,1.,n),r.random(n)*6,r.uniform(.002,.012,n),np.maximum(.012,slow*(lo/f)**.75*r.uniform(.4,1.6,n)))); x=top(x)*(1-np.exp(-q/.0005)); z=top(filt(r.standard_normal(len(q)),band(1500,9500,.7)))
    return top(np.tanh(1.5*top(x+.9*hiss(r,900,11000,.0028,size)+.5*thud(r,160,900,.018,size)+.30*z*np.exp(-q/(.30*slow+.004)))))
def rattle(seed,a,b,n,k=.80):                                                # it wobbles from one rim to the other, quicker and quicker, until it lies still
    r=R(seed); w=k**np.arange(n); s=np.cumsum(w)/w.sum()*(b-a); o=np.zeros((2,int((b-a+.5)*SR))); q=secs(.35); rims=[np.geomspace(520,6000,16)*np.exp(R(77+j).normal(0,.05,16)) for j in (0,1)]
    for i,u in enumerate(s-s[0]): x=sum(r.uniform(.3,1.)*np.sin(2*pi*f*q+r.random()*6)*np.exp(-q/max(.010,.2*(520/f)**.6)) for f in rims[i%2]); x=top(x)*(1-np.exp(-q/.0005))+.55*hiss(r,900,8000,.0016,.35)+.25*thud(r,200,1100,.010,.35); put(o,u,st(top(x)*(1-.9*i/n)**1.4*r.uniform(.7,1.),.25*(-1)**i))
    return top(o)
def ping(r,lo=2600,hi=9000): return top(hiss(r,2500,12000,.0012,.3)+.55*struck(r,lo,hi,14,.045,.008,.1,.3))      # a screw, a chisel's edge: small hard steel
def creep(r,d,f0,f1,lo,hi):                                                  # dry wood under load slips one small step at a time
    o=np.zeros(int(d*SR)+4800); u=0.
    while u<d: k=u/d; put(o,u,struck(r,lo,hi,10,.010,.002,.3,.1)*r.uniform(.3,1.)*np.sin(pi*np.clip(k,.04,.96))**.8+.25*hiss(r,900,5000,.0008,.1)); u+=r.uniform(.6,1.4)/(f0*(f1/f0)**k)
    return top(o)
def heavy(r,speed): n=len(speed); w=nd.gaussian_filter1d(r.standard_normal(n),SR*.035); return top(filt(r.standard_normal(n),band(45,340,.8))*speed**.8*np.clip(1+.3*w/w.std(),0,3))      # two hundred kilos of oak starting to roll
def bolt(r): return top(np.tanh(1.5*top(mix(.6,*[(a,g,mix(.4,(0,.8,thud(r,220,1100,.014,.4)),(0,.8,hiss(r,1200,7500,.003,.4)),(0,.5,struck(r,500,5200,20,.022,.004,.25,.4)),(0,.5,thud(r,80,300,.03,.4)))) for a,g in ((0,.6),(.064,1.),(.118,.28))]))))
def drift(r,n,s): k=int(n/(s*SR))+4; w=np.interp(np.arange(n)/(s*SR),np.arange(k),r.standard_normal(k)); return w/w.std()
# ---- stone that moves: hundreds of small breaks that climb, a few real cracks, and tons of it shifting underneath
def grains(r,n,span,f0,f1,bow=.7,wide=.9,short=.0006,long=.0034):
    o=np.zeros((2,int((span+.12)*SR))); p=secs(.03)
    for i in range(n): u=r.random(); f=f0*(f1/f0)**u*r.uniform(.72,1.35); put(o,u*span,st((.9*r.standard_normal(len(p))+1.1*np.sin(2*pi*f*p+r.random()*6))*np.exp(-p/r.uniform(short,long))*r.uniform(.12,1.)**1.7*np.sin(pi*np.clip(u,.03,.97))**bow,r.uniform(-wide,wide)))
    return top(filt(o,band(260,9000,.7)))
def cracks(r,n,span,f0,f1,wide):                                             # a few real cracks, each with its own splinters
    o=np.zeros((2,int((span+.25)*SR)))
    for c in np.sort(r.random(n)):
        f=f0*(f1/f0)**c; put(o,c*span,st(hiss(r,f*.5,f*3.2,.004,.2)+.6*struck(r,f*.35,f*2.2,12,.020,.004,.3,.2)+.35*thud(r,160,900,.016,.2),r.uniform(-wide,wide))*r.uniform(.4,1.))
        for j in range(14): put(o,c*span+r.random()**2*.05,st(hiss(r,f*.7,f*5,r.uniform(.0006,.003),.05),r.uniform(-wide,wide))*r.uniform(.05,.45))
    return top(o)
def roll(r,d,lo,hi): n=int(d*SR); return top(filt(r.standard_normal(n),band(lo,hi,.9))*np.clip(1+.5*drift(r,n,.03),.1,3))*np.sin(pi*np.linspace(0,1,n)**.6)      # tons of it, shifting
def rubble(seed,n,span,lo=180.,hi=3200.):
    r=R(seed); o=np.zeros((2,int((span+.8)*SR)))
    for i in range(n): a=r.random()**1.7*span; put(o,a,st(struck(r,lo,hi,9,.022,.004,.4,.25)*.8+.6*hiss(r,500,6000,.004,.25),r.uniform(-.95,.95))*r.uniform(.05,1.)**2*np.exp(-a/(span*.6)))
    return top(o)
# ---- the bell inside the stone. This is the one thing here that is in tune
def bell(f,r,parts): q=secs(max(d for _,_,d in parts)*7); return sum(g*(np.sin(2*pi*f*k*q)+.35*np.sin(2*pi*(f*k+r.uniform(.3,.9))*q))*np.exp(-q/d) for k,g,d in parts)*(1-np.exp(-q/.0012))/1.35
def chop(r,u):                                                               # wood on steel on stone. u: how far up the pillar
    x=mix(.9,(0,1.,hiss(r,1100,11000,.0019)),(0,1.,struck(r,150,1500,40,.066,.007,.40)),(.0006,.42+.1*u,struck(r,1900,6500,18,.032,.004,.12)),(0,.60,thud(r,150,700,.022)),(.002,.6,hiss(r,300,3600,.011))); g=grains(r,22,.10,900,3200,.3); x[:g.shape[1]]+=.30*g.mean(0)/np.abs(g.mean(0)).max(); return top(np.tanh(1.5*top(x)))
def tooth(f,r,long): return .62*hiss(r,900,9000,.0016,.2)+.45*struck(r,340,3000,18,.013,.003,.4,.2), bell(f,r,((1,1.,long),(2,.10,long*.5),(2.756,.26,.060),(5.404,.15,.024),(6.27,.09,.018)))      # one stone tooth of a very big comb: a short knock, and the note
# ---- a choir nobody is in: a few throats, and wind across stone pipes tuned to the same notes
VOWEL=dict(oo=((310,42,1.),(780,55,.40),(2350,80,.06)),oh=((430,45,1.),(800,55,.60),(2450,80,.12),(2900,95,.10)),ah=((690,60,1.),(1120,70,.75),(2550,100,.30),(3000,110,.22)))
def voice(f,d,r,vow,rise,fall,air=.12):
    n=int(d*SR); q=np.arange(n)/SR; g=f*2**(r.normal()*8/1200)*(1+.0040*drift(r,n,.12)+.0030*drift(r,n,.02)+.0065*np.interp(q,(.2,.7),(0,1))*np.sin(2*pi*r.uniform(4.6,5.7)*q+r.random()*6)); h=np.arange(1,int(min(40,5600/f))+1)[:,None]; w=(h**-1.2*np.sin(2*pi*h*np.arange(2049)/2048)).sum(0); x=np.interp((np.cumsum(g)/SR+r.random())%1,np.arange(2049)/2048,w)*(1+.10*drift(r,n,.008))
    return unit(filt(x/x.std()+air*r.standard_normal(n),lambda F:sum(a/np.sqrt((1-(F/c)**2)**2*(c/b)**2+(F/c)**2) for c,b,a in VOWEL[vow])*(F/(F+90))))*smooth(0,rise,q)*(1-smooth(d-fall,d,q))
def pipe(f,d,r,rise,fall,w=7.): n=int(d*SR); q=np.arange(n)/SR; s=int(r.integers(1e6)); slow=lambda i:unit(noise(lambda g:np.exp(-(g/w)**2),s+i,n)); return unit(sum(a*(slow(2*k)*np.cos(2*pi*f*k*q)+slow(2*k+1)*np.sin(2*pi*f*k*q)) for k,a in ((1,1.),(2,.30),(3,.16)))+.10*unit(filt(r.standard_normal(n),bump(f*2.4,.45))))*smooth(0,rise,q)*(1-smooth(d-fall,d,q))
def choir(lane,at,d,notes,seed,warm,vow,rise,fall,shape=None,men=3,wide=.9,**send):
    o=np.zeros((2,int(d*SR)))
    for i,m in enumerate(notes):
        r=R(seed+17*i); f=hz(m); p=wide*((i%2)*2-1)*(.3+.7*i/max(len(notes)-1,1)); g=(330/max(f,330))**.35; o+=(1-warm)*g*st(pipe(f,d,r,rise,fall),-p)
        for k in range(men): o+=warm*g/men**.5*st(voice(f,d,r,vow,rise*r.uniform(.8,1.3),fall),p+wide*(k-(men-1)/2)*.5)
    play(lane,at,o/len(notes)**.5*(1 if shape is None else shape(np.arange(o.shape[1])/SR)),1.,0.,**send)
# ---- the blow: a drop, a blast that darkens, a snap, and then something cracking
def blow(seed,f0,dec,blast,sub,crack,sn,to=46.):
    r=R(seed); q=secs(4.); n=len(q); e=lambda d:np.exp(-q/d); body=np.sin(2*pi*np.cumsum(to+(f0-to)*e(.075))/SR)*(.8*e(.20)+.5*e(dec))*(1-e(.0007)); low=np.sin(2*pi*np.cumsum(33+20*e(1.1))/SR)*e(dec*1.7)*(1-e(.05)); C=np.zeros(n)
    B=top(filt(r.standard_normal(n),band(90,1500,.45)))*(e(.030)+.45*e(.16)+.16*e(.75))*(1-e(.0005)); D=top(filt(r.standard_normal(n),band(60,420,.6)))*(.6*e(.35)+.3*e(1.1))*(1-e(.02)); S=top(filt(r.standard_normal(n),band(1200,10000,.7)))*(e(.006)+.12*e(.06))
    for i in range(34): a=(r.random()**1.8*.24+.004); put(C,a,r.standard_normal(960)*np.exp(-q[:960]/r.uniform(.0008,.004))*r.uniform(.2,1.)*np.exp(-a/.11))
    return np.tanh(2.*top(.6*np.tanh(4*body)+.45*body+sub*low+blast*(B+.5*D)+sn*S+crack*top(filt(C,band(500,6000,.7)))))
def splinter(seed,n,span):                                                   # the lens, right in front of your nose: one hard tick, and then the crack runs out to both sides. Dry, no hall round it
    r=R(seed); o=np.zeros((2,int((span+.35)*SR))); put(o,0,st(1.2*hiss(r,1700,15000,.0014,.3)+.9*struck(r,2600,11000,30,.045,.004,.1,.3)+.5*hiss(r,500,3200,.004,.3)))
    for i in range(n): u=(i+r.random())/n; put(o,.004+span*u**1.4,st(.5*hiss(r,2400,15000,r.uniform(.0004,.0014),.25)+struck(r,r.uniform(2600,5700),12500,7,.045*r.uniform(.4,1.3),.003,.1,.25),(-1)**i*(.1+.9*u))*r.uniform(.15,1.)**1.5*(1-.55*u))
    return top(o)
def fall(r):                                                                 # hips, shoulders, coat, and all the air out of us
    x=mix(.6,(0,1.,thud(r,55,280,.060)),(0,.8,thud(r,240,1100,.026)),(0,.35,hiss(r,500,4200,.010,.5)),(.043,.75,thud(r,70,360,.055)),(.043,.60,thud(r,280,1400,.022)),(.050,.22,hiss(r,900,5200,.030,.5,.006)),(.030,.30,hiss(r,480,2300,.045,.5,.022))); return top(np.tanh(1.7*top(x)))
TONES=np.geomspace(60,12000,18); BANK=[unit(noise(bump(f,.20),600+i)) for i,f in enumerate(TONES)]
def moving(c,w,late): return sum(np.roll(b,int(late*SR))[:len(c)]*np.exp(-.5*(np.log(c/f)/w)**2) for f,b in zip(TONES,BANK))      # air: one bank of noise and a color that can follow anything
def flange(x,d): i=np.arange(len(x)); return x+.8*np.interp(i-d*SR,i,x,left=0)
def go(r): q=secs(.42); f=np.cumsum(49*(1+.25*np.exp(-q/.05)))/SR; w=filt(r.standard_normal(len(q)),band(30,700,.4)); x=filt(sum(np.sin(2*pi*h*f)/h**.9 for h in range(1,14))+2.2*w/w.std(),lambda g:1.1*bump(60,.5)(g)+.55*bump(140,.4)(g)+.39*bump(390,.24)(g)+.19*bump(800,.22)(g)); return np.tanh(1.6*top(x*smooth(0,.03,q)*np.exp(-np.maximum(q-.03,0)/.16)*(1-smooth(.32,.42,q))))
def howl(f,w,seed): f=f*np.round(f.sum()/SR)/(f.sum()/SR); ph=2*pi*np.cumsum(f)/SR; a,b=(noise(lambda g:np.exp(-(g/w)**2),seed+i) for i in (0,1)); return unit(a*np.cos(ph)+b*np.sin(ph))      # wind that has found the keyhole
# ==== the film
for i,a in enumerate(A):                                                     # walking
    r=R(900+i); p=(.12,-.12)[i%2]; a+=r.uniform(-.004,.004); g=r.uniform(.90,1.05)*(1.3 if round(a*2) in (5,15) else 1.); inside=a>IN-.1
    play('steps',a,stone(r) if inside else puddle(r),g,p,**({'nave':.9 if a<IN+.1 else .50} if inside else {'yard':.45,'nave':.04*(a>2.9)})); play('weight',a,weight(R(700+i)),.10,p*.4)
# the door. Somebody is already at work in there, and whatever it is, it hits hard enough to loosen a screw
gust=lambda s:.5+.28*np.sin(2*pi*3*t/DUR+s)+.22*np.sin(2*pi*7*t/DUR+2.1*s+1); outside=(1-smooth(IN-.25,IN+.22,t))*(t<9)+smooth(OUT,OUT+.22,t)
G['wind']=np.stack([moving(300+520*gust(s),.62,2.7*s+.4)*(.35+.9*gust(s)) for s in (.4,1.1)])*outside; G['howl']=st(howl(560*2**(.55*gust(1.9)),26.,81)*gust(1.9)**2.2+.5*howl(845*2**(.5*gust(1.9)),40.,85)*gust(1.9)**3,-.2)*outside
for a,f,g,p in ((.21,1150,1.,.55),(1.27,980,.45,.7),(17.71,1240,.8,.5)): play('drip',a,mix(.3,(0,1.,drop(R(int(f)),f,.020)),(.052,.4,drop(R(int(f)+1),f*1.4,.012)),(0,.15,hiss(R(int(f)+2),1500,8000,.003,.2))),g,p,yard=.8)
for i,(a,g) in enumerate(zip(TAPS,(.74,1.))): r=R(40+i); play('knock',a,even(knock(r,.5+.5*i)),.3*g,.06,behind=1.1,yard=.35); play('plate',a+.011,rattle(30+i,0.,(.16,.26)[i],(4,6)[i],.86),(.30,.42)[i],0.,yard=.4)
play('plate',1.004,ping(R(44)),.55,.2,yard=.5)                               # the first screw
for i,(a,g) in enumerate(((1.10,.9),(1.225,1.),(1.345,.6))): play('swing',a-.10,roll(R(60+i),.10,1100,5200),.35*g,(.25,-.25)[i%2],yard=.3); play('swing',a,iron(R(64+i),20,.030,.3,500.,6500.),g,(.25,-.25)[i%2],yard=.4)      # it hangs by the other one, and scrapes along the wood
play('plate',SCREW,ping(R(45),3100,9800),.80,-.15,yard=.5)
r=R(5); play('clang',CLANG,np.tanh(2.*top(mix(1.6,(0,.55,ping(r,1500,8200)),(.013,1.,iron(r,96,.30,1.5,290.,8800.)),(.013,.75,hiss(r,700,12000,.0045,.6)),(.013,.6,thud(r,110,700,.030)),(.014,.35,struck(r,190,1500,22,.05,.008,.4)))))*(.10+.90*np.exp(-np.maximum(secs(1.6)-.03,0)/.060)),1.,.05,yard=.32,vast=.05); play('boom',CLANG+.013,top(thud(R(3),70,420,.05,1.)+.6*thud(R(4),50,150,.11,1.)),.50,0.,yard=.3)
play('clang',CLANG+.111,rattle(33,0.,.29,7,.80),.17,.1,yard=.25); play('splash',CLANG+.002,sum(st(mix(.5,(r.random()**1.5*.17,r.uniform(.1,.6),drop(r,r.uniform(700,3400),r.uniform(.006,.022)))),r.uniform(-.9,.9)) for i in range(34))+st(.9*hiss(r,1400,9000,.030,.5,.004)),.5,0.,yard=.4)
play('bolt',DOOR[0]-.030,even(bolt(R(47))),.25,.1,yard=.3,nave=.5)
q=secs(DOOR[1]-DOOR[0]+.1); u=q/q[-1]; v=np.sin(pi*u**.8)**.8; play('door',DOOR[0]+.04,heavy(R(48),np.maximum(v,1e-4)),1.,.1,nave=.45); play('door',DOOR[0]+.10,roll(R(49),.95,300,1100),.10,.2,nave=.4)
for a,g in ((2.61,.55),(3.13,.40),(DOOR[1],.90)): play('hinge',a,mix(.5,(0,1.,struck(R(int(a*100)),190,1700,26,.040,.006,.4,.4)),(0,.7,thud(R(int(a*99)),120,700,.020)),(0,.4,hiss(R(int(a*98)),700,5000,.003,.3))),g,.35,nave=.3)      # old iron takes the weight, and lets go of it
play('plate',PLATE+.004,iron(R(52),30,.045,.5,420.,7000.),.36,-.05,yard=.4,nave=.1); play('plate',PLATE+.085,rattle(53,0.,.16,4,.8),.16,-.05,yard=.4)      # we walk over the word NO
G['through']=st(moving(300+1900*np.exp(-(near(IN)/.20)**2),.55,3.1)*np.exp(-(near(IN)/.15)**2)+.55*moving(260+800*np.exp(-(near(OUT+.05)/.2)**2),.55,7.1)*np.exp(-(near(OUT+.10)/.09)**2)*(t>OUT))
# it carves itself. Every beat is nearer, lower and warmer, and leaves one more rank of notes standing in the air
RANK=((77,84),(74,69),(58,65),(55,62),(48,67,76))
for i,a in enumerate(CARVE):
    u=i/4; r=R(100+i); far=1.25-.75*u; wide=.35+.6*u
    play('carve',a+.018,grains(r,70+28*i,.27,820,4300,.6,wide),.50+.50*u,0.,nave=far*.6); play('carve',a+.010,cracks(r,4+i,.24,600,2300,wide),.35+.30*u,0.,nave=far*.6); play('quake',a+.004,thud(r,60,330,.060)+.8*np.pad(roll(r,.34,45,260),(0,int(.6*SR)))[:int(.6*SR)],.45+.55*u,0.,nave=.3*far)
    play('flakes',a+1.2,rubble(110+i,16+9*i,.42,700.,6200.),.45+.55*u,0.,nave=.35)
    choir('choir',a+.03,SUN-a+.2,RANK[i],200+40*i,.22+.16*i,('oo','oo','oh','oh','ah')[i],.30-.04*i,.1,(lambda g:lambda q:g*(1+.25*q))((.62,.70,.85,.95,1.15)[i]),3,.9,nave=.5)
swell=smooth(CARVE[0],SUN,t)**1.4*(t<SUN); G['rumble']=st((unit(noise(lambda f:band(30,150,.7)(f)*f**-.5,71))*.32+unit(noise(lambda f:band(110,420,.7)(f)*f**-.6,72))*.22)*swell)
# the sun. For the first time everything in here is in tune
play('sun',SUN,crackfirst(blow(12,190,.32,1.9,.0,.35,1.1,43.65),.028,190.,.38),1.05,0.,nave=.36,vast=.10); r=R(77); q=secs(1.4); play('sun',SUN,top(filt(r.standard_normal(len(q)),band(700,9000,.6)))*(np.exp(-q/.020)+.42*np.exp(-q/.15)+.10*np.exp(-q/.45))*(1-np.exp(-q/.0006)),.95,0.,nave=.3)
for i,m in enumerate((53,60,65,69,72,77,81)): play('gold',SUN+.0015*i,bell(hz(m),r,((1,1.,.36),(2,.45,.24),(2.756,.25,.09),(4,.22,.12),(5.404,.14,.035)))+.5*np.pad(hiss(r,500,8000,.003,.5),(0,int(.36*7*SR)-int(.5*SR))),(1.,.95,.9,.8,.75,.6,.45)[i],(-.6,.5,-.3,.35,-.7,.7,0.)[i],nave=.35)
choir('chorus',SUN+.004,2.3,(41,48,53,57,60,65,69,72,77),500,.80,'ah',.045,.9,lambda q:.16+1.05*np.exp(-q/.24),4,1.,nave=.40)
choir('bed',SUN+.35,4.1,(53,60,65,72),700,.55,'oh',.5,.45,None,3,.9,nave=.35)
e=np.exp(-np.maximum(near(SUN)-.12,0)/.42)*smooth(0,.12,near(SUN))*(np.abs(near(SUN))<4); r=R(78); G['sand']=np.stack([filt(R(780+s).standard_normal(N),band(3600,12500,.8))*np.clip(1+1.5*nd.gaussian_filter1d(R(790+s).standard_normal(N),44)*9,0,4) for s in (0,1)])*e
for i in range(16): play('glint',SUN+.10+r.random()**1.3*.9,bell(hz(r.choice((89,93,96,101))),r,((1,1.,.10),(2.756,.3,.03)))+.8*np.pad(hiss(r,3000,12000,.001,.1),(0,int(.7*SR)-int(.1*SR))),r.uniform(.1,1.)**2,r.uniform(-.9,.9),nave=.6)
# a mallet and a chisel get up. Nobody holds them
play('tools',RISE+.06,ping(R(80),1900,7000),.40,.25,nave=.6); play('tools',RISE+.14,struck(R(81),170,1200,20,.03,.006),.30,-.15,nave=.5); play('tools',7.865,ping(R(82),2300,7600),.34,.1,nave=.5)
q=secs(.62); play('air',RISE,moving(260+700*(q/.62),.5,1.9)*np.sin(pi*q/.62)**1.5,.5,0.,nave=.3)
for i,(a,m) in enumerate(BLOWS):                                             # the pillar
    u=i/6; r=R((313,333,342,363,391,417,438)[i]); f=hz(m); play('chop',a,even(chop(r,u)),.27*1.9**u,.08,nave=.45-.15*u); play('weight',a,weight(R(320+i)),.22+.18*u,0.,nave=.06)
    play('note',a+.002,bell(f,r,((1,1.,.33),(2,.75,.26),(3,.16,.12),(4,.34,.10),(5.404,.20,.030),(2.756,.30,.060))),.62+.30*u,.05,nave=.34)
    play('vine',a+.055,grains(r,34,.36,650*2**(.55*u),2300*2**(.55*u),.5,.8,.0005,.0022),.55+.45*u,0.,nave=.35); play('flakes',a+.30,rubble(330+i,9,.22,900.,6500.),.30,0.,nave=.3)
# it turns round, and comes up to our face. It waits. It breathes in, and the chisel, which had two metres to fall, lands
play('wood',TURN[0],creep(R(400),TURN[1]-TURN[0],14,30,420,2600),.8,.05,nave=.35); play('wood',STILL,creep(R(402),.10,34,46,480,3400),1.,.02); play('wood',BACK[0]+.01,creep(R(401),.17,28,64,300,1900),.7,0.,nave=.15)
c=DROP+.642; [play('tools',c+d,ping(R(410+i),(1700,2100,2500,2700)[i],(6200,7000,8000,8600)[i])+.35*np.pad(thud(R(420+i),300,1500,.008,.2),(0,int(.1*SR))),g*2.6,.3+.1*i,nave=.7) for i,(d,g) in enumerate(((0,1.),(.082,.50),(.133,.30),(.166,.17)))]
for i in range(3): play('menace',TURN[0]+.03+.13*i,go(R(430+i)),(.45,.7,1.)[i])
u=np.clip((t-TURN[0])/(TURN[1]-TURN[0]),0,1); v=np.clip((t-BACK[0])/(BACK[1]-BACK[0]),0,1); G['air']=G['air']+st(moving(240+520*u**2+900*v**2,.5,6.6)*(.55*np.sin(pi*u**1.6)**2+1.9*v**1.7*(t<LENS)))
# the blow
r=R(3); wood=crackfirst(top(np.tanh(1.6*top(mix(1.2,(0,1.,struck(r,92,1300,45,.10,.010,.45,1.2)),(0,.9,hiss(r,500,9000,.0035,1.)),(0,.7,thud(r,120,900,.034)),*[(.004+r.random()**1.8*.12,r.uniform(.1,.5),hiss(r,1200,8000,r.uniform(.0008,.003),.2)) for i in range(16)])))))
big=blow(2,300,.60,2.4,.55,1.2,1.05,38.); q=secs(4.); big=crackfirst(top(np.tanh(2.6*(big-.70*filt(big,lambda f:1/(1+(f/170)**4)))))*(.22+.78*np.exp(-np.maximum(q-.03,0)/.15)),.032,190.,1.7); crash=top(filt(R(4).standard_normal(len(q)),band(900,9000,.6)))*(np.exp(-q/.018)+.40*np.exp(-q/.12)+.08*np.exp(-q/.40))*(1-np.exp(-q/.0004)); play('lens',LENS,crash,.7,0.,vast=.3); play('lens',LENS,big,1.,0.,nave=.30,vast=.3); play('lens',LENS,wood,1.,0.,nave=.3,vast=.4); play('glass',LENS+.0005,splinter(6,40,.30),1.,0.); play('flakes',LENS+.03,rubble(8,120,.45),1.2,0.,vast=.3)
u=near(LENS)%DUR; ring=moving(np.clip(8200*np.exp(-u/.17)+210,90,11000),.5,1.3)*smooth(0,.025,u)*np.exp(-np.maximum(u-.22,0)/.20)*(u<1.2); G['ring']=np.stack([flange(ring,.0004+.0055*smooth(0,.8,u)),flange(ring,.0005+.0068*smooth(0,.8,u))])
G['ears']=st((np.sin(2*pi*3150*t)+.8*np.sin(2*pi*3157*t)+.35*np.sin(2*pi*6310*t)+.2*np.sin(2*pi*4720*t))*smooth(.02,.16,u)*np.exp(-u/.55)*(u<1.)); v=np.clip(u/(FLOOR-LENS),0,1); G['falling']=np.stack([moving(200+520*v,.6,4.4+s)*(1+.55*np.sin(2*pi*(11+9*v)*u+s)) for s in (0,1)])*v**2*(u<FLOOR-LENS)
play('back',FLOOR,fall(R(9)),1.,0.,nave=.12); play('glass',FLOOR+.002,splinter(7,22,.12),.45,0.); play('weight',FLOOR,weight(R(10)),1.1,0.)
# the ceiling plays. A short knock with a note inside it, very small, in a very big dark room
for i,(a,m) in enumerate(TUNE):
    r=R(500+i); last=a==LAST; k,b=tooth(hz(m),r,.2308 if last else .36); again=min([c-a for c,n in TUNE if n==m and c>a]+[9.]); b=b*(1-smooth(again-.014,again-.002,np.arange(len(b))/SR)); p=0. if last else -.35+.7*(i/13); w=1.3 if last else (1.,.92)[a*2%.5>0]; L='last' if last else 'box'
    play(L,a,k,w,p,vault=.40); play(L,a+.0008,b,w*(600/hz(m))**.15,p,vault=.30)
for i in range(27): play('ticks',13+i*.125,hiss(R(560+i),1800,7000,.0014,.05)+.5*struck(R(590+i),900,4200,8,.006,.002,.2,.05),R(i).uniform(.6,1.),-.5+i/26,vault=.2)      # line after line lights up
# and we are standing outside again, and the lens is whole
play('heal',OUT-.075,splinter(8,9,.05)[:,:int(.075*SR)][:,::-1],1.,0.)
r=R(12); q=secs(.6); puff=lambda a,d:top(filt(r.standard_normal(len(q)),band(210,1700,.6)))*smooth(a,a+.050,q)*np.exp(-np.maximum(q-a-.03,0)/d)*(1+.35*drift(r,len(q),.012)); play('lamp',LAMP-.012,puff(0,.055)+.5*puff(.10,.045)+.35*puff(.19,.12)+.05*np.pad(ping(r,2800,7200),(1400,len(q)-1400-int(.3*SR))),1.,-.6,yard=.5)      # a match, a wick, a pane of glass
G['flame']=st(moving(np.full(N,1500.),.6,8.)*(1+.5*np.sin(2*pi*5*t)*np.sin(2*pi*3*t/DUR*11)),-.6)*((1-smooth(2.6,3.8,t))*(t<9)+smooth(LAMP,LAMP+.05,t)*(1-.7*np.exp(-((t-LAMP-.09)/.02)**2)))
# ---- the room breathes in before each big one, and then nothing at all
def inhale(a,x,span,g): y=top(wet(np.pad(st(x[:57600]) if x.ndim==1 else x[:,:57600],((0,0),(0,6*SR))),ROOMS['vast'],345600))[:,2400:int((.05+span)*SR)][:,::-1]; play('inhale',a-span,y*np.linspace(0,1,y.shape[1])**1.7,g)
GAPS=((CLANG,.12),(SUN,.12),(LENS,.12)); inhale(CLANG-.12,iron(R(5),96,.30,1.5,290.,8800.),.36,.50); inhale(SUN-.12,blow(12,190,.75,1.45,.35,.25,.55,43.65),.62,.8); inhale(LENS-.12,big,.24,1.)
# ---- the mix. The steps are always on top: everything that hangs in the air makes room for them
for k,x in SEND.items(): G[k]=wet(x,ROOMS[k])
HARD='hinge steps weight knock plate clang boom splash bolt chop note vine carve quake flakes sun gold chorus lens glass heal ring back box last ticks tools lamp inhale yard behind nave vast vault'.split()
hush=np.prod([1-.997*smooth(-g-.02,-g+.012,near(a))*(near(a)<0) for a,g in GAPS],0); still=1-smooth(FLOOR+.10,FLOOR+.18,t)*(t<OUT); dark=1-smooth(BLACK-.05,BLACK,t)*(t<TUNE[0][0]+15)
duck=np.prod([(1-.40*np.exp(-u/.085)*(u<3))*(1-.45*smooth(-.10,-.03,near(a))*(near(a)<0)) for a in A for u in [near(a)%DUR]],0)*np.prod([1-.75*np.exp(-u/.28)*(u<3) for a in (CLANG,SUN,LENS) for u in [near(a)%DUR]],0)
sunk=1-.75*smooth(SUN+.16,SUN+.45,t)*(1-smooth(7.7,8.3,t)); sets=1-.86*smooth(SUN+.16,SUN+.46,t)*(t<OUT); hold=1-.94*smooth(TURN[0]+.05,TURN[1]+.02,t)*(t<LENS); hall=1-smooth(TURN[0]+.05,TURN[1]+.02,t)*(.93*(t<BACK[0]-.004)+.70*(t>=BACK[0]-.004))*(t<LENS); away=1-smooth(TURN[1]-.10,TURN[1]+.02,t); BOX='box last ticks vault'.split(); out=np.where((t>LAST)&(t<OUT),.5**((t-LAST)/.16),1.); G['sun']=np.tanh(1.7*G['sun'])/1.15; P={k:x*LEVELS[k]*(1. if k=='heal' else dark*(out if k=='vault' else 1.) if k in BOX else still*hush)*(1. if k in HARD else duck)*(sets if k in ('sun','gold') else sunk if k in ('chorus','nave') else 1.)*(hold if k in ('note','chop','bed','vine','flakes','steps','weight') else hall if k=='nave' else away if k=='menace' else 1.) for k,x in G.items()}; P['box']=P['box']*(1-smooth(LAST-.03,LAST+.03,t))
def broken(x):                                                               # a microphone with a mallet through it: thin, dirty, and it keeps dropping out. The first clean thing after this is the tune
    w=smooth(LENS+.06,LENS+.15,t)*(t<FLOOR); r=R(66); z=np.tanh(3.2*filt(x,band(720,2900,1.3)))*(.05+.22*np.exp(-(near(LENS)%DUR)/.10))
    for i in range(6): z=z*(1-.96*np.exp(-((t-r.uniform(LENS+.14,FLOOR-.03))/r.uniform(.003,.010))**4))
    return x*(1-w)+z*w
def loud(x): f=spec(N); y=np.fft.irfft(np.fft.rfft(x)*(1+.58*smooth(900,2600,f))/(1+(60/f)**4),N); e=nd.uniform_filter1d((y**2).sum(0)/2,19200,mode='wrap')[::4800]; l=10*np.log10(e+1e-12); return 10*np.log10(e[l>10*np.log10(e.mean())-10].mean())+2.32      # roughly the way the platforms measure it
def limit(x,roof): g=nd.minimum_filter1d(np.minimum(1,roof/np.maximum(np.abs(x).max(0),1e-9)),337,mode='wrap'); w=np.hanning(339)[1:-1]; return x*nd.convolve1d(g,w/w.sum(),mode='wrap')
def master(x,goal=-14.6):                                                    # lows and highs are held apart, so a deep hit never pushes a footstep down
    y=filt(x,lambda f:1/(1+(30/f)**6)); y=y*10**((goal-loud(y))/20); low=filt(y,lambda f:1/(1+(f/170)**4)); y=limit(low,.33)+limit(np.tanh((y-low)*.7)/.7,.64); 
    for _ in range(3): y=limit(y*10**((goal-loud(y))/20),.68)
    return y
if __name__=='__main__':                                                   # the breaking glass and the ringing are on our side of the broken microphone
    y=master(broken(sum(x for k,x in P.items() if k not in('ears','glass')))+P['ears']+P['glass']); print('steps',len(A),'loudness %.1f'%loud(y),'peak %.2f'%np.abs(y).max(),'join %.4f'%np.abs(y[:,0]-y[:,-1]).max()); wavfile.write(sys.argv[1],SR,(np.clip(y.T,-1,1)*32767).astype('<i2'))
    if len(sys.argv)>2: np.savez_compressed(sys.argv[2],**{k:x.astype('f4') for k,x in P.items()})
