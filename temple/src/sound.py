# sound.py: what the temple sounds like. No recordings: every step, knock, hinge, lamp and organ pipe is made here, and the end runs into the start.
# python3 sound.py OUT.wav      about 15 seconds. Needs nothing beside it. The film's clock is the line that starts with KNOCK; TURN is how fast the camera turns. Both were read from the picture
import sys, numpy as np, scipy.ndimage as nd
from scipy.io import wavfile
DUR=18.
SR=48000; N=int(DUR*SR); t=np.arange(N)/SR; pi=np.pi; R=np.random.default_rng
KNOCK=(.75,1.25,1.75); FRAME=2.28; OPEN,LATCH,WIDE,SHUT,SLAM=2.25,2.39,3.25,3.62,4.; LAMPS=(4.5,5.,5.5,6.); STAR=7.; LIFT,HANG,FALL,GAVEL=11.,11.72,11.86,12.; WAVE=dict(camera=12.47,throne=12.61,star=12.95,far=13.20); OUT=(15.,15.5,16.,16.5); DARK=17.04; FLICKER=(17.25,17.32,17.41,17.47,17.56)
TURN=np.array([(0,0,0),(1.6,0,3),(1.9,0,-5),(3.,0,-3),(3.45,-5,-6),(3.7,5,0),(4.3,0,0),(4.6,-38,4),(4.8,-47,6),(5.2,-58,-6),(5.5,-45,-7),(5.8,-34,-4),(6.2,-28,11),(6.4,-12,14),(6.8,-6,35),(7.,-12,22),(7.4,-7,14),(7.8,-1,-8),(8.4,-1,-14),(9.,2,-29),(9.4,2,-17),(9.8,4,-8),(10.4,0,-12),(10.6,2,-22),(11.,2,-12),(11.2,0,5),(11.6,2,2),(11.8,2,-10),(12.05,3,5),(12.2,0,70),(12.6,-8,107),(12.8,0,89),(13.2,0,58),(13.6,0,26),(13.8,0,3),(14.85,0,-3),(15.,0,-48),(15.4,0,-83),(15.6,0,-79),(15.85,0,-50),(16.05,0,-12),(16.4,0,0),(18.,0,0)]).T      # seconds, degrees a second to the right, degrees a second up
A=[0,.5,1.,1.5,2.5,3.,3.5]+[k/2 for k in range(9,24)]+[12.5,13.,13.5,17.5]; EASY={1.5:.55,12.5:1.05,13.:.8,13.5:.42}; stone=lambda a:SLAM<a<DARK       # carpet out there, marble in here
secs=lambda d:np.arange(int(d*SR))/SR; spec=lambda n:np.maximum(np.fft.rfftfreq(n,1/SR),1e-3); unit=lambda x:x/np.sqrt(np.mean(x**2)); top=lambda x:x/np.abs(x).max()
band=lambda lo,hi,s=1.:lambda f:1/(1+(lo/f)**(4*s))/(1+(f/hi)**(4*s)); bump=lambda c,w:lambda f:np.exp(-.5*(np.log(np.maximum(f,1)/c)/w)**2)
def filt(x,shape): n=x.shape[-1]; return np.fft.irfft(np.fft.rfft(x)*shape(spec(n)),n)
def noise(shape,seed,n=N): f=spec(n); return np.fft.irfft(shape(f)*np.exp(2j*pi*R(seed).random(len(f))),n)
def smooth(a,b,x): q=np.clip((x-a)/(b-a),0,1); return q*q*(3-2*q)
def near(a): return (t-a+DUR/2)%DUR-DUR/2                                    # seconds from a, around the loop
def st(x,p=0.): a=(np.clip(p,-1,1)+1)*pi/4; return np.stack([x*np.cos(a),x*np.sin(a)])*2**.5
def put(buf,at,x): buf[...,(int(round(at*SR))+np.arange(x.shape[-1]))%buf.shape[-1]]+=x
def ring(q,modes,r=None,w=0.): return sum(g*np.sin(2*pi*f*(1+(r.uniform(-w,w) if r else 0))*q+(r.random()*.5 if r else 0))*np.exp(-q/d) for f,g,d in modes)      # a thing that was hit: how high, how loud, how long
def struck(r,lo,hi,n,slow,fast,tilt=.6,size=.9,soft=.0004):                  # wood or iron
    q=secs(size); f=np.exp(r.uniform(np.log(lo),np.log(hi),n)); d=np.maximum(fast,slow*(lo/f)**.9)*r.uniform(.6,1.4,n); g=(lo/f)**tilt*r.uniform(.25,1.,n); return top((g[:,None]*np.sin(2*pi*f[:,None]*q+r.uniform(0,.8,n)[:,None])*np.exp(-q/d[:,None])).sum(0)*(1-np.exp(-q/soft)))
def hiss(r,lo,hi,d,size=.9,rise=.0003,k=.8): q=secs(size); return top(filt(r.standard_normal(len(q)),band(lo,hi,k)))*np.exp(-q/d)*(1-np.exp(-q/rise))      # the instant of contact
def thud(r,lo,hi,d,size=.6): return hiss(r,lo,hi,d,size,.0008,1.2)
def mix(size,*parts):
    o=np.zeros(int(size*SR))
    for at,g,x in parts: i=int(at*SR); m=min(len(x),len(o)-i); o[i:i+m]+=g*x[:m]
    return o
# ---- four rooms: a carpeted corridor, the lodge, the lodge through a wall, and one that is far too big to be in there
def room(seed,rt,bright,size,pre,early,lows):
    r=R(seed); q=secs(size); o=sum(filt(r.standard_normal(len(q)),band(lo,hi))*np.exp(-6.9*q/(rt*k))*g for lo,hi,k,g in ((90,350,1.25,lows),(350,1400,1.,1.),(1400,bright,.62,1.),(bright,14000,.30,1.)))*smooth(pre,pre+.026,q); o*=.62/np.sqrt((o**2).sum())
    for d,g in ((.0118,.34),(.0131,.30),(.0225,.27),(.0262,.18),(.0371,.17),(.0514,.12),(.0733,.09)): o[int((d+r.random()*.0012)*SR)]+=g*r.choice([-1,1])*early
    return o
ROOMS=dict(corr=[room(s,.30,3200,.8,.002,.9,.8) for s in (51,52)],lodge=[room(s,2.15,7600,3.6,.006,1.,.75) for s in (61,62)],vast=[room(s,4.6,2600,7.5,.02,.25,.4) for s in (31,32)]); ROOMS['wall']=[filt(np.pad(x,(0,4800)),lambda f:2.4/(1+(f/430)**3)) for x in ROOMS['lodge']]
def wet(x,ir,n=N): return np.stack([np.fft.irfft(np.fft.rfft(x[s],n)*np.fft.rfft(ir[s],n),n) for s in (0,1)])
G={}; SEND={k:np.zeros((2,N)) for k in ROOMS}
def play(lane,at,x,g=1.,pan=0.,**send):                                      # put a sound in the film, and into the rooms that should answer it
    y=(x if x.ndim>1 else st(x,pan))*g; put(G.setdefault(lane,np.zeros((2,N))),at,y); [put(SEND[k],at,y*v) for k,v in send.items()]
# ---- feet: leather heel, then the ball of the foot, never twice the same. On carpet it is the same shoe without the click
def tap(r,hard=1.):
    q=secs(.22); n=len(q); hi=r.standard_normal(n); hi=top(filt(hi,bump(r.uniform(1500,2100),.62)))*np.exp(-q/.0085)*(1-np.exp(-q/.0004)); lo=sum(g*np.sin(2*pi*(f*q+.4*(1-np.exp(-q/.012))))*np.exp(-q/d) for f,g,d in ((r.uniform(82,98),1.,.034),(r.uniform(170,205),.55,.021),(r.uniform(390,460),.28,.011)))
    i=int(r.uniform(.082,.104)*SR); p=q[:n-i]; toe=r.standard_normal(n-i); toe=top(filt(toe,bump(r.uniform(900,1300),.8)))*np.exp(-p/.013)*(1-np.exp(-p/.0025)); return 1.45*hi*hard+.30*lo+.34*np.pad(toe,(i,0))
def soft(r):                                                                 # the same shoe on carpet: no click, a dull push and the brush of the sole
    q=secs(.22); n=len(q); e=lambda a,w,b:np.where(q<a,np.exp(-((q-a)/w)**2),np.exp(-(q-a)/b)); x=struck(r,74,560,18,.030,.010,.35,.22,.002); y=top(filt(r.standard_normal(n),band(260,1500,.7)))*e(.006,.004,.020); z=top(filt(r.standard_normal(n),band(1500,5200,.8)))*(.5*e(.010,.007,.022)+.7*e(.108,.020,.022)); return top(.8*x+.75*y+.30*z)
def scuff(r): q=secs(.34); x=filt(r.standard_normal(len(q)),band(420,3600,.8)); return top(x*np.sin(pi*np.clip(q/.30,0,1))**1.6*np.clip(1+.7*nd.gaussian_filter1d(r.standard_normal(len(q)),90)*12,0,3))      # a sole pushed backwards over marble
def weight(r): q=secs(.6); x=np.sin(2*pi*np.cumsum(54+88*np.exp(-q/.030))/SR)*np.exp(-q/.10)*(1-np.exp(-q/.0015)); return .55*np.tanh(2.6*x)+.45*x+.42*top(filt(r.standard_normal(len(q)),band(150,620,.8)))*np.exp(-q/.040)
# ---- the blow: a drop, a blast that darkens, a snap, and then something cracking
def blow(seed,f0,dec,blast,sub,crack,snap,to=46.):
    r=R(seed); q=secs(4.); n=len(q); e=lambda d:np.exp(-q/d); body=np.sin(2*pi*np.cumsum(to+(f0-to)*e(.075))/SR)*(.8*e(.20)+.5*e(dec))*(1-e(.0007)); low=np.sin(2*pi*np.cumsum(33+20*e(1.1))/SR)*e(dec*1.7)*(1-e(.05)); C=np.zeros(n)
    B=top(filt(r.standard_normal(n),band(90,1500,.45)))*(e(.030)+.45*e(.16)+.16*e(.75))*(1-e(.0005)); D=top(filt(r.standard_normal(n),band(60,420,.6)))*(.6*e(.35)+.3*e(1.1))*(1-e(.02)); S=top(filt(r.standard_normal(n),band(1200,10000,.7)))*(e(.006)+.12*e(.06))
    for i in range(34): a=(r.random()**1.8*.24+.004); put(C,a,r.standard_normal(960)*np.exp(-q[:960]/r.uniform(.0008,.004))*r.uniform(.2,1.)*np.exp(-a/.11))
    return np.tanh(2.*top(.6*np.tanh(4*body)+.45*body+sub*low+blast*(B+.5*D)+snap*S+crack*top(filt(C,band(500,6000,.7)))))
def dust(seed,n):                                                            # plaster coming down
    r=R(seed); p=secs(.018); o=np.zeros((2,SR*2))
    for i in range(n): a=.02+r.random()**1.6*1.5; f=np.exp(r.uniform(7.09,8.78)); x=.8*r.standard_normal(len(p))*np.exp(-p/.0009)+np.sin(2*pi*(f*p+r.random()))*np.exp(-p*pi*f/2); put(o,a,st(x*r.uniform(.1,1.)**2.2*np.exp(-a/.45),r.uniform(-.9,.9)))
    return top(o)
# ---- air in motion: one bank of noise, and a color that can follow anything
TONES=np.geomspace(60,12000,18); BANK=[unit(noise(bump(f,.20),600+i)) for i,f in enumerate(TONES)]
def moving(c,w,late): return sum(np.roll(b,int(late*SR))[:len(c)]*np.exp(-.5*(np.log(c/f)/w)**2) for f,b in zip(TONES,BANK))
def flange(x,d): i=np.arange(len(x)); return x+.8*np.interp(i-d*SR,i,x,left=0)
def surge(a,late,c0,c1,k,far=1.72):                                          # a ring of code running outward at the speed the film draws it
    u=near(a)%DUR; m=1.6*np.minimum(u,far)+4.2*np.minimum(u,far)**2; e=smooth(0,.10,u)/(1+m/3.2)*(u<3.2)*np.exp(-np.maximum(u-far,0)/.35); c=np.clip(c0*np.exp(-m/k)+c1,90,11000); d=.0004+.0065*smooth(0,1.7,u); x,y=moving(c,.55,late)*e*.7,moving(c,.55,late+4.1)*e*.7/(1+m/9); return np.stack([flange(x+y,d),flange(x-y,d*1.17)])
def halt(r):                                                                 # seven saws and thirty-four bits of metal, all slowing down together
    q=secs(3.4); fall=2.**(-(q/1.25)**1.15*1.6); cut=5200*np.exp(-q/.42)+130; turn=np.cumsum(fall)/SR; d=.0004+.0075*smooth(0,2.2,q); o=sum(st(sum(np.sin(2*pi*h*(f*turn+u))/h/(1+(h*f*fall/cut)**4) for h in range(1,34)),(v-3)/4) for v in range(7) for f,u in [(146.83*(.5 if v%3==0 else 1.)*(1+.006*(v-3)),r.random())])
    m=sum(st(np.sin(2*pi*(r.uniform(260,4200)*turn+r.random()))*np.exp(-q/r.uniform(.25,1.1))*r.uniform(.3,1.),r.uniform(-1,1)) for i in range(34)); o=top(o)*np.exp(-q/.85)+.55*top(m); return top(np.stack([flange(o[0],d),flange(o[1],d*1.13)])*smooth(0,.05,q)*(1-smooth(2.9,3.4,q)))
# ---- wood, iron and glass. A thing that is hit is noise first and then dozens of small notes that die at different speeds
def knock(r,hard): x=struck(r,105,2600,44,.075,.006,.55)+.55*hard*hiss(r,500,3400,.004)+.35*hiss(r,120,700,.022); return top(np.tanh((1.2+hard)*top(x)))      # the side of a fist on two inches of mahogany, from where nobody can be
def rattle(r,n,span):                                                        # a frame and its glass, tapping on the plaster until they are quiet
    o=np.zeros(int(1.1*SR)); a=0.
    for i in range(n): k=1-i/n; put(o,a,(struck(r,900,6500,14,.016,.004,.25,.09)+.5*struck(r,330,900,7,.014,.008,.3,.09)*(i%2)+.5*hiss(r,2000,9000,.0012,.09))*k**1.2*r.uniform(.25,1.)); a+=span/n*r.uniform(.35,1.9)
    return top(o)
def lands(r): return top(mix(.9,(0,1.,struck(r,95,1500,36,.055,.008,.5,.6)),(0,.6,hiss(r,200,2500,.012,.6)),(.115,.45,struck(r,140,1800,26,.04,.007,.4,.5)),*[(.004+r.random()**1.7*.34,r.uniform(.06,.40),struck(r,1900,8200,6,.03,.006,.1,.12)) for i in range(34)]))
def bolt(r): return top(np.tanh(1.5*top(mix(.6,*[(a,g,mix(.4,(0,.8,thud(r,220,1100,.014,.4)),(0,.9,hiss(r,1200,7500,.003,.4)),(0,.4,struck(r,700,5200,16,.016,.004,.2,.4)),(0,.5,thud(r,80,300,.03,.4)))) for a,g in ((0,.6),(.064,1.),(.118,.28))]))))
def squeak(r,d,f0,f1,rough,shape):                                           # one short complaint of a dry hinge
    n=int(d*SR); u=np.linspace(0,1,n); w=lambda s:(lambda v:v/v.std())(nd.gaussian_filter1d(r.standard_normal(n),SR*s)); f=(f0+(f1-f0)*np.sin(pi*u**shape*.5))*np.exp(.018*w(.012)+.006*w(.0015)); e=np.sin(pi*u)**.7*np.clip(1+rough*w(.004),0,3); return top(e*sum(a*np.sin(k*2*pi*np.cumsum(f)/SR+k) for k,a in ((1,1.),(2,.55),(3,.35),(4,.12)))+.10*e*filt(r.standard_normal(n),band(1500,7000,.8)))
def heavy(r,speed): n=len(speed); w=nd.gaussian_filter1d(r.standard_normal(n),SR*.012); return top(filt(r.standard_normal(n),band(45,240,.9))*speed**.8*np.clip(1+.6*w/w.std(),0,3))      # two hundred kilos of mahogany starting to roll
def doorslam(r): return top(np.tanh(1.8*top(mix(1.6,(0,1.,thud(r,55,260,.075,1.2)),(0,.95,thud(r,220,1300,.045,1.2)),(0,.7,hiss(r,900,7000,.007,1.2)),(0,.35,struck(r,110,1200,40,.07,.014,.5,1.2)),(.019,.8,thud(r,70,900,.050,1.2)),*[(a,g,mix(.3,(0,.7,hiss(r,1500,8000,.002,.3)),(0,.5,struck(r,800,5200,16,.022,.005,.2,.3)),(0,.3,thud(r,200,900,.012,.3)))) for a,g in ((.050,.55),(.093,.42),(.151,.30),(.24,.16),(.36,.08))]))))
def switch(r,low=1.): return top(np.tanh(1.6*top(mix(.8,*[(a,g,hiss(r,1400,7500,.0014,.3)) for a,g in ((0,.30),(.018,.18),(.034,.22))],(.062,1.,thud(r,70*low,330*low,.040)),(.062,.95,thud(r,280*low,1500*low,.016)),(.062,.8,hiss(r,900,8000,.0035,.6)),(.062,.35,struck(r,700*low,5400,18,.012,.004,.2,.3)),(.081,.5,thud(r,300*low,2200*low,.010)),(.081,.4,hiss(r,1500,8000,.002,.6))))))      # a breaker as big as a hand: the lever, the contact, the plate it sits on
def glint(seed,n,air,lo=2100.,dec=.5):
    r=R(seed); q=secs(2.); o=sum(st(np.sin(2*pi*f*p)*np.exp(-p/(dec*(lo/f)**.8*r.uniform(.5,1.5)))*(1-np.exp(-p/.0006))*r.uniform(.3,1.),r.uniform(-.9,.9)) for i in range(n) for f,p in [(lo*2**(r.random()*1.7),np.maximum(q-r.random()**1.5*.05,0))]); return .8*top(o)+air*st(top(moving(2300*np.exp(np.minimum(q,.18)/.18*1.4),.30,seed)*np.exp(-((q-.11)/.06)**2)))
def gavel(r): return top(np.tanh(1.7*top(mix(.6,(0,1.,thud(r,420,1500,.013)),(0,.5,thud(r,130,420,.030)),(0,.9,hiss(r,1200,9000,.0022,.6)),(0,.35,struck(r,520,3200,14,.018,.005,.3,.4))))))
# ---- the organ over the throne: breath first, then seven ranks of pipes, none of them quite in tune. When the wind is cut the note sinks
def pipe(f,d,r,fail=0.):
    q=secs(d+.7); u=np.maximum(q-d,0); sag=np.cumsum(1-.16*fail*smooth(0,.55,u))/SR; o=np.zeros(len(q))
    for k,g in ((.5,.50),(1.,1.),(2.,.80),(3.,.30),(4.,.50),(6.,.15),(8.,.20)):
        h=f*k*(1+r.uniform(-.0012,.0012)); late=np.maximum(q-r.uniform(0,.014),0)
        if 30<h<6500: o+=g*sum(a*np.sin(2*pi*(m*h*sag+r.random())) for m,a in ((1,1.),(2,.42),(3,.26),(4,.13),(5,.08)) if m*h<11000)*(1-np.exp(-late*h/9))
    c=filt(r.standard_normal(len(q)),lambda x:bump(f*3,.30)(x)+.35*bump(f*6,.4)(x)); o=o/2.6+.35*top(c)*np.exp(-q/.026)+.012*top(c); return o*np.exp(-u/(.20 if fail else .040))*(1-smooth(.5,.7,u))
def chord(at,to,notes,g,fail=0.,seed=0,pans=.6,grow=(1.,1.),**send): [play('organ',at,(lambda x:x*np.interp(np.arange(len(x))/SR,(0,to-at),grow))(pipe(f,to-at,R(seed+int(f)),fail)),g*(90/max(f,90))**.18,pans*(-1)**i*(i+1)/len(notes),**send) for i,f in enumerate(notes)]
# ---- small things: a drum far below, a clock, a pulse
def go(r): q=secs(.42); f=np.cumsum(50*(1+.25*np.exp(-q/.05)))/SR; w=filt(r.standard_normal(len(q)),band(30,700,.4)); x=filt(sum(np.sin(2*pi*h*f)/h**.9 for h in range(1,14))+2.2*w/w.std(),lambda g:1.1*bump(60,.5)(g)+.55*bump(140,.4)(g)+.39*bump(390,.24)(g)+.19*bump(800,.22)(g)); return np.tanh(1.6*top(x*smooth(0,.03,q)*np.exp(-np.maximum(q-.03,0)/.16)*(1-smooth(.32,.42,q))))
def tick(r,k): p=secs(.12); x=1.4*r.standard_normal(len(p))*np.exp(-p/.0005)+sum(a*np.sin(2*pi*h*(1.,.84)[k%2]*p+r.random()*6)*np.exp(-p/d) for h,a,d in ((2900,.9,.003),(4300,.7,.0024),(6100,.5,.0018),(1450,1.,.0066),(760,.7,.0102))); return top(x+.3*np.roll(x,432))
def pulse(): q=secs(.6); beat=lambda a,b,d:np.sin(2*pi*np.cumsum(b+(a-b)*np.exp(-q/.028))/SR)*np.exp(-q/d)*(1-np.exp(-q/.004)); x=beat(88,40,.075)+.8*np.roll(beat(112,56,.050),8880); return filt(.8*np.tanh(6*x)+.3*x,lambda f:1/(1+(f/760)**4))
# ---- walking. From the star on, every step weighs more than the last one
for i,a in enumerate(A):
    r=R(900+i); p=(.13,-.13)[i%2]; g=r.uniform(.86,1.05)*EASY.get(a,1.)
    if stone(a): h=smooth(STAR+.9,GAVEL-.4,a)*(1. if a<GAVEL else .45); play('steps',a,tap(r,r.uniform(.85,1.1)),.85*g,p,lodge=1.1+.3*h); play('weight',a,weight(R(700+i)),(.16+1.05*h)*EASY.get(a,1.),p*.4,lodge=.5*h,vast=.5*h); GAVEL<a<DARK and play('scuff',a-.10,scuff(R(720+i)),EASY[a],p,lodge=1.)
    else: play('carpet',a,soft(r),g,p,corr=.8)
# ---- three knocks from inside the wall. Whatever is behind it is big, and it answers
for i,a in enumerate(KNOCK):
    x=knock(R(40+i),(.6,.85,1.2)[i]); g=(.62,.80,1.)[i]; play('knock',a,x,g,corr=.6,wall=(.7,1.,1.5)[i],vast=(.05,.12,.30)[i]); play('props',a+.012,rattle(R(60+i),(7,11,15)[i],(.30,.42,.5)[i]),(.22,.34,.46)[i],-.05,corr=.45)
big=blow(11,210,.26,2.,.2,1.1,.7); play('blows',KNOCK[2],big,.62,vast=.22,wall=.5); play('dust',KNOCK[2]+.02,dust(5,120),.6,corr=.5); G['rings']=.40*surge(KNOCK[0],3.,3200,260,2.4,.6)+.55*surge(KNOCK[1],7.,3600,260,2.8,.7)+1.*surge(KNOCK[2],0.,5200,230,5.,1.1)
r=R(41); p=secs(.03); Y,Z=r.uniform(-1.15,1.15,3000),r.uniform(-1.40,1.22,3000)                 # the wall is 69 letters wide and 43 high, and each one leaves with a click
for y,z in zip(Y,Z): x=(np.sin(2*pi*r.uniform(900,3600)*p)*np.exp(-p/r.uniform(.0018,.005))+.8*r.standard_normal(len(p))*np.exp(-p/.0008))*r.uniform(.15,1.)**1.5; play('letters',KNOCK[2]+.17+(np.hypot(y,z)+.70*r.random())/5,x,.30,y/1.3,corr=.5)
play('props',FRAME,lands(R(8)),.95,-.05,corr=.6)
# ---- two doors, two hinges, and then the sound of being locked in
x=np.clip((t-OPEN)/(WIDE-OPEN),0,1); speed=16*(x*(1-x))**2; play('latch',LATCH,bolt(R(9)),1.,.05,corr=.4,lodge=.7); i=slice(int((OPEN+.04)*SR),int((WIDE+.1)*SR)); play('roll',OPEN+.04,heavy(R(4),speed[i]),.9,0.,corr=.3,lodge=.6); G['air']=st(moving(190+1300*smooth(OPEN,WIDE-.2,t),.65,2.2)*(speed**1.3+.35*smooth(OPEN+.3,WIDE,t)*(1-smooth(WIDE,SHUT+.2,t))))      # the whole dark room breathes out through the gap
for a,d,f0,f1,g,rough,shape,pan in ((.25,.16,1250,1750,.5,.6,.6,-.45),(.42,.34,1150,2050,1.,.6,.45,.45),(.78,.20,1500,1180,.6,.6,.8,-.45)): play('hinge',OPEN+a,squeak(R(int(100*a)),d,f0,f1,rough,shape),g,pan,corr=.25,lodge=.8)
x=np.clip((t-SHUT)/(SLAM-SHUT),0,1); G['doors']=st(moving(150+1500*x**3,.6,2.2)*x**2.5*(t<SLAM)); slam=blow(1,185,.34,1.5,.4,.8,.6); play('blows',SLAM,slam,.72,vast=.8,lodge=.35); play('wood',SLAM,doorslam(R(2)),1.15,lodge=.55,vast=.35); play('dust',SLAM+.03,dust(9,160),.8,lodge=.4); play('props',SLAM+.16,rattle(R(66),9,.34),.16,.1,lodge=.6)
# ---- one lamp, one switch, one note of the organ
D2,A2,BB1,C2=73.42,110.,58.27,65.41
for i,(a,f,p) in enumerate(zip(LAMPS,(146.83,220.,349.23,587.33),(.6,-.1,.4,-.5))): play('lamps',a-.062,switch(R(20+i)),(.72,.82,.92,1.)[i],p,lodge=.9,vast=.25); play('glint',a,glint(20+i,7,0.,2300.,.35),(.16,.2,.24,.3)[i],p,lodge=.5); chord(a,STAR-.12,(f,),(.30,.36,.42,.46)[i],seed=i,pans=p,lodge=.55,vast=.25)
chord(LAMPS[3],STAR-.12,(D2,),.50,seed=9,lodge=.4,vast=.2)
star=blow(4,230,.5,1.5,.35,.7,1.); play('blows',STAR,star,.80,vast=.6,lodge=.3); play('glint',STAR,glint(7,26,.5,1500.,.9),1.,lodge=.6,vast=.4); play('glint',STAR+.12,glint(8,18,.2,2400.,.7),.6,lodge=.5)
for a,b,grow,notes,g in ((STAR,8.47,(.9,.8),(BB1,116.54,174.61,233.08,293.66,349.23,466.16,587.33,698.46),.40),(8.5,9.97,(.85,1.25),(C2,130.81,196.,261.63,329.63,392.,523.25,659.26,783.99),.44),(10.,HANG,(1.25,2.5),(55.,A2,164.81,220.,277.18,329.63,392.,440.,554.37,880.),.50)): chord(a,b,notes,g,seed=30+int(a),grow=grow,lodge=.55,vast=.3)
swell=np.clip((t-8.3)/3.3,0,1)**1.5*(t<HANG)+.30*smooth(OPEN+.05,WIDE-.1,t)*(1-smooth(SHUT-.1,SLAM-.1,t))
for i in range(72): put(G.setdefault('menace',np.zeros((2,N))),i*.25,st(go(R(300+i))*(1.,.78)[i%2]*np.interp((i*.25+.05)%DUR,t,swell)))      # go go go go
for i,(a,g) in enumerate(((8.75,.25),(9.25,.32),(9.75,.42),(10.25,.55),(10.75,.7),(11.,.78),(11.25,.86),(11.375,.93),(11.5,1.),(11.625,1.))): play('clock',a,tick(R(80+i),i),g,-.35,lodge=.6)
for i,(a,g,k) in enumerate(((12.32,1.,.92),(12.74,.95,.74),(13.24,.9,.56),(13.80,.85,.40))): x=tick(R(95+i),i); n=int(len(x)/k); play('stopping',a,top(np.interp(np.arange(n)*k,np.arange(len(x)),x)),g,-.35,lodge=.8,vast=.3)
G['rumble']=st((unit(noise(lambda f:band(30,150,.7)(f)*f**-.5,71))*.32+unit(noise(lambda f:band(110,420,.7)(f)*f**-.6,72))*.16)*swell)
# ---- one blow of the gavel, and time stops
hit=blow(2,250,.7,2.2,.45,1.1,.9,36.71); play('blows',GAVEL+.010,hit,1.10,vast=1.,lodge=.5); play('gavel',GAVEL,gavel(R(3)),1.25,lodge=.9,vast=.5); play('dust',GAVEL+.02,dust(5,320),1.,vast=.2); play('blows',GAVEL+.02,halt(R(5)),.85)
play('gavel',LIFT,top(mix(.5,(0,.7,struck(R(12),420,2600,16,.020,.005,.3,.3)),(.021,.5,struck(R(13),520,3200,14,.016,.004,.3,.3)),(0,.35,thud(R(14),180,900,.02,.4)))),.34,lodge=.8)      # it leaves its block by itself
q=secs(HANG-LIFT); u=q/q[-1]; r=R(15); play('lift',LIFT,sum(st(np.sin(2*pi*np.cumsum(f*2**(u**1.4*k)*(1+.006*np.sin(2*pi*5.7*q+f)))/SR+r.random()*6),p) for f,k,p in ((293.66,1.,-.5),(440.,1.,.5),(587.33,1.,0.),(880.,.58,-.3),(1174.66,1.,.3)))*u**2.2*.4,1.,lodge=.7,vast=.4)
q=secs(GAVEL-FALL); u=q/q[-1]; play('fall',FALL,top(moving(700+3300*u**1.5,.42,8.1)*u**2.),1.)
G['wave']=surge(GAVEL,0.,5600,230,7.5)
x=filt(hit,lambda f:1/(1+(f/420)**3)); play('far',WAVE['far'],x,.7,vast=.6); r=R(43)                          # the wave gets to the wall behind us
for i in range(1500): u=r.random()**.62; x=(np.sin(2*pi*r.uniform(900,3600)*(1-.35*u)*p_)*np.exp(-p_/r.uniform(.0022,.006))+r.standard_normal(len(p_))*np.exp(-p_/.0010)*.6)*(1-u)**.7*r.uniform(.3,1.) if (p_:=secs(.03)) is not None else 0; play('patter',GAVEL+.10+2.2*u,x,.71,r.uniform(-.95,.95)*(1-.5*u))
play('pulse',14.30,pulse(),.42)
# ---- the last chord hangs in the air where it stopped. Every lamp that goes out takes its note along
for i,(a,f,p) in enumerate(zip(OUT,(587.33,440.,349.23,146.83),(0.,.5,-.5,.1))):
    q=secs(a-GAVEL+.8); u=np.maximum(q-(a-GAVEL),0); sag=np.cumsum(1-.20*smooth(0,.6,u))/SR; r=R(77+i); x=sum(g*np.sin(2*pi*(f*k+d*.17*(1+.4*i))*sag+r.random()*6.28)*(1+.4*np.sin(2*pi*r.uniform(.2,.5)*q+r.random()*6.28)) for k,g in ((.5,.4),(1.,1.),(2.,.5),(3.,.28),(4.,.16),(6.,.08)) for d in (-1,1)); still=1-(.45 if i==0 else .80)*smooth(1.5,2.3,q)*(1-smooth(3.05,3.3,q)); play('hang',GAVEL,top(x)*smooth(.35,1.5,q)*still*np.exp(-u/.16)*(1-smooth(.6,.8,u)),(.75,.8,.9,1.)[i],p,lodge=.4,vast=.2)
    play('lamps',a-.062,switch(R(30+i),(.80,.90,.84,.66)[i]),(2.5,1.0,1.0,1.5)[i],p,lodge=.9,vast=(.9,.4,.4,.6)[i])
out=blow(16,190,.42,1.1,.35,.2,.4); play('blows',OUT[0],out,.62,vast=.9,lodge=.3); play('blows',OUT[3],blow(6,170,.34,1.2,.4,.2,.3),.48,vast=.4); r=R(90); play('glint',WAVE['star'],glint(18,30,.35,2300.,1.1),.95,lodge=.7,vast=.5); [play('glint',WAVE['star']+.15+r.random()*.8,glint(100+i,3,0.,2600.,.35),r.uniform(.05,.18),0.) for i in range(9)]      # the wave gets to the star, and the star turns to glass
q=secs(DARK-OUT[3]); play('hang',OUT[3],sum(np.sin(2*pi*f*q+f) for f in (1174.66,1179.2,1760.))*smooth(0,.12,q)*.10)       # three words are still on: hear, see, be silent
# ---- the room breathes in before each one, and then nothing at all
def inhale(a,x,span,g): y=top(wet(np.pad(st(x[:57600]),((0,0),(0,6*SR))),ROOMS['vast'],345600))[:,2400:int((.05+span)*SR)][:,::-1]; play('inhale',a-span,y*np.linspace(0,1,y.shape[1])**1.7,g)
GAPS=((SLAM,.045),(STAR,.11),(GAVEL,GAVEL-HANG),(OUT[0],.07)); inhale(SLAM-.045,slam,.40,.5); inhale(STAR-.11,star,.8,.6); inhale(HANG,hit,1.3,1.); inhale(OUT[0]-.07,out,.42,.7)
# ---- a hotel hums, a room that was shut for a long time doesn't. The tube in the corridor needs two tries
lit=np.where(t<SLAM,1-smooth(SHUT,SLAM,t)*.75,0.); [lit.__setitem__(slice(int(a*SR),int(b*SR)),v) for a,b,v in zip(FLICKER,(*FLICKER[1:],DUR),(.8,.04,.9,.12,1.))]; lit=nd.uniform_filter1d(lit,96,mode='wrap')
G['hum']=st(sum(g*np.sin(2*pi*100*h*t+h) for h,g in ((1,1.),(2,.6),(3,.35),(4,.28),(6,.2),(8,.12),(12,.07)))*lit*(1+.8*np.exp(-np.maximum(t-17.25,0)/.35)*(t>17.25))+unit(noise(lambda f:band(110,900,.5)(f)*f**-.6,66))*np.where(t<9,1-smooth(SHUT,SLAM,t),smooth(17.25,17.6,t))*1.1)
for a,g in ((FLICKER[0],1.),(FLICKER[2],.8),(FLICKER[4],.6)): q=secs(.25); play('props',a,top(ring(q,((3150,1.,.02),(5230,.7,.016),(7410,.4,.010),(940,.5,.008)),R(50),.01)+.8*R(51).standard_normal(len(q))*np.exp(-q/.001)),.30*g,.1,corr=.5)
G['still']=np.stack([unit(noise(lambda f:band(90,1400,.4)(f)*f**-.7,65+s)) for s in (0,1)])*smooth(SLAM,SLAM+.5,t)*(t<DARK)
vy,vp=(np.interp(t,TURN[0],v) for v in TURN[1:]); s=np.clip((np.hypot(vy,vp)-13)/42,0,1.2); G['turn']=st(moving(260+1500*s,.5,5.3)*s**1.35,np.clip(-vy/45,-.8,.8))
# ---- the mix. The steps are always on top: everything else ducks for them. When the words go out, everything does
for k,x in SEND.items(): G[k]=wet(x,ROOMS[k])
LEVELS=dict(latch=.52,gavel=.95,lift=.10,fall=.30,stopping=.24,scuff=.10,steps=.62,weight=.32,carpet=.62,knock=.95,props=.30,blows=1.,dust=.16,rings=.055,letters=.20,roll=.34,hinge=.065,air=.050,wood=.95,doors=.05,lamps=.42,organ=.13,glint=.13,menace=.42,clock=.20,rumble=.40,wave=.046,far=.40,patter=.055,pulse=.44,hang=.10,inhale=.55,hum=.010,still=.006,turn=.02,corr=.50,lodge=.42,vast=.40,wall=.50)
hush=np.prod([1-.985*smooth(-g-.02,-g+.012,near(a))*(near(a)<0) for a,g in GAPS],0)*(1-smooth(DARK-.012,DARK,t)*(t<FLICKER[0]-.004)); duck=np.prod([1-(.36 if stone(a) else .15)*np.exp(-u/.085)*(u<3) for a in A for u in [near(a)%DUR]],0)*np.prod([1-.75*np.exp(-u/.30)*(u<3) for a in (SLAM,STAR,GAVEL,OUT[0]) for u in [near(a)%DUR]],0)
P={k:x*LEVELS[k]*(hush if k!='fall' else 1.)*(1. if k in 'latch gavel fall scuff steps carpet weight knock blows dust far wave rings lamps vast props roll air wood hinge'.split() else .25+.75*duck) for k,x in G.items()}
def loud(x): f=spec(N); y=np.fft.irfft(np.fft.rfft(x)*(1+.58*smooth(900,2600,f))/(1+(60/f)**4),N); e=nd.uniform_filter1d((y**2).sum(0)/2,19200,mode='wrap')[::4800]; l=10*np.log10(e+1e-12); return 10*np.log10(e[l>10*np.log10(e.mean())-10].mean())+2.32      # roughly the way the platforms measure it
def limit(x,roof): g=nd.minimum_filter1d(np.minimum(1,roof/np.maximum(np.abs(x).max(0),1e-9)),337,mode='wrap'); w=np.hanning(339)[1:-1]; return x*nd.convolve1d(g,w/w.sum(),mode='wrap')
def master(x,goal=-14.6):                                                    # lows and highs are held apart, so a deep hit never pushes a footstep down
    y=filt(x,lambda f:1/(1+(30/f)**6)); y=y*10**((goal-loud(y))/20); low=filt(y,lambda f:1/(1+(f/170)**4)); y=limit(low,.44)+limit(np.tanh((y-low)*.8)/.8,.52); return limit(y*10**((goal-loud(y))/20),.70)
y=master(sum(P.values()))
if __name__=='__main__': print('steps',len(A),'loudness %.1f'%loud(y),'peak %.2f'%np.abs(y).max(),'join %.4f'%np.abs(y[:,0]-y[:,-1]).max()); wavfile.write(sys.argv[1],SR,(np.clip(y.T,-1,1)*32767).astype('<i2'))
