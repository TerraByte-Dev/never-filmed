# rosslyn.py: a door, a sign, and a chapel. First the plain stone, then everything the masons cut into it.
from carve import *
STONE,SMOOTH,VAULT,FLOOR,LEAF,BLOOM,VINE,OUTER,FLAG,DOOR,IRON,ENAMEL,GLOW,WOOD,STEEL,CHIP,CUBE=range(17)
NW,BAY,NB,WT=2.5,2.2,5,.56; L=BAY*NB; ZA,HA,RA=2.55,.80,1.18; ZS=4.35; ZW,HW,ZWS,RW=5.05,.42,6.2,.76; ZV,RV=7.45,3.9     # half width, bays, wall; arcade; ledge; windows; vault
PX=NW+WT/2; AX,AY=PX,L+WT/2; AW=4.9; LY=14.3; ZL=4.35                     # where the pillars stand; the apprentice's pillar; the side aisles; the chapel at the end
EYES,SOLID,MINE=2,1,1
def bay(s,i): return lambda U,Z,D:np.stack([s*(NW-D),(i+.5)*BAY+U,Z],-1)
def grown(h,rise,o): c,r=arc(h,rise); return h+o,np.sqrt((r+o)**2-c*c)
def deck(x0,x1,y0,y1,z,mat,step=.09,up=1.,**k): X,Y=np.meshgrid(lin(x0,x1,step),lin(y0,y1,step),indexing='ij'); patch(np.stack([X,Y,0*X+z],-1),np.stack([X,-Y],-1),mat,toward=tw(0,0,up),**k)
def glow(c,g): return dict(mat=GLOW,rgb=tuple(c),img=g)
def portal(at,h,rise,z0,zs,rgb,g,face,n):                 # daylight coming in: a window is a stack of bright squares
    top=zs+rise*.72; m=max(1,int(round((top-z0)/(2*h)))); a=(top-z0)/m
    for i in range(m): c=at(np.array(0.),np.array(z0+(i+.5)*a),np.array(-.20)); LAMPS.append([*c,min(h,a/2),*rgb,face,g])
def window(at,out,face,h,z0,zs,rise,front,mat=STONE,bars=1,w=.18,depth=.38,g=1):      # splayed sides, a slope below, glass, and stone bars
    pr=[(w,0),(w-.03,-.02),(w-.06,-.005),(w-.085,-.03),(w-.10,-.07),(.012,-.29),(0,-.31),(0,-depth)]; mould(at,h,rise,zs,pr,SMOOTH,lambda Q:np.broadcast_to(np.array(out,'f8'),Q.shape)*.3+(at(np.array(0.),np.array(zs),np.array(0.))-Q),z0=z0-.27)
    U,D=np.meshgrid(lin(-1,1,.10/h),np.linspace(0,1,6),indexing='ij'); ww=h+w*(1-D); patch(at(U*ww,z0-.26*(1-D),-.31*D),np.stack([U*h,D*.4],-1),SMOOTH,toward=lambda Q:Q*0+np.array([out[0],out[1],1.2]))
    u=side(h,17); hi=zs+over(u,h,rise); F=np.linspace(0,1,17); U_,F_=np.meshgrid(u,F,indexing='ij'); Z=z0+(hi-z0)[:,None]*F_; patch(at(U_,Z,0*U_-depth+.02),np.stack([U_,-Z],-1),toward=tw(*out),cell=.05,**glow((1.,1.,1.),g))
    bar=lambda P,r=.022:tube(P,r,SMOOTH,9,cell=.04); q=lambda u,z:at(np.asarray(u,'f8'),np.asarray(z,'f8'),0*np.asarray(u,'f8')-depth+.06)
    if bars:
        hh=h/(bars+1); r2=hh*1.45
        for i in range(1,bars+1): x=-h+2*hh*i; z=lin(z0,zs,.1); bar(q(0*z+x,z),.026)
        for i in range(bars+1):
            x=-h+hh*(2*i+1); a=np.linspace(-hh,hh,25); zz=zs-.02+over(a,hh,r2); bar(q(x+a,np.minimum(zz,zs+over(x+a,h,rise))))
        a=np.linspace(0,2*pi,41); R=h*.36; zc=zs+rise*.46; bar(q(R*np.cos(a),zc+R*np.sin(a))); [bar(q(R*.5*np.cos(b)+R*.46*np.cos(a),zc+R*.5*np.sin(b)+R*.46*np.sin(a)),.012) for b in np.arange(4)*pi/2+pi/4]
def pierced(at,out,h,rise,zs,w,z0,z1,half,mat=STONE,**k):  # a piece of wall with an opening in it, from z0 to z1
    H,R=grown(h,rise,w); above(at,H,R,zs,z1,mat,out,**k)
    for s in (-1,1): a,b=sorted((s*H,s*half)); sheet(at,a,b,z0,z1,mat,out,**k)
# ==== the plain chapel
deck(-AW,AW,0,LY,0,FLOOR,.07,seed=(0,0),stride=300)
IN_=[(.20,0),(.185,-.022),(.155,-.022),(.14,-.045),(.125,-.075),(.095,-.080),(.075,-.065),(.055,-.085),(.050,-.12),(.025,-.135),(.010,-.16),(0,-.19)]; ARCH=IN_+[(o,-WT-d) for o,d in IN_[::-1]]
for s in (-1,1):
    for i in range(NB):
        at=bay(s,i); out=(-s,0,0); f=4 if s<0 else 5; J=dict(ju=.62,jv=.31,seed=(s*3,0))
        pierced(at,out,HA,RA,ZA,.20,ZA-.14,ZS,BAY/2,**J); mould(at,HA,RA,ZA,ARCH,SMOOTH,lambda Q,c=at(np.array(0.),np.array(ZA-.3),np.array(-WT/2)):c-Q)
        sheet(at,-BAY/2,BAY/2,ZS,ZW-.26,STONE,out,**J); H,R=grown(HW,RW,.18); above(at,H,R,ZWS,ZV,STONE,out,**J); [sheet(at,*sorted((q*H,q*BAY/2)),ZW-.26,ZV,STONE,out,**J) for q in (-1,1)]
        window(at,out,f,HW,ZW,ZWS,RW,None); portal(at,HW,RW,ZW,ZWS,(1.,1.,1.),1,f,3)
        bk=lambda U,Z,D,s=s,i=i:np.stack([s*(NW+WT+D),(i+.5)*BAY+U,Z],-1); pierced(bk,(s,0,0),HA,RA,ZA,.20,ZA-.14,ZL,BAY/2,step=.2,**J)
        a2=lambda U,Z,D,s=s,i=i:np.stack([s*(AW-D),(i+.5)*BAY+U,Z],-1); ho,rs,z0,zs=.44,.74,1.62,2.72; H,R=grown(ho,rs,.18); above(a2,H,R,zs,ZL,STONE,out,**J); [sheet(a2,*sorted((q*H,q*BAY/2)),z0-.26,ZL,STONE,out,**J) for q in (-1,1)]; sheet(a2,-BAY/2,BAY/2,0,z0-.26,STONE,out,**J)
        window(a2,out,f,ho,z0,zs,rs,None); portal(a2,ho,rs,z0,zs,(1.,1.,1.),1,f,2)
        w=(AW-NW-WT); X=lin(0,w,.12); u=side(BAY/2-.14,25); Z=3.05+over(u,BAY/2-.14,1.18); U,X_=np.meshgrid(u,X,indexing='ij'); patch(np.stack([s*(NW+WT+X_),(i+.5)*BAY+U,np.repeat(Z[:,None],len(X),1)],-1),np.stack([X_,U],-1),STONE,toward=tw(0,0,-1.),ju=.5,jv=.28)      # each aisle bay has its own little vault
    for y in np.arange(0,NB+1)*BAY: rbox((s*(NW+WT+(AW-NW-WT)/2),y,2.86),(AW-NW-WT+.02,.30,.40),.015,.12*K,SMOOTH)
    run([(s*NW,0),(s*NW,L)][::-s],[(0,ZS-.09),(.03,ZS-.08),(.045,ZS-.04),(.09,ZS-.02),(.10,ZS+.01),(.10,ZS+.035),(.07,ZS+.05),(0,ZS+.09)],SMOOTH,step=.12); run([(s*NW,0),(s*NW,L)][::-s],[(0,ZV-.16),(.03,ZV-.15),(.05,ZV-.10),(.11,ZV-.08),(.13,ZV-.05),(.13,ZV-.01),(.0,ZV+.02)],SMOOTH,step=.12)
C,RR=arc(NW,RV); AM=np.arccos(C/RR)                        # the great vault: two circles that lean on each other
for s in (-1,1): a=np.linspace(0,AM,int(RR*AM/(.085*K))+1); y=lin(0,L,.085); A,Y=np.meshgrid(a,y,indexing='ij'); patch(np.stack([s*(-C+RR*np.cos(A)),Y,ZV+RR*np.sin(A)],-1),np.stack([Y,-A*RR],-1),VAULT,toward=lambda Q:np.array([0,0,ZV])-Q*np.array([1.,0,1.]),ju=.9,jv=.36,seed=(s*2,1))
for i in range(NB+1): y=i*BAY; mould(lambda U,Z,D,y=y:np.stack([U,y+D,Z],-1),NW,RV,ZV,[(.02,-.19),(-.02,-.185),(-.04,-.15),(-.075,-.14),(-.09,-.10),(-.13,-.085),(-.165,-.045),(-.175,0),(-.165,.045),(-.13,.085),(-.09,.10),(-.075,.14),(-.04,.15),(-.02,.185),(.02,.19)],SMOOTH,lambda Q:np.array([0,0,ZV])-Q*np.array([1.,0,1.]))
# the end wall: two arches on three pillars, the great window, and the gable
e1=lambda U,Z,D:np.stack([U,L-D,Z],-1); OE=(0,-1.,0); HE=PX/2-.28; RE=1.34; ZG=5.15; HG,ZGS,RG=1.12,6.75,2.0
for s in (-1,1):
    ec=lambda U,Z,D,s=s:np.stack([s*PX/2+U,L-D,Z],-1); H,R=grown(HE,RE,.20); above(ec,H,R,ZA,ZS,STONE,OE,ju=.62,jv=.31); [sheet(ec,*sorted((q*H,q*PX/2)),ZA-.14,ZS,STONE,OE) for q in (-1,1)]; mould(ec,HE,RE,ZA,ARCH,SMOOTH,lambda Q,s=s:np.array([s*PX/2,L+WT/2,ZA-.3])-Q)
    eb=lambda U,Z,D,s=s:np.stack([s*PX/2+U,L+WT+D,Z],-1); above(eb,H,R,ZA,ZL,STONE,(0,1.,0),step=.2); [sheet(eb,*sorted((q*H,q*PX/2)),ZA-.14,ZL,STONE,(0,1.,0),step=.2) for q in (-1,1)]
H,R=grown(HG,RG,.18); top=lambda u:ZV+over(u,NW,RV); sheet(e1,-NW,NW,ZS,ZG-.26,STONE,OE,ju=.62,jv=.31); above(e1,H,R,ZGS,top,STONE,OE,ju=.62,jv=.31); [under(e1,*sorted((q*H,q*NW)),ZG-.26,lambda u:np.maximum(top(u),ZV),STONE,OE,ju=.62,jv=.31) for q in (-1,1)]
window(e1,OE,6,HG,ZG,ZGS,RG,None,bars=3,g=4); [LAMPS.append([(a-1)*.72,L+.18,ZG+.36+b*.72,.36,1.,1.,1.,6,4]) for a in range(3) for b in range(4 if a==1 else 3)]
run([(-NW,L),(NW,L)][::-1],[(0,ZS-.09),(.03,ZS-.08),(.045,ZS-.04),(.09,ZS-.02),(.10,ZS+.01),(.10,ZS+.035),(.07,ZS+.05),(0,ZS+.09)],SMOOTH,step=.12)
# the low chapel behind them
for x in (-3.72,-PX/2,PX/2,3.72):
    a3=lambda U,Z,D,x=x:np.stack([x+U,LY-D,Z],-1); hb=.5*(AW-3.72)*1. if abs(x)>3 else PX/2; hl=min(.46,hb-.25); b=(AW-3.72) if abs(x)>3 else PX/2-0; lo,hi=(-(3.72-PX)*1.,AW-3.72) if x>3 else (-(AW-3.72),(3.72-PX)*1.) if x<-3 else (-PX/2,PX/2); H,R=grown(hl,.80,.18); above(a3,H,R,2.55,ZL,STONE,OE,ju=.62,jv=.31); sheet(a3,lo,-H,1.10,ZL,STONE,OE,ju=.62,jv=.31); sheet(a3,H,hi,1.10,ZL,STONE,OE,ju=.62,jv=.31); sheet(a3,lo,hi,0,1.10,STONE,OE,ju=.62,jv=.31)
    window(a3,OE,6,hl,1.36,2.55,.80,None,g=4); portal(a3,hl,.80,1.36,2.55,(1.,1.,1.),4,6,2)
    if abs(x)<3: rbox((x,LY-.42,.46),(1.5,.62,.92),.02,.12*K,STONE,ju=.5,jv=.3); rbox((x,LY-.44,.97),(1.66,.74,.10),.02,.12*K,SMOOTH)
for x in (-1,0,1): rbox((x*PX,(L+WT+LY)/2,2.92),(.30,LY-L-WT+.02,.34),.015,.12*K,SMOOTH)
for x in (-1.5,-.5,.5,1.5):
    hw=PX/2-.14; u=side(hw,25); Z=3.05+over(u,hw,1.28); Y=lin(L+WT,LY,.14); U,Y_=np.meshgrid(u,Y,indexing='ij'); patch(np.stack([np.clip(x*PX+U,-AW,AW),Y_,np.repeat(Z[:,None],len(Y),1)],-1),np.stack([Y_,U],-1),STONE,toward=tw(0,0,-1.),ju=.5,jv=.28)
for s in (-1,1): X,Z=np.meshgrid(lin(L,LY,.15),lin(0,ZL,.15),indexing='ij'); patch(np.stack([0*X+s*AW,X,Z],-1),np.stack([-s*X,-Z],-1),STONE,toward=tw(-s,0,0),ju=.62,jv=.31)
for s in (-1,1): deck(*sorted((s*(NW+WT),s*AW)),0,LY,ZL+.02,STONE,.4,-1.)
# pillars: eight shafts in a bundle, a turned foot, a plain bell where the leaves will be
FL=lambda A:(np.abs(np.cos(4*A))**.55)
def pillar(x,y,foot=True):
    z=np.r_[lin(.52,ZA-.52,.10)]; th=np.linspace(0,2*pi,int(144/min(K,1.5))+1); Z,A=np.meshgrid(z,th,indexing='ij'); R=.212+.050*FL(A)+.012*np.cos(4*A)**16; patch(np.stack([x+R*np.cos(A),y+R*np.sin(A),Z],-1),np.stack([A*.25,-Z],-1),SMOOTH,toward=lambda Q:(Q-np.array([x,y,0]))*np.array([1.,1,0]),seed=(1,2))
    lathe([(0,0),(0,.44),(.02,.45),(.20,.45),(.215,.43),(.235,.40),(.255,.385),(.28,.395),(.30,.385),(.33,.345),(.37,.325),(.40,.330),(.42,.315),(.47,.285),(.53,.268)],x,y,n=8 if False else 64,mat=SMOOTH,step=.03); z0=ZA-.53
    lathe([(z0,.262),(z0+.012,.290),(z0+.035,.300),(z0+.055,.290),(z0+.065,.268),(z0+.14,.272),(z0+.25,.300),(z0+.33,.345),(z0+.375,.390),(z0+.385,.42),(z0+.41,.43),(z0+.43,.415),(z0+.44,.435),(z0+.50,.445),(z0+.53,.42),(z0+.53,0)],x,y,n=64,mat=SMOOTH,step=.03)
for s in (-1,1):
    for i in range(NB+1): pillar(s*PX,i*BAY if i<NB else AY)
pillar(0,AY)
for s in (-1,1): rbox((s*PX,(10.63+AY+.36)/2,ZA-.06),(.74,AY+.36-10.63,.16),.025,.06*K,SMOOTH)      # the last arch stands a little beside its pillar
for x in (-PX,0,PX): rbox((x,AY,(ZA+ZS)/2-.02),(WT+(.05 if x else -.02),WT+.05,ZS-ZA+.10),.03,.09*K,STONE,ju=.62,jv=.31)
# two hundred and thirteen cubes hang from the ribs, each with a pattern like sand on a plate that rings
CO=[((x*PX+q*.15,L+WT+.13+.165*i,2.745),(q,0,0)) for x in (1,0,-1) for q in (1,-1) for i in range(16)]+[((s*(NW+WT+.10+.165*i),y+q*.15,2.655),(0,q,0)) for y in (L,L-BAY,L-2*BAY) for s in (1,-1) for q in (1,-1) for i in range(11)]
CO,CN=(np.array(q,'f8') for q in zip(*CO[:213])); a,b=np.meshgrid(*[np.linspace(-1,1,3)]*2,indexing='ij'); o=0*a+1
for q,n in (((a,b,o),(0,0,1.)),((a,-o,-b),(0,-1.,0)),((o,b,-a),(1.,0,0)),((-o,b,a),(-1.,0,0))): stamp(grid(np.stack(q,-1)/2,np.stack([a,b],-1),n),CO,frames(CN,(0,0,1.)),.115,CUBE,img=1,tag=10*np.arange(213),cell=.05)
# what the masons cut: this part goes into rosslyn.py once it works
# ==== lights: the moon and the sun, far away
SUNL=np.array([15.,11.,6.6]); MOONL=np.array([2.6,3.9,6.6]); WB=np.array([.885,1.,1.5])
def far(d,r,rgb,g): d=np.array(d)/np.linalg.norm(d); LAMPS.append([*d,r,*(np.array(rgb)/WB),3,g])
far((.60,-.16,.785),.0075,MOONL,2); far((-.737,-.192,.648),.0060,SUNL,3)
for q in LAMPS:
    if q[7]>=4: q[4:7]=list(np.array(q[4:7])/WB)
# ==== outside: a wall, a path, a lantern, a door
YO,YD,HD,RD,ZD=-.90,-.62,.80,1.22,1.95; oa=lambda U,Z,D:np.stack([U,YO-D,Z],-1); H,R=grown(HD,RD,.42)
above(oa,H,R,ZD,5.6,OUTER,(0,-1.,0),ju=.74,jv=.33,seed=(1,0)); [sheet(oa,*sorted((q*H,q*4.6)),0,5.6,OUTER,(0,-1.,0),ju=.74,jv=.33,seed=(1,0)) for q in (-1,1)]
mould(oa,HD,RD,ZD,[(.46,0),(.455,.07),(.42,.10),(.39,.09),(.365,.05),(.35,.0),(.33,-.03),(.30,-.02),(.275,-.05),(.255,-.10),(.225,-.09),(.20,-.055),(.17,-.07),(.155,-.12),(.13,-.17),(.10,-.155),(.075,-.12),(.05,-.14),(.03,-.20),(0,-.24),(0,-.90)],OUTER,lambda Q:np.array([0,YO-.35,1.7])-Q,z0=0,seed=(2,2),cell=.09)
deck(-4.6,4.6,-7,YD+.02,0,FLAG,.09,seed=(0,0),stride=300); deck(-HD,HD,YD,0,.0,FLOOR,.07,seed=(0,0)); 
wa=lambda U,Z,D:np.stack([U,D,Z],-1); above(wa,HD,RD,ZD,top,STONE,(0,1.,0),ju=.62,jv=.31); [under(wa,*sorted((q*HD,q*NW)),0,lambda u:np.maximum(top(u),ZV),STONE,(0,1.,0),ju=.62,jv=.31) for q in (-1,1)]; [sheet(wa,*sorted((q*(NW+WT),q*AW)),0,ZL,STONE,(0,1.,0),ju=.62,jv=.31) for q in (-1,1)]
LX,LYY,LZ=-1.45,YO-.62,2.30
with put((LX,LYY,LZ)):
    for z,r in ((-.17,.095),(.13,.10)): lathe([(z,0),(z,r),(z+.018,r),(z+.022,r*.8),(z+.022,0)],0,0,n=24,mat=IRON,step=.02,cell=.03)
    lathe([(.15,.10),(.20,.055),(.24,.030),(.25,.0)],0,0,n=24,mat=IRON,step=.02,cell=.03); [rbox((.082*np.cos(a),.082*np.sin(a),-.01),(.012,.012,.29),.002,.2,IRON,rot=a,cell=.03) for a in np.arange(6)*pi/3]
    lathe([(-.145,.066),(-.05,.070),(.12,.066)],0,0,n=24,step=.03,cell=.03,**glow((1,1,1),2)); tube(np.stack([0*np.linspace(0,1,12),.62*np.linspace(0,1,12),.25+.10*np.sin(np.linspace(0,1,12)*pi)],-1),.011,IRON,8)
lamp((LX,LYY,LZ-.01),.062,np.array([250.,132.,50.])/WB,0); [LAMPS.append([x,-7.2,z,2.4,*(np.array([.42,.42,.42])/WB),7,1]) for x in (-2.4,2.4) for z in (2.4,7.2)]
# ==== things that move by themselves
part(3,0,(-HD+.02,YD+.03,0),1); DS=dict(cell=.05)              # the door
da=lambda U,Z,D:np.stack([U,YD-D,Z],-1); u=side(HD-.006,33); hi=ZD+over(u,HD-.006,RD-.006); F=np.linspace(0,1,40); U_,F_=np.meshgrid(u,F,indexing='ij'); Z=.012+(hi-.012)[:,None]*F_
for d,o in ((0.,-1.),(-.06,1.)): patch(da(U_,Z,0*U_+d),np.stack([U_,-Z],-1),DOOR,toward=tw(0,o,0),seed=(1,1),**DS)
mould(da,HD-.006,RD-.006,ZD,[(0,0),(0,-.06)],DOOR,lambda Q:Q-np.array([0,YD,1.6]),z0=.012,**DS)
def strap(z):                                              # a long iron hinge that splits into two curls
    a=lin(-HD+.01,.36,.05); w=.030-.010*(a+HD)/(HD+.36); P=np.stack([np.stack([a,0*a+YD-.012,z+w*q],-1) for q in (-1,-.7,0,.7,1)],1); P[:,[0,4],1]=YD-.001; patch(P,np.stack([np.repeat(a[:,None],5,1),np.repeat([[-.03,-.02,0,.02,.03]],len(a),0)],-1),IRON,toward=tw(0,-1.,0),**DS)
    for q in (-1,1): t=np.linspace(0,1,36); b=t*pi*1.55; r=.085*(1-.45*t); tube(np.stack([.36+r*np.sin(b)*1.1,0*t+YD-.010,z+q*(.085-r*np.cos(b))],-1),.0095*(1-.4*t),IRON,8,**DS)
    for x in np.arange(-.70,.36,.21): ball((x,YD-.012,z),.0125,IRON,12,**DS)
for z in (.52,2.14): strap(z)
for x in np.arange(-3.5,4)*.178:
    for z in (.20,.84,1.16,2.44): (abs(x)<HD-.05 and z<ZD+over(np.array(x),HD,RD)-.08) and ball((x,YD-.002,z),.017,IRON,12,sq=1.,**DS)
a=np.linspace(0,2*pi,41); tube(np.stack([.56+.062*np.sin(a),0*a+YD-.030,1.12-.062+.062*np.cos(a)],-1),.0085,IRON,9,**DS); lathe_=lambda c,r:ball(c,r,IRON,18,**DS); lathe_((.56,YD-.010,1.13),.026)
def enamel(z1,v0):                                         # a plate, bulging a little, with four screws
    X,Z=np.meshgrid(np.linspace(-.43,.43,44),np.linspace(0,.27,15),indexing='ij'); e=np.minimum(np.minimum(X+.43,.43-X),np.minimum(Z,.27-Z)); D=.013+.012*np.minimum(e/.03,1)**.5+.006*np.cos(X/.43*pi/2)*np.cos((Z/.27-.5)*pi); patch(np.stack([X,YD-D,z1-Z],-1),np.stack([X+.43,Z+v0],-1),ENAMEL,toward=tw(0,-1.,0),cell=.04)
    patch(np.stack([X[:,::14],0*X[:,::14]+YD-.010,z1-Z[:,::14]],-1),np.stack([X[:,::14]+.43,0*Z[:,::14]+v0+.002],-1),IRON,toward=tw(0,1.,0),cell=.04)
    for sx in (-1,1):
        for z in (.031,.239): ball((sx*.399,YD-.024,z1-z),.0095,STEEL,12,sq=1.,cell=.02)
enamel(1.665,.27)
part(2,1,(-.399,YD-.02,1.95-.031),2); enamel(1.95,0.)         # and the one that says no
part(2,2,(0,0,0),5); MS=1.3                                  # the mallet, on its own z axis: the grip below, the head above
lathe([(z*MS,r*MS) for z,r in [(-.215,0),(-.213,.012),(-.205,.0165),(-.17,.0175),(-.10,.0155),(-.02,.0145),(0,.017),(.004,.040),(.012,.047),(.06,.0565),(.125,.0665),(.160,.0675),(.172,.063),(.178,.052),(.180,0)]],0,0,n=64,mat=WOOD,step=.008,cell=.02)
th=np.linspace(-.78,.78,40); z=np.linspace(.035,.150,24); T_,Z=np.meshgrid(th,z,indexing='ij'); r=np.interp(Z,[0,.012,.06,.125,.160,.172],[.017,.047,.0565,.0665,.0675,.063])*MS+.0004; patch(np.stack([r*np.cos(T_),r*np.sin(T_),Z*MS],-1),np.stack([T_*.0733,.0925-Z],-1),WOOD,toward=lambda Q:Q*np.array([1.,1,0]),cell=.02,img=1)
part(2,2,(0,0,0),6)                                         # the chisel: its point is where the stone is
lathe([(z*MS,r*MS) for z,r in [(0,.0135),(.004,.0125),(.05,.0095),(.075,.0085),(.20,.0085),(.215,.0120),(.228,.0135),(.234,.0105),(.236,0)]],0,0,n=8,mat=STEEL,step=.012,cell=.02)
# ==== leaves everywhere
part(2,1)
LF=leaf(.55,3.2,14,7,.16); LF2=leaf(.75,2.6,12,7,.16)
def along(at,h,rise,o,d,size,gap,n,z0,mesh=LF,tip=1.,face=1.):          # leaves over an arch, pointing away from the opening (tip 1) or into it (-1)
    c,r=arc(h,rise); m=max(2,int((r+o)*np.arccos(c/(r+o))/gap)); O=[];U=[]; zs=z0
    for sd in (-1,1):
        f=(np.arange(m)+.5)/m*np.arccos(c/(r+o)); u=sd*(-c+(r+o)*np.cos(f)); z=zs+(r+o)*np.sin(f); e=1e-3; P=at(u,z,0*u+d); O.append(P); U.append((at(u+tip*sd*np.cos(f)*e,z+tip*np.sin(f)*e,0*u+d)-P)/e)
    O=np.concatenate(O);U=np.concatenate(U); stamp(mesh,O,frames(np.broadcast_to(n,O.shape),U),size*(.92+.16*rng.random(len(O))),LEAF,cell=.55)
def row(p0,p1,n,up,size,gap,mesh=LF): p0,p1=np.array(p0,'f8'),np.array(p1,'f8'); m=int(np.linalg.norm(p1-p0)/gap); f=((np.arange(m)+.5)/m)[:,None]; stamp(mesh,p0+(p1-p0)*f,frames(np.tile(n,(m,1)),up),size*(.92+.16*rng.random(m)),LEAF,cell=.55)
def crown(x,y,z,r,size,m,ph=0.,tilt=.35): a=(np.arange(m)+ph)/m*2*pi; n=np.stack([np.cos(a),np.sin(a),0*a-tilt*.6],-1); stamp(LF,np.stack([x+r*np.cos(a),y+r*np.sin(a),0*a+z],-1),frames(n,np.stack([tilt*np.cos(a),tilt*np.sin(a),0*a+1],-1)),size,LEAF,cell=.55)
for x,y in [(s*PX,i*BAY) for s in (-1,1) for i in range(1,NB)]+[(-PX,AY),(0,AY),(PX,AY)]: z0=ZA-.53; crown(x,y,z0+.075,.268,.185,16); crown(x,y,z0+.225,.300,.180,16,.5,.55)
for s in (-1,1):
    out=np.array([-s,0,0.])
    for i in range(NB): at=bay(s,i); along(at,HA,RA,.215,.015,.150,.125,out,ZA); along(at,HW,RW,.185,.012,.115,.105,out,ZWS)
    for y0,y1 in [(0,L)]: row((s*NW-.02*s,y0,ZS-.09),(s*NW-.02*s,y1,ZS-.09),out,(0,0,-1.),.17,.135,LF2); row((s*NW-.02*s,y0,ZV-.17),(s*NW-.02*s,y1,ZV-.17),out,(0,0,-1.),.19,.155,LF2)
for i in range(NB+1):
    for q in (-1,1):
        if 0<=i*BAY+q*.1<=L: along(lambda U,Z,D,i=i,q=q:np.stack([U,i*BAY+q*(.095+0*D)+0*U,Z],-1),NW,RV,-.10,0,.165,.135,np.array([0,q*1.,0]),ZV,LF,-1.)
row((-NW,L-.02,ZS-.09),(NW,L-.02,ZS-.09),(0,-1.,0),(0,0,-1.),.17,.135,LF2); along(e1,HG,RG,.185,.012,.17,.14,np.array([0,-1.,0]),ZGS)
for s in (-1,1): along(lambda U,Z,D,s=s:np.stack([s*PX/2+U,L-D,Z],-1),HE,RE,.215,.015,.155,.125,np.array([0,-1.,0]),ZA)
# ==== the vault: thirteen rows a side, five to a bay, six hundred and fifty flowers. Each one is a piece of its own
NA,NY,PU,PY,Y0=13,5,RR*AM/13,.36,.20; KIND=[0,3,1,2,4];      # in the order of the real ceiling, from the west: stars, lilies, roses, leaves among flowers, flowers
FLW=[bloom(k,max(5,int(9/K)),int(60/K**.5)) for k in range(5)]
for i in range(NB):
    for s in (-1,1):
        for q in range(NA):
            for j in range(NY): a=(q+.5)*PU/RR; n=np.array([-s*np.cos(a),0,-np.sin(a)]); c=np.array([s*(-C+RR*np.cos(a)),i*BAY+Y0+(j+.5)*PY,ZV+RR*np.sin(a)]); part(2,1,c,3); k=4 if i==3 and (q+j)%2 else KIND[i]; w=rng.random()*2*pi; e=np.cross([0,1.,0],n); e/=np.linalg.norm(e); f=np.cross(n,e); stamp(FLW[k],[c],np.stack([e*np.cos(w)+f*np.sin(w),f*np.cos(w)-e*np.sin(w),n],-1),(.158,.166,.165,.160,.152)[k]*(.95+.1*rng.random()),BLOOM,cell=.5)
# ==== chips: what the masons sweep up
OC=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1.]]); OT=np.array([[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]])
for i in range(NB):
    for h in (0,1):
        part(2,0,((h-.5)*.2,(i+.5)*BAY,ZV),4); m=int(320/K); a=rng.random(m)*AM; s=np.sign(rng.random(m)-.5); c=np.stack([s*(-C+(RR-.05)*np.cos(a)),i*BAY+rng.random(m)*BAY,ZV+(RR-.05)*np.sin(a)],-1); c[:,0]=np.where((np.abs(c[:,0])<.8)&(i in (1,2)),c[:,0]*.5+np.sign(c[:,0])*.8,c[:,0]); sz=.012+.055*rng.random(m)**2.4; q=OC[None]*(.5+rng.random((m,6,1)))*sz[:,None,None]*np.array([1.,.8,.4]); w=rng.random((m,3))*6.28
        R=np.stack([np.linalg.qr(rng.normal(size=(3,3)))[0] for _ in range(m)]); P=np.einsum('mij,mvj->mvi',R,q)+c[:,None]; F_=P[:,OT]; n=np.cross(F_[:,:,1]-F_[:,:,0],F_[:,:,2]-F_[:,:,0]); n/=np.linalg.norm(n,axis=-1,keepdims=True); o=(n*(F_.mean(2)-c[:,None])).sum(-1)<0; n[o]*=-1; add(F_,np.repeat(n[:,:,None],3,2),np.tile([[0,0],[.02,0],[0,.02]],(m*8,1)),np.arange(m*24).reshape(-1,3),CHIP,cell=.03)
# ==== the pillar the apprentice carved: four vines from the foot to the leaves
part(2,1); SV=.0; VT=.82; VZ0,VZ1=.50,2.10; VR=.262
def climb(f,j): return np.stack([PX+0*f,AY+0*f,VZ0+(VZ1-VZ0)*f],-1),(-2.18-.55+j*pi/2+VT*2*pi*f)
def on(f,j,r,dz=0.): c,a=climb(f,j); return c+np.stack([r*np.cos(a),r*np.sin(a),0*f+dz],-1),np.stack([np.cos(a),np.sin(a),0*a],-1),np.stack([-np.sin(a),np.cos(a),0*a],-1)
LEN=np.hypot(VT*2*pi*VR,VZ1-VZ0); VL=leaf(.62,2.6,int(24/K**.5),9,.13); m=int(38/K**.5)
for j in range(4):
    f=np.linspace(0,1,int(150/K)); h=np.array([VT*2*pi*VR,VZ1-VZ0])/LEN
    for w,r0,rr in ((0,.024,.030),(1,.013,.026),(-1,.013,.026)):
        p,n,e=on(f,j,VR+rr); side_=e*(-h[1])+np.array([0,0,h[0]]); q=w*.052*np.sin(f*2*pi*7); tube(p+side_*q[:,None]+n*(.022*np.cos(f*2*pi*7)*abs(w))[:,None],r0*(1-.25*f),VINE,9,cell=.03,seed=(LEN if w==0 else 0,0)) if w==0 else None
        if w:
            C_=p+side_*q[:,None]+n*(.024*np.cos(f*2*pi*7)*w)[:,None]; l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C_,axis=0),axis=1))][-1]; tube(C_,r0*(1-.2*f),VINE,8,cell=.03,seed=(l,0))
    i=np.arange(m); f=(i+.5)/m; p,n,e=on(f,j,VR+.030); al=e*h[0]+np.array([0,0,h[1]]); sd=e*(-h[1])+np.array([0,0,h[0]]); q=np.where(i%2==0,1.,-1.)[:,None]; stamp(VL,p+sd*q*.012,frames(n+al*.10,al*.60+sd*q*.85),.150*(.9+.2*rng.random(m)),VINE,cell=.5,img=1,seed=(m,0),tag=10*i)
# eight dragons lie around its foot, as they do in the real one, and chew on the vines
FT=lambda z:np.interp(z,[.20,.28,.30,.33,.37,.40,.42,.47,.53],[.44,.395,.385,.345,.325,.330,.315,.285,.268])
for q in range(8):
    a0=-2.73+q*pi/4; s=np.linspace(0,1,int(64/K**.5)); r=.031*(1-s)**.55*(.62+.38*np.clip(s*7,0,1))+.004; a=a0-.10*np.exp(-s*9)+.86*s; z=.485-.15*np.clip(s*2.2,0,1)**.8+.045*np.sin(s*2*pi*1.35)*np.clip(s*3,0,1)+.03*s; R=FT(z)+r*.72; C_=np.stack([PX+R*np.cos(a),AY+R*np.sin(a),z],-1); tube(C_,r,VINE,10,cell=.03,seed=(3.2,0))
    up=np.array([0,0,1.]); o=np.array([np.cos(a[0]),np.sin(a[0]),0]); e=np.array([-np.sin(a[0]),np.cos(a[0]),0]); h=C_[0]+o*.012+up*.012; f=np.linspace(0,1,12); v=-e*.55+up*.55+o*.45; v/=np.linalg.norm(v)      # the head: a skull, two jaws, two ears
    ball(h,.031,VINE,16,cell=.03,seed=(9.,0)); [tube(h+v*(.074*f)[:,None]+(up*w+o*.004)*(.016*f)[:,None],(.0235 if w>0 else .016)*(1-.62*f)+.001,VINE,9,cell=.03,seed=(9.,0)) for w in (1.1,-1.2)]
    stamp(LF2,[h+e*.012+up*.02,h+o*.022+e*.008+up*.012],frames([o+up*.3,o+up*.5],[up*.8+e*.9,up*.5+e*.7+o*.8]),.062,VINE,cell=.5,img=1,seed=(60.,0),tag=[0,10]); i=len(s)//4; stamp(VL,[C_[i]+o*.008],frames([np.array([np.cos(a[i]),np.sin(a[i]),.25])],[up*.95+np.array([-np.sin(a[i]),np.cos(a[i]),0])*.55]),.135,VINE,cell=.5,img=1,seed=(60.,0),tag=[0])      # and a wing
save(GLOW)
