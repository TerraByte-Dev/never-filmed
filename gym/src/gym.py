# gym.py: the two rooms. A gym, a sheet of glass, and an Egyptian hall behind it. Nothing is scanned or filmed.
from jackal import *
RUBBER,OAK,WALL,STEEL,PLATE,IRON,GLASS,GLOW,SIGN,PAD,HEXD,BLACK,SAND,FRIEZE,SHAFT,SKY,GOLD,JET,COLLAR,WIG,SLAB,BRONZE,PLUME=range(23)
GX,GL,GH=2.75,7.4,3.30; MX,M0,M1=2.35,.10,2.42           # the gym: half width, length, height. The mirror: half width, bottom, top
YB,K1,K2,YC,ZB=-1.55,1.15,2.2,13.2,.30; REST=SH[2]+L2     # the bar, the lifter (1.15 times a man), the statue (2.2 times), its base
HX,HL,HH=5.2,15.,6.7                                      # the hall: half width, length, height
LED=np.array([1.08,1.,.70]); FIRE=np.array([1.,.55,.23]); SUN=np.array([1.,.76,.45]); AX=1.55
def glow(c,g): return dict(mat=GLOW,rgb=tuple(c),img=g)
def deck(x0,x1,y0,y1,z,mat,step=.05,up=1.,**k): X,Y=np.meshgrid(lin(x0,x1,step),lin(y0,y1,step),indexing='ij'); patch(np.stack([X,Y,0*X+z],-1),np.stack([X,-Y],-1),mat,toward=tw(0,0,up),**k)
def wall(ax,c,a0,a1,z0,z1,mat,face,step=.05,uv=None,**k):      # an upright sheet: ax 0 stands at x=c and runs along y, ax 1 stands at y=c and runs along x
    A,Z=np.meshgrid(lin(a0,a1,step),lin(z0,z1,step),indexing='ij'); C=0*A+c; s=(face if ax==0 else -face); patch(np.stack([C,A,Z] if ax==0 else [A,C,Z],-1),uv(A,Z) if uv else np.stack([s*A,-Z],-1),mat,toward=tw(face,0,0) if ax==0 else tw(0,face,0),**k)
def pipe(a,b,r,mat,n=24,step=.06,**k): a,b=np.array(a,'f8'),np.array(b,'f8'); t=lin(0,1,step/np.linalg.norm(b-a))[:,None]; tube(a+(b-a)*t,r,mat,n+1,**k)
def cyl(z0,z1,r,mat,n=48,b=.004,step=.05,r0=0.,**k): lathe([(z0,r0),(z0,r-b),(z0+b*.3,r-b*.3),(z0+b,r),(z1-b,r),(z1-b*.3,r-b*.3),(z1,r-b),(z1,r0)],0,0,n=n,mat=mat,step=step,**k)   # a turned piece on the z axis
def prism(z0,z1,R,mat,n=6,**k):                           # flat sides, for the heads of a dumbbell
    b=R*.16
    for i in range(n): a=np.array([i,i+1])*2*pi/n; c=np.stack([np.cos(a),np.sin(a)],-1); m=c.mean(0); m/=np.linalg.norm(m); Z=lin(z0+b,z1-b,.05); P=np.stack([np.concatenate([np.repeat((c[j]*R)[None],len(Z),0),Z[:,None]],1) for j in (0,1)],1); patch(P,np.stack([P[...,0]+P[...,1],-P[...,2]],-1),mat,toward=tw(*m,0),cell=.03,**k); [patch(np.stack([np.concatenate([c*R,[[z],[z]]],1),np.concatenate([c*(R-b),[[z+s*b],[z+s*b]]],1)],0),np.zeros((2,2,2)),mat,toward=tw(*(m*.7),s*.7),cell=.03,**k) for z,s in ((z0+b,-1),(z1-b,1))]
    a=np.linspace(0,2*pi,n+1); q=np.linspace(0,1,3); Q,A=np.meshgrid(q,a,indexing='ij')
    for z,s in ((z0,-1),(z1,1)): X,Y=Q*(R-b)*np.cos(A),Q*(R-b)*np.sin(A); patch(np.stack([X,Y,0*X+z],-1),np.stack([X,Y],-1),mat,toward=tw(0,0,s),cell=.03,**k)
def plate(w=.066,R=.225,white=False,**k):                 # forty-five pounds, on the z axis
    sd=(0.,1. if white else 0.); q,A=np.meshgrid(np.r_[np.linspace(.026,.056,5),.060,np.linspace(.064,.186,16),.190,np.linspace(.194,R-.006,5),R-.002],np.linspace(0,2*pi,97),indexing='ij'); d=np.interp(q,[.056,.062,.186,.193],[0,.010,.010,0])+np.interp(q,[R-.006,R-.002],[0,.0025])
    for s in (-1,1): X,Y=q*np.cos(A),q*np.sin(A); patch(np.stack([X,Y,s*(w/2-d)],-1),np.stack([X*s,-Y],-1),PLATE,toward=tw(0,0,s),img=1,seed=sd,cell=.022,**k)
    lathe([(-w/2+.0025,R-.002),(-w/2+.007,R),(w/2-.007,R),(w/2-.0025,R-.002)],0,0,n=96,mat=PLATE,step=.02,cell=.03,**k); lathe([(-w/2-.002,.026),(-w/2-.002,.040),(-w/2+.002,.042)],0,0,n=40,mat=STEEL,step=.01,cell=.03,**k); lathe([(w/2-.002,.042),(w/2+.002,.040),(w/2+.002,.026)],0,0,n=40,mat=STEEL,step=.01,cell=.03,**k)
def bell(k=1.,mat=IRON):                                  # a kettlebell
    ball((0,0,.105*k),.105*k,mat,36,.97); a=np.linspace(-.18*pi,1.18*pi,40); tube(np.stack([.062*k*np.cos(a)*(1+.14*np.sin(a)),0*a,(.205+.070*np.sin(a))*k],-1),.0165*k,STEEL,14)
def dumbbell(R,l): prism(-l/2-.13*R/.08,-l/2,R,HEXD); prism(l/2,l/2+.13*R/.08,R,HEXD); tube(np.stack([0*np.linspace(0,1,9),0*np.linspace(0,1,9),np.linspace(-l/2,l/2,9)],-1),.0165+.003*np.sin(np.linspace(0,pi,9)),STEEL,14,img=1)
# ==== the gym
deck(-GX,GX,-GL,.0,0,RUBBER,seed=(0,0),stride=300)
rbox((0,YB,.011),(1.30,2.5,.026),.004,.05*K,OAK,seed=(0,0),stride=300)
for s in (-1,1): rbox((s*1.02,YB,.012),(.735,2.5,.028),.004,.05*K,RUBBER,seed=(0,0),stride=300)
for s in (-1,1): wall(0,s*GX,-GL,0,0,GH,WALL,-s,seed=(0,s)); rbox((s*(GX-.012),-GL/2,.06),(.024,GL,.12),.004,.2,BLACK)
wall(1,-GL,-GX,GX,0,GH,WALL,1.,seed=(0,3)); wall(1,0,-GX,GX,0,M0,WALL,-1.); wall(1,0,-GX,-MX,M0,M1,WALL,-1.); wall(1,0,MX,GX,M0,M1,WALL,-1.); wall(1,0,-GX,GX,M1,M1+.05,WALL,-1.)
wall(1,0,-MX,MX,M1+.05,M1+.85,SIGN,-1.,uv=lambda A,Z:np.stack([A+1.90,M1+.78-Z],-1),seed=(0,4),cell=.08); wall(1,0,-GX,-MX,M1+.05,GH,WALL,-1.); wall(1,0,MX,GX,M1+.05,GH,WALL,-1.); wall(1,0,-MX,MX,M1+.85,GH,WALL,-1.)
deck(-GX,GX,-GL,0,GH,BLACK,.08,-1.)
for x,z in ((-MX-.008,0),(MX+.008,0)): rbox((x,-.006,(M0+M1)/2),(.016,.022,M1-M0+.03),.003,.2,STEEL,cell=.03)
for z in (M0-.008,M1+.008): rbox((0,-.006,z),(2*MX+.03,.022,.016),.003,.2,STEEL,cell=.03)
for s in (-1,1):                                          # ducts under the black ceiling
    tube(np.stack([0*lin(-GL,0,.08)+s*2.15,lin(-GL,0,.08),0*lin(-GL,0,.08)+GH-.27],-1),.19,BLACK,33)
    for y in np.arange(-6.8,-.2,1.1): tube(np.stack([s*2.15+.197*np.cos(np.linspace(0,2*pi,41)),0*np.linspace(0,1,41)+y,GH-.27+.197*np.sin(np.linspace(0,2*pi,41))],-1),.008,IRON,7)
E={}; a6=.60                                              # honeycomb of light
for ci,cx in enumerate((-1.5*a6,0,1.5*a6)):
    for j in range(6 if ci==1 else 5):
        cy=-.95-j*a6*3**.5-(0 if ci==1 else a6*3**.5/2); p=[(cx+a6*np.cos(q*pi/3),cy+a6*np.sin(q*pi/3)) for q in range(6)]
        for q in range(6): A,B=p[q],p[(q+1)%6]; E[tuple(sorted([(round(A[0],3)+0.,round(A[1],3)+0.),(round(B[0],3)+0.,round(B[1],3)+0.)]))]=1
for A,B in E: A,B=np.array(A),np.array(B); c=(A+B)/2; d=B-A; r=np.arctan2(d[1],d[0]); rbox((*c,GH-.155),(np.linalg.norm(d)-.05,.036,.022),.008,.12,rot=r,**glow(15*LED,0)); rbox((*c,GH-.137),(np.linalg.norm(d)-.01,.050,.018),.004,.3,BLACK,rot=r); lamp((*c,GH-.172),.055,95*LED,0,.10)
for A in {tuple(np.round(p,2)) for e in E for p in e}: pipe((*A,GH-.13),(*A,GH),.004,IRON,6,.2)
# the wall with the dumbbells, light ones first
for z,x in ((.42,-2.40),(.86,-2.50)):
    for dx in (-.13,.13): rbox((x+dx,-3.55,z),(.045,4.3,.03),.006,.2,IRON)
for i in range(11):
    for z,x,g in ((.42,-2.40,.012),(.86,-2.50,0)):
        R=.050+.0036*i+g
        with put((x,-1.62-i*.385,z+.015+R*.87),y=pi/2): dumbbell(R,.13)
        with put((x,-1.62-i*.385-.17,z+.015+R*.87),y=pi/2): dumbbell(R,.13)
for y in (-1.45,-3.55,-5.65): rbox((-2.60,y,.48),(.06,.06,.96),.008,.2,IRON); rbox((-2.45,y,.035),(.50,.06,.07),.008,.2,IRON); rbox((-2.47,y,.39),(.34,.05,.05),.006,.2,IRON); rbox((-2.52,y,.83),(.30,.05,.05),.006,.2,IRON)
# a rack, a bench, plates on pegs
for x in (1.42,2.42):
    for y in (-5.05,-3.85): rbox((x,y,1.22),(.075,.075,2.44),.006,.12*K,IRON); [rbox((x,y-.0385,z),(.018,.004,.018),.001,.5,STEEL) for z in np.arange(.4,2.3,.12)]
    rbox((x,-4.45,2.40),(.075,1.2,.075),.006,.2,IRON); rbox((x,-4.45,.04),(.075,1.35,.08),.006,.2,IRON)
for y in (-5.05,-3.85): rbox((1.92,y,2.40),(1.0,.075,.075),.006,.2,IRON)
pipe((1.42,-3.85,2.28),(2.42,-3.85,2.28),.016,STEEL,16)
for z in (.55,1.12,1.69):
    for y in (-5.05,-3.85):
        with put((2.46,y,z),y=pi/2): cyl(0,.24,.025,STEEL,20)
        for j in range(2 if z<1.5 else 1):
            with put((2.53+j*.07,y,z),y=-pi/2,z=0.): plate(white=j==1 or z>1)
rbox((1.93,-4.42,.44),(.29,1.18,.075),.03,.05*K,PAD,cell=.04); rbox((1.93,-4.42,.385),(.10,1.10,.05),.006,.2,IRON)
for y in (-4.92,-3.95): rbox((1.93,y,.19),(.06,.06,.38),.006,.2,IRON); rbox((1.93,y,.025),(.46,.07,.05),.006,.2,IRON)
for x,k,m in ((1.58,1.,IRON),(1.86,1.08,HEXD),(2.16,1.18,IRON)):
    with put((x,-.33,0),z=.3*x,k=k): bell(1.,m)
for x,l,wt in ((-1.72,.17,False),(-2.02,.13,True)):        # two plates leaning on the wall, so you can read them
    with put((x,-.23,.224),x=pi/2-l): plate(white=wt)
rbox((2.735,-6.5,1.05),(.03,.95,2.1),.004,.12,BLACK); rbox((2.70,-6.5,2.30),(.03,.42,.16),.004,.2,**glow((.10,2.0,.34),0))
tube(np.stack([2.68+0*np.linspace(0,1,5),-6.12+0*np.linspace(0,1,5),np.linspace(.96,1.12,5)],-1),.010,STEEL,8)
with put((1.28,-2.62,.026)): lathe([(0,0),(0,.036),(.004,.038),(.19,.038),(.205,.030),(.215,.020),(.245,.020),(.247,0)],0,0,n=28,mat=STEEL,step=.02,cell=.02)       # somebody left a bottle
with put((1.62,-.95,.026)): lathe([(0,0),(0,.165),(.012,.170),(.022,.12),(.040,.024),(.70,.020),(.72,.05),(.76,.12),(.83,.185),(.845,.190),(.848,.180),(.79,.12)],0,0,n=48,mat=IRON,step=.03,cell=.04); q,A=np.meshgrid(np.linspace(0,1,10),np.linspace(0,2*pi,33),indexing='ij'); patch(np.stack([.172*q*np.cos(A),.172*q*np.sin(A),.822+.018*np.cos(A*3+q*4)*q*(1-q)*4+.015*(1-q)],-1),np.stack([q*np.cos(A),q*np.sin(A)],-1),PLUME,toward=tw(0,0,1.))     # chalk
# ==== the hall
FZ=lambda s,z1:(lambda A,Z:np.stack([s*A,z1-Z],-1))
deck(-HX,HX,0,HL,0,SLAB,.055,seed=(0,0),stride=300)
for s in (-1,1): wall(0,s*HX,0,HL,0,.5,SAND,-s,ju=.9,jv=.25); wall(0,s*HX,0,HL,.5,4.1,FRIEZE,-s,uv=FZ(-s,4.1)); wall(0,s*HX,0,HL,4.1,HH,SAND,-s,.08,ju=1.1,jv=.52)
wall(1,HL,-HX,HX,0,.5,SAND,-1.,ju=.9,jv=.25); wall(1,HL,-HX,HX,.5,4.1,FRIEZE,-1.,uv=lambda A,Z:np.stack([A+.75+3.,4.1-Z],-1)); wall(1,HL,-HX,HX,4.1,HH,SAND,-1.,ju=1.1,jv=.52)
wall(1,.12,-HX,HX,M1,HH,SAND,1.,.08,ju=1.1,jv=.52); wall(1,.12,-HX,-MX,0,M1,SAND,1.,.08,ju=1.1,jv=.52); wall(1,.12,MX,HX,0,M1,SAND,1.,.08,ju=1.1,jv=.52)
for s in (-1,1): wall(0,s*MX,.0,.12,0,M1,SAND,-s,.04)
deck(-MX,MX,0,.12,M1,SAND,.04,-1.); deck(-HX,HX,0,HL,HH,SKY,.055,-1.,seed=(0,0))
CR,CZ=.55,4.15
def column(x,y):
    rbox((x,y,.05),(1.62,1.62,.10),.012,.08*K,SAND); lathe([(.10,.0),(.10,.70),(.12,.73),(.26,.73),(.30,.70),(.30,.5)],x,y,n=64,mat=SAND,step=.05)
    z=np.linspace(.29,CZ+.31,90); r=CR*np.interp(z,[.29,.55,1.0,3.9,4.5],[.90,.99,1.0,.92,.88]); th=np.linspace(0,2*pi,int(120/K)+1); Z,A=np.meshgrid(z,th,indexing='ij'); R=np.repeat(r[:,None],len(th),1); patch(np.stack([x+R*np.sin(A),y-R*np.cos(A),Z],-1),np.stack([A*CR,CZ+.31-Z],-1),SHAFT,toward=lambda Q:Q*np.array([1.,1,0])-np.array([x,y,0]),cell=.085)
    for i in range(5): lathe([(CZ+.31+i*.055,.47),(CZ+.32+i*.055,.505),(CZ+.355+i*.055,.505),(CZ+.365+i*.055,.47)],x,y,n=64,mat=GOLD if i%2==0 else SAND,step=.012,cell=.05)
    z0=CZ+.585; t=np.linspace(0,1,26); th=np.linspace(0,2*pi,int(192/K)+1); T_,A=np.meshgrid(t,th,indexing='ij'); R=.46+.44*T_**2.4+.012*np.cos(A*16)*np.sin(T_*pi*.9)**.6; patch(np.stack([x+R*np.sin(A),y-R*np.cos(A),z0+T_*.62],-1),np.stack([A*CR,3.42+.78*(1-T_)],-1),SHAFT,toward=lambda Q:Q*np.array([1.,1,0])-np.array([x,y,0]),cell=.085)
    lathe([(z0+.62,.90),(z0+.66,.905),(z0+.67,.88),(z0+.67,.0)],x,y,n=96,mat=GOLD,step=.03); rbox((x,y,z0+.78),(.86,.86,.24),.01,.1*K,SAND)
for s in (-1,1):
    for y in (1.9,4.3,6.7): column(s*2.05,y)
    zt=CZ+.585+.90; Y0,Y1=.12,7.6                          # the beam on top of them, written on both sides
    for f in (-1,1): wall(0,s*2.05+f*.44,Y0,Y1,zt,zt+.56,FRIEZE,f,uv=lambda A,Z,f=f:np.stack([f*A,.99-(Z-zt)*1.06],-1)); wall(0,s*2.05+f*.44,Y0,Y1,zt+.56,HH,SAND,f,ju=1.4,jv=.0)
    deck(s*2.05-.44,s*2.05+.44,Y0,Y1,zt,SAND,.06,-1.,ju=1.2)
    X,Z=np.meshgrid(lin(s*2.05-.44,s*2.05+.44,.05),lin(zt,HH,.05),indexing='ij'); patch(np.stack([X,0*X+Y1,Z],-1),np.stack([X,-Z],-1),SAND,toward=tw(0,1.,0))
def fire(x,y,z,r,g,k=1.,e=34.):                             # coals, and two lamps; the flame itself is drawn in the air
    q,A=np.meshgrid(np.linspace(0,1,10),np.linspace(0,2*pi,41),indexing='ij'); R=q*r*.90; patch(np.stack([x+R*np.cos(A),y+R*np.sin(A),z-.012+.03*k*(1-q**2)+.012*k*np.sin(A*7+q*9)*q*(1-q)*4],-1),np.stack([R,A*r],-1),toward=tw(0,0,1.),**glow(3.4*np.array([1.,.16,.02]),g)); s=r/1.45*.92; lamp((x,y,z+s*2.4-.03),s,e*FIRE*k**.3,g,2.); lamp((x,y,z+s*4.6),s*.55,e*1.35*FIRE*k**.3,g)
def bowl(z,r,k): return [(z-.13*k,.06*k),(z-.11*k,.09*k),(z-.07*k,.15*k),(z-.02*k,r*.97),(z+.005,r),(z+.022,r*1.02),(z+.030,r),(z+.024,r*.95),(z-.02*k,r*.88)]
def brazier(x,y,h,r,g,k=1.): lathe([(0,0),(0,.17*k),(.02,.18*k),(.05,.17*k),(.07,.10*k),(.12,.045*k),(.20,.030*k),(h*.45,.026*k),(h*.47,.045*k),(h*.50,.050*k),(h*.53,.045*k),(h*.55,.026*k),(h-.16*k,.034*k)]+bowl(h,r,k),x,y,n=48,mat=GOLD,step=.02,cell=.04); fire(x,y,h,r,g,k)
for i,y in enumerate((3.1,5.5,9.45)): [brazier(s*1.05,y,1.12,.20,i+1) for s in (-1,1)]
for s in (-1,1):
    brazier(s*3.0,11.5,1.35,.40,4,1.9)
    with put((s*.60,12.14,ZB)): lathe([(0,0),(0,.115),(.02,.12),(.04,.10),(.075,.052)]+bowl(.235,.17,.85),0,0,n=48,mat=GOLD,step=.015,cell=.04); fire(0,0,.235,.17,4,.85,20.)
# the statue's base, the sun behind its head, and rays of gold on the wall
rbox((0,YC-.02,.13),(1.75,2.55,.26),.015,.05*K,SLAB,cell=.06,img=1); rbox((0,YC-.02,.28),(1.60,2.40,.04),.01,.06*K,GOLD,cell=.05)
SZ=ZB+K2*1.74; q,A=np.meshgrid(np.linspace(0,1,24),np.linspace(0,2*pi,129),indexing='ij'); X,Z=1.15*q*np.cos(A),1.15*q*np.sin(A); patch(np.stack([X,14.42-.16*np.sqrt(1-q*q*.96),SZ+Z],-1),np.stack([X,-Z],-1),toward=tw(0,-1.,0),**glow((2.3,1.12,.24),5))
a=np.linspace(0,2*pi,161); [tube(np.stack([R*np.cos(a),0*a+y,SZ+R*np.sin(a)],-1),r,GOLD,12,cell=.05) for R,r,y in ((1.185,.045,14.40),(1.30,.018,14.46))]
for i in range(7): b=i/6*2*pi; R=0 if i==6 else .74; lamp((R*np.cos(b),14.12,SZ+R*np.sin(b)),.30,3.4*SUN,5)
for i in range(72): b=(i+.5)/72*2*pi; l=(2.75,2.15,2.45,2.15)[i%4]*(1.0+.10*np.cos(2*b)); f=np.linspace(0,1,30); R=1.42+(l-1.42)*f; tube(np.stack([R*np.cos(b),0*f+14.93,SZ+R*np.sin(b)],-1),.020*np.clip((1-f)*14,0,1)**.5*(1+.6*f)+.002,GOLD,8,cell=.05)
YA=YC+.085*K2
for s in (-1,1): rbox((s*AX,YA,.115),(1.14,1.14,.23),.012,.05*K,SLAB,cell=.06); rbox((s*AX,YA,.24),(1.06,1.06,.03),.008,.06*K,GOLD,cell=.05)
with put((0,YC,ZB),k=K2): body(JET,GOLD,COLLAR,WIG)
# ==== things that move by themselves
part(8|2); X,Z=np.meshgrid(lin(-MX,MX,.10),lin(M0,M1,.10),indexing='ij'); patch(np.stack([X,0*X-.001,Z],-1),np.stack([X,-Z],-1),GLASS,toward=tw(0,-1.,0))
part(2); GR=dict(cell=.02)                                 # the bar
with put((0,YB,K1*REST),y=pi/2):
    f=lambda z0,z1,**k:tube(np.stack([0*np.linspace(0,1,40),0*np.linspace(0,1,40),np.linspace(z0,z1,40)],-1),.0142,STEEL,20,**GR,**k)
    f(-.06,.06,img=1); [(f(*sorted((s*.06,s*.13))),f(*sorted((s*.13,s*.60)),img=1),f(*sorted((s*.60,s*.66)))) for s in (-1,1)]
    for s in (-1,1):
        with put((0,0,0),x=0 if s>0 else pi):
            cyl(.655,.672,.038,STEEL,32,**GR); cyl(.672,1.10,.025,STEEL,32,step=.04,**GR); cyl(.878,.905,.043,IRON,28,**GR)
            for j in range(2):
                with put((0,0,.706+.0+j*.069),z=.7*j+.4*s): plate(white=j==1)
            cyl(.845,.872,.225*.46,PLATE,64,b=.006,**GR)
def lifter(at,z,k,first,own,mask,fixed):                  # arms, head and, for the one in the mirror, the rest of the body
    for s in (1,-1):
        for i in (0,1):
            part(mask,own); w=put(at,z=z,k=k); w.R=w.R@np.diag([s,1.,1.])
            with w:
                with put(tuple(SH+np.array([L1*i,0,0]))): (fore if i else upper)(JET,GOLD)
lifter((0,YB+.085*K1,0),pi,K1,3,1,4,False)
part(4,1)
with put((0,YB+.085*K1,0),z=pi,k=K1): head(JET,GOLD,WIG,GLOW,(3.2,1.9,.40),g=6)
part(4,1)
with put((0,YB+.085*K1,.026),z=pi,k=K1): body(JET,GOLD,COLLAR,WIG)
part(2,2); CB=np.array([0,YA,ZB+K2*1.975])                 # the balance: a barbell four metres wide, all gold
with put(tuple(CB),y=pi/2):
    cyl(-1.18,1.18,.0315,GOLD,28,step=.05,cell=.04)
    for s in (-1,1):
        with put((0,0,0),x=0 if s>0 else pi): cyl(1.16,1.22,.085,GOLD,40,**GR); cyl(1.22,1.72,.055,GOLD,36,**GR); lathe([(1.72,.055),(1.74,.075),(1.77,.080),(1.82,.066),(1.87,.030),(1.89,0)],0,0,n=36,mat=GOLD,step=.01,**GR); lathe([(AX-.035,.055),(AX-.03,.072),(AX+.03,.072),(AX+.035,.055)],0,0,n=36,mat=BRONZE,step=.01,**GR)
lifter((0,YC,ZB),0,K2,11,2,2,True)
part(2,2)
with put((0,YC,ZB),k=K2): head(JET,GOLD,WIG,GLOW,(3.2,1.9,.40),g=7)
def pan(x,b=1.32):                                          # a gold dish on three chains
    z=.70; lathe([(z,0),(z+.003,.14*b),(z+.020,.28*b),(z+.060,.385*b),(z+.085,.405*b),(z+.100,.412*b),(z+.104,.402*b),(z+.085,.392*b),(z+.055,.365*b),(z+.028,.26*b),(z+.014,.12*b),(z+.012,0)],x,YA,n=120,mat=GOLD,step=.015,cell=.045)
    for i in range(3): c=pi/2+i*2*pi/3+.52; f=np.linspace(0,1,260); tube(np.stack([x+.395*b*np.cos(c)*(1-f),YA+.395*b*np.sin(c)*(1-f),z+.10+(CB[2]-.10-z-.10)*f],-1),.0065+.0046*np.sin(f*pi*110),GOLD,6)
    ball((x,YA,CB[2]-.10),.045,GOLD,20)
part(2,3); pan(-AX)                                        # five of these, 225 pounds
with put((-AX,YA,.718),k=1.32):
    for j in range(4):
        with put((.012*np.sin(j*2.3),.05+.010*np.cos(j*1.7),.034+j*.068),z=j*1.1): plate(white=j%2==1)
    with put((0,-.247,.235),x=pi/2-.17): plate(white=False)
part(2,4); pan(AX)                                       # and one feather
def feather(h,n=150):
    c=lambda s:np.stack([.05*np.sin(s*2.2)+.16*np.clip(s-.72,0,1)**2*6,-.10*np.clip(s-.70,0,1)**2*6,h*(s-.55*np.clip(s-.80,0,1)**2*2)],-1); s=np.linspace(0,1,60); tube(c(s),.0065*(1-.85*s)+.0010,PLUME,8,img=1,cell=.03)
    for q in (-1,1):
        for i in range(n):
            u=.13+.87*(i+.5)/n; w=.150*np.clip((u-.10)*5.5,0,1)**.7*(1-.55*np.clip(u-.90,0,1)*10)*(.90+.16*np.sin(i*1.7)*np.sin(i*.37)); f=np.linspace(0,1,9); p=c(np.array([u]))[0]; t=c(np.array([u+.01]))[0]-c(np.array([u-.01]))[0]; t/=np.linalg.norm(t); o=np.cross(t,[0,1.,0])*q; C=p+o*(w*(f-.12*f**3))[:,None]+t*(w*(.55*f+.10*f*f))[:,None]+np.array([0,-1.,0])*(.020*np.sin(f*pi)*(1+.5*np.sin(i*.9))+.030*f*f)[:,None]-np.array([0,0,1.])*(.045*f**3)[:,None]; wd=(.0042*(1-.6*f)+.0008)[:,None]*t; patch(np.stack([C-wd,C+wd],1),np.stack([np.repeat(f[:,None]*w,2,1),np.repeat([[0,.008]],9,0)],-1),PLUME,toward=tw(0,-1.,0),cell=.03,seed=(1,1))
with put((AX-.06,YA-.02,.715),y=.05,k=1.36): feather(.98)
save(GLOW)
