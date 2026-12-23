# hall.py: the place. Every surface of the hall is written here as numbers; nothing is scanned or filmed.
import numpy as np, sys, os
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'
rng=np.random.default_rng(8)
L=28.8; B=3.6; NB=8                       # one loop of the hall, one bay, bays per loop
HW=2.1; SPR=3.0; RISE=1.95                # half width, spring line, vault rise
FLOOR,PLASTER,STONE,VAULT,BRONZE,WOOD,GRASS,GRAVEL,LEAF,ROOF,FACADE,IRON,TABLET,LINTEL,GLOBE,TERRA,BARK,GLASS,DRY,FLAT=range(20)
V=[];N=[];UV=[];T=[];TM=[];MESH=[];nv=0
def add(P,Nn,uv,tri,mat,ju=0,jv=0,cell=.105,stride=492,seed=None,img=-1,rgb=None):
    global nv
    if rgb: seed,ju=rgb[:2],rgb[2]
    P=np.asarray(P,'f4').reshape(-1,3); Nn=np.asarray(Nn,'f4').reshape(-1,3); uv=np.asarray(uv,'f4').reshape(-1,2); tri=np.asarray(tri,'i4').reshape(-1,3)
    s=rng.random(2)*50 if seed is None else seed
    V.append(P);N.append(Nn);UV.append(uv);T.append(tri+nv);TM.append(np.full(len(tri),len(MESH),'i4'))
    MESH.append([mat,s[0],s[1],ju,jv,cell,stride,img]); nv+=len(P)
def gridtri(n,m,wrap=False):
    i,j=np.meshgrid(np.arange(n-1),np.arange(m if wrap else m-1),indexing='ij'); j2=(j+1)%m
    a=i*m+j;b=i*m+j2;c=(i+1)*m+j2;d=(i+1)*m+j
    return np.concatenate([np.stack([a,b,c],-1).reshape(-1,3),np.stack([a,c,d],-1).reshape(-1,3)])
def patch(P,uv,mat,toward=None,wrap=False,**k):        # a grid of points with normals from its own slopes
    P=np.asarray(P,'f8'); n,m,_=P.shape
    du=np.gradient(P,axis=0) if n>2 else np.repeat((P[-1:]-P[:1]),n,0)
    if wrap: dv=(np.roll(P,-1,1)-np.roll(P,1,1))*.5
    else: dv=np.gradient(P,axis=1) if m>2 else np.repeat((P[:,-1:]-P[:,:1]),m,1)
    Nn=np.cross(du,dv); l=np.linalg.norm(Nn,axis=-1,keepdims=True)
    bad=l[...,0]<1e-12
    Nn=Nn/np.maximum(l,1e-12)
    if bad.any():
        good=Nn[~bad].mean(0); Nn[bad]=good/max(np.linalg.norm(good),1e-9)
    tri=gridtri(n,m,wrap)
    if toward is not None:
        tw=toward(P) if callable(toward) else np.asarray(toward,'f8')-P
        if (Nn*tw).sum(-1).mean()<0: Nn=-Nn; tri=tri[:,::-1]
    add(P,Nn,uv,tri,mat,**k)
def lin(a,b,step): return np.linspace(a,b,max(2,int(np.ceil(abs(b-a)/step))+1))
def noise3(P,s,seed=0):                                # cheap smooth 3d noise from a few sines, for chips and wobble
    r=np.random.default_rng(seed); o=0
    for k in range(5):
        d=r.normal(size=3); d*=s*(1.7**k)/np.linalg.norm(d); o=o+np.sin(P@d+r.random()*6.28)/(1.35**k)
    return o/2.6
def rbox(c,size,r=.012,step=.05,mat=STONE,chip=.0,seed=0,rot=0.,**k):  # a block with worn, rounded edges
    c=np.array(c,'f8'); h=np.array(size,'f8')/2; r=min(r,h.min()*.9); R=np.array([[np.cos(rot),-np.sin(rot),0],[np.sin(rot),np.cos(rot),0],[0,0,1]])
    def ax(hh):
        inner=lin(-hh+r,hh-r,step); a=np.linspace(0,1,4)[:-1]; return np.concatenate([-hh+r*a*1.0,inner,hh-r*a[::-1]])
    for d in range(3):
        for s in (-1,1):
            a,b=[i for i in range(3) if i!=d]; ua=ax(h[a]); ub=ax(h[b]); A,Bb=np.meshgrid(ua,ub,indexing='ij'); P=np.zeros(A.shape+(3,)); P[...,a]=A;P[...,b]=Bb;P[...,d]=s*h[d]
            q=np.clip(P,-(h-r),(h-r)); v=P-q; l=np.linalg.norm(v,axis=-1,keepdims=True); P=q+v/np.maximum(l,1e-9)*r
            if chip>0:
                e=np.sort(np.abs(P)/h,axis=-1); edge=np.clip((e[...,1]-.80)/.2,0,1); n=noise3((P+c)*1.0,22,seed); P=P*(1-(edge*np.clip(n-.35,0,1)*chip/np.maximum(h.min(),.05))[...,None])
            W=P@R.T+c
            if d==2: uv=np.stack([W[...,0],-W[...,1]],-1)
            elif d==0: uv=np.stack([W[...,1]*(1 if s>0 else -1),-W[...,2]],-1)
            else: uv=np.stack([W[...,0]*(-1 if s>0 else 1),-W[...,2]],-1)
            patch(W,uv,mat,toward=lambda Q,cc=c:Q-cc,**k)
def lathe(prof,cx,cy,n=72,mat=STONE,disp=None,step=.03,seed=0,**k):    # prof: (z,r) points, spun around an axis
    prof=np.array(prof,'f8'); s=np.r_[0,np.cumsum(np.hypot(*np.diff(prof,axis=0).T))]; t=lin(0,s[-1],step); z=np.interp(t,s,prof[:,0]); r=np.interp(t,s,prof[:,1])
    th=np.linspace(0,2*np.pi,n,endpoint=False); Z,TH=np.meshgrid(z,th,indexing='ij'); Rr=np.repeat(r[:,None],n,1)
    if disp is not None: Rr=Rr+disp(TH,Z)
    P=np.stack([cx+Rr*np.cos(TH),cy+Rr*np.sin(TH),Z],-1); rm=max(r.max(),.02)
    uv=np.stack([TH*rm,-Z],-1)
    P2=np.concatenate([P,P[:,:1]],1); uv2=np.concatenate([uv,uv[:,:1]+np.array([2*np.pi*rm,0])],1)     # close the seam with its own texture edge
    nn=P.shape[1]; du=np.gradient(P,axis=0); dv=(np.roll(P,-1,1)-np.roll(P,1,1))*.5; Nn=np.cross(du,dv); Nn/=np.maximum(np.linalg.norm(Nn,axis=-1,keepdims=True),1e-12)
    out=np.stack([np.cos(TH),np.sin(TH),0*TH],-1); tri=gridtri(len(z),nn+1)
    if (Nn*out).sum(-1).mean()<0: Nn=-Nn; tri=tri[:,::-1]
    add(P2,np.concatenate([Nn,Nn[:,:1]],1),uv2,tri,mat,**k)
def sweep(C,Tn,Up,prof,mat=STONE,closed=False,**k):                   # drag a moulding profile (side, out) along a curve
    C=np.asarray(C,'f8');Tn=np.asarray(Tn,'f8');Up=np.asarray(Up,'f8'); Tn/=np.linalg.norm(Tn,axis=-1,keepdims=True); S=np.cross(Tn,Up); S/=np.linalg.norm(S,axis=-1,keepdims=True)
    prof=np.array(prof,'f8'); s=np.r_[0,np.cumsum(np.hypot(*np.diff(prof,axis=0).T))]; a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=-1))]
    P=C[:,None]+S[:,None]*prof[None,:,:1]+Up[:,None]*prof[None,:,1:]; uv=np.stack([np.repeat(a[:,None],len(prof),1),np.repeat(s[None],len(C),0)],-1)
    cen=C[:,None]-Up[:,None]*.2
    patch(P,uv,mat,toward=lambda Q:Q-np.broadcast_to(cen,Q.shape),**k)
def frame(at,pts,prof,mat=STONE,out=(1.,0,0),**k):                     # a moulding around corners: at(u,z,d) places it, pts walk the inner edge
    pr=np.array(prof,'f8'); s_=np.r_[0,np.cumsum(np.hypot(*np.diff(pr,axis=0).T))]
    for (ua,za,ea,fa),(ub,zb,eb,fb) in zip(pts[:-1],pts[1:]):             # e,f: which way the corner grows with the profile
        n=max(6,int(np.hypot(ub-ua,zb-za)/.05)); t=np.linspace(0,1,n)[:,None]; o=pr[None,:,0]; U=(ua+ea*o)*(1-t)+(ub+eb*o)*t; Z=(za+fa*o)*(1-t)+(zb+fb*o)*t; D=np.repeat(pr[None,:,1],n,0)
        patch(at(U,Z,D),np.stack([np.repeat(t*np.hypot(ub-ua,zb-za),len(pr),1),np.repeat(s_[None],n,0)],-1),mat,toward=lambda Q:np.broadcast_to(np.array(out,'f8'),Q.shape),**k)
def dense(prof,step):
    prof=np.array(prof,'f8'); o=[prof[0]]
    for a,b in zip(prof[:-1],prof[1:]):
        n=max(1,int(np.ceil(np.linalg.norm(b-a)/step)))
        for i in range(1,n+1): o.append(a+(b-a)*i/n)
    return np.array(o)
# ---- floor
x=lin(-HW-.05,2.3,.035); y=np.linspace(0,L,int(L/.035)+1); X,Y=np.meshgrid(x,y,indexing='ij')
patch(np.stack([X,Y,0*X],-1),np.stack([X,-Y],-1),FLOOR,toward=(0,0,1e4),stride=79,seed=(0,0))
# ---- vaults: two barrels crossing, painted blue with gold stars
def zx(x): return RISE*np.sqrt(np.clip(1-(x/HW)**2,0,1))
def zy(y): return RISE*np.sqrt(np.clip(1-(y/(B/2))**2,0,1))
def arc(v,h):                                                         # length along the half ellipse, so stars keep their spacing
    t=np.linspace(-1,1,2001); p=np.stack([t*h,RISE*np.sqrt(1-t*t)],-1); s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; return np.interp(v,t,s-s[1000])
for k in range(NB):
    yc=(k+.5)*B; s=np.linspace(.004,1,46); v=np.sin(np.linspace(-np.pi/2,np.pi/2,61)); S,Vv=np.meshgrid(s,v,indexing='ij')
    for sg in (-1,1):
        x_=sg*HW*S; y_=B/2*S*Vv; patch(np.stack([x_,yc+y_,SPR+zy(y_)],-1),np.stack([x_,yc+arc(S*Vv,B/2)],-1),VAULT,toward=(0,yc,1.0),stride=72,seed=(k*7.13+sg,k*3.7+sg*1.3))
        y_=sg*B/2*S; x_=HW*S*Vv; patch(np.stack([x_,yc+y_,SPR+zx(x_)],-1),np.stack([arc(S*Vv,HW),yc+y_],-1),VAULT,toward=(0,yc,1.0),stride=72,seed=(k*5.31+sg*2+9,k*2.9-sg))
    rib=dense([(-.085,-.03),(-.085,.045),(-.06,.055),(-.052,.075),(-.03,.105),(0,.118),(.03,.105),(.052,.075),(.06,.055),(.085,.045),(.085,-.03)],.02)
    for a,b in ((1,1),(1,-1)):                                        # crossing ribs
        t=np.sin(np.linspace(-1,1,99)*np.pi/2); C=np.stack([a*HW*t,yc+b*B/2*t,SPR+RISE*np.sqrt(np.clip(1-t*t,0,1))],-1); C[[0,-1],2]-=.05; Tn=np.gradient(C,axis=0); side=np.cross(Tn,[0,0,1.]); side/=np.linalg.norm(side,axis=-1,keepdims=True); Up=np.cross(Tn,side); Up/=np.linalg.norm(Up,axis=-1,keepdims=True); Up*=np.sign(((np.array([0,yc,SPR-1.])-C)*Up).sum(-1,keepdims=True))
        sweep(C,Tn,Up,rib,STONE,ju=.42,cell=.06)
    petals=lambda th,z:0*th
    lathe([(4.955,.02),(4.79,.02),(4.785,.05),(4.80,.10),(4.80,.145),(4.815,.175),(4.84,.19),(4.87,.185),(4.88,.20),(4.955,.20)],0,yc,n=96,step=.008,disp=lambda th,z:.012*np.cos(th*8)*np.exp(-((z-4.80)/.02)**2),cell=.05)
for k in range(1,NB):                                                 # broad arches between bays
    yc=k*B; t=np.sin(np.linspace(-1,1,99)*np.pi/2); C=np.stack([HW*t,0*t+yc,SPR+RISE*np.sqrt(np.clip(1-t*t,0,1))],-1); C[[0,-1],2]-=.05; Tn=np.gradient(C,axis=0); Up=np.cross(Tn,[0,1.,0]); Up/=np.linalg.norm(Up,axis=-1,keepdims=True); Up*=np.sign(((np.array([0,yc,SPR-1.])-C)*Up).sum(-1,keepdims=True))
    sweep(C,Tn,Up,dense([(-.19,-.05),(-.19,.045),(-.175,.055),(-.165,.075),(-.145,.085),(.145,.085),(.165,.075),(.175,.055),(.19,.045),(.19,-.05)],.03),STONE,ju=.36,img=7 if k==5 else -1)
# ---- left wall, bench, pilasters
DOOR=4.5*B; TAB=[1.5*B,3.5*B,6.5*B]
y=np.linspace(0,L,int(L/.05)+1); z=lin(0,5.0,.05); Z,Y=np.meshgrid(z,y,indexing='ij'); W=np.stack([0*Y-HW,Y,Z],-1); W[...,0]+=.004*np.sin(Y*2*np.pi/L*7+Z*2.1); patch(W,np.stack([Y,-Z],-1),PLASTER,toward=(1e4,0,2),stride=492,seed=(0,0))     # this wall is one line of code
def bench(y0,y1):
    n=max(1,round((y1-y0)/1.2)); e=np.linspace(y0,y1,n+1)
    for i in range(n):
        m=(e[i]+e[i+1])/2; w=e[i+1]-e[i]-.004; rbox((-HW+.205,m,.425),(.43,w,.07),.014,.045,chip=.012,seed=int(m*31)); rbox((-HW+.17,m,.195),(.33,w,.39),.008,.05,chip=.006,seed=int(m*17))
for k in range(NB):
    a,b=k*B+.2,(k+1)*B-.2
    if a<DOOR<b: bench(a,DOOR-.74); bench(DOOR+.74,b)
    else: bench(a,b)
for k in range(1,NB):
    yc=k*B
    rbox((-HW+.05,yc,.14),(.17,.44,.28),.01,.05,chip=.01,seed=k); rbox((-HW+.045,yc,.31),(.14,.40,.06),.02,.04,seed=k)
    rbox((-HW+.03,yc,1.52),(.12,.34,2.40),.007,.05,chip=.006,seed=k+9)
    for z0,dz,ex in ((2.70,.05,.02),(2.755,.06,.05),(2.82,.05,.085),(2.90,.10,.10)): rbox((-HW+.05,yc,z0+dz/2),(.12+ex*2,.36+ex*1.5,dz),.012,.04,chip=.006,seed=k+int(z0*9))
# wooden door in one bay
rbox((-HW+.02,DOOR,1.12),(.05,1.06,2.24),.004,.04,WOOD,cell=.07)
for s in (-1,1): rbox((-HW+.06,DOOR+s*.61,1.16),(.18,.16,2.32),.012,.045,chip=.008,seed=5+s)
rbox((-HW+.06,DOOR,2.41),(.20,1.50,.19),.014,.045,chip=.01,seed=77); rbox((-HW+.09,DOOR,2.54),(.30,1.62,.07),.02,.045,chip=.01,seed=78)
for zz in (.35,1.12,1.9): rbox((-HW+.052,DOOR-.02,zz),(.016,.96,.055),.004,.05,IRON,cell=.05)
# marble tablets with carved lines
for i,yc in enumerate(TAB):
    w,h=1.34,.78; zc=1.62; yy=lin(-w/2,w/2,.03); zz=lin(-h/2,h/2,.03); Z,Y=np.meshgrid(zz,yy,indexing='ij'); patch(np.stack([0*Y-HW+.055,Y+yc,Z+zc],-1),np.stack([(Y+w/2)/w,(h/2-Z)/h],-1),TABLET,toward=(1e4,yc,zc),cell=.05,img=i)
    fr=dense([(-.02,-.055),(-.02,.0),(-.012,.018),(.01,.03),(.035,.03),(.055,.012),(.055,-.055)],.012); a,b=w/2,h/2
    frame(lambda U,Z,D,yc=yc:np.stack([D-HW+.055,U+yc,Z+zc],-1),[(-a,b,-1,1),(a,b,1,1),(a,-b,1,-1),(-a,-b,-1,-1),(-a,b,-1,1)],fr,cell=.05)
# ---- columns
def leafdisp(seed):
    r=np.random.default_rng(seed); j=r.normal(size=40)*.004
    def f(th,z):
        o=np.zeros_like(th)
        for row,(z0,z1,off,w,amp) in enumerate(((2.375,2.535,0,.40,.036),(2.40,2.665,np.pi/8,.36,.050))):
            for i in range(8):
                c=off+i*np.pi/4; d=(th-c+np.pi)%(2*np.pi)-np.pi; h=np.clip((z-z0)/(z1-z0+j[row*8+i]),0,1.0)
                on=(z>=z0)&(h<1); wd=w*np.sqrt(np.clip(1-h**2.6,0,1))*(1-.13*np.abs(np.sin(h*11)))*(.55+.75*h*(1-h)+.35); e=np.clip(1-np.abs(d)/np.maximum(wd,1e-3),0,1)
                lf=np.clip(e*5,0,1)**.7*(.010+amp*h**2.4)+.007*np.exp(-(d/.028)**2)*(e>0)-.0035*np.cos(d*52)*np.clip(e*3,0,1)
                o=np.maximum(o,np.where(on,lf,0))
        return o
    return f
def column(cx,cy,seed=0,hi=True):
    st=.035 if hi else .09; n=96 if hi else 28
    rbox((cx,cy,.05),(.52,.52,.10),.012,.04 if hi else .2,chip=.014,seed=seed)
    base=[(.10,.25)]+[(.10+.045*(1-np.cos(a)),.232+.028*np.sin(a)) for a in np.linspace(0,np.pi,9)]+[(.195,.222),(.205,.205),(.225,.198),(.235,.212)]+[(.235+.026*(1-np.cos(a)),.212+.016*np.sin(a)) for a in np.linspace(0,np.pi,7)]+[(.29,.205),(.298,.194),(.306,.176)]
    lathe(base,cx,cy,n=n,step=.010 if hi else .04)
    sh=[(z,.182-.024*((z-.30)/2.02)**1.7) for z in np.linspace(.30,2.32,24)]
    lathe(sh+[(2.325,.160),(2.33,.172),(2.342,.178),(2.354,.172),(2.36,.160)],cx,cy,n=n,step=st,disp=(lambda th,z:.0012*noise3(np.stack([np.cos(th),np.sin(th),z*2],-1),4,seed)) if hi else None)
    bell=[(2.36,.158),(2.42,.160),(2.52,.168),(2.60,.183),(2.66,.205),(2.70,.235),(2.715,.238)]
    lathe(bell,cx,cy,n=288 if hi else 40,step=.0042 if hi else .05,disp=leafdisp(seed) if hi else None,cell=.05)
    if hi:
        for q in range(4):                                            # scrolls under the four corners, each on its stalk
            a=np.pi/4+q*np.pi/2; ra=np.array([np.cos(a),np.sin(a),0]); up=np.array([0,0,1.]); tn=np.array([-np.sin(a),np.cos(a),0]); c=np.array([cx,cy,2.664])+ra*.246; f=np.linspace(0,2*np.pi,65)
            for sg in (-1,1):
                q_=np.linspace(0,1,30); Q,F=np.meshgrid(q_,f,indexing='ij'); h=.022+.0050*np.cos(F-2*np.pi*2.4*Q**.85)*np.clip((Q-.16)*9,0,1)*np.clip((1-Q)*12,0,1)+.009*np.sqrt(np.clip(1-(Q/.20)**2,0,1))-.006*np.clip((Q-.88)/.12,0,1)**2
                P=c+tn*(sg*h)[...,None]+(ra*np.cos(F)[...,None]+up*np.sin(F)[...,None])*(Q*.048)[...,None]; patch(P,np.stack([Q*.05,F*.04],-1),STONE,toward=lambda Z_,t2=tn*sg:np.broadcast_to(t2,Z_.shape),cell=.05)
            W_,F=np.meshgrid(np.linspace(-1,1,9),f,indexing='ij'); P=c+tn*(W_*.0165)[...,None]+(ra*np.cos(F)[...,None]+up*np.sin(F)[...,None])*(.048-.004*(1-W_**2))[...,None]; patch(P,np.stack([F*.05,W_*.03],-1),STONE,toward=lambda Z_,c2=c:Z_-c2,cell=.05)
            t=np.linspace(0,1,26)[:,None]; C=np.array([cx,cy,0.])+ra*(.166+.092*t**2.2)+up*(2.50+.212*t**.9); Tn=np.gradient(C,axis=0); Tn/=np.linalg.norm(Tn,axis=1,keepdims=True); O=np.cross(tn,Tn); O*=np.sign((O*ra).sum(1,keepdims=True)); g=np.linspace(0,2*np.pi,15); wd=.010+.010*t; P=C[:,None]+tn*(np.cos(g)[None]*wd)[...,None]+O[:,None]*(np.sin(g)*.011)[None,:,None]
            patch(P,np.stack([np.repeat(t*.24,15,1),np.repeat((g*.015)[None],26,0)],-1),STONE,toward=lambda Z_,C2=C:Z_-C2[:,None],cell=.05)
    th=np.linspace(0,2*np.pi,(145 if hi else 41))
    # abacus: a square with hollow sides and cut corners
    def ab(t,h): 
        b=h/np.maximum(np.abs(np.cos(t)),np.abs(np.sin(t))); m=np.abs(((t+np.pi/4)%(np.pi/2))-np.pi/4)/(np.pi/4); return np.minimum(b,h*1.30)-.032*np.cos(m*np.pi/2)
    prof=[(2.712,.16),(2.714,.232),(2.72,.240),(2.738,.246),(2.745,.262),(2.765,.268),(2.785,.262),(2.79,.10)]; pz=dense(prof,.012 if hi else .05); Z,TH=np.meshgrid(np.arange(len(pz)),th,indexing='ij'); R=ab(TH,1.0)*pz[:,1][:,None]; P=np.stack([cx+R*np.cos(TH),cy+R*np.sin(TH),np.repeat(pz[:,0][:,None],len(th),1)],-1); patch(P,np.stack([TH*.27,-P[...,2]],-1),STONE,toward=lambda Q:Q-np.array([cx,cy,2.75]),cell=.05)
    rbox((cx,cy,2.915),(.44,.452,.25),.012,.04 if hi else .2,chip=.010,seed=seed+3)
for k in range(1,NB): column(2.1,k*B,k)
# ---- arcade wall with its arches
def arcade(x0,x1,inner,step=.05,top=6.2,hi=True):
    R=1.57
    for k in range(NB):
        yc=(k+.5)*B; a=np.linspace(0,np.pi,73 if hi else 25); d=lin(x0,x1,step); D,A=np.meshgrid(d,a,indexing='ij'); patch(np.stack([D,yc-R*np.cos(A),SPR+R*np.sin(A)],-1),np.stack([-A*R,D],-1),STONE,toward=(0.5*(x0+x1),yc,SPR),ju=.33)
        for face,sg in ((x0,-1),(x1,1)):
            r=np.concatenate([np.linspace(R,R+.24,3),np.linspace(R+.3,3.4,24 if hi else 8)]); Rr,A=np.meshgrid(r,a,indexing='ij'); Py=np.clip(-Rr*np.cos(A),-B/2,B/2); Pz=np.minimum(SPR+Rr*np.sin(A),top); patch(np.stack([0*Py+face,yc+Py,Pz],-1),np.stack([(yc+Py)*sg*1.0,-Pz],-1),PLASTER,toward=(face+sg*1e3,yc,SPR),stride=492)
            if hi or sg<0:
                C=np.stack([0*a+face,yc-R*np.cos(a),SPR+R*np.sin(a)],-1); O=np.stack([0*a,-np.cos(a),np.sin(a)],-1)
                pr=dense([(.0,-.02),(.0,.018),(.055,.018),(.06,.030),(.125,.030),(.13,.046),(.165,.052),(.19,.040),(.20,-.02)],.022); P=C[:,None]+O[:,None]*pr[None,:,:1]+np.array([sg*1.,0,0])*pr[None,:,1:]
                s_=np.r_[0,np.cumsum(np.hypot(*np.diff(pr,axis=0).T))]; patch(P,np.stack([np.repeat((a*R)[:,None],len(pr),1),np.repeat(s_[None],len(a),0)],-1),STONE,toward=lambda Q,F=face,s2=sg:np.broadcast_to(np.array([s2*1.,0,0]),Q.shape),ju=.33,cell=.06)
arcade(1.9,2.3,True)
y=np.linspace(0,L,49); z=np.linspace(6.1,7.2,3); Z,Y=np.meshgrid(z,y,indexing='ij'); patch(np.stack([0*Y+2.3,Y,Z],-1),np.stack([Y,-Z],-1),FACADE,toward=(1e4,0,6))
X,Y=np.meshgrid(np.array([-2.5,0,2.9]),y,indexing='ij'); patch(np.stack([X,Y,0*X+7.2],-1),np.stack([X,Y],-1),ROOF,toward=(0,0,1e4))
# ---- end wall and its doorway
dw,dh=1.0,3.0; th=.25
for s in (-1,1):
    yy=s*th
    for (xa,xb,za,zb) in ((-2.3,-dw-.0,0,5.2),(dw,2.3,0,5.2),(-dw,dw,dh,5.2)):
        x=lin(xa,xb,.045); z=lin(za,zb,.045); X,Z=np.meshgrid(x,z,indexing='ij'); patch(np.stack([X,0*X+yy,Z],-1),np.stack([X*(-s),-Z],-1),PLASTER,toward=(0,yy+s*1e4,2),stride=72,seed=(11.3+s,4.1))
for s in (-1,1): 
    y=lin(-th,th,.05); z=lin(0,dh,.05); Y,Z=np.meshgrid(y,z,indexing='ij'); patch(np.stack([0*Y+s*dw,Y,Z],-1),np.stack([Y*s,-Z],-1),STONE,toward=(0,0,1.5),ju=.0,jv=.62)
x=lin(-dw,dw,.05); y=lin(-th,th,.05); X,Y=np.meshgrid(x,y,indexing='ij'); patch(np.stack([X,Y,0*X+dh],-1),np.stack([X,-Y],-1),STONE,toward=(0,0,0))
for s in (-1,1):                                                      # moulded frame, both faces
    pr=dense([(.005,-.02),(.005,.055),(.05,.055),(.06,.075),(.13,.075),(.14,.100),(.19,.110),(.23,.100),(.25,.07),(.25,-.02)],.022)
    if s<0: frame(lambda U,Z,D,s2=s:np.stack([U,s2*(th+D),Z],-1),[(-dw,0,-1,0),(-dw,dh,-1,1),(dw,dh,1,1),(dw,0,1,0)],pr,out=(0,s*1.,0),ju=.62,cell=.06)
    # carved lintel slab and cornice
    w,h=2.60,.44; zc=dh+.25+.24; xx=lin(-w/2,w/2,.03); zz=lin(-h/2,h/2,.03); X,Z=np.meshgrid(xx,zz,indexing='ij'); patch(np.stack([X,0*X+s*(th+.075),Z+zc],-1),np.stack([((X*(-s))+w/2)/w if s>0 else (X+w/2)/w,(h/2-Z)/h],-1),LINTEL,toward=(0,s*1e4,zc),cell=.07,img=3)
    rbox((0,s*(th+.03),zc),(w+.02,.085,h+.02),.008,.05); 
    for z0,dz,ex in ((zc+h/2+.0,.05,.03),(zc+h/2+.05,.05,.07),(zc+h/2+.10,.07,.13)): rbox((0,s*(th+.05+ex/2),z0+dz/2),(w+.08+ex*2,.12+ex,dz),.014,.045,chip=.012,seed=int(z0*50)+s)
# ---- two pillars with globes, on the near side of the door
for s in (-1,1):
    cx,cy=s*1.47,L-1.02
    rbox((cx,cy,.17),(.50,.50,.34),.014,.045,chip=.014,seed=50+s); rbox((cx,cy,.365),(.44,.44,.05),.018,.04,seed=51+s)
    lathe([(.39,.20),(.40,.205),(.42,.212),(.44,.205),(.455,.185),(.47,.175),(.49,.182),(.505,.175),(.52,.150)]+[(z,.146-.020*((z-.52)/1.6)**1.6) for z in np.linspace(.52,2.12,20)]+[(2.125,.14),(2.135,.15),(2.15,.14),(2.16,.126)],cx,cy,n=96,mat=BRONZE,step=.014)
    net=lambda th,z:.012*np.maximum(np.cos(th*8+z*60),np.cos(th*8-z*60))**6*((z>2.18)&(z<2.36))
    lathe([(2.16,.126),(2.18,.135),(2.24,.160),(2.32,.172),(2.37,.160),(2.39,.17),(2.405,.19),(2.43,.19),(2.44,.14),(2.455,.10),(2.47,.07),(2.52,.06),(2.55,.075)],cx,cy,n=192,mat=BRONZE,step=.008,disp=net,cell=.05)
    r=.27; zc=2.55+r-.01; a=np.linspace(.02,np.pi-.02,97); b=np.linspace(0,2*np.pi,193); A,Bb=np.meshgrid(a,b,indexing='ij'); tilt=np.radians(23.4); P=np.stack([r*np.sin(A)*np.cos(Bb),r*np.sin(A)*np.sin(Bb),r*np.cos(A)],-1); Rm=np.array([[np.cos(tilt),0,np.sin(tilt)],[0,1,0],[-np.sin(tilt),0,np.cos(tilt)]]); P=P@Rm.T+[cx,cy,zc]
    patch(P,np.stack([Bb/(2*np.pi),A/np.pi],-1),GLOBE,toward=lambda Q,c=np.array([cx,cy,zc]):Q-c,cell=.04,img=4 if s>0 else 5)
    for q in range(1):                                                # meridian ring
        t=np.linspace(0,2*np.pi,121); C=np.stack([cx+(r+.035)*np.cos(t),0*t+cy,zc+(r+.035)*np.sin(t)],-1); U=np.stack([np.cos(t),0*t,np.sin(t)],-1); sweep(C,np.gradient(C,axis=0),U,[(-.016,-.006),(-.016,.006),(.016,.006),(.016,-.006),(-.016,-.006)],BRONZE,cell=.04)
# ---- lanterns
for k in (1,3,5):
    yc=(k+.5)*B; cz=3.62
    for i in range(11): 
        t=np.linspace(0,2*np.pi,17); zc=4.78-i*.075; a=i%2; C=np.stack([.014*np.cos(t)*(1-a),yc+.014*np.cos(t)*a,zc+.048*np.sin(t)],-1); U=np.stack([np.cos(t)*(1-a),np.cos(t)*a,np.sin(t)],-1); U/=np.linalg.norm(U,axis=-1,keepdims=True); sweep(C,np.gradient(C,axis=0),U,[(-.005,-.005),(-.005,.005),(.005,.005),(.005,-.005),(-.005,-.005)],IRON,cell=.04)
    lathe([(cz+.36,.012),(cz+.34,.03),(cz+.32,.03),(cz+.30,.05),(cz+.22,.15),(cz+.20,.165),(cz+.185,.165),(cz+.18,.15)],0,yc,n=6,mat=IRON,step=.03,cell=.05); lathe([(cz-.20,.12),(cz-.215,.13),(cz-.23,.13),(cz-.25,.06),(cz-.29,.02),(cz-.31,.0)],0,yc,n=6,mat=IRON,step=.03,cell=.05)
    for q in range(6):
        a=q*np.pi/3; t=np.linspace(0,1,7); C=np.stack([(.115+.035*t)*np.cos(a),yc+(.115+.035*t)*np.sin(a),cz-.2+.38*t],-1); sweep(C,np.gradient(C,axis=0),np.tile([np.cos(a),np.sin(a),0],(7,1)),[(-.007,-.007),(-.007,.007),(.007,.007),(.007,-.007),(-.007,-.007)],IRON,cell=.05)
    lathe([(cz-.2,.028),(cz+.02,.026),(cz+.025,.0)],0,yc,n=16,mat=PLASTER,step=.02,cell=.05)
# ---- courtyard
def ground(x0,x1,z,mat,step): x=lin(x0,x1,step); y=np.linspace(0,L,int(L/step)+1); X,Y=np.meshgrid(x,y,indexing='ij'); patch(np.stack([X,Y,0*X+z+(.03*np.sin(X*2.1)*np.sin(Y*2*np.pi/L*9) if mat==GRASS else 0)],-1),np.stack([X,-Y],-1),mat,toward=(0,0,1e4),stride=300)
for i in range(16): rbox((2.46,(i+.5)*1.8,-.07),(.36,1.795,.14),.014,.06,chip=.02,seed=200+i)
ground(2.6,5.2,-.05,GRAVEL,.12); ground(5.2,13.2,-.03,GRASS,.2); ground(13.2,16.2,-.05,GRAVEL,.2)
# ---- grass: tufts all over the lawn, thicker along the path where it spills over the edge
def tufts(n,xa,xb,seed,hh):
    r=np.random.default_rng(seed); x=xa+(xb-xa)*r.random(n); y=L*r.random(n); m=3; G0=lambda X,Y:.03*np.sin(X*2.1)*np.sin(Y*2*np.pi/L*9)-.036; X=np.repeat(x,m)+r.normal(0,.013,n*m); Y=np.repeat(y,m)+r.normal(0,.013,n*m); h=hh*(.55+.75*r.random(n*m)); a=r.random(n*m)*6.283; w=.0026+.0022*r.random(n*m); le=h*(.25+.65*r.random(n*m)); c,s_=np.cos(a),np.sin(a); b=r.random(n*m)*6.283
    g0=G0(X,Y); base=np.stack([X,Y,g0],-1); side=np.stack([c*w,s_*w,0*w],-1); mid=np.stack([X+np.cos(b)*le*.35,Y+np.sin(b)*le*.35,h*.62+g0],-1); tip=np.stack([X+np.cos(b)*le,Y+np.sin(b)*le,h+g0],-1)
    Pp=np.stack([base-side,base+side,mid-side*.7,mid+side*.7,tip],1); up=np.stack([np.cos(a+1.57)*.55,np.sin(a+1.57)*.55,0*a+.84],-1); Nn=np.repeat(up[:,None],5,1); i=np.arange(n*m)[:,None]*5
    add(Pp,Nn,np.stack([Pp[...,0],-Pp[...,1]],-1),np.concatenate([i+[0,1,3],i+[0,3,2],i+[2,3,4]]),LEAF,ju=1.,seed=(0,0),cell=.05)
for n,xa,xb,hh in ((7000,5.10,5.50,.085),(20000,5.2,8.4,.058),(17000,8.4,13.2,.055)): tufts(n,xa,xb,n,hh)
X0=18.4
_V,_N,_n=len(V),0,nv
arcade(X0-2.3,X0-1.9,False,step=.2,top=5.3,hi=False)
for k in range(NB): column(X0-2.1,k*B,k,hi=False)
y=np.linspace(0,L,97); z=np.linspace(-.1,5,12); Z,Y=np.meshgrid(z,y,indexing='ij'); patch(np.stack([0*Y+X0+2.1,Y,Z],-1),np.stack([-Y,-Z],-1),PLASTER,toward=(0,0,2)); X,Y=np.meshgrid(np.linspace(X0-2.1,X0+2.1,8),y,indexing='ij'); patch(np.stack([X,Y,0*X+4.9],-1),np.stack([X,Y],-1),PLASTER,toward=(0,0,0)); patch(np.stack([X,Y,0*X],-1),np.stack([X,Y],-1),GRAVEL,toward=(0,0,1e4))
X,Y=np.meshgrid(np.linspace(0,1,24),np.linspace(0,L,361),indexing='ij'); patch(np.stack([X0-2.75+X*3.2,Y,5.25+X*1.35+.035*np.abs(np.sin(Y*np.pi/.24))],-1),np.stack([Y,X*3.4],-1),ROOF,toward=(0,0,1e4))
rb=np.linspace(0,L,49); 
for z0,dz,ex in ((5.08,.10,.10),(5.18,.10,.28)): 
    for i in range(8): rbox((X0-2.3-ex/2,(i+.5)*3.6,z0+dz/2),(ex+.04,3.598,dz),.02,.3)
# trees and pots: thousands of small leaves
def leaves(c,rad,n,size,seed,shape='ball',mat=LEAF):
    r=np.random.default_rng(seed); c=np.array(c,'f8')
    if shape=='cone': 
        h=r.random(n)**.8; a=r.random(n)*6.283; g=r.random(6)*6.283; rr=rad[0]*np.sin(np.pi*np.clip(h*.86+.13,0,1))**.62*(1-h*.42)*(r.random(n)**.28)*(1+.10*np.sin(a*3+h*17+g[0])+.09*np.sin(a*2-h*9+g[1])+.08*np.sin(h*31+g[2]))+.05*np.sin(h*5+g[3]); p=np.stack([rr*np.cos(a),rr*np.sin(a),h*rad[2]],-1)
    else:
        cl=r.normal(size=(26,3)); cl/=np.linalg.norm(cl,axis=1,keepdims=True); cl*=r.random((26,1))**.4*.72; w=r.integers(0,26,n); q=r.normal(size=(n,3)); q/=np.linalg.norm(q,axis=1,keepdims=True); p=(cl[w]+q*(r.random((n,1))**.45)*.42)*np.array(rad)
    d=r.normal(size=(n,3)); d/=np.linalg.norm(d,axis=1,keepdims=True); d[:,2]=np.abs(d[:,2])*.6 if shape!='cone' else d[:,2]+1.2; d/=np.linalg.norm(d,axis=1,keepdims=True); s=np.cross(d,r.normal(size=(n,3))); s/=np.linalg.norm(s,axis=1,keepdims=True); l=size*(.6+.8*r.random((n,1))); b=p+c
    Q=np.stack([b,b+d*l*.5+s*l*.24,b+d*l,b+d*l*.5-s*l*.24],1); nn=np.cross(d,s); out=p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-6); nn*=np.sign((nn*out).sum(1,keepdims=True)+1e-9); nn=nn*.55+out*.6; nn/=np.linalg.norm(nn,axis=1,keepdims=True)
    i=np.arange(n)[:,None]*4; add(Q.reshape(-1,3),np.repeat(nn,4,0),np.tile([[0,0],[.5,.5],[1,0],[.5,-.5]],(n,1))*.08,np.concatenate([i+[0,1,2],i+[0,2,3]]),mat,cell=.06)
for i,(x,y,h,w) in enumerate(((13.9,2.1,6.7,.80),(14.3,8.7,9.2,1.05),(13.7,17.6,7.7,.74),(14.4,24.1,8.5,.98))): lathe([(-.1,.13),(.3,.10),(1.2,.08)],x,y,n=12,mat=BARK,step=.2); leaves((x,y,.02),(w,w,h),30000,.088,i,'cone')
lathe([(-.1,.16),(.6,.12),(1.6,.10),(2.2,.07)],9.0,12.6,n=20,mat=BARK,step=.1,disp=lambda th,z:.025*np.sin(th*3+z*4)); leaves((9.0,12.6,3.1),(1.75,1.75,1.35),24000,.085,40)
lathe([(-.1,.15),(.7,.11),(1.7,.09),(2.2,.06)],8.4,25.4,n=20,mat=BARK,step=.1,disp=lambda th,z:.02*np.sin(th*3+z*5)); leaves((8.4,25.4,3.0),(1.6,1.6,1.25),20000,.085,41)
for i,(y,s) in enumerate(((5.4,1),(12.6,.9),(19.8,1.05),(27.0,.95))):
    lathe([(-.055,.18*s),(-.045,.19*s),(.12,.235*s),(.22,.255*s),(.225,.285*s),(.30,.29*s),(.305,.25*s),(.27,.235*s),(.265,.0)],2.98,y,n=56,mat=TERRA,step=.025); lathe([(.25,.02),(.62,.018)],2.98,y,n=8,mat=BARK,step=.05); leaves((2.98,y,.88),(.40*s,.40*s,.42*s),4200,.075,60+i)
# ---- small signs of life: fallen leaves, a chair, a forgotten coffee
r=np.random.default_rng(77)
for i in range(190):
    k=r.integers(0,3); y=r.random()*L
    if k==0: x=2.0-abs(r.normal())*.55
    elif k==1: x=-1.60+abs(r.normal())*.16
    else: b=r.integers(1,NB)*B; x=1.72-abs(r.normal())*.14; y=b+r.normal()*.30
    if abs(x)>1.95: continue
    a=r.random()*6.283; l=.055+.045*r.random(); u=np.linspace(-1,1,3); A,Bb=np.meshgrid(u,u,indexing='ij'); w=l*.42*(1-.92*np.abs(A)**1.5); px=A*l*.5; pq=Bb*w*.5; z=.004+.010*r.random()*np.abs(Bb)+.016*r.random()*(A*.5+.5)**2+.006*r.random()
    patch(np.stack([x+px*np.cos(a)-pq*np.sin(a),y+px*np.sin(a)+pq*np.cos(a),z],-1),np.stack([px,pq],-1),DRY,toward=(x,y,1e3),cell=.05)
def chair(cx,cy,rot):
    c,s=np.cos(rot),np.sin(rot); at=lambda x,y,z:(cx+x*c-y*s,cy+x*s+y*c,z); w=dict(mat=WOOD,cell=.05,step=.06)
    for x in(-.19,.19):
        rbox(at(x,.19,.225),(.036,.036,.45),.008,rot=rot,**w); rbox(at(x,-.19,.46),(.036,.036,.92),.008,rot=rot,**w); rbox(at(x,0,.20),(.022,.36,.026),.006,rot=rot,**w)
    for z in(.64,.76,.87): rbox(at(0,-.19,z),(.36,.018,.052),.006,rot=rot,**w)
    for z in(.16,.28): rbox(at(0,.19,z),(.36,.022,.026),.006,rot=rot,**w)
    rbox(at(0,0,.455),(.43,.41,.035),.012,rot=rot,mat=FLAT,rgb=(.36,.25,.12),step=.04,cell=.05)
chair(-1.42,5.62*B,-1.25)
def cup(x,y,z): 
    lathe([(z,.0),(z,.028),(z+.03,.031)],x,y,n=32,mat=FLAT,rgb=(.72,.70,.66),step=.01,cell=.03); lathe([(z+.03,.0325),(z+.075,.0365)],x,y,n=32,mat=FLAT,rgb=(.30,.18,.09),step=.01,cell=.03); lathe([(z+.075,.0355),(z+.105,.039),(z+.106,.0425),(z+.114,.0425),(z+.116,.037),(z+.120,.036),(z+.118,.0)],x,y,n=32,mat=FLAT,rgb=(.80,.79,.77),step=.006,cell=.03)
cup(-1.80,2.62*B,.46)
# ---- one bell tower, so far off that it keeps still while you walk
FAR=sum(len(t) for t in T)
def tower(tx,ty,w,h):
    turn=lambda P,k:np.stack([tx+P[...,0]*np.cos(k*np.pi/2)-P[...,1]*np.sin(k*np.pi/2),ty+P[...,0]*np.sin(k*np.pi/2)+P[...,1]*np.cos(k*np.pi/2),P[...,2]],-1); a=w/2; z0=h*.66; z1=h*.84; R=w*.135
    rbox((tx,ty,z0/2),(w,w,z0),.04,1.2,FACADE)
    for x in (-1,1):
        for y in (-1,1): rbox((tx+x*(a-.42),ty+y*(a-.42),z1/2),(1.05,1.05,z1),.05,1.2,FACADE)
    for z,e,d in ((h*.24,.5,.35),(h*.46,.5,.35),(z0,.8,.5),(z1,1.,.55)): rbox((tx,ty,z),(w+e,w+e,d),.08,1.2)
    for k in range(4):
        for u in (-w*.17,w*.17):                                         # two arches a side, a thin column between them
            t=np.linspace(0,np.pi,17); zs=z1-R-.9; U=u-R*np.cos(t); Z=zs+R*np.sin(t); P=np.stack([np.stack([U,0*U-a+.12,Z],-1),np.stack([np.where(np.abs(np.cos(t))>.99,U*1.0,U),0*U-a+.12,0*U+z1],-1)],0); patch(turn(P,k),np.stack([P[...,0],-P[...,2]],-1),FACADE,toward=turn(np.array([0,-1e4,z1]),k))
            P=np.stack([np.stack([U,0*U-a+q,Z],-1) for q in (.12,.95)],0); patch(turn(P,k),np.stack([P[...,1],-P[...,2]],-1),FACADE,toward=turn(np.array([u,-a+.5,zs]),k))
            for v in (u-R,u+R): c=turn(np.array([v+(.10 if v>u else -.10),-a+.5,(z0+zs)/2]),k); rbox(c,(.24,.24,zs-z0),.03,.8)
        P=np.array([[[-a-.6,-a-.6,z1+.25],[a+.6,-a-.6,z1+.25]],[[0,0,h],[0,0,h]]],'f8'); S_,T_=np.meshgrid(np.linspace(0,.995,14),np.linspace(0,1,14),indexing='ij'); Q=(P[0,0]*(1-T_)[...,None]+P[0,1]*T_[...,None])*(1-S_)[...,None]+P[1,0]*S_[...,None]; patch(turn(Q,k),np.stack([Q[...,0],S_*w*.8],-1),ROOF,toward=lambda q:np.broadcast_to(np.array([0,0,1.]),q.shape))
    lathe([(z0+.5,.9),(z0+.9,.95),(z0+2.2,.6),(z0+2.8,.35),(z0+3.,.0)],tx,ty,n=20,mat=BRONZE,step=.3); lathe([(h-.1,.12),(h+.5,.10),(h+.6,.28),(h+.9,.30),(h+1.2,.12),(h+2.4,.04)],tx,ty,n=10,mat=BRONZE,step=.3)
tower(47.,122.,6.4,37.)
P=np.concatenate(V).astype('<f4');Nn=np.concatenate(N).astype('<f4');U=np.concatenate(UV).astype('<f4');Tt=np.concatenate(T).astype('<i4');M=np.concatenate(TM).astype('<i4');ME=np.array(MESH,'<f4')
Nn/=np.maximum(np.linalg.norm(Nn,axis=1,keepdims=True),1e-9)
os.makedirs(OUT,exist_ok=True)
with open(f'{OUT}/scene.bin','wb') as f: np.array([len(P),len(Tt),len(ME),FAR],'<i4').tofile(f); P.tofile(f);Nn.tofile(f);U.tofile(f);Tt.tofile(f);M.tofile(f);ME.tofile(f)
print('points',len(P),'triangles',len(Tt),'pieces',len(ME),'nan',int(np.isnan(P).sum()+np.isnan(Nn).sum()))
