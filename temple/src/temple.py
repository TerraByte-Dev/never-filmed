# temple.py: the place. A lodge room hidden inside a London hotel, written here as numbers. Nothing is scanned or filmed.
import numpy as np, sys, os
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'
rng=np.random.default_rng(12); pi=np.pi
W=4.4; LEN=12.4; H=4.9; OX,OY,CY=2.9,4.2,6.2            # half width, length, ceiling, and the oval in it
UP=1.24; DC=1.15                                       # the corridor is this much higher; the middle of the door
FLOOR,IVORY,CREAM,RED,STREAK,DARK,MAHOG,LEATHER,GOLD,BRONZE,BRASS,DOME,GLOW,CARPET,PAINT,LETTER,EBONY,VEIL,BOARD,PIPE,PLAN=range(21)
STONE=CREAM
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
def rbox(c,size,r=.012,step=.05,mat=CREAM,chip=.0,seed=0,rot=0.,**k):  # a block with worn, rounded edges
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
def lathe(prof,cx,cy,n=72,mat=CREAM,disp=None,step=.03,seed=0,**k):    # prof: (z,r) points, spun around an axis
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
def sweep(C,Tn,Up,prof,mat=CREAM,closed=False,**k):                   # drag a moulding profile (side, out) along a curve
    C=np.asarray(C,'f8');Tn=np.asarray(Tn,'f8');Up=np.asarray(Up,'f8'); Tn/=np.linalg.norm(Tn,axis=-1,keepdims=True); S=np.cross(Tn,Up); S/=np.linalg.norm(S,axis=-1,keepdims=True)
    prof=np.array(prof,'f8'); s=np.r_[0,np.cumsum(np.hypot(*np.diff(prof,axis=0).T))]; a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=-1))]
    P=C[:,None]+S[:,None]*prof[None,:,:1]+Up[:,None]*prof[None,:,1:]; uv=np.stack([np.repeat(a[:,None],len(prof),1),np.repeat(s[None],len(C),0)],-1)
    cen=C[:,None]-Up[:,None]*.2
    patch(P,uv,mat,toward=lambda Q:Q-np.broadcast_to(cen,Q.shape),**k)
def frame(at,pts,prof,mat=CREAM,out=(1.,0,0),**k):                     # a moulding around corners: at(u,z,d) places it, pts walk the inner edge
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
K=float(os.environ.get('COARSE','1'))
def lin(a,b,step): return np.linspace(a,b,max(2,int(np.ceil(abs(b-a)/(step*K)))+1))
def tw(*n): return lambda Q:np.broadcast_to(np.array(n,'f8'),Q.shape)
NORM=dict(w=(0,1.,0),e=(0,-1.,0),l=(1.,0,0),r=(-1.,0,0))
def at(s,u,z,d):                                       # a place on one of the four walls: along it, up it, out of it
    u,z,d=np.broadcast_arrays(np.asarray(u,'f8'),np.asarray(z,'f8'),np.asarray(d,'f8')); return np.stack(dict(w=(u,d,z),e=(u,LEN-d,z),l=(d-W,u,z),r=(W-d,u,z))[s],-1)
def flat(s,u0,u1,z0,z1,d,mat,step=.05,**k): U,Z=np.meshgrid(lin(u0,u1,step),lin(z0,z1,step),indexing='ij'); patch(at(s,U,Z,d),np.stack([U*(1 if s in 'el' else -1),-Z],-1),mat,toward=tw(*NORM[s]),**k)
def box(s,u,z,d,su,sz,sd,mat,r=.008,step=.14,**k): rbox(at(s,u,z,d),(su,sd,sz) if s in 'we' else (sd,su,sz),r,step*K,mat,**k)
def edge(s,u0,u1,z0,z1,d,prof,mat,**k): frame(lambda U,Z,D:at(s,U,Z,d+D),[(u0,z1,-1,1),(u1,z1,1,1),(u1,z0,1,-1),(u0,z0,-1,-1),(u0,z1,-1,1)],prof,mat,out=NORM[s],**k)
def run(pts,prof,mat,closed=False,step=.10,up=-.4,**k):   # a moulding (out,z) dragged along a plan line, mitred at the corners
    p=np.array(pts,'f8'); n=len(p); m=n if closed else n-1; pr=np.array(prof,'f8'); s_=np.r_[0,np.cumsum(np.hypot(*np.diff(pr,axis=0).T))]; t=[(p[(i+1)%n]-p[i])/np.linalg.norm(p[(i+1)%n]-p[i]) for i in range(m)]; nr=[np.array([-q[1],q[0]]) for q in t]
    def mi(i): a=nr[(i-1)%m] if closed or i>0 else nr[0]; b=nr[i%m] if closed or i<m else nr[-1]; return (a+b)/(1+a@b)
    for i in range(m):
        A,B=p[i],p[(i+1)%n]; l=np.linalg.norm(B-A); f=lin(0,l,step)/l; F,O=np.meshgrid(f,pr[:,0],indexing='ij'); F=F[...,None];O=O[...,None]; XY=(A+mi(i)*O)*(1-F)+(B+mi((i+1)%n if closed else i+1)*O)*F
        patch(np.concatenate([XY,np.repeat(pr[None,:,1:],len(f),0)],-1),np.stack([-F[...,0]*l,np.repeat(s_[None],len(f),0)*(-1 if pr[-1,1]>pr[0,1] else 1)],-1),mat,toward=tw(nr[i][0],nr[i][1],up),**k)
def tube(C,r,mat,n=9,**k):                              # a round bar along any curve; r may change along it
    C=np.asarray(C,'f8'); t=np.gradient(C,axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True); a=np.cross(t,[.31,.17,.93]); a/=np.linalg.norm(a,axis=1,keepdims=True); b=np.cross(t,a); g=np.linspace(0,2*pi,n); R=np.broadcast_to(np.asarray(r,'f8'),len(C))
    P=C[:,None]+(a[:,None]*np.cos(g)[None,:,None]+b[:,None]*np.sin(g)[None,:,None])*R[:,None,None]; l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; patch(P,np.stack([np.repeat(l[:,None],n,1),np.repeat((g*R.max())[None],len(C),0)],-1),mat,toward=lambda Q:Q-C[:,None],cell=.04,**k)
def ball(c,r,mat,n=24,sq=1.,**k): a=np.linspace(.001,pi-.001,n//2+1); b=np.linspace(0,2*pi,n+1); A,B_=np.meshgrid(a,b,indexing='ij'); patch(np.stack([c[0]+r*np.sin(A)*np.cos(B_),c[1]+r*np.sin(A)*np.sin(B_),c[2]+r*sq*np.cos(A)],-1),np.stack([B_*r,A*r],-1),mat,toward=lambda Q:Q-np.array(c,'f8'),cell=.03,**k)
LAMPS=[]
def lamp(c,r,rgb,g,up=1.): LAMPS.append([*c,r,*rgb,up,g])
WARM=np.array([1.,.66,.34]); PALE=np.array([1.,.86,.66]); FIRE=np.array([1.,.52,.18])
def glow(c,g): return dict(mat=GLOW,rgb=tuple(c),img=g)
def volute(c,tn,ra,R,h,mat):                           # one scroll of an Ionic capital, spiral on both ends
    c,tn,ra=(np.array(v,'f8') for v in (c,tn,ra)); up=np.array([0,0,1.]); f=np.linspace(0,2*pi,41); Q,F=np.meshgrid(np.linspace(0,1,18),f,indexing='ij'); D=lambda F:ra*np.cos(F)[...,None]+up*np.sin(F)[...,None]
    for sg in (-1,1): o=h+R*.11*np.cos(F*sg-2*pi*2.2*Q**.85)*np.clip((Q-.16)*9,0,1)*np.clip((1-Q)*12,0,1)+R*.18*np.sqrt(np.clip(1-(Q/.20)**2,0,1))-R*.12*np.clip((Q-.88)/.12,0,1)**2; patch(c+tn*(sg*o)[...,None]+D(F)*(Q*R)[...,None],np.stack([Q*R,F*R],-1),mat,toward=tw(*(tn*sg)),cell=.04)
    Wd,F=np.meshgrid(np.linspace(-1,1,9),f,indexing='ij'); patch(c+tn*(Wd*h)[...,None]+D(F)*(R*(1-.18*(1-Wd**2)))[...,None],np.stack([F*R,Wd*h],-1),mat,toward=lambda Z_:Z_-c,cell=.04)
def ionic(cx,cy,z0,z1,r,shaft,face,base=DARK,cap=GOLD,flutes=0,n=48):
    if flutes: n=flutes*8
    rbox((cx,cy,z0+.03),(r*2.9,r*2.9,.06),.006,.2,base); z=z0+.06; a=np.linspace(0,pi,7); f=np.array(face,'f8'); s=np.array([-f[1],f[0],0])
    lathe([(z+.25*r*(1-np.cos(q)),r*(1.22+.16*np.sin(q))) for q in a]+[(z+.56*r,1.15*r),(z+.68*r,1.06*r),(z+.80*r,1.12*r)]+[(z+.80*r+.17*r*(1-np.cos(q)),r*(1.10+.11*np.sin(q))) for q in a]+[(z+1.18*r,1.02*r)],cx,cy,n=n,mat=base,step=.02)
    zb,zt=z+1.18*r,z1-.83*r; lathe([(q,r*(1-.15*((q-zb)/(zt-zb))**1.6)) for q in np.linspace(zb,zt,14)],cx,cy,n=n,mat=shaft,step=.06*K,disp=(lambda th,z:-.10*r*np.abs(np.sin(th*flutes/2))**.6*((z>zb+.05)&(z<zt-.03))) if flutes else None)
    lathe([(zt-.01,.86*r),(zt+.02*r,.96*r),(zt+.12*r,.96*r),(zt+.2*r,1.08*r),(zt+.36*r,1.20*r),(zt+.42*r,.9*r)],cx,cy,n=n,mat=cap,step=.012,disp=lambda th,z:.035*r*np.cos(th*20)*((z>zt+.17*r)&(z<zt+.40*r)))
    for q in (-1,1): volute(np.array([cx,cy,zt+.30*r])+s*(q*1.12*r),f,s,.46*r,1.02*r,cap)
    rbox((cx,cy,zt+.70*r),(2.75*r if abs(s[0])>.5 else 2.35*r,2.75*r if abs(s[1])>.5 else 2.35*r,.24*r),.006,.2,cap)
# ---- floor: chequerboard in the middle, timber round the edge
def deck(x0,x1,y0,y1,z,mat,step=.05,**k): X,Y=np.meshgrid(lin(x0,x1,step),lin(y0,y1,step),indexing='ij'); patch(np.stack([X,Y,0*X+z],-1),np.stack([X,-Y],-1),mat,toward=tw(0,0,1.),**k)
deck(-W,W,0,LEN,0,FLOOR,.05,seed=(0,0),stride=300)
# ---- walls: cream marble in blocks
BL=dict(ju=.92,jv=.46)
flat('e',-W,W,0,3.92,0,CREAM,**BL); flat('w',-W,W,0,3.92,0,CREAM,**BL); flat('r',0,LEN,0,3.92,0,CREAM,**BL)
D0,D1,DT=DC-.75,DC+.75,UP+2.30
flat('l',0,D0,0,3.92,0,CREAM,**BL); flat('l',D1,LEN,0,3.92,0,CREAM,**BL); flat('l',D0,D1,DT,3.92,0,CREAM,**BL); flat('l',D0,D1,0,UP,0,CREAM,**BL)
CORN=[(0,3.86),(.05,3.86),(.05,3.98),(.065,3.985),(.065,4.10),(.085,4.105),(.085,4.13),(.04,4.15),(.04,4.42),(.06,4.43),(.075,4.45),(.075,4.54),(.16,4.56),(.17,4.58),(.30,4.60),(.30,4.68),(.32,4.69),(.35,4.73),(.38,4.79),(.40,4.84),(.40,4.905)]
ROOM=[(-W,0),(W,0),(W,LEN),(-W,LEN)]
run(ROOM,dense(CORN,.02),IVORY,True,.10,img=1)
for s,l in (('w',2*W),('e',2*W),('l',LEN),('r',LEN)):
    m=int(l/.105); o=-W if s in 'we' else 0
    for i in range(m): box(s,o+(i+.5)*l/m,4.495,.105,.058,.075,.06,IVORY,.004,.5,img=2)
# ---- the oval: rim, key pattern, dome
def oval(prof,mat,n=300,step=.02,toward=None,**k):      # like a lathe, but around an ellipse
    p=dense(prof,step); th=np.linspace(0,2*pi,n+1); O,TH=np.meshgrid(p[:,0],th,indexing='ij'); Z=np.repeat(p[:,1:],n+1,1); s_=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; patch(np.stack([(OX+O)*np.cos(TH),CY+(OY+O)*np.sin(TH),Z],-1),np.stack([-TH*3.6,-np.repeat(s_[:,None],n+1,1)],-1),mat,toward=toward or (lambda Q:np.array([0,CY,1.])-Q),**k)
oval([(.46,4.90),(.46,4.862),(.43,4.85),(.40,4.82),(.36,4.80),(.31,4.80),(.27,4.82),(.25,4.85),(.22,4.855),(.20,4.84),(.17,4.83),(.10,4.83),(.07,4.85),(.05,4.885),(.0,4.90),(.0,5.20),(-.03,5.21),(-.045,5.225),(-.045,5.25),(-.03,5.262),(.13,5.262)],IVORY,img=3)
KEY=['11111000','10001000','10001000','10001000','10001111']; CELLS=74; hc=.215/5
el=lambda u,o:((OX+o)*np.cos(u),CY+(OY+o)*np.sin(u))
for q in range(CELLS):
    for r_,row in enumerate(KEY):
        c=0
        while c<8:
            if row[c]=='1':
                e=c
                while e<8 and row[e]=='1': e+=1
                ua,ub=((q+v/8)/CELLS*2*pi for v in (c,e)); z1=5.16-r_*hc; z0=z1-hc; u=np.linspace(ua,ub,max(2,e-c)); pr=[(0,z0),(-.016,z0),(-.016,z1),(0,z1)]
                U,I=np.meshgrid(u,range(4),indexing='ij'); O=np.array([v[0] for v in pr])[I]; Z=np.array([v[1] for v in pr])[I]; X,Y=el(U,O); patch(np.stack([X,Y,Z],-1),np.stack([U*3.6,Z],-1),GOLD,toward=lambda Q:np.array([0,CY,5.06])-Q,cell=.04); c=e
            else: c+=1
DH=.95
def dz(r): r=np.clip(r,0,1); a=np.sqrt(1-.97**2); return 5.262+DH*(np.sqrt(1-(.97*r)**2)-a)/(1-a)
R_,TH=np.meshgrid(np.linspace(.004,1,60),np.linspace(0,2*pi,181),indexing='ij'); X,Y=(OX+.13)*R_*np.cos(TH),(OY+.13)*R_*np.sin(TH); patch(np.stack([X,CY+Y,dz(R_)],-1),np.stack([X,Y],-1),DOME,toward=lambda Q:np.array([0,CY,1.])-Q,seed=(0,0),cell=.10)
def under(x,y): return dz(np.hypot(x/(OX+.13),y/(OY+.13)))     # height of the painted sky above a point, seen from the middle
NR=17; L8=[2.42,2.10,2.95,2.10]*2                       # eight points, seventeen gilded rods in each
for i in range(8*NR):
    a=(i-(NR-1)/2)/NR*pi/4; k_=(i//NR); t=abs(i%NR-(NR-1)/2)/((NR+1)/2); va=abs(i%NR-(NR-1)/2)/NR*pi/4; vb=pi/8; Lr=L8[k_]/(np.cos(va)+np.sin(va)*(1/.50-np.cos(vb))/np.sin(vb))*(1-.012*((i*7)%3)); f=np.linspace(0,1,22); r=.34+(Lr-.34)*f; w=r*pi/8/NR*1.04*np.clip((1-f)*22,0,1)**.5; g=np.linspace(-1,1,7); R2,G=np.meshgrid(r,g,indexing='ij'); wd=w[:,None]*G; X=R2*np.cos(a)-wd*np.sin(a); Y=R2*np.sin(a)+wd*np.cos(a); hgt=(w[:,None]*np.sqrt(np.clip(1-G*G,0,1))*.95+.03*(1-f[:,None])+.004)
    patch(np.stack([X,CY+Y,under(X,Y)-hgt],-1),np.stack([R2,wd],-1),GOLD,toward=tw(0,0,-1.),cell=.05)
q,TH=np.meshgrid(np.linspace(0,1,30),np.linspace(0,2*pi,161),indexing='ij'); Ro=.60+.055*np.abs(np.cos(TH*4.5+.3)); r=.14+(Ro-.14)*q; X,Y=r*np.cos(TH),r*np.sin(TH); h=.10*np.sqrt(np.clip(1-(2*q-1)**2,0,1))*(1+.28*np.cos(TH*9+4*q)+.18*np.cos(TH*17-9*q)); patch(np.stack([X,CY+Y,under(X,Y)-.07-h],-1),np.stack([r,TH*.4],-1),GOLD,toward=lambda Q:np.array([0,CY,4.])-Q,img=1,cell=.05)
q,TH=np.meshgrid(np.linspace(.01,1,8),np.linspace(0,2*pi,49),indexing='ij'); X,Y=.19*q*np.cos(TH),.19*q*np.sin(TH); patch(np.stack([X,CY+Y,under(X,Y)-.062],-1),np.stack([X,Y],-1),GOLD,toward=tw(0,0,-1.),img=1,cell=.05)      # gold behind the lamp
zs=5.98                                                 # the star itself, five points of lit glass
for i in range(10):
    a0,a1=(pi/2+j*pi/5 for j in (i,i+1)); r0,r1=((.33,.135)[j%2] for j in (i,i+1)); A,B_,C_=np.array([r0*np.cos(a0),CY+r0*np.sin(a0),zs]),np.array([r1*np.cos(a1),CY+r1*np.sin(a1),zs]),np.array([0,CY,zs-.075]); s,t=np.meshgrid(np.linspace(0,1,7),np.linspace(0,1,7),indexing='ij'); P=(A*(1-t[...,None])+B_*t[...,None])*(1-s[...,None])+C_*s[...,None]; patch(P,np.stack([s,t],-1),toward=tw(0,0,-1.),**glow((5.2,4.9,4.4),5))
lamp((0,CY,zs-.12),.22,(46*np.array([1.,.90,.74])),5)
for i in range(18): a=(i+.5)/18*2*pi; lamp(((OX+.03)*np.cos(a),CY+(OY+.03)*np.sin(a),5.30),.035,130*PALE,5)
for sx in (-1,1):                                       # Jacob's ladder
    y=np.linspace(.62,2.72,30); x=sx*(.15+.035*(y-.62)); tube(np.stack([x,CY+y,under(x,y)-.05],-1),.017,GOLD,7)
for j in range(9): y=.80+j*.235; hw=.15+.035*(y-.62); x=np.linspace(-hw,hw,5); tube(np.stack([x,0*x+CY+y,under(x,0*x+y)-.052],-1),.012,GOLD,7)
# ---- ceiling: sunk panels fanned around the oval
NSC=28; na,nr=int(34/K),int(56/K); a=(np.arange(NSC*na+1))/(NSC*na)*2*pi; TH,q=np.meshgrid(a,np.linspace(0,1,nr),indexing='ij'); ix,iy=(OX+.46)*np.cos(TH),(OY+.46)*np.sin(TH); k_=np.minimum((W-.40)/np.maximum(np.abs(ix),1e-6),(LEN/2-.40)/np.maximum(np.abs(iy),1e-6)); f=1+(k_-1)*q; X,Y=ix*f,iy*f
wr=np.hypot(ix,iy)*(k_-1); wt=np.hypot(np.gradient(X,axis=0),np.gradient(Y,axis=0))*na; fr_=(TH/(2*pi)*NSC)%1; e=np.minimum(np.minimum(fr_,1-fr_)*wt,np.minimum(q,1-q)*wr)-.075
Z=4.90+np.interp(e,[0,.012,.03,.06,.065,.10,.12,.125],[0,.004,.035,.045,.075,.085,.12,.125])-np.interp(e,[-.03,-.02,-.008,0],[0,.012,.012,0]); patch(np.stack([X,CY+Y,Z],-1),np.stack([TH*4,e],-1),IVORY,toward=tw(0,0,-1.),img=4,cell=.06); UV[-1][:]=np.stack([X,Y],-1).reshape(-1,2); EDGE=e
# ---- tall bays on the side walls: red marble between streaked columns, and blind windows between those
FR=dense([(-.004,0),(-.004,.03),(.02,.05),(.05,.055),(.075,.04),(.09,.045),(.11,.02),(.11,0)],.02)
def candelabrum(s,u,z0,g,k=1.):
    c=at(s,u,z0,.16); cx,cy=c[0],c[1]; box(s,u,z0+.05,.05,.15*k,.30*k,.10,BRONZE); lathe([(z0-.02,.0),(z0,.03),(z0+.04,.055),(z0+.07,.03),(z0+.12,.022),(z0+.30,.028),(z0+.34,.05),(z0+.37,.028),(z0+.62,.022),(z0+.66,.05),(z0+.70,.06),(z0+.73,.02)],cx,cy,n=20,mat=BRONZE,step=.015,cell=.04)
    n=np.array(NORM[s]); t=np.array([-n[1],n[0],0])
    for i in range(5):
        a=pi*(.5+i)/5; d=(t*np.cos(a)+n*np.sin(a))*(.21 if i!=2 else .16); f=np.linspace(0,1,12)[:,None]; P=np.array([cx,cy,z0+.60])+d*f+np.array([0,0,1.])*(.16*f**2-.10*np.sin(f*pi)); tube(P,.010,BRONZE,7); e_=P[-1]; lathe([(e_[2],.0),(e_[2]+.004,.028),(e_[2]+.02,.034),(e_[2]+.03,.018)],e_[0],e_[1],n=14,mat=BRONZE,step=.01,cell=.04); ball((e_[0],e_[1],e_[2]+.078),.052,n=16,**glow(5.0*PALE,g))
    ball((cx,cy,z0+.80),.058,n=16,**glow(5.0*PALE,g)); lamp((cx+n[0]*.10,cy+n[1]*.10,z0+.80),.16,24*WARM,g)
def bay(s,u,g,z0=1.80):
    flat(s,u-.60,u+.60,z0+.12,3.80,.02,RED); edge(s,u-.60,u+.60,z0+.12,3.80,.02,FR,MAHOG); edge(s,u-.60,u+.60,z0+.12,3.80,.045,[(.02,0),(.02,.012),(.034,.012),(.034,0)],GOLD); box(s,u,z0+.05,.10,2.3,.12,.24,DARK)
    for q in (-1,1): c=at(s,u+q*.94,0,.17); ionic(c[0],c[1],z0+.10,3.87,.135,STREAK,NORM[s],DARK,BRONZE)
    candelabrum(s,u,z0+.42,g)
def window(s,u,z0=1.95):
    flat(s,u-.50,u+.50,z0,3.62,.01,EBONY); edge(s,u-.50,u+.50,z0,3.62,.0,FR,CREAM)
    for i in range(-3,9):
        for d in (-1,1):
            a=np.array([u-.5+i*.25,z0]) if d>0 else np.array([u+.5-i*.25,z0]); p=a+np.array([d,1.])*np.linspace(0,1.67,34)[:,None]; m=(np.abs(p[:,0]-u)<=.5)
            if m.sum()>2: tube(at(s,p[m,0],p[m,1],.035),.009,BRONZE,5)
for s in 'lr': bay(s,8.55,3); bay(s,4.05,2); window(s,6.30)
window('r',1.75); bay('w',-1.75,1); bay('w',1.75,2)
# ---- the east end: throne, words, organ pipes
flat('e',-1.10,1.10,0,3.90,.10,CREAM,ju=.0,jv=.46)
for q in (-1,1): X,Z=np.meshgrid(lin(0,.10,.05),lin(0,3.9,.05),indexing='ij'); patch(at('e',q*1.10,Z,X),np.stack([X,-Z],-1),CREAM,toward=tw(q,0,0))
X,Z=np.meshgrid(lin(-1.05,1.05,.03),lin(-.14,.14,.03),indexing='ij'); patch(at('e',X,Z+3.725,.104),np.stack([(X+1.05)/2.1,(.14-Z)/.28],-1),LETTER,toward=tw(0,-1.,0),cell=.05,img=0)
for q in (-1,1):
    flat('e',*sorted((q*1.12,q*4.3)),1.75,3.86,.02,EBONY)
    for i in range(8): x=q*(1.30+i*.105); h=2.95+.62*abs(i-3.5)/3.5; lathe([(1.76,.012),(1.95,.044),(2.05,.044),(2.052,.040),(2.10,.040),(2.105,.044),(h,.044),(h+.004,.036),(h-.05,.034)],x,LEN-.13,n=20,mat=PIPE,step=.05,cell=.05)
    for x in (2.25,3.10,3.95): ionic(q*x,LEN-.20,1.80,3.87,.125,STREAK,(0,-1.,0),DARK,DARK)
    box('e',q*2.72,1.76,.20,3.2,.07,.42,MAHOG)
# dais, one step up, and the pedestal that stands before the throne
rbox((0,11.15,.075),(5.4,2.5,.15),.02,.07*K,CREAM); rbox((0,11.55,.225),(2.3,1.7,.15),.02,.07*K,CREAM)
A0=9.98; rbox((0,A0+.30,.60),(2.70,.56,.90),.012,.07*K,MAHOG); rbox((0,A0+.30,.19),(2.80,.66,.09),.02,.1*K,MAHOG); rbox((0,A0+.29,1.075),(2.92,.74,.05),.02,.07*K,MAHOG); rbox((0,A0+.29,1.035),(2.82,.66,.05),.016,.1*K,MAHOG)
GL=[(0,0),(0,.009),(.014,.009),(.014,0)]; PN=dense([(-.03,-.012),(-.02,.0),(.0,.012),(.018,.016),(.03,.006),(.03,0)],.012); ea=lambda U,Z,D:np.stack([U,A0+.02-D,Z],-1)
def face(at_,u0,u1,z0,z1,out,g=.035): p=[(u0,z1,-1,1),(u1,z1,1,1),(u1,z0,1,-1),(u0,z0,-1,-1),(u0,z1,-1,1)]; frame(at_,p,PN,MAHOG,out=out,cell=.05); q=[(a+g*(1 if a==u0 else -1),b+g*(1 if b==z0 else -1),e_,f) for a,b,e_,f in p]; frame(at_,q,GL,GOLD,out=out,cell=.05)
for u in (-.99,-.33,.33,.99): face(ea,u-.25,u+.25,.33,.94,(0,-1.,0))
for u in (-.66,0,.66): lathe([(.90,.0),(.91,.035),(.96,.04),(.98,.03)],u,A0+.02,n=14,mat=GOLD,step=.01)
for u in (-.99,.99):                                    # square and compasses on the outer panels
    for q in (-1,1):
        tube(np.stack([u+q*np.linspace(0,.075,6),0*np.zeros(6)+A0+.012,.74-np.linspace(0,.19,6)],-1),.0065,GOLD,6); tube(np.stack([u+q*np.linspace(0,.085,6),np.zeros(6)+A0+.010,.53+np.linspace(0,.075,6)],-1),.0065,GOLD,6)
    ball((u,A0+.01,.745),.013,GOLD,10)
GX,GY,GZ=-.08,10.08,1.124; lathe([(1.099,.100),(1.112,.100),(1.118,.096),(GZ,.088),(GZ,.0)],GX,GY,n=48,mat=MAHOG,step=.006,cell=.05); lathe([(1.100,.101),(1.107,.103),(1.107,.099)],GX,GY,n=48,mat=GOLD,step=.004,cell=.05)    # the block the gavel comes down on
# the throne
TY=11.72; z1=2.32
for q in (-1,1): ionic(q*.80,TY,.30,z1,.095,MAHOG,(0,-1.,0),MAHOG,GOLD,flutes=16); rbox((q*.80,TY+.28,1.38),(.20,.34,2.16),.006,.12*K,MAHOG)
rbox((0,TY+.44,1.38),(1.5,.06,2.16),.006,.12*K,MAHOG); et=lambda U,Z,D:np.stack([U,TY+.40-D,Z],-1); face(et,-.52,.52,.42,2.18,(0,-1.,0),.03); rbox((0,TY+.20,z1+.07),(1.96,.62,.14),.008,.1*K,MAHOG); rbox((0,TY+.20,z1+.20),(1.90,.58,.12),.008,.1*K,MAHOG)
for i in range(29): rbox((-.94+i*.067,TY-.115,z1+.285),(.036,.05,.045),.003,.5,GOLD)
rbox((0,TY+.18,z1+.335),(2.12,.74,.055),.012,.1*K,MAHOG); zp=z1+.36; ap=zp+.50
S_,T_=np.meshgrid(np.linspace(0,1,int(150/K)),np.linspace(-1,1,int(420/K)),indexing='ij'); X=T_*(1-S_)*.94; Zt=zp+S_*.44; y=Zt-zp-.165; e_=np.hypot(X/.150,y/.085); lid=lambda h,p:h*np.clip(1-(X/.125)**2,0,1)**p; up_,lo_=lid(.060,.75),-lid(.045,.9); r_=np.hypot(X,y-.004)      # the eye in the gable: rays, lids, a ball, an iris
ry=.013*(.5+.5*np.tanh(4*np.cos(np.arctan2(y,X)*20)))*np.clip((e_-1)/.12,0,1)+((y<up_)&(y>lo_))*(.022*np.sqrt(np.clip(1-(X/.13)**2-(y/.075)**2,0,1))-.007*np.exp(-((r_-.034)/.0035)**2)-.011*np.exp(-(r_/.013)**4))+(np.abs(X)<.128)*.017*np.maximum(np.exp(-((y-up_)/.0055)**2),np.exp(-((y-lo_)/.0050)**2)); patch(np.stack([X,TY-.04-ry,Zt],-1),np.stack([X,-Zt],-1),GOLD,toward=tw(0,-1.,0),img=1,cell=.05)
RK=[(-.42,0),(-.42,.05),(-.40,.075),(.10,.075),(.13,.055),(.14,.02),(.11,.005),(.08,-.01)]
for q in (-1,1): f=np.linspace(0,1,24)[:,None]; C=np.array([q*1.06,TY,zp])*(1-f)+np.array([0,TY,ap])*f; n_=np.array([q*(ap-zp),0,1.06]); n_/=np.linalg.norm(n_); Tn=np.gradient(C,axis=0)*q; sweep(C,Tn*-1.,np.tile(n_,(24,1)),dense([(a_,b) for a_,b in RK],.03),MAHOG,cell=.05); sweep(C+np.array([0,-.142,-.012]),Tn*-1.,np.tile(n_,(24,1)),[(-.005,-.006),(-.005,.012),(.012,.012),(.012,-.006)],GOLD,cell=.05)
def palm(x,z,s,n=9):                                    # a gilded palm leaf ornament
    for i in range(n): a=(i-(n-1)/2)/(n-1)*2.5; l=s*(1-.35*abs(a)/1.25); f=np.linspace(0,1,9); tube(np.stack([x+np.sin(a)*l*f,0*f+TY-.10-.02*np.sin(f*pi),z+np.cos(a)*l*f],-1),s*.11*np.sqrt(np.clip(1-(1.7*f-.8)**2*.9,.02,1)),GOLD,7,img=1)
palm(0,ap+.02,.17); palm(-1.02,zp+.09,.13,7); palm(1.02,zp+.09,.13,7)
CH=TY+.02                                               # the chair: gold frame, dark leather, and the lit arch above the head
for q in (-1,1): rbox((q*.33,CH+.20,1.22),(.075,.09,1.50),.012,.08*K,GOLD); rbox((q*.355,CH-.08,.74),(.10,.54,.09),.035,.05,LEATHER); rbox((q*.355,CH-.34,.62),(.085,.07,.42),.014,.06,GOLD); volute((q*.355,CH-.36,.80),(1.,0,0),(0,1.,0),.055,.045,GOLD); lathe([(1.97,.045),(2.0,.05),(2.02,.03),(2.05,.04),(2.09,.0)],q*.33,CH+.20,n=14,mat=GOLD,step=.01)
rbox((0,CH-.06,.60),(.60,.54,.17),.06,.04,LEATHER); rbox((0,CH+.17,1.27),(.56,.10,1.12),.04,.04,LEATHER); rbox((0,CH-.08,.42),(.66,.60,.18),.012,.08,GOLD); rbox((0,CH+.20,1.90),(.74,.10,.10),.012,.06,GOLD)
q_,TH=np.meshgrid(np.linspace(0,1,20),np.linspace(0,pi,121),indexing='ij'); Ro=.40*(1-.10*(np.floor(TH/pi*36)%2)-.06*np.abs(np.cos(TH*4.5))); r=.13+(Ro-.13)*q_; ry=.016*np.abs(np.sin(TH*18)); patch(np.stack([r*np.cos(TH),CH+.17-ry*(1-q_*.5),1.95+r*1.06*np.sin(TH)],-1),np.stack([r,TH*.3],-1),GOLD,toward=tw(0,-1.,0),cell=.05)
t=np.linspace(-1,1,33); S_,T_=np.meshgrid(np.linspace(0,1,12),t,indexing='ij'); X=T_*.115; Zt=1.955+S_*.255*np.sqrt(np.clip(1-np.abs(T_)**1.6,0,1)); patch(np.stack([X,0*X+CH+.150,Zt],-1),np.stack([X,-Zt],-1),toward=tw(0,-1.,0),**glow((6.,3.5,1.35),4)); lamp((0,CH+.02,2.07),.06,150*WARM,4)
lamp((0,TY-.05,2.28),.05,60*WARM,4)
# ---- chairs: a row on the floor, a row on the step behind, leather and polished wood
def seat(cx,cy,rot,z0,tall=False):
    c,s=np.cos(rot),np.sin(rot)
    def b(x,y,z,sx,sy,sz,mat=MAHOG,r=.012,st=.17,**k): rbox((cx+x*c-y*s,cy+x*s+y*c,z0+z),(sx,sy,sz),r,st*K,mat,rot=rot,cell=.05,**k)
    b(0,0,.445,.50,.48,.11,LEATHER,.045,.09); b(0,-.215,.75,.45,.075,.46,LEATHER,.034,.09); b(0,-.262,.70,.56,.035,.66); b(0,-.262,1.05,.60,.055,.075,r=.024); b(0,.235,.365,.55,.03,.10); b(0,.252,.365,.47,.006,.012,GOLD,.002,.3)
    for q in (-1,1): b(q*.275,.0,.665,.055,.50,.05,r=.022,st=.09); b(q*.275,.215,.33,.05,.05,.66,r=.010); b(q*.265,-.235,.18,.05,.05,.36,r=.010); b(q*.275,.0,.365,.03,.42,.09)
    if tall: b(0,-.31,1.12,.62,.03,.66); b(0,-.29,1.14,.44,.03,.42,LEATHER,.014,.10)
PT=.625
for s,x,rot,ya in ((1,'r',pi/2,.98),(-1,'l',-pi/2,3.62)):
    n=int((9.62-ya)/PT); xs=s
    for i in range(n): y=ya+(i+.5)*PT; seat(xs*3.02,y,rot,0); seat(xs*3.80,y,rot,.30,True)
    ym,yl=ya+n*PT/2,n*PT+.06; rbox((xs*3.92,ym,.15),(.96,yl,.30),.014,.09*K,MAHOG); rbox((xs*3.435,ym,.292),(.03,yl,.03),.006,.2,GOLD)
    flat(x,ya-.03,ya+n*PT+.03,.30,1.72,.10,MAHOG); rbox((xs*(W-.13),ym,1.755),(.34,yl,.07),.018,.10*K,MAHOG); rbox((xs*(W-.295),ym,1.70),(.02,yl,.014),.004,.3,GOLD)
    for i in range(0,n,2): c=(xs*(W-.15),ya+(i+.9)*PT); lathe([(1.79,.022),(1.79+.10+.05*((i*5)%3)/2,.022),(1.79+.10+.05*((i*5)%3)/2,.0)],*c,n=12,mat=IVORY,step=.03,img=5,cell=.04); h=1.79+.115+.05*((i*5)%3)/2; lathe([(h,.0),(h+.010,.006),(h+.022,.0075),(h+.045,.003),(h+.055,.0)],*c,n=8,step=.006,**glow(9*FIRE,4)); lamp((*c,h+.03),.02,120*FIRE,4)
for q in (-1,1):
    for i in range(4): x=q*(1.72+i*.66); seat(x,10.62,pi,.15); seat(x,11.55,pi,.45,True)
    rbox((q*2.72,11.72,.30),(2.72,1.30,.30),.014,.09*K,MAHOG); flat('e',*sorted((q*1.36,q*4.1)),.45,1.72,.24,MAHOG)
    for i in range(3): c=(q*(1.75+i*.95),LEN-.24); lathe([(1.80,.022),(1.92+.03*i,.022),(1.92+.03*i,.0)],*c,n=12,mat=IVORY,step=.03,img=5,cell=.04); h=1.935+.03*i; lathe([(h,.0),(h+.010,.006),(h+.022,.0075),(h+.045,.003),(h+.055,.0)],*c,n=8,step=.006,**glow(9*FIRE,4)); lamp((*c,h+.03),.02,120*FIRE,4)
# ---- four alabaster bowls on chains
for x,y,g in ((-2.85,2.95,2),(2.85,2.95,2),(-2.85,9.45,3),(2.85,9.45,3)):
    zr=3.64; a=np.linspace(0,pi/2,14); lathe([(zr-.19*np.cos(q),.33*np.sin(q)) for q in a],x,y,n=56,step=.018,**glow(3.1*WARM,g)); lathe([(zr-.02,.33),(zr-.012,.345),(zr+.012,.35),(zr+.02,.335),(zr+.012,.32),(zr-.01,.318)],x,y,n=56,mat=BRONZE,step=.01,cell=.04); lathe([(zr-.10,.0),(zr-.09,.12),(zr-.03,.31)],x,y,n=24,step=.05,**glow(9.*PALE,g)); lathe([(zr-.235,.0),(zr-.225,.012),(zr-.205,.02),(zr-.188,.03),(zr-.18,.0)],x,y,n=14,mat=BRONZE,step=.008,cell=.04)
    for i in range(3): b=pi/2+i*2*pi/3; f=np.linspace(0,1,150); tube(np.stack([x+(.335-.31*f)*np.cos(b),y+(.335-.31*f)*np.sin(b),zr+(4.80-zr)*f],-1),.0052+.0036*np.sin(f*pi*60),BRONZE,6)
    lathe([(4.80,.0),(4.81,.05),(4.84,.06),(4.89,.09),(4.905,.09)],x,y,n=24,mat=BRONZE,step=.012,cell=.04); lamp((x,y,zr-.02),.30,13.5*WARM,g,3.2)
# ---- the stair: seven steps of cream marble that turn left as they come down
PX,PY,RI,RO=-3.0,2.6,.72,2.33; RS=UP/8; AN=[-pi/2+j*pi/14 for j in range(8)]
deck(-W-.46,PX,PY-RO,PY-RI,UP,CREAM,.05)
for j in range(-1,7):
    za,zb=UP-(j+1)*RS,UP-(j+2)*RS; p=[] if j<0 else [(AN[j]+(AN[j+1]-AN[j])*f,0.,za) for f in np.linspace(0,.97,8)]
    p+=[(AN[j+1],.012+.018*np.cos(f),za-.018+.018*np.sin(f)) for f in np.linspace(pi/2,-pi/2,7)]+[(AN[j+1],.0,za-.037)]+[(AN[j+1],.0,z) for z in np.linspace(za-.045,zb,4)]; p=np.array(p); r=lin(RI-.02,RO+.02,.05); R2,I=np.meshgrid(r,np.arange(len(p)),indexing='ij'); an=p[I,0]+p[I,1]/R2; l=np.r_[0,np.cumsum(np.hypot(np.diff(p[:,0])*1.5+np.diff(p[:,1]),np.diff(p[:,2])))]
    patch(np.stack([PX+R2*np.cos(an),PY+R2*np.sin(an),p[I,2]],-1),np.stack([R2,l[I]],-1),CREAM,toward=lambda Q:np.stack([-(Q[...,1]-PY)*0,0*Q[...,0]+.6,0*Q[...,0]+1.],-1) if j>3 else np.stack([0*Q[...,0]+.6,0*Q[...,0],0*Q[...,0]+1.],-1),seed=(3.1*j+11,1.7*j+5))
line=lambda a:UP*np.clip(-a/(pi/2),0,1)
def flank(r0,r1,sg):                                    # the marble wall that follows the steps, on both sides of them
    a=np.linspace(-pi/2,.02,40); x=lin(-W,PX,.05)[:-1]; P=[]
    for r in (r0,r1): P.append(np.concatenate([np.stack([x,0*x+PY-r],-1),np.stack([PX+r*np.cos(a),PY+r*np.sin(a)],-1)])); 
    top=np.concatenate([0*x+UP,line(a)])+.93; base=np.concatenate([0*x+UP,line(a)]); l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[0],axis=0),axis=1))]
    for f,q,z0 in ((0,-sg,np.maximum(base-.17,0)),(1,sg,0*base)):
        v=np.linspace(0,1,int(24/K)); L_,V_=np.meshgrid(np.arange(len(l)),v,indexing='ij'); Z=z0[L_]+(top[L_]-z0[L_])*V_; patch(np.concatenate([P[f][L_],Z[...,None]],-1),np.stack([l[L_],-Z],-1),DARK,toward=lambda Q,f=f:np.concatenate([(P[f]-P[1-f])[L_],0*Z[...,None]],-1))
    O=dense([(-.03,-.05),(-.03,.0),(-.02,.03),(0,.045),(1,.045),(1.02,.03),(1.03,.0),(1.03,-.05)],.2); w=np.linalg.norm(P[1][0]-P[0][0]); d=(P[1]-P[0])/w; o=np.where(O[:,0]<0,O[:,0],np.where(O[:,0]>1,w+O[:,0]-1,O[:,0]*w)); patch(np.concatenate([P[0][:,None]+d[:,None]*o[None,:,None],(top[:,None]+O[None,:,1])[...,None]],-1),np.stack([np.repeat(l[:,None],len(o),1),np.repeat(o[None],len(l),0)],-1),DARK,toward=tw(0,0,1.))
flank(RO,RO+.15,1); flank(RI,RI-.15,1)
for r in (RO+.075,RI-.075): c=(PX+r,PY+.18); rbox((*c,.56),(.32,.32,1.12),.012,.07*K,DARK); rbox((*c,1.17),(.39,.39,.10),.02,.06*K,CREAM); rbox((*c,.07),(.38,.38,.14),.016,.1*K,DARK)
a=np.linspace(-pi/2,-.05,50); x=np.linspace(-W+.1,PX,12)[:-1]; C=np.concatenate([np.stack([x,0*x+PY-RO+.075,0*x+UP+.86],-1),np.stack([PX+(RO-.075)*np.cos(a),PY+(RO-.075)*np.sin(a),line(a)+.86],-1)]); f=np.linspace(0,1,40); e_=C[-1]; sp=.085*(1-.72*f); an=pi/2-f*2*pi*1.35; S2=np.stack([0*f+e_[0],e_[1]+.02+sp*np.cos(an)*1.,e_[2]-.085+sp*np.sin(an)],-1); tube(np.concatenate([C,S2]),np.concatenate([0*C[:,0]+.021,.021-.007*f]),BRASS,12)
for i in range(6): j=8+i*9; p=C[j]; q=p-np.array([PX,PY,0]); q[2]=0; q/=max(np.linalg.norm(q),1e-6); q=np.array([0,-1.,0]) if p[0]<PX else q; tube(p+q*np.linspace(0,.08,6)[:,None]-np.array([0,0,.03])*np.sin(np.linspace(0,1,6)*pi/2)[:,None],.008,BRASS,7)
# ---- the way in
for y,n_ in ((D0,1.),(D1,-1.)): X,Z=np.meshgrid(lin(-W-.45,-W,.05),lin(UP,DT,.05),indexing='ij'); patch(np.stack([X,0*X+y,Z],-1),np.stack([X,-Z],-1),DARK,toward=tw(0,n_,0))
X,Y=np.meshgrid(lin(-W-.45,-W,.05),lin(D0,D1,.05),indexing='ij'); patch(np.stack([X,Y,0*X+DT],-1),np.stack([X,-Y],-1),DARK,toward=tw(0,0,-1.))
frame(lambda U,Z,D:at('l',U,Z,D),[(D0,UP,-1,0),(D0,DT,-1,1),(D1,DT,1,1),(D1,UP,1,0)],FR,MAHOG,out=(1.,0,0))
X0,XV,XP,CW_=-12.6,-5.08,-4.85,2.3; CT=UP+2.62           # the corridor: where it starts, the false wall, the real one, its width and ceiling
X,Y=np.meshgrid(lin(X0,XP,.05),lin(0,CW_,.05),indexing='ij'); patch(np.stack([X,Y,0*X+UP],-1),np.stack([-Y,-X],-1),CARPET,toward=tw(0,0,1.),seed=(0,0))
cor=lambda s,u,z,d:np.stack(np.broadcast_arrays(np.asarray(u,'f8'),d if s>0 else CW_-np.asarray(d,'f8'),np.asarray(z,'f8')),-1)
for s in (1,-1):
    U,Z=np.meshgrid(lin(X0,XP,.05),lin(UP,CT,.05),indexing='ij'); patch(cor(s,U,Z,0*U),np.stack([-s*U,-Z],-1),PAINT,toward=tw(0,s*1.,0),seed=(0,s))
    path=[(X0,0),(XV,0)] if s>0 else [(XV,CW_),(X0,CW_)]
    run(path,[(.0,UP+.16),(.012,UP+.15),(.018,UP+.13),(.018,UP)],PAINT,up=.4,img=1); run(path,dense([(.0,UP+.90),(.016,UP+.905),(.03,UP+.93),(.03,UP+.955),(.012,UP+.97),(.0,UP+.985)],.015),PAINT,up=.1,img=1); run(path,dense([(0,CT-.12),(.012,CT-.115),(.03,CT-.07),(.07,CT-.03),(.10,CT-.02),(.10,CT)],.02),PAINT,img=1)
    for xd in (-7.75,-10.7):                              # guest rooms
        cd=lambda U,Z,D,xd=xd:cor(s,U+xd,Z,D); rbox(cor(s,xd,UP+1.02,.0),(.86,.03,2.04),.006,.09*K,MAHOG)
        frame(cd,[(-.43,UP,-1,0),(-.43,UP+2.04,-1,1),(.43,UP+2.04,1,1),(.43,UP,1,0)],dense([(0,0),(0,.03),(.02,.045),(.07,.045),(.085,.03),(.10,0)],.02),PAINT,out=(0,s*1.,0),img=1)
        for z0,z2 in ((UP+.22,UP+.82),(UP+1.06,UP+1.86)): face(lambda U,Z,D:cd(U,Z,D+.016),-.28,.28,z0,z2,(0,s*1.,0))
        ball(tuple(cor(s,xd+.36*s,UP+.98,.075)),.028,BRASS,16); tube(np.stack([np.full(5,xd+.36*s),cor(s,0,0,np.linspace(.01,.075,5))[:,1],np.full(5,UP+.98)],-1),.010,BRASS,8); rbox(cor(s,xd,UP+1.95,.025),(.13,.012,.07),.003,.2,BRASS)
    for xs_ in (-6.35,-9.2):                              # wall lights
        p=cor(s,xs_,UP+1.78,.10); rbox(cor(s,xs_,UP+1.66,.012),(.07,.024,.20),.006,.2,BRASS); tube(np.stack([np.full(7,xs_),cor(s,0,0,np.linspace(.02,.10,7))[:,1],UP+1.62+.06*np.linspace(0,1,7)**2],-1),.007,BRASS,7); lathe([(UP+1.68,.045),(UP+1.86,.068)],p[0],p[1],n=28,step=.03,**glow(2.6*WARM,0)); lamp((p[0],p[1],UP+1.80),.05,85*WARM,0)
X,Y=np.meshgrid(lin(X0,XP,.06),lin(0,CW_,.06),indexing='ij'); patch(np.stack([X,Y,0*X+CT],-1),np.stack([X,Y],-1),PAINT,toward=tw(0,0,-1.),img=2)
lathe([(CT,.19),(CT-.03,.19),(CT-.035,.175)],-6.9,DC,n=40,mat=BRASS,step=.02,cell=.04,img=9); lathe([(CT-.035,.172),(CT-.07,.15),(CT-.09,.09),(CT-.095,.0)],-6.9,DC,n=40,step=.02,**glow(6.*PALE,0)); lamp((-6.9,DC,CT-.09),.07,(150*PALE),0)
lathe([(CT,.19),(CT-.03,.19),(CT-.035,.175)],-10.4,DC,n=40,mat=BRASS,step=.02,cell=.04,img=9); lathe([(CT-.035,.172),(CT-.07,.15),(CT-.09,.09),(CT-.095,.0)],-10.4,DC,n=40,step=.02,**glow(6.*PALE,0)); lamp((-10.4,DC,CT-.09),.07,(110*PALE),0)
Y,Z=np.meshgrid(lin(0,CW_,.08),lin(UP,CT,.08),indexing='ij'); patch(np.stack([0*Y+X0,Y,Z],-1),np.stack([Y,-Z],-1),PAINT,toward=tw(1.,0,0))
port=lambda U,Z,D:np.stack(np.broadcast_arrays(XP-np.asarray(D,'f8'),np.asarray(U,'f8'),np.asarray(Z,'f8')),-1)
for y0,y1,z0,z2 in ((0,D0,UP,CT),(D1,CW_,UP,CT),(D0,D1,DT,CT)): U,Z=np.meshgrid(lin(y0,y1,.04),lin(z0,z2,.04),indexing='ij'); patch(port(U,Z,0*U),np.stack([U,-Z],-1),RED,toward=tw(-1.,0,0),seed=(3,4))
frame(port,[(D0,UP,-1,0),(D0,DT,-1,1),(D1,DT,1,1),(D1,UP,1,0)],FR,MAHOG,out=(-1.,0,0)); frame(lambda U,Z,D:port(U,Z,D+.045),[(D0-.03,UP,-1,0),(D0-.03,DT+.03,-1,1),(D1+.03,DT+.03,1,1),(D1+.03,UP,1,0)],GL,GOLD,out=(-1.,0,0))
for y in (.155,CW_-.155): ionic(XP-.105,y,UP,UP+2.18,.066,STREAK,(-1.,0,0),DARK,GOLD); ball((XP-.105,y,UP+2.29),.088,GOLD,32); tube(np.stack([XP-.105+.098*np.cos(np.linspace(0,2*pi,33)),np.full(33,y),UP+2.29+.098*np.sin(np.linspace(0,2*pi,33))],-1),.006,BRONZE,6)
S0=sum(len(t) for t in T)
# ---- two door leaves, studded; each swings on its own hinge
HX=-4.70; parts=[]
def disc(x,y,z,r,h,mat,n=20):                            # a turned boss facing the corridor
    q,TH=np.meshgrid(np.linspace(0,1,7),np.linspace(0,2*pi,n+1),indexing='ij'); patch(np.stack([x-h*np.sqrt(np.clip(1-q**2.4,0,1)),y+r*q*np.cos(TH),z+r*q*np.sin(TH)],-1),np.stack([q*r,TH*r],-1),mat,toward=tw(-1.,0,0),cell=.03)
for s in (1,-1):
    y0=D0 if s>0 else D1; yc=y0+s*.373; rbox((HX-.03,yc,(UP+DT)/2+.005),(.055,.742,DT-UP-.02),.006,.05*K,MAHOG,cell=.07); fc=lambda U,Z,D:np.stack(np.broadcast_arrays(HX-.0575-np.asarray(D,'f8'),np.asarray(U,'f8'),np.asarray(Z,'f8')),-1)
    for z0,z2 in ((UP+.16,UP+.74),(UP+.92,UP+1.50),(UP+1.68,UP+2.18)):
        face(fc,yc-.27,yc+.27,z0,z2,(-1.,0,0),.028)
        for i in range(3):
            for j in range(3):
                if not (i==1 and j==1): disc(HX-.058,yc+(i-1)*.165,(z0+z2)/2+(j-1)*.165,.043,.022,EBONY)
        disc(HX-.058,yc,(z0+z2)/2,.060,.040,BRASS,32); a=np.linspace(-.5,pi+.5,30); tube(np.stack([np.full(30,HX-.095),yc+.052*np.cos(a),(z0+z2)/2-.012-.058*np.sin(a)],-1),.0065,BRASS,8)
    parts.append(sum(len(t) for t in T))
# ---- the wall that isn't there
Y,Z=np.meshgrid(lin(0,CW_,.035),lin(UP,CT,.035),indexing='ij'); patch(np.stack([0*Y+XV,Y,Z],-1),np.stack([-Y,-Z],-1),VEIL,toward=tw(-1.,0,0),seed=(0,0),stride=230,cell=.06)
vl=[(XV,CW_-.0),(XV,.0)]
for pr,u in (([(.0,UP+.16),(.012,UP+.15),(.018,UP+.13),(.018,UP)],.4),(dense([(.0,UP+.90),(.016,UP+.905),(.03,UP+.93),(.03,UP+.955),(.012,UP+.97),(.0,UP+.985)],.015),.1),(dense([(0,CT-.12),(.012,CT-.115),(.03,CT-.07),(.07,CT-.03),(.10,CT-.02),(.10,CT)],.02),-.4)): run([(XV,0),(XV,CW_)],pr,VEIL,up=u,img=1)
parts.append(sum(len(t) for t in T))
# ---- a framed floor plan on that wall. Every room is on it but one
PW,PH,PZ=.50,.66,UP+1.50; pic=lambda U,Z,D:np.stack(np.broadcast_arrays(XV-.012-np.asarray(D,'f8'),DC-np.asarray(U,'f8'),np.asarray(Z,'f8')+PZ),-1)
U,Z=np.meshgrid(lin(-PW/2,PW/2,.03),lin(-PH/2,PH/2,.03),indexing='ij'); patch(pic(U,Z,0*U+.006),np.stack([(U+PW/2)/PW,(PH/2-Z)/PH],-1),PLAN,toward=tw(-1.,0,0),cell=.03,seed=(0,0))
frame(pic,[(-PW/2,PH/2,-1,1),(PW/2,PH/2,1,1),(PW/2,-PH/2,1,-1),(-PW/2,-PH/2,-1,-1),(-PW/2,PH/2,-1,1)],dense([(-.004,.004),(-.004,.012),(.008,.022),(.018,.026),(.028,.020),(.036,.022),(.040,.012),(.040,.0)],.006),MAHOG,out=(-1.,0,0),cell=.03); frame(lambda U,Z,D:pic(U,Z,D+.010),[(-PW/2,PH/2,-1,1),(PW/2,PH/2,1,1),(PW/2,-PH/2,1,-1),(-PW/2,-PH/2,-1,-1),(-PW/2,PH/2,-1,1)],[(-.006,0),(-.006,.004),(.002,.007),(.002,0)],GOLD,out=(-1.,0,0),cell=.03)
parts.append(sum(len(t) for t in T))
# ---- the gavel. Nobody is holding it
gz=GZ; hz=GZ+.0625; HD=[(0,.0),(0,.030),(.004,.036),(.018,.036),(.022,.031),(.028,.041),(.040,.045),(.0625,.046),(.085,.045),(.097,.041),(.103,.031),(.107,.036),(.121,.036),(.125,.030),(.125,.0)]
lathe([(gz+a,b) for a,b in HD],GX,GY,n=40,mat=IVORY,step=.004,img=6,cell=.03)
for z in (.020,.105): lathe([(gz+z-.003,.031),(gz+z-.002,.0375),(gz+z+.002,.0375),(gz+z+.003,.031)],GX,GY,n=40,mat=BRASS,step=.002,cell=.03)
gx=np.linspace(.035,.33,40); tube(np.stack([GX+gx,0*gx+GY,0*gx+hz],-1),.0115+.0040*np.sin((gx-.035)/.295*pi)+.004*np.exp(-((gx-.052)/.008)**2)+.004*np.exp(-((gx-.312)/.014)**2),IVORY,16,img=6); ball((GX+.342,GY,hz),.018,IVORY,18,img=6)
for x in (.046,.296): tube(np.stack([GX+x+np.linspace(0,.010,4),np.full(4,GY),np.full(4,hz)],-1),.0178,BRASS,16)
P=np.concatenate(V).astype('<f4');Nn=np.concatenate(N).astype('<f4');U=np.concatenate(UV).astype('<f4');Tt=np.concatenate(T).astype('<i4');M=np.concatenate(TM).astype('<i4');ME=np.array(MESH,'<f4'); LA=np.array(LAMPS,'<f4')
dim=(ME[M[:S0],0]==GLOW)|((ME[M[:S0],0]==BRASS)&(ME[M[:S0],7]==9)); o=np.argsort(dim,kind='stable'); Tt[:S0]=Tt[:S0][o]; M[:S0]=M[:S0][o]; SG=S0-int(dim.sum())    # lamps come last: they throw light, not shadows
Nn/=np.maximum(np.linalg.norm(Nn,axis=1,keepdims=True),1e-9); os.makedirs(OUT,exist_ok=True)
with open(f'{OUT}/scene.bin','wb') as f: np.array([len(P),len(Tt),len(ME),SG,S0,*parts,len(LA)],'<i4').tofile(f); P.tofile(f);Nn.tofile(f);U.tofile(f);Tt.tofile(f);M.tofile(f);ME.tofile(f);LA.tofile(f)
print('points',len(P),'triangles',len(Tt),'pieces',len(ME),'lamps',len(LA),'nan',int(np.isnan(P).sum()+np.isnan(Nn).sum()),'parts',SG,S0,parts)
