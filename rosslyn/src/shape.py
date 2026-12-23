# shape.py: how to make a thing out of numbers. Blocks, turned columns, mouldings, bars, and flesh.
import numpy as np, sys, os
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'; K=float(os.environ.get('COARSE','1'))
rng=np.random.default_rng(12); pi=np.pi
V=[];N=[];UV=[];T=[];TM=[];MESH=[];LAMPS=[];PARTS=[];nv=0; WHERE=[np.eye(3),np.zeros(3)]
def add(P,Nn,uv,tri,mat,ju=0,jv=0,cell=.105,stride=492,seed=None,img=-1,rgb=None):
    global nv
    if rgb: seed,ju=rgb[:2],rgb[2]
    P=np.asarray(P,'f4').reshape(-1,3); Nn=np.asarray(Nn,'f4').reshape(-1,3); uv=np.asarray(uv,'f4').reshape(-1,2); tri=np.asarray(tri,'i4').reshape(-1,3)
    s=rng.random(2)*50 if seed is None else seed; P=(P@WHERE[0].T+WHERE[1]).astype('f4'); Nn=(Nn@WHERE[0].T).astype('f4')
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
def lin(a,b,step): return np.linspace(a,b,max(2,int(np.ceil(abs(b-a)/(step*K)))+1))
def noise3(P,s,seed=0):                                # cheap smooth 3d noise from a few sines, for chips and wobble
    r=np.random.default_rng(seed); o=0
    for k in range(5):
        d=r.normal(size=3); d*=s*(1.7**k)/np.linalg.norm(d); o=o+np.sin(P@d+r.random()*6.28)/(1.35**k)
    return o/2.6
def rbox(c,size,r=.012,step=.05,mat=0,chip=.0,seed=0,rot=0.,**k):  # a block with worn, rounded edges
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
def lathe(prof,cx,cy,n=72,mat=0,disp=None,step=.03,seed=0,**k):    # prof: (z,r) points, spun around an axis
    prof=dense(prof,step*K); s=np.r_[0,np.cumsum(np.hypot(*np.diff(prof,axis=0).T))]; z,r=prof.T
    th=np.linspace(0,2*np.pi,n,endpoint=False); Z,TH=np.meshgrid(z,th,indexing='ij'); Rr=np.repeat(r[:,None],n,1)
    if disp is not None: Rr=Rr+disp(TH,Z)
    P=np.stack([cx+Rr*np.cos(TH),cy+Rr*np.sin(TH),Z],-1); rm=max(r.max(),.02)
    uv=np.stack([TH*rm,np.repeat(s[:,None],n,1)],-1)
    P2=np.concatenate([P,P[:,:1]],1); uv2=np.concatenate([uv,uv[:,:1]+np.array([2*np.pi*rm,0])],1)     # close the seam with its own texture edge
    nn=P.shape[1]; du=np.gradient(P,axis=0); dv=(np.roll(P,-1,1)-np.roll(P,1,1))*.5; Nn=np.cross(du,dv); Nn/=np.maximum(np.linalg.norm(Nn,axis=-1,keepdims=True),1e-12)
    out=np.stack([np.cos(TH),np.sin(TH),0*TH],-1); tri=gridtri(len(z),nn+1)
    if (Nn*out).sum(-1).mean()<0: Nn=-Nn; tri=tri[:,::-1]
    add(P2,np.concatenate([Nn,Nn[:,:1]],1),uv2,tri,mat,**k)
def sweep(C,Tn,Up,prof,mat=0,closed=False,**k):                   # drag a moulding profile (side, out) along a curve
    C=np.asarray(C,'f8');Tn=np.asarray(Tn,'f8');Up=np.asarray(Up,'f8'); Tn/=np.linalg.norm(Tn,axis=-1,keepdims=True); S=np.cross(Tn,Up); S/=np.linalg.norm(S,axis=-1,keepdims=True)
    prof=np.array(prof,'f8'); s=np.r_[0,np.cumsum(np.hypot(*np.diff(prof,axis=0).T))]; a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=-1))]
    P=C[:,None]+S[:,None]*prof[None,:,:1]+Up[:,None]*prof[None,:,1:]; uv=np.stack([np.repeat(a[:,None],len(prof),1),np.repeat(s[None],len(C),0)],-1)
    cen=C[:,None]-Up[:,None]*.2
    patch(P,uv,mat,toward=lambda Q:Q-np.broadcast_to(cen,Q.shape),**k)
def frame(at,pts,prof,mat=0,out=(1.,0,0),**k):                     # a moulding around corners: at(u,z,d) places it, pts walk the inner edge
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
def tw(*n): return lambda Q:np.broadcast_to(np.array(n,'f8'),Q.shape)
def run(pts,prof,mat,closed=False,step=.10,up=-.4,**k):   # a moulding (out,z) dragged along a plan line, mitred at the corners
    p=np.array(pts,'f8'); n=len(p); m=n if closed else n-1; pr=np.array(prof,'f8'); s_=np.r_[0,np.cumsum(np.hypot(*np.diff(pr,axis=0).T))]; t=[(p[(i+1)%n]-p[i])/np.linalg.norm(p[(i+1)%n]-p[i]) for i in range(m)]; nr=[np.array([-q[1],q[0]]) for q in t]
    def mi(i): a=nr[(i-1)%m] if closed or i>0 else nr[0]; b=nr[i%m] if closed or i<m else nr[-1]; return (a+b)/(1+a@b)
    for i in range(m):
        A,B=p[i],p[(i+1)%n]; l=np.linalg.norm(B-A); f=lin(0,l,step)/l; F,O=np.meshgrid(f,pr[:,0],indexing='ij'); F=F[...,None];O=O[...,None]; XY=(A+mi(i)*O)*(1-F)+(B+mi((i+1)%n if closed else i+1)*O)*F
        patch(np.concatenate([XY,np.repeat(pr[None,:,1:],len(f),0)],-1),np.stack([-F[...,0]*l,np.repeat(s_[None],len(f),0)*(-1 if pr[-1,1]>pr[0,1] else 1)],-1),mat,toward=tw(nr[i][0],nr[i][1],up),**k)
def tube(C,r,mat,n=9,**k):                              # a round bar along any curve; r may change along it
    C=np.asarray(C,'f8'); t=np.gradient(C,axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True); a=np.cross(t,[.31,.17,.93]); a/=np.linalg.norm(a,axis=1,keepdims=True); b=np.cross(t,a); g=np.linspace(0,2*pi,n); R=np.broadcast_to(np.asarray(r,'f8'),len(C))
    P=C[:,None]+(a[:,None]*np.cos(g)[None,:,None]+b[:,None]*np.sin(g)[None,:,None])*R[:,None,None]; l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; patch(P,np.stack([np.repeat(l[:,None],n,1),np.repeat((g*R.max())[None],len(C),0)],-1),mat,toward=lambda Q:Q-C[:,None],**{'cell':.04,**k})
def ball(c,r,mat,n=24,sq=1.,**k): a=np.linspace(.001,pi-.001,n//2+1); b=np.linspace(0,2*pi,n+1); A,B_=np.meshgrid(a,b,indexing='ij'); patch(np.stack([c[0]+r*np.sin(A)*np.cos(B_),c[1]+r*np.sin(A)*np.sin(B_),c[2]+r*sq*np.cos(A)],-1),np.stack([B_*r,A*r],-1),mat,toward=lambda Q:Q-np.array(c,'f8'),**{'cell':.03,**k})
def lamp(c,r,rgb,g,up=1.): LAMPS.append([*(WHERE[0]@np.array(c,'f8')+WHERE[1]),r,*rgb,up,g])
class put:                                              # everything made inside "with put(...)" is turned and moved together
    def __init__(s,at=(0,0,0),x=0,y=0,z=0,k=1.):
        c,q=np.cos,np.sin; X=np.array([[1,0,0],[0,c(x),-q(x)],[0,q(x),c(x)]]); Y=np.array([[c(y),0,q(y)],[0,1,0],[-q(y),0,c(y)]]); Z=np.array([[c(z),-q(z),0],[q(z),c(z),0],[0,0,1]]); s.R=Z@Y@X*k; s.p=np.array(at,'f8')
    def __enter__(s): s.old=WHERE[:]; WHERE[1]=WHERE[0]@s.p+WHERE[1]; WHERE[0]=WHERE[0]@s.R
    def __exit__(s,*a): WHERE[:]=s.old
def part(mask=3,own=0,at=(0,0,0),kind=0): PARTS.append([sum(len(t) for t in T),mask,own,*(WHERE[0]@np.array(at,'f8')+WHERE[1]),kind])      # from here on: a piece that can move by itself
# ---- flesh: shapes given as "how far am I from the skin", then wrapped in triangles
def ell(P,c,r): q=(P-np.array(c))/np.array(r); a=np.linalg.norm(q,axis=-1); b=np.linalg.norm(q/np.array(r),axis=-1); return a*(a-1)/np.maximum(b,1e-9)
def cone(P,a,b,ra,rb): a,b=np.array(a,'f8'),np.array(b,'f8'); d=b-a; h=np.clip((P-a)@d/(d@d),0,1); return np.linalg.norm(P-a-h[...,None]*d,axis=-1)-(ra+(rb-ra)*h)
def brick(P,c,h,r): q=np.abs(P-np.array(c))-np.array(h)+r; return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)-r
def melt(k,*f):                                        # join shapes with a soft seam
    a=f[0]
    for b in f[1:]: h=np.clip(.5+.5*(b-a)/k,0,1); a=b+(a-b)*h-k*h*(1-h)
    return a
def carve(a,b,k=.004): h=np.clip(.5-.5*(a+b)/k,0,1); return a+(-b-a)*h+k*h*(1-h)
def slope(f,P,e): return np.stack([f(P+E)-f(P-E) for E in np.eye(3)*e],-1)/(2*e)
def net(f,lo,hi,h,mat,uv,fix=3,**k):
    h=h*K; lo=np.array(lo,'f8'); n=np.ceil((np.array(hi)-lo)/h).astype(int)+1; ax=[lo[i]+h*np.arange(n[i]) for i in range(3)]; Y,Z=np.meshgrid(ax[1],ax[2],indexing='ij'); F=np.stack([f(np.stack([0*Y+x,Y,Z],-1)) for x in ax[0]])
    s=F<0; c=[s[a:n[0]-1+a,b:n[1]-1+b,e:n[2]-1+e] for a in (0,1) for b in (0,1) for e in (0,1)]; on=np.logical_or.reduce(c)&~np.logical_and.reduce(c); I=-np.ones(on.shape,'i4'); q=np.argwhere(on); I[on]=np.arange(len(q)); S=np.zeros((len(q),3)); m=np.zeros(len(q)); E=np.eye(3,dtype=int)
    for d in range(3):
        for a in (0,1):
            for b in (0,1): o=E[(d+1)%3]*a+E[(d+2)%3]*b; A=F[tuple((q+o).T)]; B=F[tuple((q+o+E[d]).T)]; x=(A<0)!=(B<0); t=np.where(x,A/np.where(x,A-B,1),0); S+=x[:,None]*(q+o+t[:,None]*E[d]); m+=x
    P=lo+h*S/m[:,None]
    for _ in range(fix): g=slope(f,P,h*.3); P=P-np.clip(f(P),-h,h)[:,None]*g/np.maximum((g*g).sum(-1,keepdims=True),.25)
    G=slope(f,P,h*.35); G/=np.maximum(np.linalg.norm(G,axis=-1,keepdims=True),1e-9); tri=[]
    for d in range(3):
        u,v=E[(d+1)%3],E[(d+2)%3]; p=np.argwhere(s!=np.roll(s,-1,d)); p=p[(p[:,d]<n[d]-1)&(p@u>0)&(p@v>0)&(p@u<n[(d+1)%3]-1)&(p@v<n[(d+2)%3]-1)]; a,b,c_,e=(I[tuple((p-w).T)] for w in (0*u,u,u+v,v)); tri+=[np.stack([a,b,c_],-1),np.stack([a,c_,e],-1)]
    add(P,G,uv(P),np.concatenate(tri),mat,**k)
def save(glow):                                        # lamps throw light, not shadows, so their skins go into a part of their own at the end
    P=np.concatenate(V).astype('<f4');Nn=np.concatenate(N).astype('<f4');U=np.concatenate(UV).astype('<f4');Tt=np.concatenate(T).astype('<i4');M=np.concatenate(TM).astype('<i4');ME=np.array(MESH,'<f4');LA=np.array(LAMPS,'<f4').reshape(-1,9); S=PARTS[0][0] if PARTS else len(Tt)
    lit=ME[M[:S],0]==glow; o=np.argsort(lit,kind='stable'); Tt[:S]=Tt[:S][o]; M[:S]=M[:S][o]; G=S-int(lit.sum()); Nn/=np.maximum(np.linalg.norm(Nn,axis=1,keepdims=True),1e-9); os.makedirs(OUT,exist_ok=True); PA=[[0,3,0,0,0,0,0],[G,2,0,0,0,0,0],*PARTS]
    with open(f'{OUT}/scene.bin','wb') as f: np.array([len(P),len(Tt),len(ME),len(PA),len(LA)],'<i4').tofile(f); P.tofile(f);Nn.tofile(f);U.tofile(f);Tt.tofile(f);M.tofile(f);ME.tofile(f);LA.tofile(f);np.array(PA,'<f4').tofile(f)
    print('points',len(P),'triangles',len(Tt),'pieces',len(ME),'lamps',len(LA),'parts',len(PA),'nan',int(np.isnan(P).sum()+np.isnan(Nn).sum()))
