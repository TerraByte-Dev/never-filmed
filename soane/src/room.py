# room.py: the place. Sir John Soane's council chamber in London, pulled down in 1863 and put back here as numbers,
# measured off two old watercolours. In front of it stands a dark gallery. Nothing is scanned, filmed or photographed.
import numpy as np, sys, os
from scipy.spatial import Voronoi, Delaunay
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'; K=float(os.environ.get('COARSE','1'))
rng=np.random.default_rng(1863); pi=np.pi
W,LEN=4.0,20.4                                          # half the width and the length of the chamber, in metres
YX=11.0; BACK=5.74                                      # where the way out stands, and where in the gallery it leads
OPX,OZ0,OZ1=.85,.24,3.24                                # the opening of both picture frames
PLASTER,STONE,OAK,MARBLE,SCAG,GOLD,IRON,BRASS,SKY,AMBER,VELVET,INSIDE,DAMASK,CARPET,IVORY,CRYSTAL,CANOPY,MAHOG,PLATE,GLOW,CANVAS=range(21)
GLASS=(SKY,GLOW)                                        # the sun comes in through these
B=[dict(P=[],N=[],UV=[],PC=[],TI=[],T=[],TM=[],EF=[],n=0) for _ in range(4)]   # gallery and its lights, chamber and its glass
MESH=[]; KIND=[0]; REG=LATE=0; PEN=lambda P:np.full(len(P),9.); QUAD=[]
def late(k): global LATE; LATE=k                        # what the painter has not got round to when you walk in. One of these on every step
def piece(kind=1): KIND.append(kind); return len(KIND)-1
def nrm(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def pen(t0,t1,axis,lo,hi):                              # when the pen gets to each point of whatever is built next
    global PEN; ax=np.array(axis,'f8'); PEN=lambda P:t0+(t1-t0)*np.clip((P@ax-lo)/(hi-lo),0,1)
def add(P,N,uv,tri,mat,rgb=(1,1,1),ju=0,jv=0,cell=.046,stride=233,seed=None,img=-1,rough=.5,pc=None,ef=None,ti=None):
    P=np.asarray(P,'f8').reshape(-1,3); N=np.asarray(N,'f8').reshape(-1,3); uv=np.asarray(uv,'f8').reshape(-1,2); tri=np.asarray(tri,'i4').reshape(-1,3)
    if pc is None: pc=piece() if REG else 0
    b=B[2*REG+(mat in GLASS)]; s=rng.random(2)*50 if seed is None else seed
    b['P'].append(P); b['N'].append(N); b['UV'].append(uv); b['PC'].append(np.full(len(P),pc,'i4')); b['TI'].append(PEN(P) if ti is None else np.full(len(P),ti,'f8'))
    b['T'].append(tri+b['n']); b['TM'].append(np.full(len(tri),len(MESH),'i4')); b['EF'].append(np.zeros(len(tri),'i4') if ef is None else ef); b['n']+=len(P)
    MESH.append([mat,s[0],s[1],ju,jv,cell,stride,img,*rgb,rough,LATE])
def lin(a,b,step): return np.linspace(a,b,max(2,int(np.ceil(abs(b-a)/(step*K)))+1))
def noise3(P,s,seed=0):                                 # cheap smooth noise from a few sines
    r=np.random.default_rng(seed); o=0
    for k in range(5): d=r.normal(size=P.shape[-1]); d*=s*(1.7**k)/np.linalg.norm(d); o=o+np.sin(P@d+r.random()*6.28)/(1.35**k)
    return o/2.6
def grid(n,m): i,j=np.meshgrid(np.arange(n-1),np.arange(m-1),indexing='ij'); a=i*m+j; return np.concatenate([np.stack([a,a+1,a+m+1],-1).reshape(-1,3),np.stack([a,a+m+1,a+m],-1).reshape(-1,3)])
def rim(n,m): return np.r_[np.arange(m),np.arange(1,n)*m+m-1,(n-1)*m+np.arange(m-2,-1,-1),np.arange(n-2,0,-1)*m]
def slopes(P,toward,ring=False):                        # normals of a grid of points, all on the side of 'toward'
    du=np.gradient(P,axis=0) if len(P)>2 else np.repeat(P[-1:]-P[:1],len(P),0)
    dv=(np.roll(np.pad(P[:,:-1],((0,0),(0,0),(0,0))),-1,1)-np.roll(P[:,:-1],1,1))*.5 if ring else np.gradient(P,axis=1) if P.shape[1]>2 else np.repeat(P[:,-1:]-P[:,:1],P.shape[1],1)
    if ring: dv=np.concatenate([dv,dv[:,:1]],1)
    N=np.cross(du,dv); l=np.linalg.norm(N,axis=-1); bad=l<1e-12; N=nrm(N)
    if bad.any(): N[bad]=nrm(N[~bad].mean(0))
    t=toward(P) if callable(toward) else np.broadcast_to(np.asarray(toward,'f8'),P.shape); return -N if (N*t).sum(-1).mean()<0 else N
def reads(P,N,uv,tri):                                  # letters must not come out mirrored
    a,b,c=(P[tri[:,i]] for i in range(3)); u=[uv[tri[:,i]] for i in range(3)]; D=(u[1]-u[0])[:,0]*(u[2]-u[0])[:,1]-(u[1]-u[0])[:,1]*(u[2]-u[0])[:,0]; g=np.cross(b-a,c-a); s=(g*N[tri[:,0]]).sum(-1)*np.sign(D); return uv*[-1,1] if s.sum()>0 else uv
def patch(P,uv,mat,toward,ring=False,**k): P=np.asarray(P,'f8'); n,m,_=P.shape; add(P,slopes(P,toward,ring),uv,grid(n,m),mat,**k)
def solid(P,N,uv,tri,loop,thick,mat,pc,inner=None,rough_=.12,**k):   # a sheet gets a back and four broken sides. Inside, everything is made of code
    loop=np.asarray(loop); nx=np.full(len(P),-1); nx[loop]=np.roll(loop,-1); e=lambda a,b:(nx[a]==b)|(nx[b]==a); t=tri; ef=e(t[:,1],t[:,2])*1+e(t[:,2],t[:,0])*2+e(t[:,0],t[:,1])*4
    add(P,N,uv,tri,mat,pc=pc,ef=ef,**k); nm=nrm(N.mean(0)); kk=dict(pc=pc,ti=99); im=INSIDE if inner is None else inner; kk['cell']=.088
    if inner is not None: kk.update({q:k[q] for q in ('rgb','img') if q in k})
    Q=P-nm*(thick*(1+rough_*2*noise3(P,17,3)))[:,None]; add(Q,np.repeat(-nm[None],len(Q),0),reads(Q,np.repeat(-nm[None],len(Q),0),uv,tri),tri,im,**kk)
    L=np.r_[loop,loop[:1]]; A,C=P[L],Q[L]; mid=(A+C)/2; o=mid-P.mean(0); o=nrm(o-(o@nm)[:,None]*nm); mid=mid+o*(thick*rough_*1.5*noise3(mid,31,5))[:,None]; G=np.stack([A,mid,C]); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(A,axis=0),axis=1))]; U=np.stack([np.repeat(s[None],3,0),np.repeat(np.array([0,.5,1])[:,None]*thick,len(L),1)],-1)
    M=slopes(G,np.repeat(o[None],3,0)); tr=grid(3,len(L)); add(G,M,reads(G.reshape(-1,3),M.reshape(-1,3),U.reshape(-1,2),tr),tr,im,**kk)
def blocks(P,uv,mat,cuts,toward,thick=.05,ring=False,inner=None,pc=None,**k):   # a long moulding, sawn through at some of its rows
    P=np.asarray(P,'f8'); N=slopes(P,toward,ring); m=P.shape[1]; c=np.unique(np.clip(np.round(cuts).astype(int),0,len(P)-1))
    if REG==0: return add(P,N,uv,grid(len(P),m),mat,**k)
    for a,b in zip(c[:-1],c[1:]): n=b-a+1; solid(P[a:b+1].reshape(-1,3),N[a:b+1].reshape(-1,3),uv[a:b+1].reshape(-1,2),grid(n,m),rim(n,m),thick,mat,piece() if pc is None else pc,inner=inner,**k)
def shard(f,ur,vr,mat,size=.7,thick=.15,step=.085,jag=.013,toward=(0,0,1.),inner=None,uvs=(1,-1),kind=1,pc=None,**k):   # any surface f(u,v), broken along random lines you can't see yet
    (u0,u1),(v0,v1)=ur,vr; h=step*K; size*=1 if mat in GLASS else 1.7; a,b=max(1,round((u1-u0)/size)),max(1,round((v1-v0)/size)); i,j=np.meshgrid(np.arange(a),np.arange(b),indexing='ij'); q=(np.stack([i.ravel()+.5,j.ravel()+.5],-1)+(rng.random((a*b,2))-.5)*.62)*[(u1-u0)/a,(v1-v0)/b]+[u0,v0]
    mi=lambda c,x:np.stack([2*x-q[:,0],q[:,1]],-1) if c==0 else np.stack([q[:,0],2*x-q[:,1]],-1); vo=Voronoi(np.concatenate([q,mi(0,u0),mi(0,u1),mi(1,v0),mi(1,v1)])); vs=vo.vertices; side={}
    def along(p,r):                                     # both neighbours must agree on the points of the line between them
        key=(min(p,r),max(p,r))
        if key not in side: A,C=vs[key[0]],vs[key[1]]; side[key]=A+(C-A)*np.linspace(0,1,max(1,int(np.ceil(np.linalg.norm(C-A)/h)))+1)[:,None]
        return (side[key] if p==key[0] else side[key][::-1])[:-1]
    def F(p): return np.asarray(f(p[:,0],p[:,1]),'f8')
    for c in range(len(q)):
        g=[x for x in vo.regions[vo.point_region[c]] if x>=0]; w=vs[g]; o=w.mean(0); g=[g[x] for x in np.argsort(np.arctan2(w[:,1]-o[1],w[:,0]-o[0]))]; r=np.concatenate([along(g[x],g[(x+1)%len(g)]) for x in range(len(g))]); r=r[np.linalg.norm(r-np.roll(r,1,0),axis=1)>2e-4]
        lo,hi=r.min(0),r.max(0); X,Y=np.meshgrid(np.arange(lo[0]+h*.5,hi[0],h),np.arange(lo[1]+h*.5,hi[1],h),indexing='ij'); X=X+(np.arange(X.shape[1])%2)*h*.5; I=np.stack([X.ravel(),Y.ravel()],-1); d=np.roll(r,-1,0)-r; d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9); I=I[(d[None,:,0]*(I[:,None,1]-r[None,:,1])-d[None,:,1]*(I[:,None,0]-r[None,:,0])).min(1)>.38*h] if len(I) else I
        p=np.concatenate([r,I]); t=Delaunay(p).simplices; ar=(p[t[:,1]]-p[t[:,0]])[:,0]*(p[t[:,2]]-p[t[:,0]])[:,1]-(p[t[:,1]]-p[t[:,0]])[:,1]*(p[t[:,2]]-p[t[:,0]])[:,0]; t=t[np.abs(ar)>1e-7]
        if jag: e=np.clip(np.minimum(np.minimum(p[:,0]-u0,u1-p[:,0]),np.minimum(p[:,1]-v0,v1-p[:,1]))/.07,0,1)*jag; p=p+np.stack([noise3(p,55,7),noise3(p,55,8)],-1)*e[:,None]
        P=F(p); E=1e-3; N=nrm(np.cross(F(p+[E,0])-F(p-[E,0]),F(p+[0,E])-F(p-[0,E]))); tw=toward(P) if callable(toward) else np.broadcast_to(np.asarray(toward,'f8'),P.shape); N=N*np.sign((N*tw).sum(-1,keepdims=True)+1e-9)
        solid(P,N,p*np.array(uvs),t,np.arange(len(r)),thick,mat,piece(kind) if pc is None else pc,inner=inner,**k)
def rbox(c,size,r=.012,step=.12,mat=STONE,rot=0.,pc=None,**k):   # a block with soft edges
    c=np.array(c,'f8'); h=np.array(size,'f8')/2; r=min(r,h.min()*.9); co,si=np.cos(rot),np.sin(rot); R=np.array([[co,-si,0],[si,co,0],[0,0,1]]); pc=(piece() if REG else 0) if pc is None else pc; s=rng.random(2)*50
    ax=lambda hh:np.concatenate([-hh+r*np.linspace(0,1,4)[:-1],lin(-hh+r,hh-r,step),hh-r*np.linspace(0,1,4)[:-1][::-1]])
    for d in range(3):
        a,b=[i for i in range(3) if i!=d]
        for sg in (-1,1):
            A,Bb=np.meshgrid(ax(h[a]),ax(h[b]),indexing='ij'); P=np.zeros(A.shape+(3,)); P[...,a]=A;P[...,b]=Bb;P[...,d]=sg*h[d]; q=np.clip(P,-(h-r),h-r); P=q+nrm(P-q)*r; w=P@R.T+c
            patch(w,np.stack([w[...,a]+w[...,3-a-b]*.0+(c[d]+sg*h[d]),-w[...,b]],-1),mat,lambda Q:Q-c,pc=pc,seed=s,**k)
def lathe(prof,cx,cy,n=48,mat=PLASTER,step=.03,cuts=None,thick=.05,axis=None,**k):   # (z, radius) spun round an axis
    p=np.array(prof,'f8'); s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; t=lin(0,s[-1],step); z,r=np.interp(t,s,p[:,0]),np.interp(t,s,p[:,1]); th=np.linspace(0,2*pi,n+1); TH,Z=np.meshgrid(th,z,indexing='ij'); R=np.broadcast_to(r,TH.shape); P=np.stack([cx+R*np.cos(TH),cy+R*np.sin(TH),Z],-1); uv=np.stack([TH*max(r.max(),.02),np.broadcast_to(-t,TH.shape)],-1)
    c=np.array([cx,cy,0]); tw=axis or (lambda Q:np.stack([Q[...,0]-cx,Q[...,1]-cy,0*Q[...,0]],-1))
    if cuts: blocks(P,uv,mat,np.linspace(0,n,cuts+1),tw,thick,**k)
    else: patch(np.swapaxes(P,0,1),np.swapaxes(uv,0,1),mat,tw,True,**k)
def tube(C,r,mat,n=8,**k):
    C=np.asarray(C,'f8'); t=nrm(np.gradient(C,axis=0)); a=nrm(np.cross(t,[.31,.17,.93])); b=np.cross(t,a); g=np.linspace(0,2*pi,n+1); R=np.broadcast_to(np.asarray(r,'f8'),len(C)); P=C[:,None]+(a[:,None]*np.cos(g)[None,:,None]+b[:,None]*np.sin(g)[None,:,None])*R[:,None,None]; l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; patch(P,np.stack([np.repeat(l[:,None],n+1,1),np.repeat((g*R.max())[None],len(C),0)],-1),mat,lambda Q:Q-C[:,None],True,**k)
def ball(c,r,mat,n=16,sq=1.,**k): A,Q=np.meshgrid(np.linspace(.001,pi-.001,n//2+1),np.linspace(0,2*pi,n+1),indexing='ij'); patch(np.stack([c[0]+r*np.sin(A)*np.cos(Q),c[1]+r*np.sin(A)*np.sin(Q),c[2]+r*sq*np.cos(A)],-1),np.stack([Q*r,A*r],-1),mat,lambda P:P-np.array(c,'f8'),True,**k)
def drum(ring,z0,z1,n,mat,scale=None,step=.14,c=None,kind=1,**k):   # a post with any outline, in n lengths, each with a broken top and bottom
    g=np.asarray(ring,'f8'); g=np.concatenate([g,g[:1]]); c=g[:-1].mean(0) if c is None else np.array(c,'f8'); l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(g,axis=0),axis=1))]; zz=np.linspace(z0,z1,n+1)+np.r_[0,(rng.random(n-1)-.5)*.3*(z1-z0)/n,0] if n>1 else np.array([z0,z1]); sc=scale or (lambda z:1+0*z); sd=rng.random(2)*50
    rows=np.unique(np.concatenate([lin(a,b,step) for a,b in zip(zz[:-1],zz[1:])])); P=np.concatenate([c+(g[None]-c)*sc(rows)[:,None,None],np.broadcast_to(rows[:,None,None],(len(rows),len(g),1))],-1); N=slopes(P,lambda Q:np.concatenate([Q[...,:2]-c,0*Q[...,:1]],-1),True); uv=np.stack([np.broadcast_to(l,P.shape[:2]),-P[...,2]],-1)
    for a,b in zip(zz[:-1],zz[1:]):
        s=(rows>=a-1e-9)&(rows<=b+1e-9); q,m=P[s],len(g); pc=piece(kind); add(q,N[s],uv[s],grid(len(q),m),mat,pc=pc,seed=sd,ef=None,**k)
        for e,sg in ((0,-1),(-1,1)):
            r=q[e][:-1]; o=np.r_[c,r[0,2]]; f=np.linspace(0,1,4)[1:]; D=np.concatenate([o[None]]+[o+(r-o)*v for v in f]); D[:-len(r),2]+=sg*0-.02*noise3(D[:-len(r)],40,4)*sg; t=[[0,1+i,1+(i+1)%len(r)] for i in range(len(r))]
            for v in range(2): x,y=1+v*len(r),1+(v+1)*len(r); i=np.arange(len(r)); j=(i+1)%len(r); t+=np.stack([x+i,y+i,y+j],-1).tolist()+np.stack([x+i,y+j,x+j],-1).tolist()
            t=np.array(t); n_=np.tile([0,0,float(sg)],(len(D),1)); add(D,n_,reads(D,n_,D[:,:2],t),t,INSIDE,pc=pc,ti=99)
def at(s,u,z,d): u,z,d=np.broadcast_arrays(*(np.asarray(v,'f8') for v in (u,z,d))); return np.stack(dict(l=(d-W,u,z),r=(W-d,u,z),e=(u,LEN-d,z))[s],-1)   # a place on the left, right or end wall: along it, up it, out of it
NORM=dict(l=(1.,0,0),r=(-1.,0,0),e=(0,-1.,0))
def wall(s,u0,u1,z0,z1,mat=PLASTER,d=0.,**k): shard(lambda u,v:at(s,u,v,d),(u0,u1),(z0,z1),mat,toward=NORM[s],**k)
def box(s,u,z,d,su,sz,sd,mat,**k): rbox(at(s,u,z,d),(su,sd,sz) if s=='e' else (sd,su,sz),mat=mat,**k)
def dense(prof,step):
    p=np.array(prof,'f8'); o=[p[0]]
    for a,b in zip(p[:-1],p[1:]): n=max(1,int(np.ceil(np.linalg.norm(b-a)/step))); o+=[a+(b-a)*i/n for i in range(1,n+1)]
    return np.array(o)
def mould(a,b,A,C,prof,mat,toward=None,cut=1.35,m0=0.,m1=0.,step=.12,thick=.05,caps=0,**k):   # a straight moulding from a to b, its profile measured along A and C
    a,b,A,C=(np.array(v,'f8') for v in (a,b,A,C)); l=np.linalg.norm(b-a); d=(b-a)/l; p=np.array(prof,'f8'); s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; t=lin(0,l,step); f=(t/l)[:,None]
    P=a+d*t[:,None,None]+A*p[None,:,:1]+C*p[None,:,1:]+d*((m0*(1-f)+m1*f)*p[None,:,0])[...,None]; blocks(P,np.stack([np.broadcast_to(t[:,None],P.shape[:2]),np.broadcast_to(s,P.shape[:2])],-1),mat,np.linspace(0,len(t)-1,max(1,round(l/cut))+1),A+C if toward is None else toward,thick,**k)
    for i,e,sg in ((1,0,-1),(2,-1,1)):                  # close the ends you can see
        if caps&i: c=len(KIND)-1 if e else len(KIND)-max(1,round(l/cut)); patch(np.stack([P[e]-A*p[:,:1],P[e]-A*p[:,:1]*.5,P[e]],1),np.stack([np.stack([0*p[:,0],p[:,0]*.5,p[:,0]],1),np.repeat(p[:,1:],3,1)],-1),mat,d*sg,pc=c if REG else 0,**{q:k[q] for q in k if q!='pc'})
def surround(f,u0,u1,z0,z1,prof,mat,out,cut=9.,step=.1,thick=.04,pc=None,**k):   # a moulding round a rectangle. prof: (away from the opening, out of the wall)
    p=np.array(prof,'f8'); s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]; q=[(u0,z1,-1,1),(u1,z1,1,1),(u1,z0,1,-1),(u0,z0,-1,-1),(u0,z1,-1,1)]
    for (ua,za,ea,fa),(ub,zb,eb,fb) in zip(q[:-1],q[1:]):
        l=np.hypot(ub-ua,zb-za); t=lin(0,1,step/l)[:,None]; o=p[None,:,0]; P=f((ua+ea*o)*(1-t)+(ub+eb*o)*t,(za+fa*o)*(1-t)+(zb+fb*o)*t,np.repeat(p[None,:,1],len(t),0)); blocks(P,np.stack([np.repeat(t*l,len(p),1),np.repeat(s[None],len(t),0)],-1),mat,np.linspace(0,len(t)-1,max(1,round(l/cut))+1),out,thick,pc=pc,**k)
ARCHI=[(0,-.02),(0,.025),(.05,.028),(.055,.04),(.12,.044),(.125,.06),(.15,.066),(.17,.055),(.172,0)]
# ---- colours, by eye from the watercolours
CREAM=(.76,.69,.55); PALE=(.80,.765,.66); GREY=(.50,.57,.53); SAGE=(.60,.65,.60); GREEN=(.075,.17,.135); TIMBER=(.60,.52,.37)
SKYL,SKYR,SKYB=np.array([2.7,2.55,2.45]),np.array([2.05,2.35,2.65]),np.array([.55,.80,1.15])
def light(c,eu,ev,rgb,reg=1,grp=0): QUAD.append([*c,*eu,*ev,*rgb,reg,grp])
def window(s,y0,y1,z0,z1,nx,nz,rgb,deep=.32,head=None,wide=3,k=.72,size=.36):   # glass that glows like an overcast sky, in a painted wooden frame
    hd=head or (lambda u:0*np.asarray(u,'f8')+z1); f=lambda u,z,d:at(s,u,z,d); us=np.linspace(y0,y1,nx+1); fr=np.linspace(0,1,nz+1); g=lambda u,v:z0+(hd(u)-z0)*v
    for i in range(nx):
        for j in range(nz): shard(lambda u,v,j=j:at(s,u,g(u,fr[j]+(fr[j+1]-fr[j])*v),-deep),(us[i],us[i+1]),(0,1),SKY,size=size,thick=.006,step=.3,jag=0,toward=NORM[s],inner=SKY,rgb=tuple(rgb),kind=2)
    for i,u in enumerate(us): w=.075 if i in (0,nx) or (wide and i%max(1,nx//wide)==0) else .034; h=float(hd(u)); box(s,u,(z0+h)/2,-deep+.02,w,h-z0,.055,IVORY,r=.008,rgb=TIMBER)
    for j in range(nz+1):
        q=lin(y0,y1,.12); z=g(q,fr[j]); w=.07 if j in (0,nz) else .032; P=np.stack([at(s,q,z+a*w/2,-deep+.02+b) for a,b in ((-1,-.02),(-1,.024),(1,.024),(1,-.02))],1); blocks(P,np.stack([np.repeat(q[:,None],4,1),np.repeat(np.arange(4)[None]*.03,len(q),0)],-1),IVORY,np.linspace(0,len(q)-1,max(1,round((y1-y0)/.7))+1),NORM[s],.03,rgb=TIMBER)
    for u,sg in ((y0,1),(y1,-1)): shard(lambda a,b,u=u:at(s,0*a+u,b,-a),(0,deep+.04),(z0,float(hd(u))),PLASTER,size=.8,thick=.1,toward=(0,sg,0) if s!='e' else (sg,0,0),rgb=CREAM)
    for v,sg in ((0,1),(1,-1)): shard(lambda a,b,v=v:at(s,a,g(a,v),-b),(y0,y1),(0,deep+.04),PLASTER,size=.8,thick=.1,toward=(0,0,sg),rgb=CREAM)
    top=float(hd((y0+y1)/2)); c=at(s,y0,z0,-deep+.05); eu=np.array([1,0,0]) if s=='e' else np.array([0,1,0]); a,b=eu*(y1-y0),np.array([0,0,top-z0]); light(c,*((b,a) if s=='r' else (a,b)),np.array(rgb)*k)
def flutes(l,n,dep,m=9):                                # one side of a fluted post: distance along it, and how far in the groove goes
    e=.10*l; x=[0,e*.6]; y=[0,0]; w=(l-2*e)/n
    for i in range(n): q=np.linspace(0,1,m); x+=list(e+w*(i+.12+.76*q)); y+=list(dep*np.sqrt(np.clip(1-(2*q-1)**2,0,1)))
    return np.array(x+[l-e*.6]),np.array(y+[0])
def post(s,u,w,d,nw,nd,dep=.02):                        # the outline of a square post that stands out of a wall
    a,b=flutes(w,nw,dep); c,e=flutes(d,nd,dep) if nd else (np.array([0,d*.5]),np.zeros(2)); U=np.r_[-w/2+e,a-w/2,w/2-e]; D=np.r_[c,d-b,(d-c)]; return at(s,u+U,0*U,D)[:,:2]
def anta(s,u,z0,z1,w=.40,d=.48,nw=5,nd=5,mat=SCAG,n=5,**k):
    drum(post(s,u,w,d,nw,nd),z0+.16,z1-.20,n,mat,c=at(s,u,0,d/2)[:2],**k); box(s,u,z0+.05,d/2,w+.10,.10,d+.10,mat,r=.01,**k); box(s,u,z0+.13,d/2,w+.05,.06,d+.05,mat,r=.025,**k)
    box(s,u,z1-.17,d/2,w+.02,.06,d+.02,mat,r=.02,**k); box(s,u,z1-.105,d/2,w+.07,.07,d+.07,mat,r=.03,**k); box(s,u,z1-.035,d/2,w+.13,.07,d+.13,mat,r=.008,**k)
def fireplace(s,u,w,lit=1.):                            # pale marble, an iron grate, a brass fender
    j=w*.19; m=dict(rgb=(.62,.66,.68)); h=1.16
    for q in (-1,1): box(s,u+q*(w/2-j/2),h/2,.10,j,h,.20,MARBLE,**m); box(s,u+q*(w/2-j/2),h+.13,.115,j,.26,.23,MARBLE,**m); surround(lambda a,z,d:at(s,a,z,.23+d),u+q*(w/2-j/2)-j*.28,u+q*(w/2-j/2)+j*.28,h+.05,h+.21,[(0,.0),(.0,.012),(.018,.014),(.02,0)],MARBLE,NORM[s],**m); box(s,u+q*(w/2-j/2),.06,.12,j+.05,.12,.24,MARBLE,**m)
    box(s,u,h+.13,.10,w-2*j,.26,.20,MARBLE,**m); box(s,u,h+.30,.15,w+.16,.075,.32,MARBLE,r=.02,**m); a=u-w/2+j; b=u+w/2-j; wall(s,a,b,0,h,IRON,d=.02,size=1.2,thick=.05)
    for q in range(5): x=lin(a+.10,b-.10,.08); c=.26+.075*q; blk=at(s,x,c+0*x,.12+.05*np.sin((x-a-.1)/(b-a-.2)*pi)); tube(blk,.011,IRON,6)
    for q in (0,1): box(s,(a+.08,b-.08)[q],.30,.13,.05,.60,.05,IRON,r=.012); ball(at(s,(a+.08,b-.08)[q],.64,.13),.035,BRASS)
    x=lin(a+.12,b-.12,.05); X,Z=np.meshgrid(x,np.linspace(.27,.50,6),indexing='ij'); patch(at(s,X,Z+.03*np.sin(X*47+Z*31),.10+.03*np.sin(X*61)*np.cos(Z*53)),np.stack([X,Z],-1),GLOW,NORM[s],rgb=(1.5*lit,.32*lit,.05*lit),img=1)
    F=[(u-w/2+.05,.02),(u-w/2+.05,.50),(u+w/2-.05,.50),(u+w/2-.05,.02)]
    for z,r in ((.03,.02),(.20,.014),(.23,.01)):
        for (p,d0),(q,d1) in zip(F[:-1],F[1:]): f=np.linspace(0,1,12); tube(at(s,p+(q-p)*f,z+0*f,d0+(d1-d0)*f),r,BRASS,7)
    for p,d0 in F[1:3]: ball(at(s,p,.27,d0),.03,BRASS)
R0,ZC=6.083,.317; SA=R0*np.arcsin(W/R0)                 # the big flat arches over both ends of the room
def vault(u,y,dep=0.): t=u/R0; return np.stack(np.broadcast_arrays((R0+dep)*np.sin(t),y,ZC+(R0+dep)*np.cos(t)),-1)
UPW=lambda P:np.stack([-P[...,0]*.3,0*P[...,0],0*P[...,0]-1.],-1)
SUNK=[(0,0),(.075,0),(.080,-.012),(.092,-.012),(.098,.006),(.112,.050),(.125,.056),(.145,.058),(.150,.075),(.165,.078)]   # how a sunk panel steps back: distance from its edge, depth
def coffer(f,u0,u1,v0,v1,rgb,prof=SUNK,rose=0.,pc=None,panel=None):   # one sunk panel of a ceiling, with its half of the ribs round it
    e=np.array([p[0] for p in prof]); dp=np.array([p[1] for p in prof]); s=lambda a,b:np.unique(np.round(np.r_[a+e[e<(b-a)/2],lin(a+e[-1],b-e[-1],.16) if b-a>2*e[-1]+.02 else [(a+b)/2],b-e[e<(b-a)/2]],5)); U,V=np.meshgrid(s(u0,u1),s(v0,v1),indexing='ij'); q=np.minimum(np.minimum(U-u0,u1-U),np.minimum(V-v0,v1-V)); D=np.interp(q,e,dp); P=f(U,V,D); pc=piece() if pc is None else pc; n,m=U.shape
    solid(P.reshape(-1,3),slopes(P,UPW).reshape(-1,3),np.stack([U,V],-1).reshape(-1,2),grid(n,m),rim(n,m),.16,PLASTER,pc,rgb=rgb)
    if rose:
        r=rose; Q,TH=np.meshgrid(np.linspace(0,1,13),np.linspace(0,2*pi,49),indexing='ij'); pet=np.abs(np.cos(TH*4)); a=np.linspace(0,1,13)[:,None]; hgt=.055*(np.exp(-((Q-.12)/.10)**2)+(.55+.45*pet)*np.sin(np.clip((Q-.2)/.8,0,1)*pi)**.8*(Q>.2)); rr=Q*r*(.80+.20*pet**.6); c=((u0+u1)/2,(v0+v1)/2); P=f(c[0]+rr*np.cos(TH),c[1]+rr*np.sin(TH),dp[-1]-hgt); patch(P,np.stack([Q,TH],-1),PLASTER,UPW,pc=pc,rgb=PALE)
def barrel(y0,rows,rgb=GREY,sg=1):                      # an arch with rows of panels: long ones, then roses, then long ones
    y=y0
    for kind,d in rows:
        a,b=(y,y+sg*d) if sg>0 else (y-d,y); n=11
        if kind=='edge': pr=[(0,0),(.06,0),(.065,-.02),(.10,-.025),(.12,-.05),(.17,-.055),(.19,-.03),(.21,-.03),(.215,0),(d,0)]; t=lin(-SA,SA,.10); pp=dense(pr,.08); P=vault(t[:,None],a+pp[None,:,0],pp[None,:,1]); blocks(P,np.stack([np.repeat(t[:,None],len(pp),1),np.repeat(pp[None,:,0],len(t),0)],-1),PLASTER,np.linspace(0,len(t)-1,12),UPW,.14,rgb=rgb)
        else:
            for i in range(n):
                u=-SA+2*SA*np.array([i,i+1])/n
                if kind=='rose': coffer(vault,u[0]+.0,u[1],a,b,rgb,rose=.24)
                else: coffer(vault,*u,a,b,rgb)
        y=y+sg*d
# ==== the chamber
REG=1; still=dict(pc=0)
def sheet(f,ur,vr,mat,toward,step=.09,**k): U,V=np.meshgrid(lin(*ur,step),lin(*vr,step),indexing='ij'); patch(f(U,V),np.stack([U,-V],-1),mat,toward,**{**still,**k})
pen(.10,.60,(0,1,0),2,20); sheet(lambda x,y:np.stack([x,y,0*x],-1),(-W,W),(0,LEN),OAK,(0,0,1.),seed=(0,0),rgb=(1,1,1),img=2)
# the end you come in by. It is always behind you, so it never has to break
pen(.0,.5,(1,0,0),-4,4)
for a,b,c,d in ((-W,-OPX,0,6.9),(OPX,W,0,6.9),(-OPX,OPX,OZ1,6.9),(-OPX,OPX,0,OZ0)): sheet(lambda x,z:np.stack([x,0*x+.002,z],-1),(a,b),(c,d),PLASTER,(0,1.,0),.2,rgb=CREAM)
sheet(lambda u,y:vault(u,y),(-SA,SA),(.04,2.3),PLASTER,UPW,rgb=GREY)
for s in 'lr': sheet(lambda y,z:at(s,y,z,0),(.04,2.3),(0,4.9),PLASTER,NORM[s],rgb=CREAM)
# the bay under the first arch: a tall window over a fireplace on each side
YW=3.9
for s in 'lr':
    q=-1 if s=='l' else 1; pen(.35,.85,(0,0,1),0,5); SK=SKYL if s=='l' else SKYR
    for a,b,c,d in ((2.3,2.95,0,4.5),(4.85,6.0,0,4.5),(2.95,4.85,0,2.10),(2.95,4.85,4.25,4.5)): wall(s,a,b,c,d,rgb=CREAM)
    pen(.9,1.5,(0,0,1),2,4.4); window(s,2.95,4.85,2.10,4.25,3,4,SK); surround(lambda u,z,d:at(s,u,z,d),2.95,4.85,2.10,4.25,ARCHI,IVORY,NORM[s],cut=.8,rgb=CREAM)
    pen(.8,1.3,(0,1,0),2.5,5.3); fireplace(s,YW,2.05)
    pen(.5,.9,(0,0,1),0,4.4)
    for u in (2.52,5.32): drum(post(s,u,.40,.09,5,0),0.14,4.32,5,PLASTER,c=at(s,u,0,.05)[:2],rgb=CREAM); box(s,u,.07,.06,.46,.14,.13,PLASTER,rgb=CREAM); box(s,u,4.40,.06,.46,.16,.14,PLASTER,rgb=CREAM)
    pen(.02,.5,(0,1,0),2,6); mould(at(s,2.3,0,0),at(s,6.02,0,0),NORM[s],(0,0,1),dense([(0,4.48),(.05,4.49),(.05,4.58),(.08,4.60),(.09,4.66),(.17,4.72),(.19,4.76),(.19,4.83),(.23,4.87),(.23,4.905),(0,4.91)],.04),PLASTER,toward=NORM[s],rgb=CREAM)
pen(.02,.55,(1,0,0),-4,4); barrel(2.3,[('edge',.35)]); barrel(6.0,[('edge',.45)],sg=-1); pen(1.15,1.7,(1,0,0),-4,4); barrel(2.65,[('long',.95),('rose',1.0),('long',.95)])
# the edge of that arch, seen against the ceiling behind it
pen(.0,.45,(1,0,0),-4,4); t=lin(-SA,SA,.10); pr=dense([(0,0),(-.03,0),(-.035,.03),(-.02,.05),(0,.055),(0,.10),(0,.40)],.06); P=vault(t[:,None],6.0+pr[None,:,0]*-1,pr[None,:,1]); blocks(P,np.stack([np.repeat(t[:,None],len(pr),1),np.repeat(pr[None,:,1],len(t),0)],-1),PLASTER,np.linspace(0,len(t)-1,12),(0,1.,-.3),.10,rgb=CREAM)
# two pairs of posts with an open gable on each side, in front of a green door
def gable(s,y0,y1):
    m=(y0+y1)/2; pen(.5,1.0,(0,0,1),0,4); 
    wall(s,y0,m-.42,0,4.5,rgb=CREAM); wall(s,m+.42,y1,0,4.5,rgb=CREAM); wall(s,m-.42,m+.42,2.55,4.5,rgb=CREAM); wall(s,m-.42,m+.42,0,2.55,PLASTER,d=-.10,rgb=GREEN,size=1.0); wall(s,y0,y1,4.5,6.9,rgb=CREAM,size=.8)
    for z0,z1 in ((.25,1.05),(1.25,2.35)): surround(lambda u,z,d:at(s,u,z,d-.10),m-.28,m+.28,z0,z1,[(0,0),(0,.012),(.03,.02),(.05,.012),(.055,0)],PLASTER,NORM[s],rgb=GREEN)
    surround(lambda u,z,d:at(s,u,z,d),m-.42,m+.42,.0,2.55,ARCHI,IVORY,NORM[s],cut=.9,rgb=CREAM)
    late(1 if y0<9 else 5); [anta(s,u,0,3.75,rgb=(1,1,1)) for u in (y0+.30,y1-.30)]; late(0)
    pen(.9,1.3,(0,1,0),y0,y1); E=[(0,3.74),(.52,3.76),(.52,3.86),(.55,3.87),(.55,3.98),(.60,4.02),(.62,4.08),(.70,4.12),(.72,4.20),(.72,4.24),(0,4.26)]
    mould(at(s,y0,0,0),at(s,y1,0,0),NORM[s],(0,0,1),dense(E,.06),PLASTER,toward=NORM[s],cut=.6,thick=.12,caps=3,rgb=PALE)
    for sg in (-1,1):                                   # the gable is open in the middle, for the urn
        a,b=at(s,m+sg*(y1-y0)/2,4.26,0),at(s,m+sg*.20,4.80,0); mould(a,b,NORM[s],(0,0,1),dense([(.0,0),(.60,0),(.62,.05),(.68,.08),(.70,.14),(0,.15)],.06),PLASTER,toward=np.array(NORM[s])+[0,0,.4],cut=.45,thick=.06,caps=3,rgb=PALE)
        shard(lambda u,v,sg=sg:at(s,m+sg*(.20+u),4.26+v*(1-u/((y1-y0)/2-.20))*.54,.30),(0,(y1-y0)/2-.20),(0,1),PLASTER,size=.6,thick=.08,toward=NORM[s],rgb=PALE)
    c=at(s,m,0,.34); lathe([(4.26,.0),(4.26,.10),(4.31,.10),(4.33,.05),(4.40,.035),(4.44,.08),(4.55,.145),(4.68,.155),(4.76,.10),(4.80,.075),(4.86,.12),(4.88,.115),(4.90,.04),(4.96,.03),(5.0,.0)],c[0],c[1],n=28,mat=GOLD,step=.02)
for s in 'lr': gable(s,6.0,7.6); gable(s,15.2,16.8)
# ---- the middle: arched recesses below, a wide window above them
YC=11.4; AR=1.4; ZA=2.3
CT=dense([(0,4.08),(.04,4.10),(.04,4.20),(.06,4.21),(.06,4.33),(.09,4.35),(.10,4.40),(.20,4.44),(.22,4.48),(.22,4.54),(.26,4.58),(.26,4.62),(0,4.64)],.04)
head=lambda u:5.45+.70*np.sqrt(np.clip(1-((np.asarray(u,'f8')-YC)/2.95)**2,0,1))**2
for s in 'lr':
    pen(.45,1.0,(0,1,0),7.6,15.2); JO=dict(ju=1.1,jv=.31)
    for a,b in ((7.6,YC-AR),(YC+AR,15.2)): wall(s,a,b,0,2.17,STONE,rgb=(1,1,1),**JO); wall(s,a,b,2.17,4.1,rgb=CREAM)
    f=lambda u,v:at(s,YC-AR*np.cos(u/AR),(ZA+AR*np.sin(u/AR))*(1-v/1.1)+4.1*v/1.1,0); shard(f,(0,pi*AR),(0,1.1),PLASTER,toward=NORM[s],rgb=CREAM,size=.65)
    wall(s,YC-AR,YC+AR,0,3.75,d=-.66,rgb=(.72,.65,.50)); 
    for y,sg in ((YC-AR,1),(YC+AR,-1)): shard(lambda u,v,y=y:at(s,0*u+y,v,-u),(0,.66),(0,ZA),STONE,toward=(0,sg,0),**JO)
    shard(lambda u,v:at(s,YC-AR*np.cos(u/AR),ZA+AR*np.sin(u/AR),-v),(0,pi*AR),(0,.66),PLASTER,toward=lambda P:np.stack([0*P[...,0],YC-P[...,1],ZA-P[...,2]],-1),rgb=(.62,.60,.50))
    pen(.8,1.1,(0,1,0),YC-AR,YC+AR); a=lin(-.12,pi+.12,.05); pr=np.array([(0,-.01),(0,.03),(.05,.035),(.055,.05),(.13,.055),(.135,.075),(.17,.08),(.19,.06),(.192,0)]); P=at(s,YC-(AR+pr[None,:,0])*np.cos(a)[:,None],ZA+(AR+pr[None,:,0])*np.sin(a)[:,None],pr[None,:,1]); blocks(P,np.stack([np.repeat(a[:,None]*AR,len(pr),1),np.repeat(pr[None,:,0]*1.4,len(a),0)],-1),PLASTER,np.linspace(0,len(a)-1,10),NORM[s],.05,rgb=PALE)
    pen(.35,.8,(0,1,0),7.6,15.2); mould(at(s,7.6,0,0),at(s,15.2,0,0),NORM[s],(0,0,1),CT,PLASTER,toward=NORM[s],rgb=PALE); mould(at(s,7.6,0,0),at(s,YC-AR-.02,0,0),NORM[s],(0,0,1),[(0,2.13),(.04,2.14),(.055,2.18),(.055,2.22),(.03,2.25),(0,2.26)],PLASTER,toward=NORM[s],rgb=PALE); mould(at(s,YC+AR+.02,0,0),at(s,15.2,0,0),NORM[s],(0,0,1),[(0,2.13),(.04,2.14),(.055,2.18),(.055,2.22),(.03,2.25),(0,2.26)],PLASTER,toward=NORM[s],rgb=PALE)
    wall(s,7.6,YC-2.1,4.62,6.9,rgb=CREAM); wall(s,YC+2.1,15.2,4.62,6.9,rgb=CREAM); wall(s,YC-2.1,YC+2.1,4.62,4.85,rgb=CREAM); shard(lambda u,v:at(s,u,head(u)+(6.9-head(u))*v,0),(YC-2.1,YC+2.1),(0,1),PLASTER,toward=NORM[s],rgb=CREAM)
    pen(.95,1.45,(0,1,0),YC-2.1,YC+2.1); window(s,YC-2.1,YC+2.1,4.85,6.1,7,2,SKYL*1.1 if s=='l' else SKYR,head=head,wide=0)
# the flat ceiling up there, round the canopy
pen(1.2,1.75,(0,1,0),6,16.8); fl=lambda x,y,d:np.stack(np.broadcast_arrays(x,y,6.9+d),-1); CS=2.85
for i in range(8):
    y=7.6+np.array([i,i+1])*.95
    for x0,x1 in ((-W,-CS-.2),(CS+.2,W)): coffer(fl,x0,x1,*y,SAGE)
for i in range(8):
    x=-W+np.array([i,i+1])
    for y0,y1 in ((6.0,7.05),(7.05,YC-CS-.2),(YC+CS+.2,15.75),(15.75,16.8)): coffer(fl,*x,y0,y1,SAGE)
# ---- the canopy: a shallow shell that hangs from the ceiling and touches nothing. Its four corners just stop in the air
RS=np.sqrt(28.9); ZS=1.39; shell=lambda x,y:ZS+np.sqrt(RS**2-x**2-(y-YC)**2); RR=1.78
def edge_r(t): return CS/np.maximum(np.abs(np.cos(t)),np.abs(np.sin(t)))
def shellf(u,v): t=u/2.4; r=RR+(edge_r(t)-RR)*v/1.5; x,y=r*np.cos(t),YC+r*np.sin(t); return np.stack([x,y,shell(x,y)],-1)
pen(.55,1.1,(1,0,0),-2.8,2.8); D8=pi/4*2.4
late(7); [shard(shellf,(q*D8,(q+1)*D8),(0,1.5),CANOPY,size=.62,thick=.09,step=.06,toward=lambda P:np.array([0,YC,2.])-P) for q in range(8)]; late(0)
BAND=[(-.02,.02),(0,-.03),(.03,-.055),(.17,-.055),(.21,-.03),(.23,.03),(.26,.04),(.26,.09),(.235,.10)]
for q in range(4):
    c,s_=[(1,0),(0,1),(-1,0),(0,-1)][q]; t=lin(-CS,CS,.09); za=ZS+np.sqrt(RS**2-CS**2-t**2); pr=dense(BAND,.05); o=CS+pr[None,:,0]; tt=t[:,None]*(o/CS); X=c*o-s_*tt; Y=YC+s_*o+c*tt; Z=za[:,None]+pr[None,:,1]; pen(.35,.8,(1,0,0),-3,3); blocks(np.stack([X,Y,Z],-1),np.stack([np.repeat(t[:,None],len(pr),1),np.repeat(pr[None,:,0],len(t),0)],-1),PLASTER,np.linspace(0,len(t)-1,8),lambda P,c=c,s_=s_:np.broadcast_to(np.array([c*.4,s_*.4,-1.]),P.shape),.09,rgb=PALE)
    zz=lambda u:ZS+np.sqrt(np.maximum(RS**2-CS**2-(u*CS/3.085)**2,0)); shard(lambda u,v,c=c,s_=s_:np.stack([c*3.085-s_*u,YC+s_*3.085+c*u,zz(u)+.10+(6.9-zz(u)-.10)*v],-1),(-3.085,3.085),(0,1.2),PLASTER,size=.75,thick=.10,toward=(c,s_,0),rgb=GREY)
    pen(1.3,1.6,(1,0,0),-3,3); g=lambda x,z:zz(x)+.10+.13+(6.9-zz(x)-.36)*z
    for a,b in ((-2.75,-1.05),(-.95,.95),(1.05,2.75)):
        for sd in range(4): f=lin(0,1,.09); A,Bz=(a+(b-a)*f,0*f) if sd==0 else (a+(b-a)*f,0*f+1) if sd==1 else (0*f+a,f) if sd==2 else (0*f+b,f); tube(np.stack([c*3.10-s_*A,YC+s_*3.10+c*A,g(A,Bz)],-1),.014,PLASTER,6,rgb=PALE)
# the ring, and above it the lantern: a little dome of gold glass
pen(.75,1.2,(1,0,0),-1.8,1.8); ZR=shell(RR,YC)
late(7); lathe([(ZR+.03,1.80),(ZR-.045,1.79),(ZR-.06,1.75),(ZR-.055,1.69),(ZR-.01,1.66),(ZR-.01,1.58),(ZR-.045,1.56),(ZR-.045,1.50),(ZR+.01,1.47),(ZR+.02,1.38),(ZR+.06,1.36),(ZR+.06,1.30),(ZR+.03,1.28),(ZR+.03,1.22),(ZR+.08,1.20),(ZR+.36,1.20)],0,YC,n=112,mat=PLASTER,step=.03,cuts=16,thick=.06,axis=lambda Q:np.array([0,YC,2.])-Q,rgb=PALE)
ZL=ZR+.36; dome=lambda t,p:np.stack(np.broadcast_arrays(1.20*np.cos(p)*np.cos(t),YC+1.20*np.cos(p)*np.sin(t),ZL+1.0*np.sin(p)),-1); FI=[0,.40,.80,1.18]; inw=lambda P:np.array([0,YC,ZL-.6])-P
late(8); TINT=[(3.3,1.95,.50),(2.9,1.35,.24),(3.5,2.7,1.35),(3.1,1.75,.60),(2.6,1.0,.34),(3.6,2.3,.8)]
for i in range(16):
    for j in range(3): t0=i*pi/8; shard(lambda u,v,t0=t0,j=j:dome(t0+u/1.0,FI[j]+(FI[j+1]-FI[j])*v/.4),(0,pi/8),(0,.4),AMBER,size=.42,thick=.008,step=.1,jag=0,toward=inw,inner=AMBER,rgb=TINT[(i*5+j*3+i//3)%6],kind=2)
    p=np.linspace(0,1.18,14); tube(dome(0*p+i*pi/8,p)*[1,1,1]-nrm(dome(0*p+i*pi/8,p)-np.array([0,YC,ZL]))*.012,.017,GOLD,6)
for p in FI[1:]: t=np.linspace(0,2*pi,65); [tube(dome(t[a:a+17],0*t[a:a+17]+p)-[0,0,.012],.014,GOLD,6) for a in (0,16,32,48)]
sheet(lambda r,t:np.stack([r*np.cos(t),YC+r*np.sin(t),0*r+ZL+.925],-1),(.001,.47),(0,2*pi),AMBER,(0,0,-1.),.1,rgb=(3.6,3.3,2.6),pc=None)
late(0); light((-.95,YC-.95,ZL-.02),(0,1.9,0),(1.9,0,0),np.array([3.2,2.15,.95])*1.0)
# ---- the far bay: the second arch, two smaller fireplaces, and the end wall with its columns
za=lambda x:ZC+np.sqrt(R0**2-np.asarray(x,'f8')**2)
pen(.25,.75,(1,0,0),-4,4); P=vault(t:=lin(-SA,SA,.10)[:,None],0*t+16.8); pr=dense([(-.02,.0),(0,-.02),(.035,-.025),(.04,.0),(.10,.0),(.105,-.03),(.16,-.035),(.18,.0),(.185,.0)],.05); P=vault(t,16.8+pr[None,:,1],pr[None,:,0]); blocks(P,np.stack([np.repeat(t,len(pr),1),np.repeat(pr[None,:,0],len(t),0)],-1),PLASTER,np.linspace(0,len(t)-1,12),(0,-1.,-.2),.08,rgb=PALE)
shard(lambda x,v:np.stack([x,0*x+16.8,za(x)+.17+(6.9-za(x)-.17)*v],-1),(-W,W),(0,1),PLASTER,size=.8,toward=(0,-1.,0),rgb=SAGE)
late(4); pen(.7,1.2,(1,0,0),-4,4); barrel(16.8,[('edge',.35)]); pen(1.2,1.7,(1,0,0),-4,4); barrel(17.15,[('long',.95),('rose',1.0),('long',.95)]); pen(.7,1.2,(1,0,0),-4,4); barrel(20.4,[('edge',.35)],sg=-1); late(0)
for s in 'lr':
    y=18.6; SK=SKYL if s=='l' else SKYR; pen(.6,1.1,(0,0,1),0,5)
    for a,b,c,d in ((16.8,y-.75,0,4.9),(y+.75,LEN,0,4.9),(y-.75,y+.75,0,2.1),(y-.75,y+.75,4.1,4.9)): wall(s,a,b,c,d,rgb=CREAM)
    window(s,y-.75,y+.75,2.1,4.1,3,4,SK*.9); surround(lambda u,z,d:at(s,u,z,d),y-.75,y+.75,2.1,4.1,ARCHI,IVORY,NORM[s],cut=.8,rgb=CREAM); fireplace(s,y,1.5,.8); mould(at(s,16.8,0,0),at(s,LEN,0,0),NORM[s],(0,0,1),[(0,4.55),(.05,4.56),(.05,4.64),(.09,4.70),(.17,4.76),(.19,4.84),(.22,4.90),(0,4.91)],PLASTER,toward=NORM[s],caps=1,rgb=CREAM)
pen(.3,.9,(1,0,0),-4,4); HE=lambda x:za(x)
for a,b,c,d in ((-4,-3.45,0,4),(-2.65,-.62,0,4),(.62,2.65,0,4),(3.45,4,0,4),(-3.45,-2.65,2.25,4),(2.65,3.45,2.25,4),(-.62,.62,3.15,4),(-4,-1.35,4,4.85),(1.35,4,4,4.85),(-1.35,1.35,4,4.65)): wall('e',a,b,c,d,rgb=CREAM)
shard(lambda x,v:at('e',x,4.85+np.maximum(za(x)-4.85,.02)*v,0),(-W,-1.35),(0,1),PLASTER,toward=NORM['e'],rgb=CREAM); shard(lambda x,v:at('e',x,4.85+np.maximum(za(x)-4.85,.02)*v,0),(1.35,W),(0,1),PLASTER,toward=NORM['e'],rgb=CREAM); shard(lambda x,v:at('e',x,5.55+(za(x)-5.55)*v,0),(-1.35,1.35),(0,1),PLASTER,toward=NORM['e'],rgb=CREAM)
window('e',-1.35,1.35,4.65,5.55,8,2,SKYR*.75,wide=0,deep=.2)
pen(.35,.95,(0,0,1),0,4)
for q in (-1,1):
    for x in (.98,2.05):
        late(5); a=np.linspace(0,2*pi,161)[:-1]; r=.165*(1-.075*np.abs(np.sin(a*10))**.7); c=at('e',q*x,0,.26); drum(np.stack([c[0]+r*np.cos(a),c[1]+r*np.sin(a)],-1),.16,3.22,5,SCAG,scale=lambda z:1-.14*((z-.16)/3.06)**1.7); rbox((c[0],c[1],.05),(.48,.48,.10),mat=PLASTER,rgb=PALE); lathe([(.10,.0),(.10,.215),(.125,.225),(.15,.20),(.165,.185),(.18,.0)],c[0],c[1],n=32,rgb=PALE); late(0)
        pc=piece(); lathe([(3.20,.0),(3.20,.145),(3.23,.155),(3.25,.150),(3.31,.20),(3.33,.0)],c[0],c[1],n=32,pc=pc,rgb=PALE); rbox((c[0],c[1],3.40),(.42,.40,.06),mat=PLASTER,pc=pc,rgb=PALE)
        for e in (-1,1): Q,F=np.meshgrid(np.linspace(0,1,10),np.linspace(0,2*pi,25),indexing='ij'); o=.02*np.cos(F*e-2*pi*2.2*Q**.85); [patch(np.stack([c[0]+e*.17+np.cos(F)*Q*.085,c[1]-.0+g_*(.17+o),3.30+np.sin(F)*Q*.085],-1),np.stack([Q,F],-1)*.1,PLASTER,(0,float(g_),0),pc=pc,rgb=PALE) for g_ in (-1,1)]
    pen(.8,1.2,(1,0,0),-3,3); mould(at('e',q*1.52-1.02*1,0,0),at('e',q*1.52+1.02,0,0),(0,-1.,0),(0,0,1),dense([(0,3.43),(.44,3.43),(.44,3.53),(.46,3.54),(.46,3.66),(.50,3.70),(.58,3.76),(.60,3.84),(.60,3.88),(0,3.90)],.06),PLASTER,toward=(0,-1.,0),cut=.7,thick=.1,caps=3,rgb=PALE)
    for sg in (-1,1): mould(at('e',q*1.52+sg*1.08,3.88,0),at('e',q*1.52,4.32,0),(0,-1.,0),(0,0,1),[(0,0),(.52,0),(.54,.05),(.60,.08),(.62,.13),(0,.14)],PLASTER,toward=(0,-1.,.4),cut=.6,caps=3,rgb=PALE); shard(lambda u,v,sg=sg:at('e',q*1.52+sg*u,3.88+v*(1-u/1.08)*.44,.44),(0,1.08),(0,1),PLASTER,size=.6,thick=.08,toward=(0,-1.,0),rgb=PALE)
mould(at('e',-.5,0,0),at('e',.5,0,0),(0,-1.,0),(0,0,1),[(0,3.43),(.20,3.43),(.20,3.66),(.26,3.72),(.34,3.80),(.34,3.88),(0,3.90)],PLASTER,toward=(0,-1.,0),rgb=PALE)
pen(1.0,1.4,(0,0,1),0,3)                                # three doorways: the middle one is open on a blue room
sheet(lambda x,z:at('e',x,z,-.5),(-.62,.62),(0,3.15),SKY,(0,-1.,0),.5,rgb=tuple(SKYB*.8),pc=None,img=3); sheet(lambda x,z:at('e',x,z,-.5),(2.65,3.45),(0,2.25),SKY,(0,-1.,0),.5,rgb=tuple(SKYB),pc=None,img=3); wall('e',-3.45,-2.65,0,2.25,PLASTER,d=-.12,rgb=GREEN); shard(lambda u,v:np.stack([-.60+.0*u+.12*u,LEN+.02+u*.55-.0,v],-1),(0,1),(0,3.1),PLASTER,toward=(1.,-.2,0),rgb=GREEN,size=.8); shard(lambda u,v:np.stack([.62-.45*u,LEN+.05+.35*u,v],-1),(0,1),(0,3.1),PLASTER,toward=(-.5,-1.,0),rgb=GREEN,size=.8)
for a,b,z in ((-.62,.62,3.15),(2.65,3.45,2.25),(-3.45,-2.65,2.25)): surround(lambda u,z_,d:at('e',u,z_,d),a,b,0,z,ARCHI,IVORY,NORM['e'],cut=.9,rgb=CREAM); light(at('e',a,0,-.3),(b-a,0,0),(0,0,z),SKYB*(.5 if a>-3 else 0))
rbox((0,19.2,.075),(5.6,2.4,.15),mat=PLASTER,rgb=PALE,pc=0)
# ---- four chandeliers on long rods, all glass drops
pen(1.4,1.75,(0,0,1),2,5); late(3)
for x in (-1,1):
    for y in (-1,1):
        cx,cy=x*(CS+.05),YC+y*(CS+.05); lathe([(4.70,.0),(4.72,.05),(4.80,.09),(4.90,.12),(4.98,.09),(5.02,.0)],cx,cy,n=20,mat=GOLD,step=.02); tube(np.stack([0*np.zeros(20)+cx,np.zeros(20)+cy,np.linspace(4.72,3.95,20)],-1),.009,BRASS,6)
        for z,r in ((3.95,.10),(3.20,.29),(2.93,.17)): lathe([(z-.012,r-.012),(z-.012,r+.012),(z+.012,r+.012),(z+.012,r-.012),(z-.012,r-.012)],cx,cy,n=36,mat=BRASS,step=.02)
        for lv in range(15):
            f=lv/14; z,r=(3.93-.73*(f/.70),.09+.20*(f/.70)**1.6) if f<.70 else (3.20-.42*(f-.70)/.30,.29-.20*((f-.70)/.30)**1.3); n=int(10+r*62)
            for i in range(n):
                a=(i+.5*(lv%2))/n*2*pi; c=np.array([cx+r*np.cos(a),cy+r*np.sin(a),z]); h,w=.034,.013; e=np.array([[0,0,h],[w,0,0],[0,w,0],[-w,0,0],[0,-w,0],[0,0,-h*1.3]])@np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1]]); tr=np.array([[0,1,2],[0,2,3],[0,3,4],[0,4,1],[5,2,1],[5,3,2],[5,4,3],[5,1,4]]); Q=e[tr].reshape(-1,3); fn=np.repeat(nrm(np.cross(Q[1::3]-Q[::3],Q[2::3]-Q[::3])),3,0); fn=fn*np.sign((fn*Q).sum(-1,keepdims=True)); add(Q+c,fn,Q[:,:2]*0,np.arange(24).reshape(-1,3),CRYSTAL,pc=piece(4))
# ---- what was standing about in there: a gilt throne on a blue carpet, a tall ivory cabinet, a table under a blue cloth
pen(1.35,1.75,(0,0,1),0,2.6); late(6)
sheet(lambda x,y:np.stack([x,y,0*x+.012],-1),(-3.95,-1.75),(9.85,12.95),CARPET,(0,0,1.),rgb=(.05,.14,.24),img=1); late(0)
def rug(x0,x1,y0,y1): sheet(lambda x,y:np.stack([x,y,0*x+.010],-1),(x0,x1),(y0,y1),CARPET,(0,0,1.),rgb=(.42,.36,.24),img=2)
for q in (-1,1): rug(*sorted((q*3.35,q*2.55)),2.9,4.9); rbox((q*3.72,3.9,.014),(.56,2.1,.03),mat=MARBLE,pc=0,rgb=(.62,.66,.68))
late(2); TH=piece(3); tx,ty=-3.05,YC; RED=(.33,.030,.028); g=dict(pc=TH); v=dict(pc=TH,rgb=RED,step=.05)
rbox((tx,ty,.30),(.78,.86,.10),mat=GOLD,**g); rbox((tx+.02,ty,.42),(.70,.76,.16),r=.06,mat=VELVET,**v); rbox((tx-.34,ty,1.15),(.10,.80,1.45),mat=GOLD,**g); rbox((tx-.28,ty,1.12),(.10,.62,1.15),r=.045,mat=VELVET,**v)
for q in (-1,1): rbox((tx,ty+q*.41,.72),(.66,.09,.10),r=.035,mat=VELVET,**v); rbox((tx+.32,ty+q*.41,.40),(.09,.09,.62),mat=GOLD,**g); rbox((tx-.34,ty+q*.41,.62),(.09,.09,1.10),mat=GOLD,**g); ball((tx-.34,ty+q*.41,1.96),.055,GOLD,**g); ball((tx+.33,ty+q*.41,.78),.06,GOLD,**g); rbox((tx+.32,ty+q*.41,.05),(.12,.12,.10),mat=GOLD,**g)
Q,F=np.meshgrid(np.linspace(0,1,14),np.linspace(0,pi,61),indexing='ij'); r=.36*Q*(1-.10*np.abs(np.cos(F*6))); patch(np.stack([0*r+tx-.30+.03*np.sin(Q*pi)*np.abs(np.sin(F*12)),ty+r*np.cos(F),1.86+r*np.sin(F)*1.1],-1),np.stack([Q,F],-1),GOLD,(1.,0,0),**g); ball((tx-.28,ty,2.0),.10,GOLD,**g)
late(5); pen(1.3,1.7,(0,0,1),0,3.4); cbx=3.42
for y,w,h in ((YC,.95,3.05),(YC-.80,.62,2.35),(YC+.80,.62,2.35)):
    pc=piece(3); d=.62 if y==YC else .48; x=W+.10-d/2; IV=dict(rgb=(.72,.66,.50),pc=pc); rbox((x,y,h/2),(d,w,h),mat=IVORY,r=.008,**IV); rbox((x,y,h+.04),(d+.12,w+.12,.09),mat=IVORY,r=.02,**IV); rbox((x,y,.09),(d+.08,w+.08,.18),mat=IVORY,r=.012,**IV); rbox((x,y,h*.44),(d+.05,w+.05,.06),mat=IVORY,r=.012,**IV)
    fr=lambda u,z,dd,x=x,d=d:np.stack(np.broadcast_arrays(x-d/2-np.asarray(dd,'f8'),u,z),-1); surround(fr,y-w*.32,y+w*.32,.30,h*.44-.12,[(-.03,0),(-.02,.012),(0,.016),(.025,.012),(.03,0)],IVORY,(-1.,0,0),**IV); surround(fr,y-w*.32,y+w*.32,h*.44+.14,h-.16,[(-.03,0),(-.02,.012),(0,.016),(.025,.012),(.03,0)],IVORY,(-1.,0,0),**IV); X,Z=np.meshgrid(np.linspace(y-w*.29,y+w*.29,5),np.linspace(h*.44+.17,h-.19,9),indexing='ij'); patch(fr(X,Z,.004),np.stack([X,-Z],-1),GOLD,(-1.,0,0),pc=pc)
late(6); pen(1.3,1.7,(1,0,0),-1.5,1.5); TBY=YX+.85; rbox((0,TBY,.74),(2.9,.95,.05),mat=MAHOG,pc=0)
a=np.linspace(0,1,241); pe=np.interp(a,[0,.377,.5,.877,1],[0,1,2,3,4]); cor=np.array([[-1.47,-.49],[1.47,-.49],[1.47,.49],[-1.47,.49],[-1.47,-.49]]); i=np.minimum(pe.astype(int),3); xy=cor[i]*(1-(pe-i))[:,None]+cor[i+1]*(pe-i)[:,None]; no=nrm(xy/[2.4,.6]); fo=np.sin(a*210)+.6*np.sin(a*333+1); z=np.linspace(.772,.02,20); f=((.772-z)/.75)[:,None]; P=np.stack([xy[None,:,0]+no[None,:,0]*(.05*f+.035*fo[None]*f**.8),TBY+xy[None,:,1]+no[None,:,1]*(.05*f+.035*fo[None]*f**.8),np.broadcast_to(z[:,None],(20,241))],-1); patch(P,np.stack([np.broadcast_to(a*7.8,(20,241)),np.broadcast_to(-z[:,None],(20,241))],-1),VELVET,lambda Q:Q-np.array([0,TBY,.4]),pc=0,rgb=(.03,.10,.22)); sheet(lambda x,y:np.stack([x,y,0*x+.772],-1),(-1.47,1.47),(TBY-.49,TBY+.49),VELVET,(0,0,1.),.06,rgb=(.03,.10,.22))
late(0)
for i,(x,y,r_,l) in enumerate(((-1.22,.1,.3,.9),(-1.16,-.12,.5,.8),(1.20,.05,-.4,.9),(1.27,.2,-.15,.7))): a=np.linspace(-l/2,l/2,8); tube(np.stack([x+a*np.sin(r_),TBY+y+a*np.cos(r_)*.6,0*a+.81+.03*(i%2)],-1),.036,PLASTER,14,pc=0,rgb=(.78,.72,.58))
# ---- both gilt frames: the one you walk in through and the one you walk out through
def gilt(y,reg):                                        # y: the face of the picture; the frame stands proud on your side
    global REG; keep=REG; REG=reg; f=lambda u,z,d:np.stack([u,y-d,z],-1); G=[(-.012,-.01),(-.012,.012),(.0,.02),(.018,.02),(.022,.030),(.030,.034),(.040,.030),(.046,.018),(.075,.022),(.105,.045),(.125,.075),(.135,.088),(.150,.094),(.165,.088),(.175,.070),(.190,.066),(.200,.050),(.200,-.05)]
    surround(f,-OPX,OPX,OZ0,OZ1,dense(G,.02),GOLD,(0,-1.,0),step=.06,**still)
    for (a,b),n in ((((-OPX-.03,OZ0-.03),(OPX+.03,OZ0-.03)),62),(((OPX+.03,OZ0-.03),(OPX+.03,OZ1+.03)),108),(((OPX+.03,OZ1+.03),(-OPX-.03,OZ1+.03)),62),(((-OPX-.03,OZ1+.03),(-OPX-.03,OZ0-.03)),108)):
        for i in range(n): p=np.array(a)+(np.array(b)-a)*(i+.5)/n; ball((p[0],y-.034,p[1]),.0115,GOLD,8,**still)
    for sx in (-1,1):                                   # leaves on the corners
        for sz,z in ((-1,OZ0-.10),(1,OZ1+.10)):
            Q,F=np.meshgrid(np.linspace(0,1,14),np.linspace(0,2*pi,97),indexing='ij'); lob=.62+.38*np.abs(np.cos(F*3.5))**.7; r=.165*Q*lob; patch(np.stack([sx*(OPX+.10)+r*np.cos(F),y-.085-.035*np.sin(np.clip(Q*1.05,0,1)*pi)-.03*np.exp(-(Q/.2)**2)-.010*np.cos(F*14)*Q,z+r*np.sin(F)],-1),np.stack([Q,F],-1),GOLD,(0,-1.,0),**still)
    if y==0:
        X,Z=np.meshgrid(np.linspace(-.46,.46,5),np.linspace(.055,.185,3),indexing='ij'); patch(np.stack([X,0*X-.100,Z],-1),np.stack([(X+.46)/.92,(.185-Z)/.13],-1),PLATE,(0,-1.,0),**still)
    else: sheet(lambda x,z:np.stack([x,0*x+y+.03,z],-1),(-OPX-.2,OPX+.2),(OZ0-.2,OZ1+.2),MAHOG,(0,1.,0),.3)
    REG=keep
pen(1.2,1.6,(0,0,1),0,3.4); gilt(YX,1)
for q in (-1,1): rbox((q*.80,YX+.26,1.5),(.07,.09,3.0),mat=MAHOG,pc=0)
# ---- crimson velvet, tied back on both sides, the way the painter framed the view
def fold(x,z,k=0): return .055*np.sin(x*31+2.2*np.sin(z*.8+k))+.030*np.sin(x*57+1.3*np.sin(z*1.4)+k)+.012*np.sin(x*97+z*2)
CR=(.30,.022,.040); pen(1.1,1.7,(0,0,1),0,4.4)
for q in (-1,1):
    U,Z=np.meshgrid(np.linspace(0,1,150),lin(0,4.3,.05),indexing='ij'); tie=np.exp(-((Z-1.35)/.42)**2); inn=1.12-.17*np.clip((Z-1.35)/1.6,0,1)**1.3+.24*tie-.05*np.clip((1.35-Z)/1.3,0,1); X=inn+U*(1.15-.55*tie); Y=.42+fold(U*1.5*(1+.0*tie),Z,q)*(1-.35*tie)+.08*tie*np.sin(U*pi); patch(np.stack([q*X,Y,Z],-1),np.stack([U*1.9,-Z],-1),VELVET,(0,-1.,0),rgb=CR,**still)
    a=np.linspace(0,1,40); tube(np.stack([q*(1.33+.62*a),.33-.10*np.sin(a*pi),1.35+.16*a],-1),.022,GOLD,8,**still); lathe([(1.36,.0),(1.34,.04),(1.28,.045),(1.26,.03),(1.24,.055),(1.02,.075),(1.02,.0)],q*1.36,.24,n=24,mat=GOLD,step=.02,**still)
for c,wd,dr in ((-.80,1.75,.62),(.80,1.75,.62)):          # the swag across the top, with a gold fringe
    U,V=np.meshgrid(np.linspace(-1,1,120),np.linspace(0,1,60),indexing='ij'); sag=dr*(1-U**2)*(.35+.65*V)+.30*V; Z=3.95-sag+.02*np.sin(V*40+U*3); Y=.34-.10*np.sin(V*pi)*(1-U**2)-.028*np.sin(V*38+U*U*6)*(1-.3*np.abs(U)); patch(np.stack([c+U*wd/2,Y,Z],-1),np.stack([U*.9,V],-1),VELVET,(0,-1.,0),rgb=CR,**still)
    u=np.linspace(-1,1,161); z0=3.95-dr*(1-u**2)-.30; P=np.stack([np.stack([c+u*wd/2,0*u+.33+j,z0-h+.004*np.sin(u*300)],-1) for j,h in ((0,0),(-.012,.02),(0,.075))],1); patch(P,np.stack([np.repeat(u[:,None]*.9,3,1),np.repeat(np.array([[0,.02,.075]]),161,0)],-1),GOLD,(0,-1.,0),img=4,**still)
# ==== the gallery you start in, at night. One lamp, one sheet of paper
REG=0; PEN=lambda P:np.full(len(P),9.); GW,GH,GL_=2.3,4.3,-8.6
F0=lambda u,z,d:np.stack(np.broadcast_arrays(u,-.004-np.asarray(d,'f8'),z),-1); FL=lambda y,z,d:np.stack(np.broadcast_arrays(np.asarray(d,'f8')-GW,y,z),-1); FR_=lambda y,z,d:np.stack(np.broadcast_arrays(GW-np.asarray(d,'f8'),y,z),-1)
sheet(lambda x,y:np.stack([x,y,0*x],-1),(-GW,GW),(GL_,0),OAK,(0,0,1.),.06,seed=(0,0),img=1)
for a,b,c,d in ((-GW,-OPX,0,GH),(OPX,GW,0,GH),(-OPX,OPX,OZ1,GH),(-OPX,OPX,0,OZ0)): sheet(lambda x,z:F0(x,z,0),(a,b),(c,d),DAMASK,(0,-1.,0),.05,seed=(0,0))
sheet(lambda x,z:np.stack([x,0*x+GL_,z],-1),(-GW,GW),(0,GH),DAMASK,(0,1.,0),.12,seed=(0,0)); sheet(lambda x,y:np.stack([x,y,0*x+GH],-1),(-GW,GW),(GL_,0),PLASTER,(0,0,-1.),.10,rgb=(.30,.32,.29))
SKIRT=dense([(0,.0),(.03,.0),(.03,.20),(.035,.21),(.025,.235),(.012,.25),(.012,.26),(0,.265)],.04); DADO=dense([(0,.86),(.02,.865),(.03,.88),(.045,.90),(.045,.92),(.03,.94),(.02,.955),(0,.96)],.03); COVE=dense([(0,3.92),(.03,3.93),(.03,3.99),(.05,4.0),(.08,4.05),(.15,4.12),(.17,4.16),(.17,4.20),(.21,4.24),(.22,4.31)],.03)
for f,nn,a,b in ((FL,(1.,0,0),GL_,0),(FR_,(-1.,0,0),GL_,0)):
    sheet(lambda y,z,f=f:f(y,z,0),(a,b),(0,GH),DAMASK,nn,.06,seed=(0,0))
    for pr in (SKIRT,DADO,COVE): mould(f(a,0,0),f(b,0,0),nn,(0,0,1),pr,MAHOG if pr is not COVE else PLASTER,toward=np.array(nn)-np.array([0,0,.6 if pr is COVE else 0]),rgb=(.34,.35,.31),**still)
for (a,b) in ((-GW,-OPX-.21),(OPX+.21,GW)): [mould((a,-.004,0),(b,-.004,0),(0,-1.,0),(0,0,1),pr,MAHOG,toward=(0,-1.,0),**still) for pr in (SKIRT,DADO)]
mould((-GW,-.004,0),(GW,-.004,0),(0,-1.,0),(0,0,1),COVE,PLASTER,toward=(0,-1.,-.6),rgb=(.34,.35,.31),**still)
OLD=dense([(0,-.02),(0,.012),(.012,.02),(.03,.018),(.05,.03),(.075,.055),(.09,.058),(.105,.045),(.115,.03),(.12,0)],.02)   # what else hangs there: drawings it's too dark to read
for k,(f,nn,y,w,z0,z1) in enumerate(((FL,(1.,0,0),-6.9,1.1,1.15,2.55),(FL,(1.,0,0),-5.05,1.35,1.10,2.95),(FL,(1.,0,0),-3.15,.95,1.25,2.50),(FL,(1.,0,0),-1.35,1.25,1.10,2.85),(FR_,(-1.,0,0),-6.7,1.35,1.10,2.95),(FR_,(-1.,0,0),-4.75,1.0,1.25,2.55),(FR_,(-1.,0,0),-2.95,1.35,1.10,2.95),(FR_,(-1.,0,0),-1.25,.95,1.2,2.5))):
    surround(lambda u,z,d,f=f:f(u,z,d),y-w/2,y+w/2,z0,z1,OLD,GOLD,nn,**still); Y,Z=np.meshgrid(lin(y-w/2,y+w/2,.06),lin(z0,z1,.06),indexing='ij'); U=(Y-y)/w+.5; patch(f(Y,Z,.004),np.stack([(U if f is FL else 1-U),(z1-Z)/(z1-z0)],-1),CANVAS,nn,img=k,**still)
gilt(0.,0)
# the picture lamp, a brass tube on two arms
a=np.linspace(-.1,pi+.1,14); x=np.linspace(-.50,.50,9); X,A=np.meshgrid(x,a,indexing='ij'); LY,LZ=-.60,3.66
for r,sg in ((.052,1),(.047,-1)): patch(np.stack([X,LY+r*np.cos(A)*1.,LZ+r*np.sin(A)],-1),np.stack([X,A*.05],-1),BRASS if sg>0 else IVORY,lambda Q,sg=sg:sg*(Q-np.stack([Q[...,0],0*Q[...,0]+LY,0*Q[...,0]+LZ-.0],-1)),rgb=(.9,.8,.6),**still)
for q in (-.30,.30): f=np.linspace(0,1,16); tube(np.stack([0*f+q,-.02+(LY+.02)*f,3.52+.19*np.sin(f*pi*.62)],-1),.010,BRASS,8,**still)
sheet(lambda x,y:np.stack([x,LY+y,0*x+LZ+.012],-1),(-.47,.47),(-.02,.02),GLOW,(0,.28,-.96),.2,rgb=(9.,7.0,4.6))
light((-.46,LY+.02,LZ-.004),(.92,0,0),(0,-.0384,-.0112),np.array([1.,.74,.47])*150,0,0); light((-OPX,-.01,OZ0),(2*OPX,0,0),(0,0,OZ1-OZ0),np.array([1.,.86,.66])*.36,0,0); light((-OPX,-.01,OZ0),(2*OPX,0,0),(0,0,OZ1-OZ0),np.array([1.,.97,.90])*.62,0,1); light((-1.2,-6.,GH-.02),(0,3.5,0),(2.4,0,0),np.array([.10,.16,.26])*.10,0,0)
# ==== what comes off when it all goes: crumbs, hidden inside the walls until then
REG=1; cat=lambda k,b=2:np.concatenate(B[b][k]); PP,NN,CC=cat('P'),cat('N'),cat('PC'); TT,TMs=cat('T'),cat('TM'); mt=np.zeros(len(PP),'i4'); mt[TT.ravel()]=np.repeat(TMs,3); kd=np.array(KIND)[CC]; ma=np.array([m[0] for m in MESH])[mt]; ok=np.flatnonzero((kd==1)&np.isin(ma,(PLASTER,STONE,CANOPY))&(PP[:,1]>4.5)&(PP[:,1]<17)); pick=rng.choice(ok,int(1500/K))
for i in pick:
    sz=.008+.030*rng.random()**2.5; e=(np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])+rng.normal(size=(8,3))*.35)*sz*rng.uniform(.6,1.3,3); q=np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]); t=np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]]); Q=e[t].reshape(-1,3); fn=np.repeat(nrm(np.cross(Q[1::3]-Q[::3],Q[2::3]-Q[::3])),3,0); fn=fn*np.sign((fn*Q).sum(-1,keepdims=True)); m=MESH[mt[i]]; add(PP[i]-NN[i]*.055+Q,fn,Q[:,:2]+Q[:,2:]*.7,np.arange(36).reshape(-1,3),INSIDE if rng.random()<.35 else PLASTER,pc=piece(5),rgb=tuple(m[8:11]) if m[0]!=CANOPY else PALE,ti=99)
# ==== the blow: where every piece flies, and how far it gets before time stops
off=np.cumsum([0]+[b['n'] for b in B]); C4=lambda k:np.concatenate([np.concatenate(b[k]) for b in B]); P,N,UV,PC,TI=(C4(k) for k in ('P','N','UV','PC','TI')); T=np.concatenate([np.concatenate(b['T'])+o for b,o in zip(B,off)]); TM,EF=C4('TM'),C4('EF'); TO=np.cumsum([0]+[sum(len(t) for t in b['T']) for b in B])
KD=np.array(KIND); nP=len(KD); cnt=np.maximum(np.bincount(PC,minlength=nP),1); C=np.stack([np.bincount(PC,P[:,i],nP)/cnt for i in range(3)],-1); rad=np.zeros(nP); np.maximum.at(rad,PC,np.linalg.norm(P-C[PC],axis=1))
r=rng.random; HUB=np.array([0,YC,6.6]); MID=np.array([0,10.8,1.4]); away=nrm(C-np.array([0,10.6,2.6])); D=(C-MID)*[.50,.30,.42]*(1+.22*rng.normal(size=(nP,1)))+rng.normal(size=(nP,3))*[.09,.09,.07]      # like the exploded view of a machine: everything keeps its order and moves apart
top_=(np.linalg.norm(C[:,:2]-HUB[:2],axis=1)<3.4)&(C[:,2]>5.4); D[top_]+=nrm((C-HUB)*[1,1,0]+1e-9)[top_]*.40; lo=r(nP)<.09; k=lo.sum(); D[lo]=D[lo]*.3+rng.normal(size=(k,3))*[.35,.45,.2]-np.array([0,0,1.])*(np.clip(C[lo,2]-3.2,0,4)*(.15+.45*r(k)))[:,None]      # and some of it just falls
lan=(np.linalg.norm(C[:,:2]-HUB[:2],axis=1)<1.9)&(C[:,2]>6.2)&((KD==2)|(rad<.12)); k=lan.sum(); a=rng.random(k)*2*pi; q=.3+2.2*r(k)**.8; D[lan]=np.stack([np.cos(a)*q,np.sin(a)*q*1.25-.8,-.4-3.6*r(k)**1.2],-1)
g=KD==2; D[g]*=1.35; g=KD==4; k=g.sum(); D[g]=rng.normal(size=(k,3))*np.array([.34,.34,.30])+np.array([0,0,-.1]); g=KD==5; k=g.sum(); D[g]=away[g]*-.2+rng.normal(size=(k,3))*np.array([.8,.9,.6])-np.array([0,0,.5]); g=KD==3; k=g.sum(); D[g]=np.stack([-np.sign(C[g,0])*(.2+.2*r(k)),(r(k)-.5)*.5,.35+.5*r(k)],-1)
E=C+D; pa=np.array([0,5.2,1.62]); pb=np.array([0,YX,1.62])
for it in range(6):                                     # leave a way through, and nothing on the floor or in front of the way out
    s=np.clip((E[:,1]-pa[1])/(pb[1]-pa[1]),0,1); q=pa+(pb-pa)*s[:,None]; v=E-q; v[np.linalg.norm(v,axis=1)<1e-3]+=[.3,0,.3]; l=np.linalg.norm(v,axis=1); need=.56+rad*.92; m=l<need; E[m]=q[m]+v[m]/l[m,None]*need[m,None]
    m=(np.abs(E[:,0])<1.12+rad*.8)&(np.abs(E[:,1]-YX)<.35+rad*.8)&(E[:,2]<3.5+rad*.8); E[m,1]+=np.where(E[m,1]<YX,-.25,.35); E[m,0]+=np.sign(E[m,0]+1e-6)*.3; E[:,2]=np.maximum(E[:,2],rad*.8+.03)
ang=np.clip(rng.normal(size=nP)*np.where((KD==1)&~lo,.075,.20)/np.maximum(rad,.05),-2.6,2.6)*np.where(KD==3,.6,1); ax=nrm(rng.normal(size=(nP,3))); on=(KD>0).astype('f8'); MV=np.concatenate([C,(E-C)*on[:,None],ax*(ang*on)[:,None],nrm(E-C+1e-9)*(.012*on)[:,None],ax*(.03*on*np.sign(ang))[:,None],(np.linalg.norm(C-HUB,axis=1)/75)[:,None],KD[:,None],rad[:,None],np.zeros((nP,2))],1)
# ==== neighbours share their light, so nobody sees where it will break
ins=np.zeros(len(P),bool); ism=np.array([m[0]==INSIDE for m in MESH])[TM]; ins[T[ism].ravel()]=True
key=np.concatenate([np.round(P/2e-3),np.round(N*6)],1).astype('i8'); h=np.zeros(len(P),'u8')
for i in range(6): h=(h^(key[:,i].astype('u8')+np.uint64(0x9e3779b97f4a7c15)+(h<<np.uint64(6))+(h>>np.uint64(2))))*np.uint64(0xff51afd7ed558ccd)
_,first,inv=np.unique(h[~ins],return_index=True,return_inverse=True); WD=np.full(len(P),-1,'i4'); WD[~ins]=inv; REP=np.flatnonzero(~ins)[first]
os.makedirs(OUT,exist_ok=True)
with open(f'{OUT}/scene.bin','wb') as f:
    np.array([len(P),len(T),len(MESH),nP,len(QUAD),len(REP),*TO],'<i4').tofile(f)
    for a in (P,N,UV): a.astype('<f4').tofile(f)
    PC.astype('<i4').tofile(f); TI.astype('<f4').tofile(f); WD.tofile(f); REP.astype('<i4').tofile(f)
    for a in (T,TM,EF): a.astype('<i4').tofile(f)
    np.array(MESH,'<f4').tofile(f); MV.astype('<f4').tofile(f); np.array(QUAD,'<f4').tofile(f)
print('points',len(P),'triangles',len(T),'pieces',nP-1,'lights',len(QUAD),'shared points',len(REP),'by bucket',TO.tolist())
