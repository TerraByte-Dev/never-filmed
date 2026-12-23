# carve.py: what the mason knew. Pointed arches, mouldings, flowers, leaves, and a vine that climbs.
from shape import *
def arc(h,rise): c=(rise*rise-h*h)/(2*h); return c,h+c                     # a pointed arch is two circles that lean on each other
def over(u,h,rise): c,r=arc(h,rise); return np.sqrt(np.maximum(r*r-(np.minimum(np.abs(u),h)+c)**2,0))
def side(h,n): return h*np.sin(np.linspace(-pi/2,pi/2,n))                  # steps across an opening, close together at the edges
def above(at,h,rise,zs,top,mat,out,n=33,step=.10,**k):                     # the wall over an arch, up to a height or a curve
    u=side(h,n); lo=zs+over(u,h,rise); hi=top(u) if callable(top) else 0*u+top; m=max(2,int((hi-lo).max()/(step*K))+1); f=np.linspace(0,1,m); U,F=np.meshgrid(u,f,indexing='ij'); Z=lo[:,None]+(hi-lo)[:,None]*F; patch(at(U,Z,0*U),np.stack([U,-Z],-1),mat,toward=tw(*out),**k)
def sheet(at,u0,u1,z0,z1,mat,out,step=.10,**k): U,Z=np.meshgrid(lin(u0,u1,step),lin(z0,z1,step),indexing='ij'); patch(at(U,Z,0*U),np.stack([U,-Z],-1),mat,toward=tw(*out),**k)
def under(at,u0,u1,z0,top,mat,out,step=.10,**k):                            # a wall whose top follows a curve
    u=lin(u0,u1,step*.6); hi=top(u); m=max(2,int((hi-z0).max()/(step*K))+1); U,F=np.meshgrid(u,np.linspace(0,1,m),indexing='ij'); Z=z0+(hi-z0)[:,None]*F; patch(at(U,Z,0*U),np.stack([U,-Z],-1),mat,toward=tw(*out),**k)
def mould(at,h,rise,zs,prof,mat,out,z0=None,step=.06,**k):                 # a moulding (away from the opening, depth) up one side, over the arch and down
    c,r=arc(h,rise); pr=dense(prof,.035*K); o,d=pr.T; s_=np.r_[0,np.cumsum(np.hypot(*np.diff(pr,axis=0).T))]; n=max(8,int(r*np.arccos(np.clip(c/r,-1,1))/(step*K)))
    for sd in (-1,1):
        f=np.linspace(0,1,n)[:,None]*np.arccos(np.clip(c/(r+o),-1,1)); U=sd*(-c+(r+o)*np.cos(f)); Z=zs+(r+o)*np.sin(f); D=np.repeat(d[None],n,0); L=f*r
        if z0 is not None and z0<zs-.02: q=lin(z0,zs,step*1.6)[:-1]; U=np.concatenate([np.repeat((sd*(h+o))[None],len(q),0),U]); Z=np.concatenate([np.repeat(q[:,None],len(o),1),Z]); D=np.concatenate([np.repeat(d[None],len(q),0),D]); L=np.concatenate([np.repeat((q-zs)[:,None],len(o),1),L])
        patch(at(U,Z,D),np.stack([L,np.repeat(s_[None],len(U),0)*sd],-1),mat,toward=out if callable(out) else tw(*out),**k)
def grid(P,uv,up=(0,0,1.),loop=False):                                               # one small thing, to be set down many times
    n,m,_=P.shape; N_=np.cross(np.gradient(P,axis=0),np.gradient(P,axis=1)); l=np.linalg.norm(N_,axis=-1,keepdims=True); N_=np.where(l<1e-12,np.array(up),N_/np.maximum(l,1e-12)); t=gridtri(n,m)
    if loop: q=N_[:,0]+N_[:,-1]; N_[:,0]=N_[:,-1]=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-9)
    if (N_@np.array(up)).mean()<0: N_=-N_; t=t[:,::-1]
    return P.reshape(-1,3),N_.reshape(-1,3),uv.reshape(-1,2),t
def stamp(m,O,R,S,mat,tag=None,**k):                                                 # set it down at every place O, turned by R (columns: right, up, out), size S
    P,N_,uv,t=m; O=np.atleast_2d(np.asarray(O,'f8')); R=np.asarray(R,'f8').reshape(-1,3,3); S=np.broadcast_to(np.asarray(S,'f8'),len(O)); q=np.einsum('mij,vj->mvi',R,P)*S[:,None,None]+O[:,None]; w=np.einsum('mij,vj->mvi',R,N_); fl=np.linalg.det(R)<0; T_=np.where(fl[:,None,None],t[None,:,::-1],t[None])+(np.arange(len(O))*len(P))[:,None,None]
    u=np.tile(uv[None],(len(O),1,1)); u[...,0]+=0 if tag is None else np.asarray(tag)[:,None]; add(q,w,u,T_,mat,**k)
def bloom(kind,nr=9,nt=48):                                                 # five flowers, each a height over a circle. 0 star, 1 rose, 2 leaves, 3 lily, 4 four petals
    r,a=np.meshgrid(np.r_[np.linspace(0,1,nr),1.0],np.linspace(0,2*pi,nt+1),indexing='ij'); B=lambda c,w:np.clip(1-((r-c)/w)**2,0,1); C=lambda n,p:np.abs(np.cos(a*n/2))**p; S_=lambda n,p:np.abs(np.sin(a*n/2))**p; dome=lambda R,h:h*np.sqrt(np.clip(1-(r/R)**2,0,1))
    if kind==0: q=np.abs(((a/(2*pi)*5+.5)%1)-.5)*2*pi/5; w=.42*np.sin(pi/5)/np.sin(pi/5+0*q); e=np.array([1.,0]); f=np.array([.44*np.cos(pi/5),.44*np.sin(pi/5)]); nx,ny=f[1]-e[1],-(f[0]-e[0]); R=(e[0]*nx+e[1]*ny)/(np.cos(q)*nx+np.sin(q)*ny); h=.33*(1-r)+.04
    elif kind==1: R=.82+.18*C(5,.6); h=.20*C(5,.35)*B(.74,.34)+.30*S_(5,.35)*B(.40,.26)+dome(.17,.36)+.05
    elif kind==2: R=.66+.34*C(8,.75); h=.25*C(8,.55)*B(.64,.46)-.05*C(8,9.)*B(.66,.30)+dome(.13,.30)+.05
    elif kind==3: R=.40+.60*C(6,1.3); h=.30*C(6,.8)*B(.55,.52)+dome(.16,.34)+.04
    else: R=.74+.26*C(4,.45); h=.27*C(4,.35)*B(.62,.42)-.06*C(4,14.)*B(.68,.26)+dome(.22,.36)+.05
    h*=1.45; h[-1]=-.30; x,y=r*R*np.cos(a),r*R*np.sin(a); return grid(np.stack([x,y,h],-1),np.stack([x,-y],-1),loop=True)
def leaf(curl=.55,lobes=3.2,ns=13,nt=11,rim=.0):                            # one unit high, standing on its stalk, tip rolled over. With a rim its sides go down into the stone
    s,t=np.meshgrid(np.linspace(0,1,ns),np.linspace(-1,1,nt),indexing='ij'); w=.44*np.sin(np.clip(s*.93+.05,0,1)*pi)**.75*(1+.26*np.cos(s*2*pi*lobes))+.02; a=curl*pi*1.5*np.clip(s-.35,0,1)**1.6; ds=1/(ns-1); up=np.concatenate([[0],np.cumsum((np.cos(a[:-1,0])+np.cos(a[1:,0]))/2*ds)]); o=np.concatenate([[0],np.cumsum((np.sin(a[:-1,0])+np.sin(a[1:,0]))/2*ds)])
    d=.13*(1-t*t)-.07*np.exp(-(t/.13)**2)+.035*np.cos((s*lobes*2-np.abs(t)*.9)*pi*2); P=np.stack([t*w,up[:,None]+0*t,o[:,None]+.10*s+d*np.cos(a)*.8],-1); u=np.stack([t*w,-s],-1)
    if rim: P,u=(np.concatenate([q[:,:1],q,q[:,-1:]],1) for q in (P,u)); P,u=(np.concatenate([q,q[-1:]]) for q in (P,u)); P[:,[0,-1],2]-=rim; P[-1,:,2]-=rim; P[:,[0,-1],0]*=.90
    return grid(P,u)
def frames(n,up):                                                           # turn "out" and "up" into a rotation
    n=np.atleast_2d(np.asarray(n,'f8')); n=n/np.linalg.norm(n,axis=1,keepdims=True); up=np.broadcast_to(np.asarray(up,'f8'),n.shape); e=np.cross(up,n); e/=np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-9); return np.stack([e,np.cross(n,e),n],-1)
