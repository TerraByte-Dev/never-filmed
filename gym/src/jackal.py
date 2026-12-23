# jackal.py: the one who lifts. A body, a kilt, a collar, a jackal's head, and two arms that bend.
from shape import *
SH=np.array([.215,.065,1.47]); L1,L2=.30,.32; EYE=(.0545,-.112,1.742)       # the shoulder, both arm bones, the eye
def round_(cx,cy,r): return lambda P:np.stack([np.arctan2(P[...,0]-cx,-(P[...,1]-cy))*r,-P[...,2]],-1)
def torso(P):
    Q=P.copy(); Q[...,0]=np.abs(Q[...,0]); f=melt(.05,ell(P,(0,.02,1.345),(.178,.108,.165)),ell(P,(0,.035,1.455),(.205,.078,.068)),ell(P,(0,.02,1.13),(.122,.083,.17)),ell(P,(0,.02,.98),(.148,.100,.11)))
    f=melt(.028,f,ell(Q,(.082,-.040,1.375),(.090,.058,.062))); f=melt(.05,f,cone(P,(0,.035,1.47),(0,-.015,1.66),.082,.060)); f=melt(.035,f,ell(Q,(.200,.048,1.452),(.058,.062,.062)))
    for z in (1.232,1.165,1.098): f=melt(.014,f,ell(Q,(.034,-.050,z),(.031,.024,.030)))
    return f
def legs(P):
    f=9.
    for s,k,a,t in ((1,-.085,-.150,-.37),(-1,.045,.100,-.115)):
        x=s*.086; q=melt(.03,cone(P,(x*.92,.01,.92),(x*1.05,k,.50),.080,.056),cone(P,(x*1.05,k,.50),(x*1.05,a,.095),.054,.037),ell(P,(x*1.16,(k+a)/2+.030,.365),(.060,.064,.122)),ell(P,(x*1.05,k-.020,.505),(.044,.044,.050)),ell(P,(x*1.06,k-.028,.635),(.062,.052,.105))); q=melt(.03,q,melt(.03,cone(P,(x*1.05,a+.025,.045),(x*1.08,t+.05,.030),.043,.030),ell(P,(x*1.10,t+.045,.022),(.044,.055,.022)))); f=np.minimum(f,np.maximum(q,-P[...,2]))
    return f
def skull(P):
    Q=P.copy(); Q[...,0]=np.abs(Q[...,0]); S=P.copy(); S[...,0]*=1.12
    f=melt(.035,ell(P,(0,-.045,1.728),(.068,.088,.070)),cone(S,(0,-.10,1.716),(0,-.262,1.684),.050,.0215)); f=melt(.010,f,cone(S,(0,-.085,1.688),(0,-.240,1.660),.034,.0135)); f=melt(.016,f,cone(Q,(.030,-.128,1.757),(.050,-.075,1.772),.014,.016)); f=melt(.008,f,ell(P,(0,-.279,1.692),(.0150,.0110,.0105)))
    return melt(.03,f,cone(P,(0,-.005,1.56),(0,-.03,1.69),.060,.055))
def wig(P):
    Q=P.copy(); Q[...,0]=np.abs(Q[...,0]); f=melt(.03,ell(P,(0,.000,1.735),(.108,.080,.098)),brick(P,(0,.034,1.60),(.098,.026,.16),.024)); f=melt(.03,f,cone(Q,(.090,-.018,1.72),(.096,-.030,1.62),.028,.030))
    return melt(.02,f,brick(Q-np.array([0,1,0])*np.clip((1.60-P[...,2:])*.18,0,.1)*-1.,(.088,-.050,1.49),(.036,.017,.135),.014))
def face(y,z,s,off=.0):                                 # go in from the side until you touch the head
    x=np.full(np.shape(y),.12)
    for _ in range(40): x=x-.8*(skull(np.stack([x,y,z],-1))-off)
    return np.stack([s*x,y,z],-1)
def body(black,gold,collar,stripe,h=.0085):
    net(torso,(-.31,-.13,.86),(.31,.16,1.62),h,black,round_(0,.02,.17),cell=.05); net(legs,(-.17,-.43,-.001),(.17,.19,.95),h,black,round_(0,0,.12),cell=.05)
    th,z=np.meshgrid(np.linspace(0,2*pi,321),dense([(0,1.066),(0,.60),(1,.60)],.02)[:,1],indexing='ij'); q=(1.066-z)/.466; g=np.linspace(0,1,z.shape[1]); inn=(np.arange(z.shape[1])>=z.shape[1]-1)*.012
    fr=np.clip(-np.cos(th)*1.6-.9,0,1)**.7; rx=.152+.080*q**.8-inn; ry=.112+.074*q**.8+.050*q*fr-inn; pl=.0035*np.abs(np.sin(th*36))*np.clip(q*8,0,1); patch(np.stack([(rx+pl)*np.sin(th),.02-.022*q+(ry+pl)*np.cos(th),z],-1),np.stack([th*.17,-z],-1),gold,toward=lambda Q:Q-np.array([0,0,1.])*Q[...,2:]-np.array([0,.02,0]),cell=.05,img=2)
    s,t=np.meshgrid(np.linspace(0,1,24),np.linspace(-1,1,25),indexing='ij'); w=.030+.052*s; patch(np.stack([t*w,-.104-.130*s-.010*np.sqrt(1-t**2*.9),1.062-.47*s],-1),np.stack([t*w,s*.47],-1),gold,toward=tw(0,-1.,.2),cell=.04,img=3)        # the apron
    a=np.linspace(0,2*pi,97); tube(np.stack([.154*np.sin(a),.02+.114*np.cos(a),0*a+1.062],-1),.0145,gold,10); ball((0,-.100,1.062),.024,gold,20)
    C=np.array([0,.012,1.575]); rad=lambda P:np.linalg.norm((P-C)*np.array([1.,1.,.86]),axis=-1); net(lambda P:np.maximum(np.maximum(melt(.01,torso(P)-.0085),.088-rad(P)),np.maximum(rad(P)-.222,P[...,2]-1.575)),(-.25,-.14,1.28),(.25,.17,1.60),h*.75,collar,lambda P:np.stack([np.arctan2(P[...,0],-P[...,1])*.16,rad(P)],-1),cell=.03)
def head(black,gold,stripe,glow,eye,h=.0055,g=5,off=.0016):
    net(skull,(-.09,-.31,1.56),(.09,.08,1.82),h,black,round_(0,-.05,.08),cell=.03); net(wig,(-.16,-.10,1.33),(.16,.09,1.85),h*1.2,stripe,round_(0,.02,.11),cell=.03)
    for s in (-1,1):
        q,t=np.meshgrid(np.linspace(0,1,40),np.linspace(-1,1,21),indexing='ij'); w=.0430*np.sin(np.clip(q*.86+.14,0,1)**.80*pi)**.80*(1-q**6)+.0006; b=np.array([s*.056,-.018,1.778]); up=np.array([s*.21,.04,1.]); up/=np.linalg.norm(up); rt=np.array([.93,-.37*s,0]); fw=np.array([-.30*s,-.95,0.])
        for k,m,sc in ((1,black,1.),(0,gold,.58)): d=(.030*(1-t**2)*np.sin(q*pi*.9+.25)**.7+.0035*np.sqrt(np.clip(1-t**2,0,1))) if k else (.022*(1-t**2)*np.sin(q*pi*.9+.25)**.7); patch(b+up*((q*.226-.01)*(1 if k else .93)+.01)[...,None]+rt*(t*w*sc)[...,None]-fw*(d-(0 if k else .0025))[...,None],np.stack([t*w,-q*.226],-1),m,toward=tw(*(fw*(-1 if k else 1))),cell=.03,img=4 if not k else -1)
        u=np.linspace(-1,1,25); r,U=np.meshgrid(np.linspace(-1,1,9),u,indexing='ij'); lid=.0110*(1-np.abs(U)**1.9); y=EYE[1]+U*.021; z=EYE[2]+U*.0045+r*lid; P=face(y,z,s,.0022+.0030*np.clip(1-r**2,0,1)*(1-U**2)); patch(P,np.stack([U*.02,r*.01],-1),glow,toward=tw(s*.8,-.6,0),cell=.02,img=g,rgb=eye)
        for sg in (-1,1): lid=.0118*(1-np.abs(u)**1.9)*sg; tube(face(EYE[1]+u*.0225,EYE[2]+u*.0048+lid,s,off),.0021,gold,6)
        v=np.linspace(0,1,14); tube(face(EYE[1]+.021+.034*v,EYE[2]+.004-.004*v-.006*v*v,s,off),.0020,gold,6); tube(face(EYE[1]-.028+.082*v,EYE[2]+.0175+.006*np.sin(v*pi)-.004*v,s,off),.0022,gold,6)
def upper(black,gold,h=.007):                            # from the shoulder out; at rest it points sideways
    net(lambda P:melt(.03,cone(P,(0,0,0),(L1,0,0),.056,.041),ell(P,(.030,-.002,.012),(.092,.068,.070)),ell(P,(.145,-.012,.020),(.100,.042,.045)),ell(P,(.130,.014,-.022),(.105,.040,.042))),(-.09,-.09,-.09),(L1+.06,.09,.10),h,black,lambda P:np.stack([P[...,0],np.arctan2(P[...,2],P[...,1])*.05],-1),cell=.04)
    for x,r in ((.205,.0545),): lathe_x(x,r,.032,gold)
def lathe_x(x,r,w,mat): a,q=np.meshgrid(np.linspace(0,2*pi,49),np.linspace(-1,1,9),indexing='ij'); R=r+.004*np.cos(q*pi*1.0)+.0025*np.cos(q*3*pi)-.012*(np.abs(q)>.99); patch(np.stack([x+q*w/2,R*np.cos(a),R*np.sin(a)],-1),np.stack([a*r,q*w/2],-1),mat,toward=lambda Q:Q*np.array([0,1.,1.]),cell=.03)
def fore(black,gold,h=.006):                             # from the elbow up, with a fist round the bar
    def f(P):
        a=melt(.03,cone(P,(0,0,0),(0,.010,L2-.055),.042,.026),ell(P,(.006,-.004,.085),(.046,.043,.085))); y,z=P[...,1]-.020,P[...,2]-L2; rr=np.hypot(y,z); a=melt(.02,a,brick(P-np.array([0,.020,L2-.010]),(0,.018,-.008),(.043,.022,.040),.018))
        for x in (-.033,-.011,.011,.033): a=melt(.004,a,np.hypot(rr-.0290,P[...,0]-x)-.0118)
        return melt(.006,a,np.maximum(np.hypot(rr-.0300,P[...,0]-.052)-.0120,y-.02))
    net(f,(-.075,-.07,-.06),(.085,.09,L2+.06),h,black,lambda P:np.stack([np.arctan2(P[...,0],-P[...,1])*.04,-P[...,2]],-1),cell=.04)
    a,q=np.meshgrid(np.linspace(0,2*pi,49),np.linspace(-1,1,11),indexing='ij'); R=.0335-.0035*q+.0025*np.cos(q*3*pi)-.010*(np.abs(q)>.99); patch(np.stack([R*np.cos(a),.0075+R*np.sin(a),L2-.098+q*.024],-1),np.stack([a*.034,q*.024],-1),gold,toward=lambda Q:(Q-np.array([0,.0075,0]))*np.array([1.,1.,0]),cell=.03)
