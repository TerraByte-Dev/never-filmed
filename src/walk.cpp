// walk.cpp: the light. It bounces sunlight around the hall, then walks a camera through it, ray by ray.
#include <embree4/rtcore.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
struct V3{ float x,y,z; };
static inline V3 v3(float a){ return {a,a,a}; }
static inline V3 operator+(V3 a,V3 b){ return {a.x+b.x,a.y+b.y,a.z+b.z}; }
static inline V3 operator-(V3 a,V3 b){ return {a.x-b.x,a.y-b.y,a.z-b.z}; }
static inline V3 operator*(V3 a,V3 b){ return {a.x*b.x,a.y*b.y,a.z*b.z}; }
static inline V3 operator*(V3 a,float s){ return {a.x*s,a.y*s,a.z*s}; }
static inline float dot(V3 a,V3 b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
static inline V3 cross(V3 a,V3 b){ return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
static inline float len(V3 a){ return sqrtf(dot(a,a)); }
static inline V3 norm(V3 a){ return a*(1.f/std::max(len(a),1e-12f)); }
static inline float cl(float x,float a=0,float b=1){ return x<a?a:x>b?b:x; }
static inline float sst(float a,float b,float x){ float t=cl((x-a)/(b-a)); return t*t*(3-2*t); }
static inline float mix(float a,float b,float t){ return a+(b-a)*t; }
static inline V3 mix(V3 a,V3 b,float t){ return a+(b-a)*t; }
static inline float lum(V3 c){ return .2126f*c.x+.7152f*c.y+.0722f*c.z; }
static inline uint32_t hsh(uint32_t x){ x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16; return x; }
static inline float h01(uint32_t a,uint32_t b=0,uint32_t c=0){ return (hsh(a*0x9e3779b1u^hsh(b*0x85ebca77u^hsh(c+0x1234567u)))>>8)*(1.f/16777216.f); }
static inline float pw(float x,float p){ return powf(std::max(x,0.f),p); }
static inline bool sane(float x){ uint32_t u; memcpy(&u,&x,4); return (u&0x7f800000u)!=0x7f800000u; }
static inline float fr(float x){ return x-floorf(x); }
static inline int md(int a,int n){ a%=n; return a<0?a+n:a; }
const float PI=3.14159265f, L=28.8f;                                        // the hall repeats every 28.8 metres, forever
enum{FLOOR,PLASTER,STONE,VAULT,BRONZE,WOOD,GRASS,GRAVEL,LEAF,ROOF,FACADE,IRON,TABLET,LINTEL,GLOBE,TERRA,BARK,GLASS,DRY,FLAT};
struct Mesh{ int mat; float su,sv,ju,jv,cell; int stride,img; };
int nV,nT,nM; std::vector<V3> P,N; std::vector<float> UV; std::vector<int> T,TM; std::vector<Mesh> ME;
struct GI{ V3 e; float a,bx,by,bz,ao; }; std::vector<GI> G;                  // light arriving at every point, and from where
RTCScene top; RTCGeometry farG; int FAR; float FARY=0; const int COPIES=26, HOME=2;      // 26 halls in a row, and one tower that keeps its distance
struct Tex{ int w,h,c; std::vector<std::vector<float>> m; }; std::vector<Tex> TX;
struct V4{ float x,y,z,w; };
int CW,CH,NC; float STARY=.5f; std::vector<std::vector<float>> GL; std::vector<uint8_t> code,cls;   // this very file, as letters
static FILE* op(std::string f){ FILE*h=fopen(f.c_str(),"rb"); if(!h){ fprintf(stderr,"missing %s\n",f.c_str()); exit(1);} return h; }
template<class A> void rd(FILE*f,A*p,size_t n){ if(fread(p,sizeof(A),n,f)!=n){ fprintf(stderr,"short file\n"); exit(1);} }
V4 samp(const Tex&t,float u,float v,float lod){                              // soft picture lookup
  int L0=(int)cl(floorf(lod),0,(float)t.m.size()-1); float f=cl(lod-L0); V4 o[2]={{0,0,0,0},{0,0,0,0}};
  for(int q=0;q<(f>0.01f&&L0+1<(int)t.m.size()?2:1);q++){ int l=L0+q,w=std::max(1,t.w>>l),h=std::max(1,t.h>>l); const float*d=t.m[l].data(); float x=fr(u)*w-.5f,y=fr(v)*h-.5f; int xi=(int)floorf(x),yi=(int)floorf(y); float fx=x-xi,fy=y-yi; int x0=md(xi,w),x1=md(xi+1,w),y0=md(yi,h),y1=md(yi+1,h);
    const float*a=d+4*(y0*w+x0),*b=d+4*(y0*w+x1),*c=d+4*(y1*w+x0),*e=d+4*(y1*w+x1); float wa=(1-fx)*(1-fy),wb=fx*(1-fy),wc=(1-fx)*fy,we=fx*fy; o[q]={a[0]*wa+b[0]*wb+c[0]*wc+e[0]*we,a[1]*wa+b[1]*wb+c[1]*wc+e[1]*we,a[2]*wa+b[2]*wb+c[2]*wc+e[2]*we,a[3]*wa+b[3]*wb+c[3]*wc+e[3]*we}; }
  if(f<=.01f||L0+1>=(int)t.m.size()) return o[0]; return {mix(o[0].x,o[1].x,f),mix(o[0].y,o[1].y,f),mix(o[0].z,o[1].z,f),mix(o[0].w,o[1].w,f)}; }
void load(std::string d){
  FILE*f=op(d+"/scene.bin"); int h[4]; rd(f,h,4); nV=h[0];nT=h[1];nM=h[2];FAR=h[3]; P.resize(nV);N.resize(nV);UV.resize(2*nV);T.resize(3*nT);TM.resize(nT); rd(f,P.data(),nV);rd(f,N.data(),nV);rd(f,UV.data(),2*nV);rd(f,T.data(),3*nT);rd(f,TM.data(),nT);
  for(int i=0;i<nM;i++){ float m[8]; rd(f,m,8); ME.push_back({(int)m[0],m[1],m[2],m[3],m[4],m[5],(int)m[6],(int)m[7]}); } fclose(f);
  f=op(d+"/tex.bin"); int n; rd(f,&n,1); TX.resize(n); for(auto&t:TX){ int q[3]; rd(f,q,3); t.w=q[0];t.h=q[1];t.c=q[2]; t.m.push_back(std::vector<float>((size_t)t.w*t.h*4)); rd(f,t.m[0].data(),t.m[0].size()); } fclose(f);
  std::vector<std::thread> th; for(auto&t:TX) th.emplace_back([&t]{ int w=t.w,h=t.h; while(w>1||h>1){ int W=std::max(1,w/2),H=std::max(1,h/2); std::vector<float> o((size_t)W*H*4); auto&s=t.m.back(); for(int y=0;y<H;y++)for(int x=0;x<W;x++)for(int k=0;k<4;k++){ int x1=std::min(2*x+1,w-1),y1=std::min(2*y+1,h-1); o[4*(y*W+x)+k]=.25f*(s[4*(2*y*w+2*x)+k]+s[4*(2*y*w+x1)+k]+s[4*(y1*w+2*x)+k]+s[4*(y1*w+x1)+k]); } t.m.push_back(std::move(o)); w=W;h=H; } }); for(auto&t:th)t.join();
  f=op(d+"/code.bin"); int c[3]; rd(f,c,3); CW=c[0];CH=c[1];NC=c[2]; GL.resize(7); GL[0].resize(96*CW*CH); rd(f,GL[0].data(),GL[0].size()); { float a=0,b=0; const float*g=&GL[0][10ul*CW*CH]; for(int y=0;y<CH;y++)for(int x=0;x<CW;x++){ a+=g[y*CW+x]; b+=g[y*CW+x]*(y+.5f); } if(a>0) STARY=b/a/CH; } code.resize(NC);cls.resize(NC); rd(f,code.data(),NC);rd(f,cls.data(),NC); fclose(f);
  int w=CW,hh=CH; for(int l=1;l<7;l++){ int W=std::max(1,w/2),H=std::max(1,hh/2); GL[l].assign(96*W*H,0); for(int g=0;g<96;g++)for(int y=0;y<H;y++)for(int x=0;x<W;x++){ int y0=y*hh/H,y1=std::max(y0+1,(y+1)*hh/H),x0=x*w/W,x1=std::max(x0+1,(x+1)*w/W); float s=0; for(int j=y0;j<y1;j++)for(int i=x0;i<x1;i++)s+=GL[l-1][(g*hh+j)*w+i]; GL[l][(g*H+y)*W+x]=s/((y1-y0)*(x1-x0)); } w=W;hh=H; }
  RTCDevice dv=rtcNewDevice(nullptr); auto part=[&](int a,int b){ RTCScene s=rtcNewScene(dv); rtcSetSceneBuildQuality(s,RTC_BUILD_QUALITY_HIGH); RTCGeometry g=rtcNewGeometry(dv,RTC_GEOMETRY_TYPE_TRIANGLE); memcpy(rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,12,nV),P.data(),12ul*nV); memcpy(rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,12,b-a),T.data()+3*a,12ul*(b-a)); rtcCommitGeometry(g); rtcAttachGeometry(s,g); rtcCommitScene(s); return s; };
  auto put=[&](RTCScene s,int id,float y){ RTCGeometry i=rtcNewGeometry(dv,RTC_GEOMETRY_TYPE_INSTANCE); rtcSetGeometryInstancedScene(i,s); float m[12]={1,0,0,0,1,0,0,0,1,0,y,0}; rtcSetGeometryTransform(i,0,RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR,m); rtcCommitGeometry(i); rtcAttachGeometryByID(top,i,id); return i; };
  top=rtcNewScene(dv); RTCScene hall=part(0,FAR),tower=part(FAR,nT); for(int k=0;k<COPIES;k++) put(hall,k,(k-HOME)*L); farG=put(tower,COPIES,0); rtcCommitScene(top); }
void carry(float y){ FARY=y; float m[12]={1,0,0,0,1,0,0,0,1,0,y,0}; rtcSetGeometryTransform(farG,0,RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR,m); rtcCommitGeometry(farG); rtcCommitScene(top); }
// ---- sun and sky
const float EL=46*PI/180, AZ=37*PI/180; const V3 SUN={cosf(EL)*cosf(AZ),cosf(EL)*sinf(AZ),sinf(EL)}, SUNC={11.6f,10.3f,8.5f};
V3 sky(V3 d){ float t=std::max(d.z,0.f); V3 c=mix(V3{.90f,.97f,1.04f},V3{.16f,.35f,.82f},pw(t,.50f)); { float k=.10f/(t+.16f); V4 a=samp(TX[0],d.x*k+.13f,d.y*k*2.3f+.41f,1.f),b=samp(TX[0],d.x*k*3.1f+.7f,d.y*k*5.2f+.2f,1.f); float w=sst(-.1f,2.1f,a.x+.55f*a.y+.38f*b.x+.2f*b.y)*.62f*sst(.0f,.16f,t); c=mix(c,V3{1.18f,1.17f,1.15f},w); } float s=std::max(dot(d,SUN),0.f); c=c+V3{1.f,.80f,.52f}*(.55f*pw(s,6)+2.2f*pw(s,90)); if(d.z<0) c=V3{.33f,.31f,.27f}; return c; }
struct Hit{ float t; int tri; float u,v; int copy; };
static inline bool cast(V3 o,V3 d,Hit&h,float tn=0,float tf=1e9f){ RTCRayHit r; r.ray={o.x,o.y,o.z,tn,d.x,d.y,d.z,0,tf,(unsigned)-1,0,0}; r.hit.geomID=RTC_INVALID_GEOMETRY_ID; r.hit.instID[0]=RTC_INVALID_GEOMETRY_ID; rtcIntersect1(top,&r); if(r.hit.geomID==RTC_INVALID_GEOMETRY_ID) return false; h={r.ray.tfar,(int)r.hit.primID+((int)r.hit.instID[0]==COPIES?FAR:0),r.hit.u,r.hit.v,(int)r.hit.instID[0]}; return true; }
static inline bool lit(V3 o,V3 d){ RTCRay r={o.x,o.y,o.z,0,d.x,d.y,d.z,0,1e9f,(unsigned)-1,0,0}; rtcOccluded1(top,&r); return r.tfar>=0; }
static inline V3 gi(const GI&g,V3 n,V3 n0){ float k0=std::max(g.a+g.bx*n0.x+g.by*n0.y+g.bz*n0.z,1e-4f),k=g.a+g.bx*n.x+g.by*n.y+g.bz*n.z; return g.e*cl(k/k0,.15f,2.6f); }
V3 paint(int m){ switch(m){ case FLOOR:return{.34f,.33f,.32f}; case PLASTER:return{.66f,.61f,.54f}; case STONE:return{.56f,.505f,.435f}; case VAULT:return{.085f,.125f,.25f}; case BRONZE:case GLOBE:return{.16f,.11f,.06f}; case WOOD:return{.16f,.09f,.045f}; case GRASS:return{.13f,.17f,.055f}; case GRAVEL:return{.48f,.42f,.34f}; case LEAF:return{.07f,.11f,.035f}; case ROOF:return{.42f,.20f,.11f}; case FACADE:return{.62f,.47f,.31f}; case IRON:return{.03f,.03f,.03f}; case TERRA:return{.42f,.19f,.10f}; case BARK:return{.14f,.11f,.08f}; case DRY:return{.22f,.13f,.05f}; case FLAT:return{.4f,.3f,.2f}; default:return{.62f,.58f,.52f}; } }
template<class F> void par(int n,int grain,F f){ std::atomic<int> i{0}; int nt=std::max(1u,std::thread::hardware_concurrency()); std::vector<std::thread> t; for(int w=0;w<nt;w++)t.emplace_back([&,w]{ for(;;){ int a=i.fetch_add(grain); if(a>=n)break; f(a,std::min(n,a+grain)); } }); for(auto&x:t)x.join(); }
void bake(std::string out,int passes,int rays){                              // every point asks: how much light reaches me?
  G.assign(nV,{v3(0),0,0,0,0,1}); std::vector<GI> H(nV); std::vector<uint8_t> bad(nV);
  for(int p=0;p<passes;p++){ int M=p==passes-1?rays:std::max(48,rays/6); auto t0=std::chrono::steady_clock::now();
    par(nV,512,[&](int a,int b){ for(int i=a;i<b;i++){ V3 n=N[i],o=P[i]+n*2e-3f; V3 t=norm(fabsf(n.z)<.9f?cross(n,{0,0,1}):cross(n,{1,0,0})),s=cross(n,t); float r0=h01(i,p,1),r1=h01(i,p,2); V3 E=v3(0); float A=0,X=0,Y=0,Z=0,ao=0; int back=0;
      for(int k=0;k<M;k++){ float u=fr(r0+k*.75487766f),v=fr(r1+k*.56984029f),z=(k+u)/M,q=sqrtf(std::max(0.f,1-z*z)); V3 d=t*(q*cosf(2*PI*v))+s*(q*sinf(2*PI*v))+n*z; Hit h; V3 R;
        if(!cast(o,d,h)){ R=sky(d); ao+=z*2; }
        else{ int*q3=&T[3*h.tri]; float w=1-h.u-h.v; V3 m=norm(N[q3[0]]*w+N[q3[1]]*h.u+N[q3[2]]*h.v); int mt=ME[TM[h.tri]].mat; if(h.t>.35f)ao+=z*2; bool bk=dot(m,d)>.02f; if(bk&&mt!=LEAF){ back++; R=v3(0); } else { V3 e=(G[q3[0]].e*w+G[q3[1]].e*h.u+G[q3[2]].e*h.v); V3 x=o+d*(h.t-1e-3f); if(bk)m=m*-1.f; float c=dot(m,SUN); if(mt==LEAF)c=fabsf(c)*.7f; if(c>0&&lit(x+m*1e-3f,SUN)) e=e+SUNC*c; R=paint(mt)*e*(1/PI); } }
        E=E+R*z; float l=lum(R); A+=l; X+=l*d.x;Y+=l*d.y;Z+=l*d.z; }
      float k=2*PI/M; H[i]={E*k,A*k*.25f,X*k*.5f,Y*k*.5f,Z*k*.5f,ao/M}; bad[i]=back>M*.22f; } });
    G=H; for(int it=0;it<(p==passes-1?6:3);it++){                             // points buried in other stones borrow light from their neighbours
      std::vector<GI> S(nV,{v3(0),0,0,0,0,0}); std::vector<float> c(nV,0); for(int t=0;t<nT;t++)for(int k=0;k<3;k++){ int i=T[3*t+k]; for(int j=0;j<3;j++){ int q=T[3*t+j]; if(q==i||bad[q])continue; auto&s=S[i];auto&g=G[q]; s.e=s.e+g.e; s.a+=g.a;s.bx+=g.bx;s.by+=g.by;s.bz+=g.bz;s.ao+=g.ao; c[i]+=1; } }
      std::vector<uint8_t> nb=bad; for(int i=0;i<nV;i++) if(c[i]>0){ float k=1/c[i]; GI m={S[i].e*k,S[i].a*k,S[i].bx*k,S[i].by*k,S[i].bz*k,S[i].ao*k}; if(bad[i]){ G[i]=m; nb[i]=0; } else if(it<2){ GI&g=G[i]; float w=.5f; g={mix(g.e,m.e,w),mix(g.a,m.a,w),mix(g.bx,m.bx,w),mix(g.by,m.by,w),mix(g.bz,m.bz,w),mix(g.ao,m.ao,w)}; } } bad=nb; }
    printf("bounce %d, %d rays a point, %.0f s\n",p+1,M,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()); fflush(stdout); }
  FILE*f=fopen(out.c_str(),"wb"); fwrite(G.data(),sizeof(GI),nV,f); fclose(f); }
// ---- what each surface is made of
struct Surf{ V3 c,n,f0; float rough; bool mirror; V3 glow; };
struct At{ V3 p,n,g; float uv[2]; int tri,mat; const Mesh*m; GI l; V3 tu,tv; float t,cosv,bu,bv,oy; };
At where(const Hit&h,V3 o,V3 d){ At a; int*q=&T[3*h.tri]; float w=1-h.u-h.v; a.t=h.t; a.p=o+d*h.t; a.tri=h.tri; a.m=&ME[TM[h.tri]]; a.mat=a.m->mat; a.bu=h.u;a.bv=h.v; a.oy=h.copy==COPIES?FARY:(h.copy-HOME)*L; a.n=norm(N[q[0]]*w+N[q[1]]*h.u+N[q[2]]*h.v); for(int k=0;k<2;k++)a.uv[k]=UV[2*q[0]+k]*w+UV[2*q[1]+k]*h.u+UV[2*q[2]+k]*h.v;
  const GI&A=G[q[0]],&B=G[q[1]],&C=G[q[2]]; a.l={A.e*w+B.e*h.u+C.e*h.v,A.a*w+B.a*h.u+C.a*h.v,A.bx*w+B.bx*h.u+C.bx*h.v,A.by*w+B.by*h.u+C.by*h.v,A.bz*w+B.bz*h.u+C.bz*h.v,A.ao*w+B.ao*h.u+C.ao*h.v};
  V3 e1=P[q[1]]-P[q[0]],e2=P[q[2]]-P[q[0]]; a.g=norm(cross(e1,e2)); float u1=UV[2*q[1]]-UV[2*q[0]],v1=UV[2*q[1]+1]-UV[2*q[0]+1],u2=UV[2*q[2]]-UV[2*q[0]],v2=UV[2*q[2]+1]-UV[2*q[0]+1],D=u1*v2-u2*v1; if(fabsf(D)>1e-12f){ a.tu=norm((e1*v2-e2*v1)*(1/D)); a.tv=norm((e2*u1-e1*u2)*(1/D)); } else { a.tu={1,0,0}; a.tv={0,1,0}; }
  if(dot(a.n,d)>0) a.n=a.n*-1.f; a.cosv=std::max(.04f,-dot(a.n,d)); return a; }
static inline V3 bump(const At&a,float gx,float gy,float k){ return norm(a.n-(a.tu*gx+a.tv*gy)*k); }
Surf surf(const At&a,float fp,bool full){                                    // fp: how wide one pixel is on this surface, in metres
  Surf s; s.n=a.n; s.f0=v3(.04f); s.rough=.8f; s.mirror=false; s.glow=v3(0); const Mesh&m=*a.m; float u=a.uv[0],v=a.uv[1]; float py=a.p.y-a.oy; auto lod=[&](float per,int n){ return log2f(std::max(fp/sqrtf(a.cosv)*n/per,1e-3f))-.6f; };
  V4 nz=samp(TX[0],a.p.x/7.2f+a.p.z/7.2f*.7f+m.su*.13f,py/7.2f+a.p.z/7.2f*.3f+m.sv*.13f,lod(7.2f,1024)); float dirt=1-sst(.25f,.92f,a.l.ao);
  switch(a.mat){
  case FLOOR:{ const float d=.72f; float x=a.p.x,ax=fabsf(x); int id,blk; float e; V3 cc; float lx,ly; 
    if(ax>1.8f){ float w=1.44f; int k=(int)floorf(py/w); id=md(k,20)+(x>0?900:500); lx=ax-1.8f; ly=fr(py/w)*w; e=std::min(std::min(ly,w-ly),std::min(lx,1.f)); blk=2; }
    else { float A=x/d+py/d,B=x/d-py/d; int i=(int)floorf(A),j=(int)floorf(B); float fa=A-i-.5f,fb=B-j-.5f; const float sd=.50912f; e=(.5f-std::max(fabsf(fa),fabsf(fb)))*sd; if(1.8f-ax<e*1.4142f) e=(1.8f-ax)/1.4142f; blk=(i+j)&1; id=md(i-j,80)*37+(i+j+50); lx=fa*sd;ly=fb*sd; }
    float r1=h01(id,3),r2=h01(id,4),r3=h01(id,5); int rot=(int)(r3*4); float tu=lx,tv=ly; if(rot&1){ float t=tu;tu=-tv;tv=t; } if(rot&2){ tu=-tu;tv=-tv; } bool dark=blk==0||blk==2; V4 c=samp(TX[dark?2:1],(tu+r1*9)/2.f,(tv+r2*9)/2.f,lod(2.f,2048));
    s.c=V3{c.x,c.y,c.z}*(.90f+.2f*h01(id,7)); if(blk==2) s.c=s.c*1.5f+V3{.012f,.010f,.008f}; float wear=sst(-.6f,1.6f,nz.x+.5f*nz.y); float path=expf(-x*x/1.1f); s.c=mix(s.c,s.c*V3{.80f,.72f,.60f}+(dark?V3{.0065f,.0060f,.0052f}:V3{.018f,.015f,.011f}),cl(.18f+.45f*wear*(1-.5f*path)+.5f*dirt)); 
    float jw=std::max(.0016f,fp*.55f),j=1-sst(jw*.5f,jw*1.7f,e); float stain=expf(-e/.010f)*.38f; s.c=s.c*(1-stain); s.c=mix(s.c,V3{.055f,.046f,.036f},j*cl(.0022f/jw+.25f)); 
    V3 t={(h01(id,8)-.5f)*.0085f,(h01(id,9)-.5f)*.0085f,0}; float wx=samp(TX[0],a.p.x/2.4f,py/2.4f,lod(2.4f,1024)).x*.0016f,wy=samp(TX[0],a.p.x/2.4f+.37f,py/2.4f+.61f,lod(2.4f,1024)).x*.0016f; s.n=norm(a.n+t+V3{wx,wy,0}); s.rough=cl(.055f+.10f*wear+.05f*path*nz.y*.3f+.35f*j+.10f*dirt+.03f*(c.w-.5f),.03f,.6f); s.f0=v3(.048f*(1-j)); s.mirror=true; break; }
  case PLASTER: case FACADE:{ float U=(u+m.su)/3,W=(v+m.sv)/3,l=lod(3,2048); V4 c=samp(TX[5],U,W,l),b=samp(TX[6],U,W,l); s.c={c.x*.98f,c.y*1.02f,c.z*1.11f}; if(a.mat==FACADE) s.c=s.c*V3{1.f,.80f,.58f}; float z=a.p.z; float dz=1-sst(.15f,1.35f,z+.32f*nz.x+.12f*nz.y); s.c=s.c*mix(v3(1),V3{.70f,.60f,.47f},dz*.8f); s.c=s.c*(1+.07f*nz.z); s.c=s.c*mix(v3(1),V3{.58f,.50f,.40f},dirt*.65f); if(full) s.n=bump(a,b.x,b.y,1.15f); s.rough=.9f; break; }
  case STONE: case GLASS:{ float U=(u+m.su)/1.6f,W=(v+m.sv)/1.6f,l=lod(1.6f,2048); V4 c=samp(TX[3],U,W,l),b=samp(TX[4],U,W,l); auto tone=[](float r,float q){ return V3{.80f+.30f*r+.030f*(q-.5f),.80f+.30f*r,.80f+.30f*r-.075f*(q-.5f)}; }; int id=(int)(m.su*991)+(int)(m.sv*877); s.c=mix(V3{.585f,.535f,.465f},V3{c.x*.98f,c.y*1.02f,c.z*1.12f},.72f); if(full) s.n=bump(a,b.x,b.y,1.05f);
      float j=0; for(int k=0;k<2;k++){ float J=k?m.jv:m.ju; if(J<=0)continue; float q=a.uv[k]/J+.5f,f=fr(q),e=std::min(f,1-f)*J; float w=std::max(.0017f,fp*.6f); j=std::max(j,(1-sst(w*.4f,w*1.6f,e))*cl(.0026f/w+.2f)); id=id*31+(int)floorf(q)+7000; s.c=s.c*(1-.20f*expf(-e/.012f)); if(full&&fp<.012f){ float k2=expf(-e*e/(.0075f*.0075f))*cl(.004f/fp,0.f,1.f); s.n=norm(s.n+(k?a.tv:a.tu)*((f<.5f?-1.f:1.f)*k2*.55f)); } }
      s.c=s.c*tone(h01(id,71),h01(id,72)); if(full&&fp<.004f){ float k=lod(.5f,1024); float g1=samp(TX[0],(u*.76f+v*.65f)/.10f+h01(id,73),(u*.65f-v*.76f)/.8f,k).w,g2=samp(TX[0],(u*.76f+v*.65f+.0015f)/.10f+h01(id,73),(u*.65f-v*.76f)/.8f,k).w; s.n=norm(s.n+(a.tu*.76f+a.tv*.65f)*cl((g1-g2)*.10f,-.22f,.22f)); }
      s.c=mix(s.c,V3{.10f,.085f,.065f},j*.85f); s.c=s.c*mix(v3(1),V3{.50f,.42f,.33f},dirt*.85f); s.c=s.c*(1+.05f*nz.x); s.rough=.72f; break; }
  case VAULT:{ float U=(u+m.su)/3,W=(v+m.sv)/3,l=lod(3,2048); V4 c=samp(TX[7],U,W,l),b=samp(TX[8],U,W,l); s.c={c.x,c.y,c.z}; float fl=b.w; s.c=s.c*(1+.10f*nz.z); if(full) s.n=bump(a,b.x,b.y,1.f); const float R=.34f; float q=v/(R*.8660254f); int row=(int)floorf(q+.5f); float x=u/R+(row&1)*.5f; int co=(int)floorf(x+.5f); float dx=(x-co)*R,dy=(q-row)*R*.8660254f; float rr=sqrtf(dx*dx+dy*dy); 
      if(rr<.075f+fp){ float th=atan2f(dy,dx)+(h01(row+500,co+500,3)-.5f)*.5f; float w=fabsf(fr(th/(PI/4)+.5f)-.5f)*2; float big=((int)floorf(th/(PI/4)+.5f)&1)?.62f:1.f; float ro=(.050f+.008f*h01(row+500,co+500,9))*mix(.36f,big,pw(1-w,1.6f)); float g=(1-sst(-fp*.6f-.0006f,fp*.6f+.0006f,rr-ro))*(1-.92f*fl)*(h01(row+500,co+500)<.965f?1.f:.12f)*(1-.55f*sst(.3f,1.7f,nz.w*.6f+nz.y*.6f)); s.c=mix(s.c,V3{.40f,.25f,.075f},g); s.f0=mix(v3(.03f),V3{.95f,.68f,.27f},g*.85f); s.rough=.34f; s.mirror=g>.25f; } s.c=s.c*mix(v3(1),V3{.6f,.55f,.5f},dirt*.6f); break; }
  case BRONZE: case GLOBE:{ float pat=sst(-.5f,1.7f,nz.y*.7f+nz.x*.7f+2.2f*dirt); s.c=mix(V3{.035f,.022f,.011f},V3{.060f,.082f,.062f},pat*.8f); s.f0=mix(V3{.60f,.40f,.19f},V3{.12f,.12f,.09f},pat); s.rough=cl(mix(.33f,.60f,pat)+(fp-.0011f)*80,.2f,.8f); if(a.mat==GLOBE){ V4 g=samp(TX[9+m.img],u,v,std::max(0.f,log2f(fp/.00083f))); s.c=mix(s.c*.6f,V3{.10f,.060f,.022f},g.w); s.f0=mix(V3{.17f,.13f,.09f},V3{.86f,.60f,.28f},g.w*.9f); s.rough=mix(.42f,.26f,g.w); if(full){ s.n=norm(a.n-(a.tu*g.y+a.tv*g.z)*.8f); } } s.mirror=true; break; }
  case WOOD:{ float U=(u+m.su)/2,W=(v+m.sv)/2,l=lod(2,2048); V4 c=samp(TX[15],U,W,l),b=samp(TX[16],U,W,l); s.c=V3{c.x,c.y,c.z}*(1-.5f*dirt); if(full)s.n=bump(a,b.x,b.y,1.f); s.rough=.5f; break; }
  case GRASS:{ V4 g=samp(TX[0],a.p.x/2.4f,py/2.4f,lod(2.4f,1024)); s.c=mix(V3{.105f,.118f,.042f},V3{.245f,.215f,.098f},cl(.5f+.24f*g.w+.40f*nz.x))*(1+.10f*nz.w); s.rough=1; break; }
  case GRAVEL:{ V4 g=samp(TX[0],a.p.x/1.2f,py/1.2f,lod(1.2f,1024)); float k=lod(.6f,1024); V4 q=samp(TX[0],a.p.x/.6f,py/.6f,k); s.c=V3{.50f,.445f,.37f}*(1+.12f*g.w+.10f*nz.x+.17f*q.w+.10f*q.z)*mix(1.f,.86f,sst(.2f,1.5f,nz.y)); if(full){ const float e=.0024f; float hx=samp(TX[0],(a.p.x+e)/.6f,py/.6f,k).w-q.w,hy=samp(TX[0],a.p.x/.6f,(py+e)/.6f,k).w-q.w; s.n=norm(a.n-V3{cl(hx*.55f,-.5f,.5f),cl(hy*.55f,-.5f,.5f),0}); } s.rough=1; break; }
  case LEAF:{ float r=h01(a.tri/2,11); s.c=mix(V3{.040f,.075f,.018f},V3{.115f,.150f,.045f},r); if(m.ju>0){ r=h01(a.tri/3,12); s.c=mix(V3{.075f,.110f,.026f},V3{.235f,.225f,.085f},cl(r*.75f+.14f+.26f*nz.x)); } s.rough=.5f; break; }
  case ROOF:{ s.c=V3{.42f,.20f,.115f}*(.72f+.5f*h01((int)floorf(u/.24f)+99,(int)floorf(v/.38f)+99))*(1+.1f*nz.y); break; }
  case IRON: s.c=V3{.022f,.019f,.017f}*(1+.3f*nz.y); s.f0=v3(.10f); s.rough=.45f; break;
  case TABLET: case LINTEL:{ float w=a.mat==TABLET?1.34f:2.60f,h=a.mat==TABLET?.78f:.44f; V4 c=samp(TX[1],u*w/2+m.su,v*h/2+m.sv,lod(2,2048)); s.c=V3{c.x,c.y,c.z}*(a.mat==TABLET?V3{.93f,.90f,.84f}:V3{.86f,.78f,.66f}); const Tex&t=TX[9+m.img]; V4 g=samp(t,u,v,std::max(0.f,log2f(fp*t.w/w)-.5f)); s.c=mix(s.c,V3{.050f,.038f,.026f},g.w*(a.mat==TABLET?.80f:.88f)); s.c=s.c*(1+.07f*nz.x)*mix(v3(1),V3{.6f,.52f,.42f},dirt*.6f); if(full)s.n=norm(a.n-(a.tu*g.y+a.tv*g.z)*.75f); s.rough=.5f; break; }
  case DRY:{ float r=h01(a.tri/8,21); s.c=mix(V3{.15f,.070f,.026f},V3{.34f,.21f,.062f},r)*(.8f+.4f*h01(a.tri/8,22)); s.rough=.6f; break; }
  case FLAT: s.c=V3{m.su,m.sv,m.ju}*(1+.05f*nz.w); s.rough=.55f; break;
  case TERRA: s.c=V3{.40f,.185f,.10f}*(1+.10f*nz.y+.06f*nz.w); s.c=mix(s.c,V3{.55f,.45f,.36f},.4f*sst(.4f,1.8f,nz.x)); break;
  default: s.c=V3{.13f,.105f,.08f}*(1+.2f*nz.w); }
  return s; }
// ---- two footsteps change the world: at the first the stone becomes its own source, at the second it comes back
const V3 GLOW={.20f,1.55f,.78f}, WIRE={.004f,.46f,.17f}, NIGHT={.0030f,.0042f,.0044f}, PAGE={.0013f,.0017f,.0019f};   // TerraByte green on near black
struct Event{ float t1; V3 f1; float t2; V3 f2; } EV;
static inline float reach(float t){ return t<0?-1.f:1.6f*t+4.2f*t*t+.9f*t*t*t*t*t; }
struct State{ float code,clay,wire,edge,scr; };
State state(V3 p,float t){ State s={0,0,0,0,0}; float b1=reach(t-EV.t1)-len(p-EV.f1); if(t<EV.t1) b1=-1e3f; float b2=t<EV.t2?-1e3f:reach(t-EV.t2)-len(p-EV.f2); 
  if(b1>-2.f) s.edge=expf(-fabsf(b1)/.055f)*1.0f+.22f*expf(-fabsf(b1)/.38f); if(b1>0){ s.clay=sst(0,.10f,b1); s.wire=sst(.0f,.15f,b1); s.code=sst(1.9f,2.7f,b1); s.scr=1-sst(2.4f,5.2f,b1); }
  if(b2>-2.f) s.edge=std::max(s.edge,expf(-fabsf(b2)/.055f)+.22f*expf(-fabsf(b2)/.38f)); if(b2>0){ s.code*=1-sst(0,.10f,b2); s.clay*=1-sst(1.5f,2.6f,b2); s.wire*=1-sst(1.2f,2.6f,b2); }
  else if(b2>-1.6f) s.scr=std::max(s.scr,sst(-1.6f,0,b2)); return s; }
const V3 INK[7]={{.80f,.90f,.93f},{.24f,.38f,.34f},{.52f,1.f,.78f},{.74f,.95f,.90f},{.015f,1.25f,.36f},{.42f,.52f,.54f},{2.6f,1.75f,.55f}};
const char*NOTE="/* you paused. good. now name a place. */";                // written along one arch, for whoever stops the film
V3 text(const At&a,V3 seen,float light,float fp,float t,float scr){         // the same surface, written out
  float h=a.m->cell,w=h*.5556f; float U=a.uv[0],W=a.uv[1]; if(a.mat==TABLET){U*=1.34f;W*=.78f;} if(a.mat==LINTEL){U*=2.6f;W*=.44f;} if(a.mat==GLOBE){U*=1.7f;W*=.85f;} int c=(int)floorf(U/w),r=(int)floorf(W/h); float x=U/w-c,y=W/h-r; long at=(long)r*a.m->stride+c+(long)(a.m->su*977)+(long)(a.m->sv*3571); at%=NC; if(at<0)at+=NC; int g=code[at],k=cls[at]; float q=h01(c+4000,r+4000,5); if(q<scr){ g=1+(int)(h01(c+4000,r+4000,(uint32_t)(t*18)+9)*93); k=0; }
  bool star=false; if(a.mat==VAULT){ const float R=.34f,q2=a.uv[1]/(R*.8660254f); int row=(int)floorf(q2+.5f); float x2=a.uv[0]/R+(row&1)*.5f; int co=(int)floorf(x2+.5f); float dx=(x2-co)*R,dy=(q2-row)*R*.8660254f; if(dx*dx+dy*dy<.0058f&&h01(row+500,co+500)<.965f){ star=true; h=.24f; w=h*.5556f; x=dx/w+.5f; y=dy/h+STARY; g='*'-32; k=6; } }   // every star up there is an asterisk
  bool gold=a.m->img==7&&a.mat==STONE&&a.uv[1]>.158f&&a.uv[1]<.448f; if(gold){ h=.17f; w=h*.5556f; x=(a.uv[0]-3.2318f)/w+20.5f; int i=(int)floorf(x); x-=i; y=(a.uv[1]-.303f)/h+.5f; g=y<0||y>1||i<0||i>40?0:NOTE[i]-32; k=6; if(g&&h01(i,77,5)<scr) g=1+(int)(h01(i,78,(uint32_t)(t*18)+9)*93); }
  float lod=cl(log2f(std::max(fp/sqrtf(a.cosv)*CH/h,1e-3f))-.35f,0,6); int l=(int)lod; float f=lod-l,o=0; for(int i=0;i<2;i++){ int m=std::min(l+i,6); int Wd=CW,Hd=CH; for(int e=0;e<m;e++){Wd=std::max(1,Wd/2);Hd=std::max(1,Hd/2);} float X=cl(x*Wd-.5f,0,Wd-1),Y=cl(y*Hd-.5f,0,Hd-1); int x0=(int)X,y0=(int)Y,x1=std::min(x0+1,Wd-1),y1=std::min(y0+1,Hd-1); float fx=X-x0,fy=Y-y0; const float*d=&GL[m][(size_t)g*Hd*Wd]; o+=(i?f:1-f)*((d[y0*Wd+x0]*(1-fx)+d[y0*Wd+x1]*fx)*(1-fy)+(d[y1*Wd+x0]*(1-fx)+d[y1*Wd+x1]*fx)*fy); }
  if(a.mat==TABLET||a.mat==LINTEL){ const Tex&q=TX[9+a.m->img]; float m=samp(q,a.uv[0],a.uv[1],std::max(0.f,log2f(fp*q.w/(a.mat==TABLET?1.34f:2.6f))-.5f)).w; return mix(INK[k]*(o*.05f)+PAGE,a.mat==TABLET?INK[6]*.30f:V3{.010f,.66f,.095f},m); }   // carved words keep glowing
  float b=star?light*.50f:lum(seen); float I=.030f+1.9f*pw(b,1.15f); if(gold) I=std::max(I,.26f); float warm=cl(seen.x/std::max(seen.z,1e-4f)-1.15f,0,1.2f); V3 ink=mix(INK[k],k==6?INK[6]:INK[k]*V3{1.35f,1.0f,.62f},warm*.55f); return ink*(o*I)+PAGE; }
static inline float wires(const At&a,float fp){ int*q=&T[3*a.tri]; V3 A=P[q[0]],B=P[q[1]],C=P[q[2]]; float ar=len(cross(B-A,C-A)); float w=1-a.bu-a.bv; float d0=w*ar/len(C-B),d1=a.bu*ar/len(C-A),d2=a.bv*ar/len(B-A); float d=std::min(d0,std::min(d1,d2)); float k=fp*.75f; float sz=sqrtf(ar)*.5f; return (1-sst(k*.4f,k*1.5f,d))*cl(sz/(fp*5.f),.12f,1.f); }
struct Rng{ uint32_t s; float a,b,c,d; float operator()(){ s=s*747796405u+2891336453u; uint32_t w=((s>>((s>>28)+4))^s)*277803737u; return (((w>>22)^w)>>8)*(1.f/16777216.f); } };
const float SEE=.30f;                                                        // how bright daylight looks from inside the code
V3 shade(const At&a,V3 d,float fp,float t,Rng&R,int depth){
  State st=state(a.p,t); bool full=depth==0; Surf s=surf(a,fp,full); if(st.clay>0){ s.c=mix(s.c,v3(.34f),st.clay*(1-st.code)); s.n=norm(mix(s.n,a.n,st.clay)); }
  V3 E=gi(a.l,s.n,a.n); float c=dot(s.n,SUN); float cg=dot(a.n,SUN); V3 sunE=v3(0); if(a.mat==LEAF){ c=c>0?c*.8f:-c*.55f; cg=1; }
  if(c>0&&cg>0){ float r=.0047f*sqrtf(depth?R():R.a),f=(depth?R():R.b)*2*PI; V3 sx=norm(cross(SUN,{0,0,1})),sy=cross(SUN,sx); V3 sd=norm(SUN+sx*(r*cosf(f))+sy*(r*sinf(f))); if(lit(a.p+a.n*2e-3f+(a.mat==LEAF?sd*.02f:v3(0)),sd)) sunE=SUNC*c; }
  if(!depth&&a.mat!=FLOOR&&a.mat!=LEAF&&a.p.z>.03f&&a.p.z<5.2f&&a.p.x>-2.2f&&a.p.x<2.35f&&st.code<1){ float r=.013f*sqrtf(-2*logf(1-.995f*R())),f=R()*2*PI; V3 d2=norm(V3{SUN.x+r*cosf(f),SUN.y+r*sinf(f),-SUN.z+r*cosf(f+1)}); float c2=dot(s.n,d2); Hit q; if(c2>0&&dot(a.n,d2)>0&&cast(a.p+a.n*2e-3f,d2,q)&&ME[TM[q.tri]].mat==FLOOR&&lit(a.p+a.n*2e-3f+d2*(q.t-.004f),SUN)) sunE=sunE+SUNC*(c2*.052f); }   // the polished floor hands some sun back
  V3 col=s.c*(E+sunE)*(1/PI); V3 spec=v3(0); 
  if(!s.mirror||depth>0){ V3 r=d-s.n*(2*dot(d,s.n)); float F=pw(1-std::max(0.f,-dot(d,s.n)),5); V3 f=s.f0+(v3(1)-s.f0)*(F*(1-s.rough)); col=col+f*gi(a.l,r,a.n)*(1/PI)*(s.mirror?1.f:.7f); if(a.mat==LEAF) col=col+v3(.02f)*sunE*(1/PI); }
  else { int reps=a.mat==FLOOR?1:6; V3 n=s.n; float al=s.rough*s.rough; V3 x=norm(cross(n,fabsf(n.z)<.9f?V3{0,0,1}:V3{1,0,0})),y=cross(n,x); float hide=0;
    for(int i=0;i<reps;i++){ float u=fr(R.c+i*.618034f),v=(R.d+i)/reps; float th=atanf(al*sqrtf(u/(1-u*.98f))); V3 h=norm(n*cosf(th)+x*(sinf(th)*cosf(2*PI*v))+y*(sinf(th)*sinf(2*PI*v))); V3 r=d-h*(2*dot(d,h)); if(dot(r,a.n)<.002f) r=norm(r+a.n*(.004f-dot(r,a.n))); float ct=cl(-dot(d,h)); float k=pw(1-ct,5)*(1-s.rough*.6f); V3 f=s.f0+(v3(1)-s.f0)*k;
      if(st.code>0&&a.mat==FLOOR) f=mix(f,v3(.10f+.6f*k),st.code); Hit q; V3 L1; V3 o=a.p+a.n*2e-3f; if(cast(o,r,q)){ At b=where(q,o,r); L1=shade(b,r,(a.t+q.t)*(fp/a.t)*(1+6*s.rough),t,R,depth+1); } else { L1=sky(r); State k2=state(a.p+r*150.f,t); L1=mix(L1,NIGHT,std::max(k2.code,k2.clay)); }
      V3 one=f*L1; if(a.mat!=FLOOR){ float q2=lum(one); if(q2>2.2f) one=one*(2.2f/q2); } spec=spec+one*(1.f/reps); hide+=lum(f)/reps; }
    if(a.mat==FLOOR) col=col*(1-hide); }
  if(st.clay<=0&&st.edge<.004f) return col+spec;
  V3 out=col+spec; 
  if(st.clay>0){ float w=wires(a,fp)*st.wire*(1-st.code); out=mix(out,out*.10f+WIRE,w*.85f); }
  if(st.code>0){ V3 tx=text(a,(s.c*(E+sunE)*(1/PI)+(s.mirror&&a.mat!=FLOOR?spec:v3(0)))*SEE,lum(E+sunE)*SEE/PI,fp,t,st.scr)*(1/SEE); if(a.mat==FLOOR) tx=tx+spec; out=mix(out,tx,st.code); }
  return out+GLOW*(st.edge*2.2f); }
struct Pose{ V3 p; float q[4]; }; std::vector<Pose> PA; int SUB; float FOV,SHUT,ROLL;
Pose pose(float f){ float x=cl(f*SUB+SUB,0,PA.size()-1.001f); int i=(int)x; float k=x-i; const Pose&a=PA[i],&b=PA[i+1]; Pose o; o.p=mix(a.p,b.p,k); float n=0; for(int j=0;j<4;j++){ o.q[j]=mix(a.q[j],b.q[j],k); n+=o.q[j]*o.q[j]; } n=1/sqrtf(n); for(int j=0;j<4;j++)o.q[j]*=n; return o; }
static inline V3 rot(const float*q,V3 v){ V3 u={q[1],q[2],q[3]}; V3 t=cross(u,v)*2.f; return v+t*q[0]+cross(u,t); }
int main(int c,char**v){ if(c<3) return puts("walk bake dir passes rays | walk shoot dir path.bin first last step width height samples outdir"),1; std::string m=v[1],d=v[2]; load(d);
  if(m=="bake"){ bake(d+"/gi.bin",atoi(v[3]),atoi(v[4])); return 0; }
  FILE*f=op(d+"/gi.bin"); G.resize(nV); rd(f,G.data(),nV); fclose(f); f=op(v[3]); int h[2]; rd(f,h,2); SUB=h[1]; float q[12]; rd(f,q,12); FOV=q[0];SHUT=q[1];ROLL=q[2]; EV={q[3],{q[4],q[5],q[6]},q[7],{q[8],q[9],q[10]}}; PA.resize(h[0]); rd(f,PA.data(),h[0]); fclose(f);
  int a=atoi(v[4]),b=atoi(v[5]),st=atoi(v[6]),W=atoi(v[7]),H=atoi(v[8]),S=atoi(v[9]); std::string od=v[10]; float fo=.5f*H/tanf(FOV*.5f); std::vector<float> im((size_t)W*H*4),JX(S),JY(S),JT(S); auto tent=[](float u){ u*=2; return u<1?sqrtf(u)-1:1-sqrtf(2-u); };
  float mx=0,my=0,mt=0; for(int s=0;s<S;s++){ JX[s]=tent(fr(.31f+s*.75487766f))*.85f; JY[s]=tent(fr(.62f+s*.56984029f))*.85f; JT[s]=fr(.17f+s*.61803399f)-.5f; mx+=JX[s]/S;my+=JY[s]/S;mt+=JT[s]/S; } for(int s=0;s<S;s++){ JX[s]-=mx;JY[s]-=my;JT[s]-=mt; }   // the same careful spread for every pixel keeps edges clean
  for(int fn=a;fn<b;fn+=st){ char nm[400]; snprintf(nm,400,"%s/%05d.raw",od.c_str(),fn); if(FILE*e=fopen(nm,"rb")){ fclose(e); continue; } auto t0=std::chrono::steady_clock::now(); carry(pose(fn).p.y);
    par(H,4,[&](int y0,int y1){ for(int y=y0;y<y1;y++)for(int x=0;x<W;x++){ V3 A=v3(0); float vol=0,sum=0; uint32_t id=hsh(y*W+x+fn*7919u); float r3=h01(id,4); 
      for(int s=0;s<S;s++){ Rng R{hsh(id+s*0x9e3779b9u),fr(h01(id,5)+s*.75487766f),fr(h01(id,6)+s*.56984029f),fr(h01(id,7)+s*.81917251f),fr(h01(id,8)+s*.67104361f)}; float px=x+.5f+JX[s],py=y+.5f+JY[s]; float ft=fn+JT[s]*SHUT+(py/H-.5f)*ROLL; Pose p=pose(ft); float sx=(px-W*.5f)/fo,sy=(H*.5f-py)/fo; float r2_=sx*sx+sy*sy; float ds=1-.035f*r2_; V3 dr=norm(rot(p.q,{sx*ds,1,sy*ds})); Hit q; float T=60; V3 L0; float sec=ft/30.f; if(cast(p.p,dr,q)){ At at=where(q,p.p,dr); T=std::min(T,q.t); L0=shade(at,dr,q.t/fo,sec,R,0); } else { L0=sky(dr); State k=state(p.p+dr*150.f,sec); if(k.code>0||k.clay>0) L0=mix(L0,NIGHT,std::max(k.code,k.clay)); L0=L0+GLOW*(k.edge*1.2f); } 
        float m1=std::max(L0.x,std::max(L0.y,L0.z)); if(!sane(L0.x+L0.y+L0.z)) L0=v3(0); else if(m1>40) L0=L0*(40/m1); float wt=1/(1+.8f*lum(L0)); A=A+L0*wt; sum+=wt; float z=T*fr(r3+s*.7320508f); V3 vp=p.p+dr*z; if(vp.x>-2.05f&&vp.x<8.f&&vp.z<4.9f){ State ss=state(vp,sec); if(ss.code<.5f&&lit(vp,SUN)) vol+=T*expf(-z*.035f)*(1-ss.clay*.7f); } }
      float*o=&im[4*((size_t)y*W+x)]; o[0]=A.x/sum;o[1]=A.y/sum;o[2]=A.z/sum;o[3]=vol/S; } });
    std::string tmp=std::string(nm)+".part"; f=fopen(tmp.c_str(),"wb"); std::vector<_Float16> hf(im.size()); for(size_t i=0;i<im.size();i++)hf[i]=(_Float16)im[i]; fwrite(hf.data(),2,hf.size(),f); fclose(f); rename(tmp.c_str(),nm); printf("%d %.1f\n",fn,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()); fflush(stdout); } }
