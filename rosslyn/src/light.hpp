// light.hpp: the machine behind the walk. Triangles, lamps, light that bounces, and walls that can turn into letters.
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
static inline float smooth(float a,float b,float t){ float x=cl((t-a)/(b-a)); return x*x*x*(x*(6*x-15)+10); }
const float PI=3.14159265f;
struct Move{ V3 x,y,z,p; };                             // where a moving piece is: its three axes, and how far it was carried
static inline V3 out(const Move&m,V3 v){ return m.x*v.x+m.y*v.y+m.z*v.z; }
static inline V3 in(const Move&m,V3 v){ return {dot(m.x,v),dot(m.y,v),dot(m.z,v)}; }
static inline V3 to(const Move&m,V3 v){ return out(m,v)+m.p; }
static inline Move operator*(const Move&a,const Move&b){ return {out(a,b.x),out(a,b.y),out(a,b.z),out(a,b.p)+a.p}; }
static inline Move slide(V3 p){ return {{1,0,0},{0,1,0},{0,0,1},p}; }
static inline Move turn(V3 c,int ax,float a){ float k=cosf(a),s=sinf(a); Move m=slide({0,0,0}); if(ax==0){ m.y={0,k,s};m.z={0,-s,k}; } else if(ax==1){ m.x={k,0,s};m.z={-s,0,k}; } else { m.x={k,s,0};m.y={-s,k,0}; } m.p=c-out(m,c); return m; }   // about a point; about y it turns x up towards z
struct Mesh{ int mat; float su,sv,ju,jv,cell; int stride,img; };
struct Part{ int a,b; uint32_t mask,own; V3 at; int kind; }; std::vector<Part> PT; std::vector<Move> NOW;
int nV,nT,nM,nL; std::vector<V3> P,N; std::vector<float> UV; std::vector<int> T,TM; std::vector<Mesh> ME; std::vector<uint16_t> VP;
struct Lamp{ V3 c; float r; V3 L; float up,g; }; std::vector<Lamp> LA; const V3 WB={.885f,1.f,1.50f};   // what the phone does to warm light
struct GI{ V3 e; float a,bx,by,bz,ao; }; std::vector<GI> G,GG[NG]; V3 WT[NG];      // light arriving at every point, one set per group of lamps
struct Tex{ int w,h,c; std::vector<std::vector<float>> m; }; std::vector<Tex> TX;
struct V4{ float x,y,z,w; };
int CW,CH,NC; std::vector<std::vector<float>> GL; std::vector<uint8_t> code,cls;   // this very program, as letters
RTCScene top; std::vector<RTCGeometry> IN;
enum:uint32_t{ SOLID=1,EYES=2,MIRRORED=4,PANE=8 };        // what blocks light, what you can see, what only a mirror can see, and the mirror itself
struct Hit{ float t; int tri; float u,v; int part; }; thread_local float SHOT=.5f; thread_local uint32_t EYE=EYES;   // how far through the shutter this ray is, and who is looking
struct At{ V3 p,q,n,d; float uv[2]; int tri,mat,part; const Mesh*m; GI l; V3 tu,tv; float t,cosv,bu,bv; };   // p: where it is now, q: where it was built
struct Surf{ V3 c,n,f0; float rough,cap; int mirror; bool keep; };
struct State{ float code,clay,wire,edge,scr; };
struct Rng{ uint32_t s; float a,b,c,d; float operator()(){ s=s*747796405u+2891336453u; uint32_t w=((s>>((s>>28)+4))^s)*277803737u; return (((w>>22)^w)>>8)*(1.f/16777216.f); } };
struct Pose{ V3 p; float q[4]; }; std::vector<Pose> PA; int SUB; float FOV,SHUT,ROLL;
Pose pose(float f){ float x=cl(f*SUB+SUB,0,PA.size()-1.001f); int i=(int)x; float k=x-i; const Pose&a=PA[i],&b=PA[i+1]; Pose o; o.p=mix(a.p,b.p,k); float n=0; for(int j=0;j<4;j++){ o.q[j]=mix(a.q[j],b.q[j],k); n+=o.q[j]*o.q[j]; } n=1/sqrtf(n); for(int j=0;j<4;j++)o.q[j]*=n; return o; }
static inline V3 rot(const float*q,V3 v){ V3 u={q[1],q[2],q[3]}; V3 t=cross(u,v)*2.f; return v+t*q[0]+cross(u,t); }
// ---- what each place has to answer for itself
V3 paint(int mat); bool calm(int mat); bool reaches(int group,V3 p); uint32_t sees(int part,V3 p); Surf surf(const At&a,float fp,bool full); State state(V3 p,int mat,float t); Move motion(int part,float t); void lamps(float t); V3 shine(const At&a,float t); float shade_of(const At&a,float t); bool words(const At&a,V3 seen,float fp,float t,float scr,V3&o); void page(); bool metal(int mat);
int meet(At&a,V3&o,V3&d,float t,float len,V3&add,V3&thr); V3 air(V3 o,V3 d,float T,float t,Rng&R,int depth); bool sunny(V3 o,V3 d,float t); float accent(const At&a,float t); void glass(float&x,float&y,float t,float fo,V3&add,float&dim);
static FILE* op(std::string f){ FILE*h=fopen(f.c_str(),"rb"); if(!h){ fprintf(stderr,"missing %s\n",f.c_str()); exit(1);} return h; }
template<class A> void rd(FILE*f,A*p,size_t n){ if(fread(p,sizeof(A),n,f)!=n){ fprintf(stderr,"short file\n"); exit(1);} }
V4 samp(const Tex&t,float u,float v,float lod){                              // soft picture lookup
  int L0=(int)cl(floorf(lod),0,(float)t.m.size()-1); float f=cl(lod-L0); V4 o[2]={{0,0,0,0},{0,0,0,0}};
  for(int q=0;q<(f>0.01f&&L0+1<(int)t.m.size()?2:1);q++){ int l=L0+q,w=std::max(1,t.w>>l),h=std::max(1,t.h>>l); const float*d=t.m[l].data(); float x=fr(u)*w-.5f,y=fr(v)*h-.5f; int xi=(int)floorf(x),yi=(int)floorf(y); float fx=x-xi,fy=y-yi; int x0=md(xi,w),x1=md(xi+1,w),y0=md(yi,h),y1=md(yi+1,h);
    const float*a=d+4*(y0*w+x0),*b=d+4*(y0*w+x1),*c=d+4*(y1*w+x0),*e=d+4*(y1*w+x1); float wa=(1-fx)*(1-fy),wb=fx*(1-fy),wc=(1-fx)*fy,we=fx*fy; o[q]={a[0]*wa+b[0]*wb+c[0]*wc+e[0]*we,a[1]*wa+b[1]*wb+c[1]*wc+e[1]*we,a[2]*wa+b[2]*wb+c[2]*wc+e[2]*we,a[3]*wa+b[3]*wb+c[3]*wc+e[3]*we}; }
  if(f<=.01f||L0+1>=(int)t.m.size()) return o[0]; return {mix(o[0].x,o[1].x,f),mix(o[0].y,o[1].y,f),mix(o[0].z,o[1].z,f),mix(o[0].w,o[1].w,f)}; }
template<class F> void par(int n,int grain,F f){ std::atomic<int> i{0}; int nt=std::max(1u,std::thread::hardware_concurrency()); std::vector<std::thread> t; for(int w=0;w<nt;w++)t.emplace_back([&,w]{ for(;;){ int a=i.fetch_add(grain); if(a>=n)break; f(a,std::min(n,a+grain)); } }); for(auto&x:t)x.join(); }
void place(int k,const Move&a,const Move&b){ int i=0; for(const Move*m:{&a,&b}){ float f[12]={m->x.x,m->x.y,m->x.z,m->y.x,m->y.y,m->y.z,m->z.x,m->z.y,m->z.z,m->p.x,m->p.y,m->p.z}; rtcSetGeometryTransform(IN[k],i++,RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR,f); } rtcCommitGeometry(IN[k]); }
void load(std::string d){
  FILE*f=op(d+"/scene.bin"); int h[5]; rd(f,h,5); nV=h[0];nT=h[1];nM=h[2];nL=h[4]; P.resize(nV+2);N.resize(nV);UV.resize(2*nV);T.resize(3*nT);TM.resize(nT); rd(f,P.data(),nV);rd(f,N.data(),nV);rd(f,UV.data(),2*nV);rd(f,T.data(),3*nT);rd(f,TM.data(),nT);
  for(int i=0;i<nM;i++){ float m[8]; rd(f,m,8); ME.push_back({(int)m[0],m[1],m[2],m[3],m[4],m[5],(int)m[6],(int)m[7]}); } LA.resize(nL); rd(f,LA.data(),nL); for(auto&q:LA) q.L=q.L*WB;
  for(int i=0;i<h[3];i++){ float m[7]; rd(f,m,7); if(i) PT.back().b=(int)m[0]; PT.push_back({(int)m[0],nT,(uint32_t)m[1],m[2]>0?1u<<(3+(int)m[2]):0u,{m[3],m[4],m[5]},(int)m[6]}); } fclose(f); VP.assign(nV,0); for(int k=0;k<(int)PT.size();k++) for(int t=3*PT[k].a;t<3*PT[k].b;t++) VP[T[t]]=k;
  f=op(d+"/tex.bin"); int n; rd(f,&n,1); TX.resize(n); for(auto&t:TX){ int q[3]; rd(f,q,3); t.w=q[0];t.h=q[1];t.c=q[2]; t.m.push_back(std::vector<float>((size_t)t.w*t.h*4)); rd(f,t.m[0].data(),t.m[0].size()); } fclose(f);
  std::vector<std::thread> th; for(auto&t:TX) th.emplace_back([&t]{ int w=t.w,h=t.h; while(w>1||h>1){ int W=std::max(1,w/2),H=std::max(1,h/2); std::vector<float> o((size_t)W*H*4); auto&s=t.m.back(); for(int y=0;y<H;y++)for(int x=0;x<W;x++)for(int k=0;k<4;k++){ int x1=std::min(2*x+1,w-1),y1=std::min(2*y+1,h-1); o[4*(y*W+x)+k]=.25f*(s[4*(2*y*w+2*x)+k]+s[4*(2*y*w+x1)+k]+s[4*(y1*w+2*x)+k]+s[4*(y1*w+x1)+k]); } t.m.push_back(std::move(o)); w=W;h=H; } }); for(auto&t:th)t.join();
  f=op(d+"/code.bin"); int c[3]; rd(f,c,3); CW=c[0];CH=c[1];NC=c[2]; GL.resize(7); GL[0].resize(96*CW*CH); rd(f,GL[0].data(),GL[0].size()); code.resize(NC);cls.resize(NC); rd(f,code.data(),NC);rd(f,cls.data(),NC); fclose(f);
  int w=CW,hh=CH; for(int l=1;l<7;l++){ int W=std::max(1,w/2),H=std::max(1,hh/2); GL[l].assign(96*W*H,0); for(int g=0;g<96;g++)for(int y=0;y<H;y++)for(int x=0;x<W;x++){ int y0=y*hh/H,y1=std::max(y0+1,(y+1)*hh/H),x0=x*w/W,x1=std::max(x0+1,(x+1)*w/W); float s=0; for(int j=y0;j<y1;j++)for(int i=x0;i<x1;i++)s+=GL[l-1][(g*hh+j)*w+i]; GL[l][(g*H+y)*W+x]=s/((y1-y0)*(x1-x0)); } w=W;hh=H; }
  RTCDevice dv=rtcNewDevice(nullptr); top=rtcNewScene(dv); NOW.assign(PT.size(),slide({0,0,0}));
  for(int k=0;k<(int)PT.size();k++){ RTCScene s=rtcNewScene(dv); rtcSetSceneBuildQuality(s,RTC_BUILD_QUALITY_HIGH); RTCGeometry g=rtcNewGeometry(dv,RTC_GEOMETRY_TYPE_TRIANGLE); int a=PT[k].a,b=PT[k].b; rtcSetSharedGeometryBuffer(g,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,P.data(),0,12,nV); memcpy(rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,12,std::max(1,b-a)),T.data()+3*a,12ul*std::max(1,b-a)); rtcSetGeometryMask(g,~0u); rtcCommitGeometry(g); rtcAttachGeometry(s,g); rtcCommitScene(s);
    RTCGeometry i=rtcNewGeometry(dv,RTC_GEOMETRY_TYPE_INSTANCE); rtcSetGeometryMask(i,PT[k].mask|PT[k].own); rtcSetGeometryInstancedScene(i,s); rtcSetGeometryTimeStepCount(i,2); IN.push_back(i); place(k,NOW[k],NOW[k]); rtcAttachGeometryByID(top,i,k); } rtcCommitScene(top); }
static inline bool cast(V3 o,V3 d,Hit&h,float tn=0,uint32_t see=0){ RTCRayHit r; r.ray={o.x,o.y,o.z,tn,d.x,d.y,d.z,SHOT,1e9f,see?see:EYE,0,0}; r.hit.geomID=RTC_INVALID_GEOMETRY_ID; r.hit.instID[0]=RTC_INVALID_GEOMETRY_ID; rtcIntersect1(top,&r); if(r.hit.geomID==RTC_INVALID_GEOMETRY_ID) return false; int k=r.hit.instID[0]; h={r.ray.tfar,(int)r.hit.primID+PT[k].a,r.hit.u,r.hit.v,k}; return true; }
static inline bool lit(V3 o,V3 d,float tf,uint32_t see=SOLID){ RTCRay r={o.x,o.y,o.z,0,d.x,d.y,d.z,SHOT,tf,see,0,0}; rtcOccluded1(top,&r); return r.tfar>=0; }
static inline V3 gi(const GI&g,V3 n,V3 n0){ float k0=std::max(g.a+g.bx*n0.x+g.by*n0.y+g.bz*n0.z,1e-4f),k=g.a+g.bx*n.x+g.by*n.y+g.bz*n.z; return g.e*cl(k/k0,.15f,2.6f); }
void bake(std::string file,int passes,int rays,int per){                      // every point asks each lamp in turn: how much of you reaches me, straight or bounced?
  std::vector<GI> D[NG],H[NG],Q[NG]; for(int g=0;g<NG;g++){ D[g].assign(nV,{v3(0),0,0,0,0,0}); H[g]=D[g]; Q[g]=D[g]; } std::vector<uint8_t> bad(nV); auto t0=std::chrono::steady_clock::now(); auto sec=[&]{ return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); };
  par(nV,512,[&](int a,int b){ for(int i=a;i<b;i++){ V3 n=N[i],o=P[i]+n*2e-3f; uint32_t see=sees(VP[i],P[i]); auto tell=[&](GI&e,V3 R,V3 dr,float z){ e.e=e.e+R*z; float L=lum(R); e.a+=L*.25f; e.bx+=L*dr.x*.5f;e.by+=L*dr.y*.5f;e.bz+=L*dr.z*.5f; };
      for(int l=0;l<nL;l++){ const Lamp&q=LA[l]; int g=(int)q.g,kind=(int)q.up; if(!reaches(g,P[i])) continue; float r0=h01(i,l,3),r1=h01(i,l,4);
        if(kind>=4){ V3 f=kind<6?V3{kind==4?1.f:-1.f,0,0}:V3{0,kind==6?-1.f:1.f,0},u=kind<6?V3{0,1,0}:V3{1,0,0}; if(dot(q.c-o,n)<-q.r*1.5f) continue; float A=4*q.r*q.r; for(int k=0;k<per;k++){ float x=(k+fr(r0+k*.754877f))/per*2-1,y=fr(r1+k*.569840f)*2-1; V3 w=q.c+u*(x*q.r)+V3{0,0,y*q.r}-o; float d2=dot(w,w),d=sqrtf(d2); w=w*(1/d); float z=dot(n,w),c=-dot(w,f); if(z<=0||c<=0||!lit(o,w,d-.01f,see)) continue; tell(D[g][i],q.L*(A*c/std::max(d2,A*.15f)/per),w,z); } continue; }      // a window is a bright square
        bool sun=kind==3; V3 w=sun?q.c:q.c-o; float d=len(w); GI&e=sun?Q[g][i]:D[g][i]; if(!sun&&d<q.r*1.15f){ e.e=e.e+q.L*1.2f; e.a+=lum(q.L)*.4f; continue; } w=w*(1/d); if(dot(n,w)*d<-q.r) continue;
        float st=sun?q.r:q.r/d,cm=sqrtf(std::max(0.f,1-st*st)),om=2*PI*(1-cm); float pk=lum(q.L)*om; int S=pk>.02f?per:pk>.002f?std::max(2,per/3):1; V3 x=norm(fabsf(w.z)<.9f?cross(w,{0,0,1}):cross(w,{1,0,0})),y=cross(w,x);
        for(int k=0;k<S;k++){ float u=(k+fr(r0+k*.754877f))/S,v=fr(r1+k*.569840f),c=1-u*(1-cm),s=sqrtf(std::max(0.f,1-c*c)); V3 dr=w*c+x*(s*cosf(2*PI*v))+y*(s*sinf(2*PI*v)); float z=dot(n,dr); if(z<=0) continue; if(!lit(o,dr,sun?1e3f:d-q.r*1.12f,see)) continue; tell(e,sun?q.L*(1.f/S):q.L*(om/S),dr,z); } } } });
  printf("lamps %d, %.0f s\n",nL,sec()); fflush(stdout); for(int g=0;g<NG;g++){ GG[g]=D[g]; for(int i=0;i<nV;i++){ GI&x=GG[g][i]; const GI&y=Q[g][i]; x.e=x.e+y.e; x.a+=y.a;x.bx+=y.bx;x.by+=y.by;x.bz+=y.bz; } }
  for(int p=0;p<passes;p++){ int M=p==passes-1?rays:std::max(40,rays/6);
    par(nV,256,[&](int a,int b){ for(int i=a;i<b;i++){ V3 n=N[i],o=P[i]+n*2e-3f; V3 t=norm(fabsf(n.z)<.9f?cross(n,{0,0,1}):cross(n,{1,0,0})),s=cross(n,t); uint32_t see=sees(VP[i],P[i]); float r0=h01(i,p,1),r1=h01(i,p,2); GI E[NG]; for(int g=0;g<NG;g++)E[g]={v3(0),0,0,0,0,0}; float ao=0; int back=0;
      for(int k=0;k<M;k++){ float u=fr(r0+k*.75487766f),v=fr(r1+k*.56984029f),z=(k+u)/M,q=sqrtf(std::max(0.f,1-z*z)); V3 d=t*(q*cosf(2*PI*v))+s*(q*sinf(2*PI*v))+n*z,w0=d; Hit h; if(!cast(o,d,h,0,see)){ ao+=z*2; continue; } if(ME[TM[h.tri]].mat==GLASSY){ V3 g=N[T[3*h.tri]]; d=d-g*(2*dot(d,g)); if(!cast(o+w0*h.t+d*2e-3f,d,h,0,see)||ME[TM[h.tri]].mat==GLASSY){ ao+=z*2; continue; } } int*q3=&T[3*h.tri]; float w=1-h.u-h.v; V3 m=N[q3[0]]*w+N[q3[1]]*h.u+N[q3[2]]*h.v; if(h.t>.35f)ao+=z*2; if(dot(m,d)>.02f){ back++; continue; } V3 al=paint(ME[TM[h.tri]].mat)*(1/PI); if(al.x<=0) continue;
        for(int g=0;g<NG;g++){ V3 R=(GG[g][q3[0]].e*w+GG[g][q3[1]].e*h.u+GG[g][q3[2]].e*h.v)*al; GI&e=E[g]; e.e=e.e+R*z; float l=lum(R); e.a+=l;e.bx+=l*w0.x;e.by+=l*w0.y;e.bz+=l*w0.z; } }
      float k=2*PI/M; for(int g=0;g<NG;g++){ GI&e=E[g]; H[g][i]={e.e*k,e.a*k*.25f,e.bx*k*.5f,e.by*k*.5f,e.bz*k*.5f,ao/M}; } bad[i]=back>M*.22f; } });
    { std::vector<uint8_t> cm(nV,0); for(int t=0;t<nT;t++){ bool c=calm(ME[TM[t]].mat); for(int k=0;k<3;k++) cm[T[3*t+k]]=c?1:0; }
      std::vector<std::thread> th; for(int g=0;g<NG;g++) th.emplace_back([&,g]{ for(int it=0;it<14;it++){ std::vector<GI> S(nV,{v3(0),0,0,0,0,0}); std::vector<float> c(nV,0); for(int t=0;t<nT;t++)for(int k=0;k<3;k++){ int i=T[3*t+k]; if(it>=3&&!cm[i]) continue; for(int j=0;j<3;j++){ int q=T[3*t+j]; if(q==i||bad[q])continue; auto&s=S[i];auto&x=H[g][q]; s.e=s.e+x.e; s.a+=x.a;s.bx+=x.bx;s.by+=x.by;s.bz+=x.bz;s.ao+=x.ao; c[i]+=1; } }
        for(int i=0;i<nV;i++) if(c[i]>0&&!bad[i]){ float k=1/c[i],w=.6f; GI&x=H[g][i]; const GI&m=S[i]; x={mix(x.e,m.e*k,w),mix(x.a,m.a*k,w),mix(x.bx,m.bx*k,w),mix(x.by,m.by*k,w),mix(x.bz,m.bz*k,w),x.ao}; } } }); for(auto&x:th)x.join(); }
    std::vector<uint8_t> b0=bad; for(int g=0;g<NG;g++){ auto&A=GG[g]; bad=b0; for(int i=0;i<nV;i++){ GI&h=H[g][i]; const GI&d=D[g][i]; A[i]=GI{h.e+d.e,h.a+d.a,h.bx+d.bx,h.by+d.by,h.bz+d.bz,h.ao}; if(p<passes-1){ const GI&y=Q[g][i]; A[i]=GI{A[i].e+y.e,A[i].a+y.a,A[i].bx+y.bx,A[i].by+y.by,A[i].bz+y.bz,h.ao}; } }      // what comes straight from the sun is worked out later, ray by ray
      for(int it=0;it<(p==passes-1?6:3);it++){ std::vector<GI> S(nV,{v3(0),0,0,0,0,0}); std::vector<float> c(nV,0); for(int t=0;t<nT;t++)for(int k=0;k<3;k++){ int i=T[3*t+k]; for(int j=0;j<3;j++){ int q=T[3*t+j]; if(q==i||bad[q])continue; auto&s=S[i];auto&x=A[q]; s.e=s.e+x.e; s.a+=x.a;s.bx+=x.bx;s.by+=x.by;s.bz+=x.bz;s.ao+=x.ao; c[i]+=1; } }
        std::vector<uint8_t> nb=bad; for(int i=0;i<nV;i++) if(c[i]>0){ float k=1/c[i]; GI m={S[i].e*k,S[i].a*k,S[i].bx*k,S[i].by*k,S[i].bz*k,S[i].ao*k}; if(bad[i]){ A[i]=m; nb[i]=0; } else if(it<1){ GI&x=A[i]; float w=.4f; x={mix(x.e,m.e,w),mix(x.a,m.a,w),mix(x.bx,m.bx,w),mix(x.by,m.by,w),mix(x.bz,m.bz,w),mix(x.ao,m.ao,w)}; } } bad=nb; } }
    printf("bounce %d, %d rays a point, %.0f s\n",p+1,M,sec()); fflush(stdout); }
  FILE*f=fopen(file.c_str(),"wb"); for(int g=0;g<NG;g++) fwrite(GG[g].data(),sizeof(GI),nV,f); fclose(f); }
At where(const Hit&h,V3 o,V3 d){ At a; int*q=&T[3*h.tri]; float w=1-h.u-h.v; a.t=h.t; a.p=o+d*h.t; a.part=h.part; a.d=h.part>1?norm(in(NOW[h.part],d)):d; a.q=P[q[0]]*w+P[q[1]]*h.u+P[q[2]]*h.v; a.tri=h.tri; a.m=&ME[TM[h.tri]]; a.mat=a.m->mat; a.bu=h.u;a.bv=h.v; a.n=norm(N[q[0]]*w+N[q[1]]*h.u+N[q[2]]*h.v); for(int k=0;k<2;k++)a.uv[k]=UV[2*q[0]+k]*w+UV[2*q[1]+k]*h.u+UV[2*q[2]+k]*h.v;
  const GI&A=G[q[0]],&B=G[q[1]],&C=G[q[2]]; a.l={A.e*w+B.e*h.u+C.e*h.v,A.a*w+B.a*h.u+C.a*h.v,A.bx*w+B.bx*h.u+C.bx*h.v,A.by*w+B.by*h.u+C.by*h.v,A.bz*w+B.bz*h.u+C.bz*h.v,A.ao*w+B.ao*h.u+C.ao*h.v};
  V3 e1=P[q[1]]-P[q[0]],e2=P[q[2]]-P[q[0]]; float u1=UV[2*q[1]]-UV[2*q[0]],v1=UV[2*q[1]+1]-UV[2*q[0]+1],u2=UV[2*q[2]]-UV[2*q[0]],v2=UV[2*q[2]+1]-UV[2*q[0]+1],D=u1*v2-u2*v1; if(fabsf(D)>1e-12f){ a.tu=norm((e1*v2-e2*v1)*(1/D)); a.tv=norm((e2*u1-e1*u2)*(1/D)); } else { a.tu={1,0,0}; a.tv={0,1,0}; }
  if(dot(a.n,a.d)>0) a.n=a.n*-1.f; a.cosv=std::max(.04f,-dot(a.n,a.d)); return a; }
static inline V3 bump(const At&a,float gx,float gy,float k){ return norm(a.n-(a.tu*gx+a.tv*gy)*k); }
static inline V3 rgb(V4 c){ return {c.x,c.y,c.z}; }
const V3 GLOWC={.20f,1.55f,.78f}, WIRE={.004f,.46f,.17f}, PAGE={.0013f,.0017f,.0019f};   // TerraByte green on near black
const V3 INK[7]={{.80f,.90f,.93f},{.24f,.38f,.34f},{.52f,1.f,.78f},{.74f,.95f,.90f},{.015f,1.25f,.36f},{.42f,.52f,.54f},{2.6f,1.75f,.55f}};
static inline float glyph(int g,float x,float y,float lod){ int l=(int)lod; float f=lod-l,o=0; for(int i=0;i<2;i++){ int m=std::min(l+i,6); int Wd=CW,Hd=CH; for(int e=0;e<m;e++){Wd=std::max(1,Wd/2);Hd=std::max(1,Hd/2);} float X=cl(x*Wd-.5f,0,Wd-1),Y=cl(y*Hd-.5f,0,Hd-1); int x0=(int)X,y0=(int)Y,x1=std::min(x0+1,Wd-1),y1=std::min(y0+1,Hd-1); float fx=X-x0,fy=Y-y0; const float*d=&GL[m][(size_t)g*Hd*Wd]; o+=(i?f:1-f)*((d[y0*Wd+x0]*(1-fx)+d[y0*Wd+x1]*fx)*(1-fy)+(d[y1*Wd+x0]*(1-fx)+d[y1*Wd+x1]*fx)*fy); } return o; }
static inline float fine(float fp,float h,float cosv=1){ return cl(log2f(std::max(fp/sqrtf(cosv)*CH/h,1e-3f))-.35f,0,6); }
float LIFE=1;
V3 text(const At&a,V3 seen,float fp,float t,float scr){                      // the same surface, written out
  V3 own; if(words(a,seen,fp,t,scr,own)) return own; float h=a.m->cell,w=h*.5556f; float U=a.uv[0],V=a.uv[1]; int c=(int)floorf(U/w),r=(int)floorf(V/h); float x=U/w-c,y=V/h-r; long at=(long)r*a.m->stride+c+(long)(a.m->su*977)+(long)(a.m->sv*3571); at%=NC; if(at<0)at+=NC; int g=code[at],k=cls[at]; if(h01(c+4000,r+4000,5)<scr){ g=1+(int)(h01(c+4000,r+4000,(uint32_t)(t*18)+9)*93); k=0; }
  float o=glyph(g,cl(x),cl(y),fine(fp,h,a.cosv)),I=(.030f*LIFE+1.9f*pw(lum(seen),1.15f))*accent(a,t); V3 ink=k==6||metal(a.mat)?INK[6]*(k==6?1.f:.62f):INK[k]; return ink*(o*I)+PAGE; }
static inline float wires(const At&a,float fp){ int*q=&T[3*a.tri]; V3 A=P[q[0]],B=P[q[1]],C=P[q[2]]; float ar=len(cross(B-A,C-A)); float w=1-a.bu-a.bv; float d0=w*ar/len(C-B),d1=a.bu*ar/len(C-A),d2=a.bv*ar/len(B-A); float d=std::min(d0,std::min(d1,d2)); float k=fp*.75f; float sz=sqrtf(ar)*.5f; return (1-sst(k*.4f,k*1.5f,d))*cl(sz/(fp*5.f),.12f,1.f); }
struct Sun{ V3 d; float r; V3 L; }; std::vector<Sun> SUNS;      // where they stand, how wide they are, how much falls on a square that faces them
V3 direct(const At&a,V3 n,float t,Rng&R){ V3 E=v3(0); V3 nw=a.part>1?norm(out(NOW[a.part],n)):n,ng=a.part>1?norm(out(NOW[a.part],a.n)):a.n; for(auto&s:SUNS){ if(s.L.x<=0&&s.L.z<=0) continue; float z=dot(nw,s.d); if(z<=0||dot(ng,s.d)<=0) continue; V3 x=norm(cross(s.d,fabsf(s.d.z)<.9f?V3{0,0,1}:V3{1,0,0})),y=cross(s.d,x); float q=2*PI*R(),r=s.r*sqrtf(R()); if(sunny(a.p+ng*3e-3f,norm(s.d+x*(r*cosf(q))+y*(r*sinf(q))),t)) E=E+s.L*z; } return E; }
int REPS=12; const float SEE=.30f;                        // fewer reflections for each ray when there are more rays
V3 shade(const At&a,float fp,float t,Rng&R,int depth);
bool travel(V3&o,V3&d,float t,float&far,At&at,V3&add,V3&thr,Rng&R,int depth){  // follow one line of sight through whatever it meets
  float tn=0; Hit q; for(int k=0;k<24;k++){ if(!cast(o,d,q,tn)){ add=add+thr*air(o,d,60,t,R,depth); return false; } at=where(q,o,d); at.t=far+q.t; V3 o2=o,d2=d,more=v3(0),th2=thr; int m=meet(at,o2,d2,t,far+q.t,more,th2); if(m==1){ add=add+thr*more; thr=th2; tn=q.t+2e-4f; continue; } add=add+thr*(air(o,d,q.t,t,R,depth)+more); if(m==0) return true; if(m==3) return false; thr=th2; o=o2; d=d2; far+=q.t; tn=0; } return false; }
V3 shade(const At&a,float fp,float t,Rng&R,int depth){
  State st=state(a.p,a.mat,t); bool full=depth==0; if(a.mat==GLOW){ V3 L=shine(a,t); if(st.code>0) L=mix(L,text(a,L*SEE,fp,t,st.scr)*(1/SEE),st.code); return L+GLOWC*(st.edge*2.2f); }
  Surf s=surf(a,fp,full); if(st.clay>0){ s.c=mix(s.c,v3(.30f),st.clay*(1-st.code)); s.n=norm(mix(s.n,a.n,st.clay)); }
  V3 E=gi(a.l,s.n,a.n)*shade_of(a,t)+direct(a,s.n,t,R); V3 col=s.c*E*(1/PI),spec=v3(0),d=a.d;
  if(!s.mirror||depth>0){ V3 r=d-s.n*(2*dot(d,s.n)); float F=pw(1-std::max(0.f,-dot(d,s.n)),5); V3 f=s.f0+(v3(1)-s.f0)*(F*(1-s.rough)); col=col+f*gi(a.l,r,a.n)*(1/PI)*(s.mirror?1.f:.7f); }
  else { int reps=std::max(1,(s.mirror*REPS+6)/12); V3 n=s.n; float al=s.rough*s.rough; V3 x=norm(cross(n,fabsf(n.z)<.9f?V3{0,0,1}:V3{1,0,0})),y=cross(n,x); float hide=0; const Move&M=NOW[a.part]; bool mv=a.part>1; V3 o=a.p+(mv?out(M,a.n):a.n)*2e-3f; uint32_t eye=EYE;
    for(int i=0;i<reps;i++){ float u=fr(R.c+i*.618034f),v=(R.d+i)/reps; float th=atanf(al*sqrtf(u/(1-u*.98f))); V3 h=norm(n*cosf(th)+x*(sinf(th)*cosf(2*PI*v))+y*(sinf(th)*sinf(2*PI*v))); V3 r=d-h*(2*dot(d,h)); if(dot(r,a.n)<.002f) r=norm(r+a.n*(.004f-dot(r,a.n))); float ct=cl(-dot(d,h)),k=pw(1-ct,5)*(1-s.rough*.6f); V3 f=s.f0+(v3(1)-s.f0)*k;
      if(st.code>0&&s.keep) f=mix(f,v3(.10f+.6f*k),st.code); V3 L1=v3(0),thr=v3(1),rw=mv?out(M,r):r,ro=o; float far=0; At b; if(travel(ro,rw,t,far,b,L1,thr,R,depth+1)) L1=L1+thr*shade(b,(a.t+b.t)*(fp/a.t)*(1+6*s.rough),t,R,depth+1); EYE=eye; V3 one=f*L1; float q2=lum(one); if(q2>s.cap) one=one*(s.cap/q2); spec=spec+one*(1.f/reps); hide+=lum(f)/reps; }
    if(reps==1) col=col*(1-hide); }
  if(st.clay<=0&&st.code<=0&&st.edge<.004f) return col+spec;
  V3 o=col+spec; if(st.clay>0){ float w=wires(a,fp)*st.wire*(1-st.code); o=mix(o,o*.10f+WIRE,w*.85f); }
  if(st.code>0){ V3 tx=text(a,(col+(s.keep?v3(0):spec))*SEE,fp,t,st.scr)*(1/SEE); if(s.keep) tx=tx+spec; o=mix(o,tx,st.code); }
  return o+GLOWC*(st.edge*2.2f); }
void clockwork(float t){ page(); lamps(t); for(int k=2;k<(int)PT.size();k++){ NOW[k]=motion(k,t); place(k,motion(k,t-SHUT/60),motion(k,t+SHUT/60)); } rtcCommitScene(top);
  G.resize(nV); par(nV,4096,[&](int b,int e){ for(int i=b;i<e;i++){ GI s={v3(0),0,0,0,0,GG[0][i].ao}; for(int g=0;g<NG;g++){ V3 c=WT[g]; float w=lum(c); if(w<=0) continue; const GI&x=GG[g][i]; s.e=s.e+x.e*c; s.a+=x.a*w;s.bx+=x.bx*w;s.by+=x.by*w;s.bz+=x.bz*w; } G[i]=s; } }); }
int main(int c,char**v){ if(c<3) return puts("bake dir passes rays perlamp | shoot dir path.bin first last step width height samples outdir"),1; std::string m=v[1],d=v[2]; load(d);
  if(m=="bake"){ bake(d+"/gi.bin",atoi(v[3]),atoi(v[4]),atoi(v[5])); return 0; }
  FILE*f=op(d+"/gi.bin"); for(int g=0;g<NG;g++){ GG[g].resize(nV); rd(f,GG[g].data(),nV); } fclose(f); f=op(v[3]); int h[2]; rd(f,h,2); SUB=h[1]; float q[12]; rd(f,q,12); FOV=q[0];SHUT=q[1];ROLL=q[2]; PA.resize(h[0]); rd(f,PA.data(),h[0]); fclose(f);
  int a=atoi(v[4]),b=atoi(v[5]),st=atoi(v[6]),W=atoi(v[7]),H=atoi(v[8]),S=atoi(v[9]),S0=S>12?8:S; std::string od=v[10]; REPS=S>=16?6:12; float fo=.5f*H/tanf(FOV*.5f); std::vector<float> JX(S),JY(S),JT(S); auto tent=[](float u){ u*=2; return u<1?sqrtf(u)-1:1-sqrtf(2-u); };
  float mx=0,my=0,mt=0; for(int s=0;s<S;s++){ JX[s]=tent(fr(.31f+s*.75487766f))*.85f; JY[s]=tent(fr(.62f+s*.56984029f))*.85f; JT[s]=fr(.17f+s*.61803399f)-.5f; mx+=JX[s]/S;my+=JY[s]/S;mt+=JT[s]/S; } for(int s=0;s<S;s++){ JX[s]-=mx;JY[s]-=my;JT[s]-=mt; }   // the same careful spread for every pixel keeps edges clean
  struct Sum{ V3 A; float w,l,l2; }; std::vector<Sum> im((size_t)W*H);
  for(int fn=a;fn<b;fn+=st){ char nm[400]; snprintf(nm,400,"%s/%05d.raw",od.c_str(),fn); if(FILE*e=fopen(nm,"rb")){ fclose(e); continue; } auto t0=std::chrono::steady_clock::now(); clockwork(fn/30.f); std::fill(im.begin(),im.end(),Sum{v3(0),0,0,0}); std::vector<uint8_t> more((size_t)W*H,1); long nmore=0;
    for(int turn=0;turn<2;turn++){ int s0=turn?S0:0,s1=turn?S:S0; if(s0>=s1) break;     // eight rays for every pixel, then the rest only where those eight disagree
      if(turn){ std::vector<float> er((size_t)W*H); for(size_t i=0;i<im.size();i++){ const Sum&u=im[i]; float m=u.l/S0; er[i]=sqrtf(std::max(0.f,u.l2/S0-m*m)/(S0-1)); } par(H,8,[&](int y0,int y1){ for(int y=y0;y<y1;y++)for(int x=0;x<W;x++){ float e=0; for(int j=std::max(0,y-1);j<=std::min(H-1,y+1);j++)for(int i=std::max(0,x-1);i<=std::min(W-1,x+1);i++) e=std::max(e,er[(size_t)j*W+i]); more[(size_t)y*W+x]=e>FUSSY; } }); for(auto u:more) nmore+=u; }
      par(H,4,[&](int y0,int y1){ for(int y=y0;y<y1;y++)for(int x=0;x<W;x++){ Sum&u=im[(size_t)y*W+x]; if(!more[(size_t)y*W+x]) continue; uint32_t id=hsh(y*W+x+fn*7919u);
        for(int s=s0;s<s1;s++){ Rng R{hsh(id+s*0x9e3779b9u),fr(h01(id,5)+s*.75487766f),fr(h01(id,6)+s*.56984029f),fr(h01(id,7)+s*.81917251f),fr(h01(id,8)+s*.67104361f)}; float px=x+.5f+JX[s],py=y+.5f+JY[s]; SHOT=cl(JT[s]+.5f); float ft=fn+JT[s]*SHUT+(py/H-.5f)*ROLL; Pose p=pose(ft); float sx=(px-W*.5f)/fo,sy=(H*.5f-py)/fo; V3 spark=v3(0); float dim=1; glass(sx,sy,ft/30.f,fo,spark,dim); float r2_=sx*sx+sy*sy; float ds=1-.035f*r2_; V3 dr=norm(rot(p.q,{sx*ds,1,sy*ds})),o=p.p,L=v3(0),thr=v3(1); float far=0,sec=ft/30.f; At at; EYE=EYES; if(travel(o,dr,sec,far,at,L,thr,R,0)) L=L+thr*shade(at,at.t/fo,sec,R,0); L=L*dim+spark;
          float m1=std::max(L.x,std::max(L.y,L.z)); if(!sane(L.x+L.y+L.z)) L=v3(0); else if(m1>40) L=L*(40/m1); float l=lum(L),wt=1/(1+.8f*l); u.A=u.A+L*wt; u.w+=wt; l=sqrtf(l/(.35f+l)); u.l+=l; u.l2+=l*l; } } }); }
    std::string tmp=std::string(nm)+".part"; f=fopen(tmp.c_str(),"wb"); std::vector<_Float16> hf(4*im.size()); for(size_t i=0;i<im.size();i++){ const Sum&u=im[i]; hf[4*i]=u.A.x/u.w;hf[4*i+1]=u.A.y/u.w;hf[4*i+2]=u.A.z/u.w;hf[4*i+3]=0; } fwrite(hf.data(),2,hf.size(),f); fclose(f); rename(tmp.c_str(),nm); printf("%d %.1f s, %.0f%% looked at twice\n",fn,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(),100.*nmore/(W*(double)H)); fflush(stdout); } }
