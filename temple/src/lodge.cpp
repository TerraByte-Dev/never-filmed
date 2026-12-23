// lodge.cpp: the light. It lets every lamp in the room shine on its own, so they can be lit one at a time, then walks a camera through.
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
const float PI=3.14159265f, W=4.4f, LEN=12.4f, UP=1.24f, XV=-5.08f, XP=-4.85f, DX=-4.70f; const V3 HINGE[2]={{DX,.40f,0},{DX,1.90f,0}};
enum{FLOOR,IVORY,CREAM,RED,STREAK,DARK,MAHOG,LEATHER,GOLD,BRONZE,BRASS,DOME,GLOW,CARPET,PAINT,LETTER,EBONY,VEIL,BOARD,PIPE,PLAN};
struct Mesh{ int mat; float su,sv,ju,jv,cell; int stride,img; };
int nV,nT,nM,SG,S0,S1,S2,S3,S4,nL; std::vector<V3> P,N; std::vector<float> UV; std::vector<int> T,TM; std::vector<Mesh> ME;
struct Lamp{ V3 c; float r; V3 L; float up,g; }; std::vector<Lamp> LA; const V3 WB={.885f,1.f,1.50f};   // what the phone does to warm light
struct GI{ V3 e; float a,bx,by,bz,ao; }; const int NG=6; std::vector<GI> G,GG[NG];   // light arriving at every point, one set per group of lamps
float WT[NG]={1,1,1,1,1,1}, OPEN=1, LIFE=1, DIM=1, OPENED=.34f; RTCScene top; RTCGeometry leaf[2],veil,pic,gavel; bool VON=true;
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
void spin(int k,float a){ float c=cosf(a),s=sinf(a); V3 h=HINGE[k]; float m[12]={c,s,0,-s,c,0,0,0,1,h.x-(c*h.x-s*h.y),h.y-(s*h.x+c*h.y),0}; rtcSetGeometryTransform(leaf[k],0,RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR,m); rtcCommitGeometry(leaf[k]); }
float ANG[2]={0,0},TILT=0,DROP=0; const V3 NAIL={XV,1.15f,UP+1.87f}; void doors(float a,bool v){ ANG[0]=-a;ANG[1]=a; spin(0,-a);spin(1,a); { float c=cosf(TILT),s=sinf(TILT); float m[12]={1,0,0,0,c,s,0,-s,c,0,NAIL.y-(c*NAIL.y-s*NAIL.z),NAIL.z-(s*NAIL.y+c*NAIL.z)-DROP}; rtcSetGeometryTransform(pic,0,RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR,m); rtcCommitGeometry(pic); } if(v!=VON){ VON=v; for(auto g:{veil,pic}){ if(v) rtcEnableGeometry(g); else rtcDisableGeometry(g); rtcCommitGeometry(g); } } rtcCommitScene(top); }
const V3 HAND={.26f,10.08f,1.1865f}; float SWING=0,RAISE=0; struct Ball{ V3 c; float r; } GB[6]; float SW[2]={0,0},RS[2]={0,0}; void strike(){ for(int k=0;k<2;k++){ float c=cosf(SW[k]),s=sinf(SW[k]); float m[12]={c,0,-s,0,1,0,s,0,c,HAND.x-(c*HAND.x+s*HAND.z),0,HAND.z-(c*HAND.z-s*HAND.x)+RS[k]}; rtcSetGeometryTransform(gavel,k,RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR,m); } float c=cosf(SWING),s=sinf(SWING); rtcCommitGeometry(gavel); rtcCommitScene(top); const float at[6][3]={{-.34f,-.035f,.045f},{-.34f,.035f,.045f},{-.26f,0,.016f},{-.18f,0,.016f},{-.10f,0,.016f},{-.02f,0,.018f}}; for(int i=0;i<6;i++){ float x=at[i][0],z=at[i][1]; GB[i]={{HAND.x+c*x+s*z,HAND.y,HAND.z-s*x+c*z+RAISE},at[i][2]}; } }
static inline V3 turn(V3 v,int copy,float sg=1){ if(copy==6){ float a=SWING*sg,c=cosf(a),s=sinf(a); return {v.x*c+v.z*s,v.y,v.z*c-v.x*s}; } if(copy==4){ float a=TILT*sg,c=cosf(a),s=sinf(a); return {v.x,v.y*c-v.z*s,v.y*s+v.z*c}; } if(copy!=1&&copy!=2) return v; float a=ANG[copy-1]*sg,c=cosf(a),s=sinf(a); return {v.x*c-v.y*s,v.x*s+v.y*c,v.z}; }
void load(std::string d){
  FILE*f=op(d+"/scene.bin"); int h[10]; rd(f,h,10); nV=h[0];nT=h[1];nM=h[2];SG=h[3];S0=h[4];S1=h[5];S2=h[6];S3=h[7];S4=h[8];nL=h[9]; P.resize(nV);N.resize(nV);UV.resize(2*nV);T.resize(3*nT);TM.resize(nT); rd(f,P.data(),nV);rd(f,N.data(),nV);rd(f,UV.data(),2*nV);rd(f,T.data(),3*nT);rd(f,TM.data(),nT);
  for(int i=0;i<nM;i++){ float m[8]; rd(f,m,8); ME.push_back({(int)m[0],m[1],m[2],m[3],m[4],m[5],(int)m[6],(int)m[7]}); } LA.resize(nL); rd(f,LA.data(),nL); for(auto&q:LA) q.L=q.L*WB; fclose(f);
  f=op(d+"/tex.bin"); int n; rd(f,&n,1); TX.resize(n); for(auto&t:TX){ int q[3]; rd(f,q,3); t.w=q[0];t.h=q[1];t.c=q[2]; t.m.push_back(std::vector<float>((size_t)t.w*t.h*4)); rd(f,t.m[0].data(),t.m[0].size()); } fclose(f);
  std::vector<std::thread> th; for(auto&t:TX) th.emplace_back([&t]{ int w=t.w,h=t.h; while(w>1||h>1){ int W=std::max(1,w/2),H=std::max(1,h/2); std::vector<float> o((size_t)W*H*4); auto&s=t.m.back(); for(int y=0;y<H;y++)for(int x=0;x<W;x++)for(int k=0;k<4;k++){ int x1=std::min(2*x+1,w-1),y1=std::min(2*y+1,h-1); o[4*(y*W+x)+k]=.25f*(s[4*(2*y*w+2*x)+k]+s[4*(2*y*w+x1)+k]+s[4*(y1*w+2*x)+k]+s[4*(y1*w+x1)+k]); } t.m.push_back(std::move(o)); w=W;h=H; } }); for(auto&t:th)t.join();
  f=op(d+"/code.bin"); int c[3]; rd(f,c,3); CW=c[0];CH=c[1];NC=c[2]; GL.resize(7); GL[0].resize(96*CW*CH); rd(f,GL[0].data(),GL[0].size()); { float a=0,b=0; const float*g=&GL[0][10ul*CW*CH]; for(int y=0;y<CH;y++)for(int x=0;x<CW;x++){ a+=g[y*CW+x]; b+=g[y*CW+x]*(y+.5f); } if(a>0) STARY=b/a/CH; } code.resize(NC);cls.resize(NC); rd(f,code.data(),NC);rd(f,cls.data(),NC); fclose(f);
  int w=CW,hh=CH; for(int l=1;l<7;l++){ int W=std::max(1,w/2),H=std::max(1,hh/2); GL[l].assign(96*W*H,0); for(int g=0;g<96;g++)for(int y=0;y<H;y++)for(int x=0;x<W;x++){ int y0=y*hh/H,y1=std::max(y0+1,(y+1)*hh/H),x0=x*w/W,x1=std::max(x0+1,(x+1)*w/W); float s=0; for(int j=y0;j<y1;j++)for(int i=x0;i<x1;i++)s+=GL[l-1][(g*hh+j)*w+i]; GL[l][(g*H+y)*W+x]=s/((y1-y0)*(x1-x0)); } w=W;hh=H; }
  RTCDevice dv=rtcNewDevice(nullptr); auto part=[&](int a,int b){ RTCScene s=rtcNewScene(dv); rtcSetSceneBuildQuality(s,RTC_BUILD_QUALITY_HIGH); RTCGeometry g=rtcNewGeometry(dv,RTC_GEOMETRY_TYPE_TRIANGLE); memcpy(rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,12,nV),P.data(),12ul*nV); memcpy(rtcSetNewGeometryBuffer(g,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,12,b-a),T.data()+3*a,12ul*(b-a)); rtcSetGeometryMask(g,3); rtcCommitGeometry(g); rtcAttachGeometry(s,g); rtcCommitScene(s); return s; };
  auto put=[&](RTCScene s,int id){ RTCGeometry i=rtcNewGeometry(dv,RTC_GEOMETRY_TYPE_INSTANCE); rtcSetGeometryMask(i,id>=3?2:1); rtcSetGeometryInstancedScene(i,s); int n=id==6?2:1; rtcSetGeometryTimeStepCount(i,n); float m[12]={1,0,0,0,1,0,0,0,1,0,0,0}; for(int k=0;k<n;k++) rtcSetGeometryTransform(i,k,RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR,m); rtcCommitGeometry(i); rtcAttachGeometryByID(top,i,id); return i; };
  top=rtcNewScene(dv); put(part(0,SG),0); leaf[0]=put(part(S0,S1),1); leaf[1]=put(part(S1,S2),2); veil=put(part(S2,S3),3); pic=put(part(S3,S4),4); put(part(SG,S0),5); gavel=put(part(S4,nT),6); rtcCommitScene(top); }
struct Hit{ float t; int tri; float u,v; int copy; }; thread_local float SHOT=.5f;   // how far through the shutter this ray is
static inline bool cast(V3 o,V3 d,Hit&h,float tn=0,float tf=1e9f){ RTCRayHit r; r.ray={o.x,o.y,o.z,tn,d.x,d.y,d.z,SHOT,tf,3u,0,0}; r.hit.geomID=RTC_INVALID_GEOMETRY_ID; r.hit.instID[0]=RTC_INVALID_GEOMETRY_ID; rtcIntersect1(top,&r); if(r.hit.geomID==RTC_INVALID_GEOMETRY_ID) return false; int k=r.hit.instID[0]; const int of[7]={0,S0,S1,S2,S3,SG,S4}; h={r.ray.tfar,(int)r.hit.primID+of[k],r.hit.u,r.hit.v,k}; return true; }
static inline bool lit(V3 o,V3 d,float tf){ RTCRay r={o.x,o.y,o.z,0,d.x,d.y,d.z,0,tf,1u,0,0}; rtcOccluded1(top,&r); return r.tfar>=0; }
static inline V3 gi(const GI&g,V3 n,V3 n0){ float k0=std::max(g.a+g.bx*n0.x+g.by*n0.y+g.bz*n0.z,1e-4f),k=g.a+g.bx*n.x+g.by*n.y+g.bz*n.z; return g.e*cl(k/k0,.15f,2.6f); }
V3 paint(int m){ switch(m){ case FLOOR:return{.30f,.26f,.22f}; case IVORY:return{.60f,.50f,.35f}; case CREAM:case LETTER:return{.62f,.52f,.38f}; case RED:return{.28f,.075f,.045f}; case STREAK:return{.45f,.38f,.30f}; case DARK:return{.045f,.050f,.045f}; case MAHOG:return{.085f,.028f,.016f}; case LEATHER:return{.05f,.026f,.028f}; case GOLD:return{.62f,.42f,.17f}; case PLAN:return{.6f,.55f,.45f}; case BRONZE:return{.12f,.08f,.045f}; case BRASS:return{.50f,.35f,.16f}; case DOME:return{.10f,.27f,.25f}; case GLOW:return{0,0,0}; case CARPET:return{.10f,.06f,.05f}; case PAINT:case VEIL:return{.50f,.45f,.37f}; case EBONY:return{.012f,.011f,.011f}; case PIPE:return{.35f,.25f,.12f}; default:return{.3f,.2f,.1f}; } }
template<class F> void par(int n,int grain,F f){ std::atomic<int> i{0}; int nt=std::max(1u,std::thread::hardware_concurrency()); std::vector<std::thread> t; for(int w=0;w<nt;w++)t.emplace_back([&,w]{ for(;;){ int a=i.fetch_add(grain); if(a>=n)break; f(a,std::min(n,a+grain)); } }); for(auto&x:t)x.join(); }
void bake(std::string out,int passes,int rays,int per){                      // every point asks each lamp in turn: how much of you reaches me, straight or bounced?
  rtcDisableGeometry(leaf[0]);rtcDisableGeometry(leaf[1]);rtcDisableGeometry(veil);rtcDisableGeometry(pic);rtcDisableGeometry(gavel); for(int k=0;k<2;k++)rtcCommitGeometry(leaf[k]); rtcCommitGeometry(veil);rtcCommitGeometry(pic);rtcCommitGeometry(gavel); rtcCommitScene(top);
  std::vector<GI> D[NG],H[NG]; for(int g=0;g<NG;g++){ D[g].assign(nV,{v3(0),0,0,0,0,0}); H[g]=D[g]; } std::vector<uint8_t> bad(nV); auto t0=std::chrono::steady_clock::now(); auto sec=[&]{ return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); };
  par(nV,512,[&](int a,int b){ for(int i=a;i<b;i++){ V3 n=N[i],o=P[i]+n*2e-3f; for(int l=0;l<nL;l++){ const Lamp&q=LA[l]; int g=(int)q.g; if(g&&P[i].x<DX-.10f) continue; V3 w=q.c-o; float d=len(w); GI&e=D[g][i]; if(d<q.r*1.15f){ e.e=e.e+q.L*1.2f; e.a+=lum(q.L)*.4f; continue; } w=w*(1/d); if(dot(n,w)*d<-q.r) continue;
        float st=q.r/d,cm=sqrtf(std::max(0.f,1-st*st)),om=2*PI*(1-cm); float pk=lum(q.L)*om; int S=pk>.02f?per:pk>.002f?std::max(2,per/3):1; V3 x=norm(fabsf(w.z)<.9f?cross(w,{0,0,1}):cross(w,{1,0,0})),y=cross(w,x); float r0=h01(i,l,3),r1=h01(i,l,4);
        for(int k=0;k<S;k++){ float u=(k+fr(r0+k*.754877f))/S,v=fr(r1+k*.569840f),c=1-u*(1-cm),s=sqrtf(std::max(0.f,1-c*c)); V3 dr=w*c+x*(s*cosf(2*PI*v))+y*(s*sinf(2*PI*v)); float z=dot(n,dr); if(z<=0) continue; if(!lit(o,dr,d-q.r*1.12f)) continue; float up=mix(1.f,q.up,sst(-.10f,.40f,-dr.z)); V3 R=q.L*(up*om/S); e.e=e.e+R*z; float L=lum(R); e.a+=L*.25f; e.bx+=L*dr.x*.5f;e.by+=L*dr.y*.5f;e.bz+=L*dr.z*.5f; } } } });
  printf("lamps %d, %.0f s\n",nL,sec()); fflush(stdout); for(int g=0;g<NG;g++) GG[g]=D[g];
  for(int p=0;p<passes;p++){ int M=p==passes-1?rays:std::max(40,rays/6);
    par(nV,256,[&](int a,int b){ for(int i=a;i<b;i++){ V3 n=N[i],o=P[i]+n*2e-3f; V3 t=norm(fabsf(n.z)<.9f?cross(n,{0,0,1}):cross(n,{1,0,0})),s=cross(n,t); float r0=h01(i,p,1),r1=h01(i,p,2); GI E[NG]; for(int g=0;g<NG;g++)E[g]={v3(0),0,0,0,0,0}; float ao=0; int back=0;
      for(int k=0;k<M;k++){ float u=fr(r0+k*.75487766f),v=fr(r1+k*.56984029f),z=(k+u)/M,q=sqrtf(std::max(0.f,1-z*z)); V3 d=t*(q*cosf(2*PI*v))+s*(q*sinf(2*PI*v))+n*z; Hit h; if(!cast(o,d,h)){ ao+=z*2; continue; } int*q3=&T[3*h.tri]; float w=1-h.u-h.v; V3 m=N[q3[0]]*w+N[q3[1]]*h.u+N[q3[2]]*h.v; if(h.t>.35f)ao+=z*2; if(dot(m,d)>.02f){ back++; continue; } V3 al=paint(ME[TM[h.tri]].mat)*(1/PI); if(al.x<=0) continue;
        for(int g=0;g<NG;g++){ V3 R=(GG[g][q3[0]].e*w+GG[g][q3[1]].e*h.u+GG[g][q3[2]].e*h.v)*al; GI&e=E[g]; e.e=e.e+R*z; float l=lum(R); e.a+=l;e.bx+=l*d.x;e.by+=l*d.y;e.bz+=l*d.z; } }
      float k=2*PI/M; for(int g=0;g<NG;g++){ GI&e=E[g]; H[g][i]={e.e*k,e.a*k*.25f,e.bx*k*.5f,e.by*k*.5f,e.bz*k*.5f,ao/M}; } bad[i]=back>M*.22f; } });
    { std::vector<uint8_t> calm(nV,0); for(int t=0;t<nT;t++){ int m=ME[TM[t]].mat; bool c=(m==PAINT||m==VEIL||m==CARPET); for(int k=0;k<3;k++) calm[T[3*t+k]]=c?1:0; }
      std::vector<std::thread> th; for(int g=0;g<NG;g++) th.emplace_back([&,g]{ for(int it=0;it<14;it++){ std::vector<GI> S(nV,{v3(0),0,0,0,0,0}); std::vector<float> c(nV,0); for(int t=0;t<nT;t++)for(int k=0;k<3;k++){ int i=T[3*t+k]; if(it>=3&&!calm[i]) continue; for(int j=0;j<3;j++){ int q=T[3*t+j]; if(q==i||bad[q])continue; auto&s=S[i];auto&x=H[g][q]; s.e=s.e+x.e; s.a+=x.a;s.bx+=x.bx;s.by+=x.by;s.bz+=x.bz;s.ao+=x.ao; c[i]+=1; } }
        for(int i=0;i<nV;i++) if(c[i]>0&&!bad[i]){ float k=1/c[i],w=.6f; GI&x=H[g][i]; const GI&m=S[i]; x={mix(x.e,m.e*k,w),mix(x.a,m.a*k,w),mix(x.bx,m.bx*k,w),mix(x.by,m.by*k,w),mix(x.bz,m.bz*k,w),x.ao}; } } }); for(auto&x:th)x.join(); }
    std::vector<uint8_t> b0=bad; for(int g=0;g<NG;g++){ auto&A=GG[g]; bad=b0; for(int i=0;i<nV;i++){ GI&h=H[g][i]; const GI&d=D[g][i]; bool sp=p==passes-1&&g==0&&P[i].x>DX; A[i]=sp?h:GI{h.e+d.e,h.a+d.a,h.bx+d.bx,h.by+d.by,h.bz+d.bz,h.ao}; }
      for(int it=0;it<(p==passes-1?6:3);it++){ std::vector<GI> S(nV,{v3(0),0,0,0,0,0}); std::vector<float> c(nV,0); for(int t=0;t<nT;t++)for(int k=0;k<3;k++){ int i=T[3*t+k]; for(int j=0;j<3;j++){ int q=T[3*t+j]; if(q==i||bad[q])continue; auto&s=S[i];auto&x=A[q]; s.e=s.e+x.e; s.a+=x.a;s.bx+=x.bx;s.by+=x.by;s.bz+=x.bz;s.ao+=x.ao; c[i]+=1; } }
        std::vector<uint8_t> nb=bad; for(int i=0;i<nV;i++) if(c[i]>0){ float k=1/c[i]; GI m={S[i].e*k,S[i].a*k,S[i].bx*k,S[i].by*k,S[i].bz*k,S[i].ao*k}; if(bad[i]){ A[i]=m; nb[i]=0; } else if(it<1){ GI&x=A[i]; float w=.4f; x={mix(x.e,m.e,w),mix(x.a,m.a,w),mix(x.bx,m.bx,w),mix(x.by,m.by,w),mix(x.bz,m.bz,w),mix(x.ao,m.ao,w)}; } } bad=nb; } }
    printf("bounce %d, %d rays a point, %.0f s\n",p+1,M,sec()); fflush(stdout); }
  FILE*f=fopen(out.c_str(),"wb"); for(int g=0;g<NG;g++) fwrite(GG[g].data(),sizeof(GI),nV,f); fclose(f); }
// ---- what each surface is made of
struct Surf{ V3 c,n,f0; float rough; int mirror; };
struct At{ V3 p,q,n,g,d; float uv[2]; int tri,mat,copy; const Mesh*m; GI l; V3 tu,tv; float t,cosv,bu,bv; };   // p: where it is now, q: where it is when the doors are shut
At where(const Hit&h,V3 o,V3 d){ At a; int*q=&T[3*h.tri]; float w=1-h.u-h.v; a.t=h.t; a.p=o+d*h.t; a.copy=h.copy; a.d=turn(d,h.copy,-1); a.q=P[q[0]]*w+P[q[1]]*h.u+P[q[2]]*h.v; a.tri=h.tri; a.m=&ME[TM[h.tri]]; a.mat=a.m->mat; a.bu=h.u;a.bv=h.v; a.n=norm(N[q[0]]*w+N[q[1]]*h.u+N[q[2]]*h.v); for(int k=0;k<2;k++)a.uv[k]=UV[2*q[0]+k]*w+UV[2*q[1]+k]*h.u+UV[2*q[2]+k]*h.v;
  const GI&A=G[q[0]],&B=G[q[1]],&C=G[q[2]]; a.l={A.e*w+B.e*h.u+C.e*h.v,A.a*w+B.a*h.u+C.a*h.v,A.bx*w+B.bx*h.u+C.bx*h.v,A.by*w+B.by*h.u+C.by*h.v,A.bz*w+B.bz*h.u+C.bz*h.v,A.ao*w+B.ao*h.u+C.ao*h.v};
  V3 e1=P[q[1]]-P[q[0]],e2=P[q[2]]-P[q[0]]; a.g=norm(cross(e1,e2)); float u1=UV[2*q[1]]-UV[2*q[0]],v1=UV[2*q[1]+1]-UV[2*q[0]+1],u2=UV[2*q[2]]-UV[2*q[0]],v2=UV[2*q[2]+1]-UV[2*q[0]+1],D=u1*v2-u2*v1; if(fabsf(D)>1e-12f){ a.tu=norm((e1*v2-e2*v1)*(1/D)); a.tv=norm((e2*u1-e1*u2)*(1/D)); } else { a.tu={1,0,0}; a.tv={0,1,0}; }
  if(dot(a.n,a.d)>0) a.n=a.n*-1.f; a.cosv=std::max(.04f,-dot(a.n,a.d)); return a; }
static inline V3 bump(const At&a,float gx,float gy,float k){ return norm(a.n-(a.tu*gx+a.tv*gy)*k); }
static inline V3 rgb(V4 c){ return {c.x,c.y,c.z}; }
Surf surf(const At&a,float fp,bool full){                                    // fp: how wide one pixel is on this surface, in metres
  Surf s; s.n=a.n; s.f0=v3(.04f); s.rough=.8f; s.mirror=0; const Mesh&m=*a.m; float u=a.uv[0],v=a.uv[1]; V3 p=a.q; auto lod=[&](float per,int n){ return log2f(std::max(fp/sqrtf(a.cosv)*n/per,1e-3f))-.6f; };
  V4 nz=samp(TX[0],p.x/7.2f+p.z/7.2f*.7f+m.su*.13f,p.y/7.2f+p.z/7.2f*.3f+m.sv*.13f,lod(7.2f,1024)); float dirt=1-sst(.25f,.92f,a.l.ao);
  auto slab=[&](int tx,float per,float rough,float jt){                      // polished stone, cut in blocks when it has joints
    float U=(u+m.su)/per,V=(v+m.sv)/per; int id=(int)(m.su*991)+(int)(m.sv*877); float j=0; for(int k=0;k<2;k++){ float J=k?m.jv:m.ju; if(J<=0)continue; float off=k==0&&m.jv>0?.5f*((int)floorf(v/m.jv+.5f)&1):0,q=a.uv[k]/J+.5f+off,f=fr(q),e=std::min(f,1-f)*J,w=std::max(.0012f,fp*.6f); j=std::max(j,(1-sst(w*.4f,w*1.6f,e))*cl(.0016f/w+.12f)); id=id*31+(int)floorf(q)+7000; }
    if(m.ju>0||m.jv>0){ U+=h01(id,5)*7; V+=h01(id,6)*7; } V4 c=samp(TX[tx],U,V,lod(per,2048)); s.c=rgb(c)*(.90f+.2f*h01(id,7)); s.c=mix(s.c,s.c*.25f,j*jt); s.rough=cl(rough+.10f*(c.w-.5f)+.3f*j+.03f*nz.x,.04f,.7f); s.mirror=1; };
  switch(a.mat){
  case FLOOR:{ float x=p.x,y=p.y,ax=fabsf(x)-1.8f,ay=fabsf(y-5.8f)-3.4f,d=std::max(ax,ay); if(d>.52f) goto boards; int id; float e; bool dark=false;
    if(d<0){ float X=(x+1.8f)/.4f,Y=(y-2.4f)/.4f; int i=(int)floorf(X),j=(int)floorf(Y); float fx=X-i,fy=Y-j; e=std::min(std::min(fx,1-fx),std::min(fy,1-fy))*.4f; dark=(i+j)&1; id=i*37+j+11; }
    else { float q=ax>ay?y:x; e=std::min(std::min(fabsf(d),fabsf(d-.12f)),std::min(fabsf(d-.42f),fabsf(d-.52f))); id=900+(int)floorf(q/.9f)+(ax>ay?100:0)+(x>0?1000:0); if(d>.12f&&d<.42f){ float f=q/.30f+.5f; int i=(int)floorf(f); float k=(d-.12f)/.60f-fabsf(f-i-.5f); dark=k>0; e=std::min(e,fabsf(k)*.26f); id=id*7+i+dark*500; } }
    float r1=h01(id,3),r2=h01(id,4); int rot=(int)(h01(id,5)*4); float tu=x,tv=y; if(rot&1)std::swap(tu,tv); if(rot&2)tu=-tu; V4 c=samp(TX[dark?2:1],tu/2+r1*9,tv/2+r2*9,lod(2,2048)); s.c=rgb(c)*(.90f+.2f*h01(id,7))*(dark?.75f:1.f); if(!dark) s.c=s.c*V3{1.02f,.96f,.84f}; float wear=sst(-.6f,1.6f,nz.x+.5f*nz.y); s.c=s.c*(1-.12f*wear);
    float jw=std::max(.0011f,fp*.55f),j=1-sst(jw*.5f,jw*1.7f,e); s.c=mix(s.c,V3{.05f,.042f,.034f},j*cl(.0016f/jw+.15f)); V3 tl={(h01(id,8)-.5f)*.0050f,(h01(id,9)-.5f)*.0050f,0}; float wx=samp(TX[0],x/2.4f,y/2.4f,lod(2.4f,1024)).x*.0010f,wy=samp(TX[0],x/2.4f+.37f,y/2.4f+.61f,lod(2.4f,1024)).x*.0010f; s.n=norm(a.n+tl+V3{wx,wy,0}); s.rough=cl(.045f+.08f*wear+.3f*j,.03f,.6f); s.f0=v3(.045f*(1-j)); s.mirror=1; break; }
  boards: case BOARD:{ int id=(int)floorf(p.x/.115f)+300; float f=fr(p.x/.115f),e=std::min(f,1-f)*.115f; V4 c=samp(TX[6],p.x/2+h01(id,1)*3,p.y/2+h01(id,2)*3,lod(2,2048)); s.c=V3{c.x*.9f,c.y*.62f,c.z*.45f}*(.8f+.4f*h01(id,3)); float jw=std::max(.0012f,fp*.6f); s.c=s.c*(1-.8f*(1-sst(jw*.4f,jw*1.6f,e))*cl(.002f/jw+.2f)); s.rough=.22f; s.mirror=1; break; }
  case CREAM: slab(3,2.f,.15f,.8f); if(a.n.z>.8f&&p.z<1.3f) s.rough+=.05f; break;
  case RED: slab(4,1.7f,.09f,.8f); break;
  case STREAK: slab(5,1.3f,.11f,.8f); break;
  case DARK:{ slab(2,1.5f,.09f,.8f); s.c=s.c*V3{.80f,1.02f,.86f}*.9f+V3{.004f,.007f,.005f}; break; }
  case EBONY: s.c=V3{.010f,.009f,.009f}*(1+.3f*nz.w); s.rough=.13f; s.mirror=1; break;
  case MAHOG:{ V4 c=samp(TX[6],(u+m.su)/1.6f,(v+m.sv)/1.6f,lod(1.6f,2048)); float t=cl((lum(rgb(c))-.055f)/.13f); s.c=mix(V3{.034f,.0085f,.0048f},V3{.135f,.038f,.0175f},t)*(1+.12f*nz.x)*mix(1.f,.55f,dirt); if(full){ V4 b=samp(TX[7],(u+m.su)/1.6f,(v+m.sv)/1.6f,lod(1.6f,2048)); s.n=bump(a,b.x,b.y,.10f); } s.f0=v3(.048f); s.rough=.13f+.05f*cl(nz.y); s.mirror=1; break; }
  case LEATHER:{ V4 b=samp(TX[11],(u+m.su)/.5f,(v+m.sv)/.5f,lod(.5f,1024)); s.c=V3{.052f,.0215f,.0245f}*(1+.25f*b.z+.15f*nz.x); if(full) s.n=bump(a,b.x,b.y,.6f*cl(.0025f/fp)); s.f0=v3(.045f); s.rough=.36f; s.mirror=full?2:0; break; }
  case GOLD:{ float w=sst(-.8f,1.8f,nz.y+.6f*nz.x+1.6f*dirt); s.c=mix(V3{.20f,.115f,.034f},V3{.085f,.050f,.018f},w); s.f0=mix(V3{.98f,.70f,.31f},V3{.60f,.39f,.15f},w); if(m.img==1){ s.c=s.c*1.5f; s.f0=s.f0*.9f; } s.rough=.27f+.14f*w; if(full){ V4 b=samp(TX[0],u/.23f,v/.23f,lod(.23f,1024)); s.n=bump(a,b.w,b.z,.035f*cl(.002f/fp)); } s.mirror=4; break; }
  case BRONZE:{ float w=sst(-.5f,1.7f,nz.y*.7f+nz.x*.7f+2.2f*dirt); s.c=mix(V3{.028f,.018f,.010f},V3{.040f,.045f,.034f},w*.7f); s.f0=mix(V3{.42f,.27f,.14f},V3{.12f,.11f,.08f},w); s.rough=.32f+.2f*w; s.mirror=3; break; }
  case BRASS: s.c=V3{.055f,.036f,.013f}; s.f0=V3{.92f,.68f,.33f}; s.rough=.13f+.07f*cl(nz.x*.5f+.5f); s.mirror=2; break;
  case PIPE: s.c=V3{.085f,.056f,.023f}; s.f0=V3{.66f,.49f,.24f}; s.rough=.26f; s.mirror=3; break;
  case IVORY:{ V4 c=samp(TX[12],(u+m.su)/2,(v+m.sv)/2,lod(2,1024)); s.c=V3{.60f,.48f,.315f}*(1+.10f*nz.x+.06f*c.z); s.c=s.c*mix(v3(1),V3{.55f,.40f,.25f},dirt*.9f); if(full) s.n=bump(a,c.x,c.y,.5f); float g=0,z=p.z; auto in=[&](float lo,float hi){ float w=fp*.6f+.0006f; g=std::max(g,sst(lo-w,lo+w,z)*(1-sst(hi-w,hi+w,z))); };
    if(m.img==1){ in(4.103f,4.132f); in(4.556f,4.584f); in(4.686f,4.734f); } if(m.img==3){ z=-v; in(.075f,.115f); in(.20f,.255f); in(.36f,.40f); in(.505f,.55f); } if(m.img==4){ z=p.z; in(4.885f,4.8995f); in(4.948f,4.972f); } if(m.img==5) s.c={.80f,.70f,.50f}; if(m.img==6){ V4 w=samp(TX[6],v*.9f,u*.9f,lod(1.1f,2048)); s.c=V3{.50f,.36f,.19f}*(.72f+2.2f*cl(lum(rgb(w)),0,.35f)); s.n=a.n; s.f0=v3(.05f); s.rough=.16f; s.mirror=1; break; }
    if(g>0){ s.c=mix(s.c,V3{.20f,.115f,.034f},g); s.f0=mix(s.f0,V3{.95f,.67f,.29f},g); s.rough=mix(.75f,.32f,g); s.mirror=g>.3f?3:0; } break; }
  case DOME:{ V4 c=samp(TX[12],u/3,v/3,lod(3,1024)); float q=.5f+.22f*nz.x+.16f*nz.z+.10f*c.z; if(full) s.n=bump(a,c.x,c.y,.4f); float ex=p.x/3.03f,ey=(p.y-6.2f)/4.33f,r=sqrtf(ex*ex+ey*ey); s.c=mix(mix(V3{.030f,.150f,.190f},V3{.095f,.310f,.360f},cl(q)),mix(V3{.030f,.165f,.150f},V3{.085f,.330f,.280f},cl(q)),sst(.35f,1.f,r)); float th=atan2f(ey,ex)/(2*PI)*12+12; int k=(int)floorf(th); float cx=cosf((k+.5f)*PI/6)*.865f*3.03f,cy=6.2f+sinf((k+.5f)*PI/6)*.865f*4.33f; V3 o=norm(V3{cx,cy-6.2f,0}); float dx=p.x-cx,dy=p.y-cy,X=(dx*o.y-dy*o.x)/.42f+.5f,Y=(dx*o.x+dy*o.y)/.42f+.5f; float g=0;
    if(X>0&&X<1&&Y>0&&Y<1){ V4 z=samp(TX[9],((k%4)+X)/4,((k/4)%3+Y)/3,std::max(0.f,log2f(fp/.42f*512)-.4f)); g=z.w; if(full&&g>.02f) s.n=norm(a.n-(V3{o.y,-o.x,0}*z.y+V3{o.x,o.y,0}*z.z)*.9f); }
    float gx=p.x/.31f,gy=p.y/.31f; int ix=(int)floorf(gx),iy=(int)floorf(gy); if(h01(ix+50,iy+50,1)<.55f&&r<.97f){ float sx=(ix+.25f+.5f*h01(ix+50,iy+50,2)-gx)*.31f,sy=(iy+.25f+.5f*h01(ix+50,iy+50,3)-gy)*.31f,rr=sqrtf(sx*sx+sy*sy),R0=.010f+.008f*h01(ix+50,iy+50,4); g=std::max(g,(1-sst(R0-fp*.7f,R0+fp*.7f,rr))*cl(R0/fp)); }
    s.c=mix(s.c,V3{.22f,.13f,.04f},g); s.f0=mix(s.f0,V3{.95f,.68f,.30f},g); s.rough=mix(.85f,.36f,g); s.mirror=g>.3f?3:0; break; }
  case CARPET:{ V4 c=samp(TX[10],u/.9f,v/.9f,lod(.9f,1024)); V4 f=samp(TX[0],u/.35f,v/.35f,lod(.35f,1024)); s.c=rgb(c)*(1+.18f*f.w+.10f*nz.x); if(full) s.n=norm(a.n+V3{f.w,f.z,0}*.08f); s.rough=1; break; }
  case PAINT: case VEIL:{ V4 c=samp(TX[12],(u+m.su)/1.5f,(v+m.sv)/1.5f,lod(1.5f,1024)); s.c=m.img==1?V3{.70f,.665f,.585f}:m.img==2?V3{.74f,.715f,.66f}:p.z<UP+.93f?V3{.165f,.205f,.180f}:V3{.60f,.545f,.44f}; s.c=s.c*(1+.025f*c.z+.015f*nz.x)*mix(v3(1),V3{.72f,.66f,.58f},dirt*.6f); if(full) s.n=bump(a,c.x,c.y,.10f); s.rough=.6f; break; }
  case PLAN:{ V4 g=samp(TX[13],u,v,std::max(0.f,log2f(fp*1024/.5f)-.4f)); s.c=V3{.72f,.66f,.52f}*(1-.10f*sst(.2f,1.6f,nz.x+nz.y))*(1-.93f*g.x)+V3{.50f,.03f,.02f}*g.y; s.rough=.05f; s.mirror=1; break; }
  case LETTER:{ slab(3,2.f,.15f,0); const Tex&t=TX[8]; V4 g=samp(t,u,v,std::max(0.f,log2f(fp*t.w/2.1f)-.5f)); s.c=mix(s.c,V3{.070f,.040f,.018f},g.w*.9f); if(full)s.n=norm(a.n-(a.tu*g.y+a.tv*g.z)*.7f); break; }
  default: s.c=V3{.3f,.2f,.1f}; }
  return s; }
// ---- the clock: three knocks, two doors, six groups of lamps, and one blow of the gavel
const float KT[3]={.75f,1.25f,1.75f}, DO=2.25f, DD=3.25f, SLAM=4.f, CHANGE=12.f, ON[NG]={17.25f,4.5f,5.f,5.5f,6.f,7.f}, OFF[NG]={4.3f,16.f,16.f,15.5f,16.5f,15.f}; const V3 KC={XV,1.15f,UP+1.40f}, GAVEL={-.08f,10.08f,1.125f}; int KEY=0;
static inline float smooth(float a,float b,float t){ float x=cl((t-a)/(b-a)); return x*x*x*(x*(6*x-15)+10); }
void clockwork(float t){ t=fr(t/18)*18; const float on=1/30.f; for(int g=1;g<NG;g++){ float x=t-ON[g]+on,y=t-OFF[g]+on; WT[g]=x<=0?0:(1-expf(-x/.018f))*(1+.60f*expf(-x/.14f))*(y<=0?1:expf(-y/(g==5?.026f:.050f))); } { float x=t-ON[0]; WT[0]=t<8?1:x<0?0:x<.07f?.75f:x<.16f?.04f:x<.22f?.85f:x<.31f?.12f:1; }
  float a=smooth(DO,DD,t)+.02f*sinf(cl((t-DD)/.5f)*PI)*(t>DD); if(t>3.5f){ float x=cl((t-3.62f)/(SLAM-3.62f)); a*=1-x*x*x; } OPEN=t>SLAM?0:cl(a); { TILT=0; const float am[3]={.030f,-.055f,.13f}; for(int k=0;k<3;k++){ float x=t-KT[k]; if(x>0) TILT+=am[k]*(expf(-x*3.2f)*sinf(x*21)+(k<2?.55f:.9f)*(1-expf(-x*9))); } if(t>8) TILT=0; DROP=t>KT[2]+.06f&&t<8?4.9f*pw(t-KT[2]-.06f,2):0; } doors(OPEN*1.52f,t<2.46f||t>16.9f); LIFE=t+on<16.5f?1:expf(-(t+on-16.5f)/.07f); { auto off=[&](float at,float k){ return t+on<at?1.f:1-k*(1-expf(-(t+on-at)/.055f)); }; DIM=off(15.f,.42f)*off(15.5f,.26f)*off(16.f,.26f); }
  { auto arm=[](float t,float&sw,float&rs){ float up=smooth(11.0f,11.72f,t),x=cl((t-11.86f)/.14f),k=t<CHANGE&&t>8?up*(1-x*x*x):0; sw=(1.02f+.10f*sst(11.70f,11.86f,t))*k; rs=.09f*k; }; arm(t,SWING,RAISE); for(int k=0;k<2;k++) arm(t+(k-.5f)*OPENED/30,SW[k],RS[k]); strike(); }   // up it goes, and down
  G.resize(nV); par(nV,4096,[&](int b,int e){ for(int i=b;i<e;i++){ GI s={v3(0),0,0,0,0,GG[0][i].ao}; for(int g=0;g<NG;g++){ float w=WT[g]*(g==0&&P[i].x>DX?OPEN:1); if(w<=0) continue; const GI&x=GG[g][i]; s.e=s.e+x.e*w; s.a+=x.a*w;s.bx+=x.bx*w;s.by+=x.by*w;s.bz+=x.bz*w; } G[i]=s; } }); }
const V3 GLOWC={.20f,1.55f,.78f}, WIRE={.004f,.46f,.17f}, NIGHT={.0030f,.0042f,.0044f}, PAGE={.0013f,.0017f,.0019f};   // TerraByte green on near black
static inline float reach(float t){ return t<0?-1.f:1.6f*t+4.2f*t*t+.9f*t*t*t*t*t; }
struct State{ float code,clay,wire,edge,scr; };
State state(V3 p,int mat,float t){ State s={0,0,0,0,0};
  if(p.x<XP+.02f){ if(mat==PLAN||t>8) return s; float d=len(p-KC); for(int k=0;k<3;k++){ float x=t-KT[k]; if(x<=0||x>1.6f) continue; float R=(k<2?1.25f+.45f*k:5.f)*(1-expf(-x*(k<2?4.4f:2.6f))),b=R-d,f=expf(-x*(k<2?3.2f:1.9f)); s.edge=std::max(s.edge,(expf(-fabsf(b)/.030f)+.16f*expf(-fabsf(b)/.22f))*f*(k<2?1.f:1.3f)); if(b>0){ s.code=std::max(s.code,sst(.10f,.45f,expf(-b/(.45f+.35f*k))*cl(f*2.f))); s.scr=1; } }
    if(mat==VEIL&&t>KT[2]){ float b=5.5f*(t-KT[2])-d; s.code=std::max(s.code,sst(0,.10f,b)); if(b>0) s.scr=std::max(s.scr,.35f); } return s; }
  float b=reach(t-CHANGE)-len(p-GAVEL); if(t<CHANGE) return s; if(b>-2.f) s.edge=expf(-fabsf(b)/.055f)+.22f*expf(-fabsf(b)/.38f); if(b>0){ s.clay=sst(0,.10f,b); s.wire=sst(0,.15f,b); s.code=sst(1.2f,2.f,b); s.scr=1-sst(1.7f,4.2f,b); } return s; }
bool gone(const At&a,float t){ if(t<KT[2]||t>6) return false; float h=a.m->cell,w=h*.5556f; int c=(int)floorf(a.uv[0]/w),r=(int)floorf(a.uv[1]/h); return 5.0f*(t-KT[2]-.17f)>len(a.p-KC)+.70f*h01(c+4000,r+4000,9); }   // the false wall leaves one letter at a time
const V3 INK[7]={{.80f,.90f,.93f},{.24f,.38f,.34f},{.52f,1.f,.78f},{.74f,.95f,.90f},{.015f,1.25f,.36f},{.42f,.52f,.54f},{2.6f,1.75f,.55f}};
const char*NOTE="/* you paused. the last word means: keep quiet. */";       // up under the ceiling, for whoever stops the film
static inline float glyph(int g,float x,float y,float lod){ int l=(int)lod; float f=lod-l,o=0; for(int i=0;i<2;i++){ int m=std::min(l+i,6); int Wd=CW,Hd=CH; for(int e=0;e<m;e++){Wd=std::max(1,Wd/2);Hd=std::max(1,Hd/2);} float X=cl(x*Wd-.5f,0,Wd-1),Y=cl(y*Hd-.5f,0,Hd-1); int x0=(int)X,y0=(int)Y,x1=std::min(x0+1,Wd-1),y1=std::min(y0+1,Hd-1); float fx=X-x0,fy=Y-y0; const float*d=&GL[m][(size_t)g*Hd*Wd]; o+=(i?f:1-f)*((d[y0*Wd+x0]*(1-fx)+d[y0*Wd+x1]*fx)*(1-fy)+(d[y1*Wd+x0]*(1-fx)+d[y1*Wd+x1]*fx)*fy); } return o; }
V3 text(const At&a,V3 seen,float light,float fp,float t,float scr){         // the same surface, written out
  float h=a.m->cell,w=h*.5556f; float U=a.uv[0],V=a.uv[1]; if(a.mat==LETTER){U*=2.1f;V*=.28f;} int c=(int)floorf(U/w),r=(int)floorf(V/h); float x=U/w-c,y=V/h-r; long at=(long)r*a.m->stride+c+(long)(a.m->su*977)+(long)(a.m->sv*3571); at%=NC; if(at<0)at+=NC; int g=code[at],k=cls[at]; if(h01(c+4000,r+4000,5)<scr){ g=1+(int)(h01(c+4000,r+4000,(uint32_t)(t*18)+9)*93); k=0; }
  if(a.mat==GLOW&&a.m->img==5){ h=1.25f; w=h*.5556f; x=a.q.x/w+.5f; y=(a.q.y-6.2f)/h+STARY; g=x<0||x>1||y<0||y>1?0:'*'-32; k=6; }   // the star up there is an asterisk
  bool gold=a.mat==IVORY&&a.m->img==1&&a.q.y>12.2f&&a.q.z>4.17f&&a.q.z<4.41f; if(gold){ h=.186f; w=h*.5556f; int n=(int)strlen(NOTE); x=a.q.x/w+n*.5f; int i=(int)floorf(x); x-=i; y=(4.29f-a.q.z)/h+.5f; g=y<0||y>1||i<0||i>=n?0:NOTE[i]-32; k=6; if(g&&h01(i,77,5)<scr) g=1+(int)(h01(i,78,(uint32_t)(t*18)+9)*93); }
  float lod=cl(log2f(std::max(fp/sqrtf(a.cosv)*CH/h,1e-3f))-.35f,0,6),o=glyph(g,cl(x),cl(y),lod); if(a.mat==GLOW&&a.m->img==5) o=sst(.38f,.62f,o);
  if(a.mat==LETTER){ const Tex&q=TX[8]; float m=samp(q,a.uv[0],a.uv[1],std::max(0.f,log2f(fp*q.w/2.1f)-.5f)).w; float e=t>16.5f?cl(1-(t-16.95f)/.10f):1; return mix(INK[k]*(o*.04f*LIFE*DIM)+PAGE,INK[6]*(.30f*e),m); }   // the motto outlives the lamps
  bool metal=a.mat==GOLD||a.mat==BRASS||a.mat==BRONZE||a.mat==PIPE||a.mat==GLOW; float b=lum(seen),I=.030f*LIFE*DIM*(a.mat==GLOW&&t>12?.15f:1.f)+1.9f*pw(b,1.15f); if(gold) I=std::max(I,.30f*LIFE); V3 ink=k==6||metal?INK[6]*(k==6?1.f:.62f):INK[k]; return ink*(o*I)+PAGE; }
static inline float wires(const At&a,float fp){ int*q=&T[3*a.tri]; V3 A=P[q[0]],B=P[q[1]],C=P[q[2]]; float ar=len(cross(B-A,C-A)); float w=1-a.bu-a.bv; float d0=w*ar/len(C-B),d1=a.bu*ar/len(C-A),d2=a.bv*ar/len(B-A); float d=std::min(d0,std::min(d1,d2)); float k=fp*.75f; float sz=sqrtf(ar)*.5f; return (1-sst(k*.4f,k*1.5f,d))*cl(sz/(fp*5.f),.12f,1.f); }
int REPS=12;     // fewer reflections for each ray when there are more rays
struct Rng{ uint32_t s; float a,b,c,d; float operator()(){ s=s*747796405u+2891336453u; uint32_t w=((s>>((s>>28)+4))^s)*277803737u; return (((w>>22)^w)>>8)*(1.f/16777216.f); } };
const float SEE=.30f;
static inline float spill(V3 p,float r1,float r2,V3&w){ const Lamp&q=LA[KEY]; V3 j={(r1-.5f)*q.r*1.6f,(r2-.5f)*q.r*1.6f,0}; w=q.c+j-p; float d=len(w); w=w*(1/d); return lit(p,w,d-.12f)?4.2f*PI*q.r*q.r/(d*d):0; }   // light from the corridor that slips in through the doors
V3 shade(const At&a,float fp,float t,Rng&R,int depth){
  State st=state(a.p,a.mat,t); bool full=depth==0; if(a.mat==GLOW){ V3 L=V3{a.m->su,a.m->sv,a.m->ju}*WB*WT[a.m->img]; V4 c=samp(TX[3],a.uv[0]*.9f,a.uv[1]*.9f,2.f); if(a.m->img>1&&a.m->img<4) L=L*(.55f+.9f*c.x)*V3{1,.96f+.1f*c.y,.92f+.2f*c.z}; if(st.code>0) L=mix(L,text(a,L*SEE,1,fp,t,st.scr)*(1/SEE),st.code); return L+GLOWC*(st.edge*2.2f); }
  Surf s=surf(a,fp,full); if(st.clay>0){ s.c=mix(s.c,v3(.30f),st.clay*(1-st.code)); s.n=norm(mix(s.n,a.n,st.clay)); }
  V3 E=gi(a.l,s.n,a.n); if(OPEN>.002f&&a.p.x>DX+.0f&&WT[0]>0){ V3 w; V3 nw=turn(s.n,a.copy); float f=spill(a.p+turn(a.n,a.copy)*2e-3f,depth?R():R.a,depth?R():R.b,w); float c=dot(nw,w); if(f>0&&c>0) E=E+LA[KEY].L*(f*c*WT[0]); }
  if(a.copy==0&&a.mat==MAHOG&&fabsf(a.p.x)<.6f&&fabsf(a.p.y-10.2f)<.7f&&a.p.z>1.0f) for(auto&b:GB){ V3 v=b.c-a.p; float d2=std::max(dot(v,v),b.r*b.r); E=E*(1-.95f*cl(dot(a.n,v)/sqrtf(d2)*2.2f*b.r*b.r/d2)); }   // its shadow on the desk
  V3 col=s.c*E*(1/PI),spec=v3(0),d=a.d;
  if(!s.mirror||depth>0){ V3 r=d-s.n*(2*dot(d,s.n)); float F=pw(1-std::max(0.f,-dot(d,s.n)),5); V3 f=s.f0+(v3(1)-s.f0)*(F*(1-s.rough)); col=col+f*gi(a.l,r,a.n)*(1/PI)*(s.mirror?1.f:.7f); }
  else { int reps=std::max(1,(s.mirror*REPS+6)/12); V3 n=s.n; float al=s.rough*s.rough; V3 x=norm(cross(n,fabsf(n.z)<.9f?V3{0,0,1}:V3{1,0,0})),y=cross(n,x); float hide=0; V3 o=a.p+turn(a.n,a.copy)*2e-3f;
    for(int i=0;i<reps;i++){ float u=fr(R.c+i*.618034f),v=(R.d+i)/reps; float th=atanf(al*sqrtf(u/(1-u*.98f))); V3 h=norm(n*cosf(th)+x*(sinf(th)*cosf(2*PI*v))+y*(sinf(th)*sinf(2*PI*v))); V3 r=d-h*(2*dot(d,h)); if(dot(r,a.n)<.002f) r=norm(r+a.n*(.004f-dot(r,a.n))); float ct=cl(-dot(d,h)),k=pw(1-ct,5)*(1-s.rough*.6f); V3 f=s.f0+(v3(1)-s.f0)*k;
      if(st.code>0&&a.mat==FLOOR) f=mix(f,v3(.10f+.6f*k),st.code); Hit q; V3 L1=v3(0),rw=turn(r,a.copy); if(cast(o,rw,q)){ At b=where(q,o,rw); L1=shade(b,(a.t+q.t)*(fp/a.t)*(1+6*s.rough),t,R,depth+1); } V3 one=f*L1; float q2=lum(one),mx=a.mat==FLOOR?9.f:a.mat==MAHOG||a.mat==EBONY||a.mat==DARK||a.mat==LEATHER?1.4f:2.6f; if(q2>mx) one=one*(mx/q2); spec=spec+one*(1.f/reps); hide+=lum(f)/reps; }
    if(reps==1) col=col*(1-hide); }
  if(st.clay<=0&&st.code<=0&&st.edge<.004f) return col+spec;
  V3 out=col+spec; if(st.clay>0){ float w=wires(a,fp)*st.wire*(1-st.code); out=mix(out,out*.10f+WIRE,w*.85f); }
  if(st.code>0){ V3 tx=text(a,(col+(a.mat!=FLOOR?spec:v3(0)))*SEE,lum(E)*SEE/PI,fp,t,st.scr)*(1/SEE); if(a.mat==FLOOR) tx=tx+spec; out=mix(out,tx,st.code); }
  return out+GLOWC*(st.edge*2.2f); }
struct Pose{ V3 p; float q[4]; }; std::vector<Pose> PA; int SUB; float FOV,SHUT,ROLL;
Pose pose(float f){ float x=cl(f*SUB+SUB,0,PA.size()-1.001f); int i=(int)x; float k=x-i; const Pose&a=PA[i],&b=PA[i+1]; Pose o; o.p=mix(a.p,b.p,k); float n=0; for(int j=0;j<4;j++){ o.q[j]=mix(a.q[j],b.q[j],k); n+=o.q[j]*o.q[j]; } n=1/sqrtf(n); for(int j=0;j<4;j++)o.q[j]*=n; return o; }
static inline V3 rot(const float*q,V3 v){ V3 u={q[1],q[2],q[3]}; V3 t=cross(u,v)*2.f; return v+t*q[0]+cross(u,t); }
int main(int c,char**v){ if(c<3) return puts("lodge bake dir passes rays perlamp | lodge shoot dir path.bin first last step width height samples outdir"),1; std::string m=v[1],d=v[2]; load(d); for(int i=0;i<nL;i++) if(LA[i].g==0&&len(LA[i].c-V3{-6.9f,1.15f,3.77f})<.1f) KEY=i;
  if(m=="bake"){ bake(d+"/gi.bin",atoi(v[3]),atoi(v[4]),atoi(v[5])); return 0; }
  FILE*f=op(d+"/gi.bin"); for(int g=0;g<NG;g++){ GG[g].resize(nV); rd(f,GG[g].data(),nV); } fclose(f); f=op(v[3]); int h[2]; rd(f,h,2); SUB=h[1]; float q[12]; rd(f,q,12); FOV=q[0];OPENED=SHUT=q[1];ROLL=q[2]; PA.resize(h[0]); rd(f,PA.data(),h[0]); fclose(f);
  int a=atoi(v[4]),b=atoi(v[5]),st=atoi(v[6]),W=atoi(v[7]),H=atoi(v[8]),S=atoi(v[9]); std::string od=v[10]; REPS=S>=16?6:12; float fo=.5f*H/tanf(FOV*.5f); std::vector<float> im((size_t)W*H*4),JX(S),JY(S),JT(S); auto tent=[](float u){ u*=2; return u<1?sqrtf(u)-1:1-sqrtf(2-u); };
  float mx=0,my=0,mt=0; for(int s=0;s<S;s++){ JX[s]=tent(fr(.31f+s*.75487766f))*.85f; JY[s]=tent(fr(.62f+s*.56984029f))*.85f; JT[s]=fr(.17f+s*.61803399f)-.5f; mx+=JX[s]/S;my+=JY[s]/S;mt+=JT[s]/S; } for(int s=0;s<S;s++){ JX[s]-=mx;JY[s]-=my;JT[s]-=mt; }   // the same careful spread for every pixel keeps edges clean
  for(int fn=a;fn<b;fn+=st){ char nm[400]; snprintf(nm,400,"%s/%05d.raw",od.c_str(),fn); if(FILE*e=fopen(nm,"rb")){ fclose(e); continue; } auto t0=std::chrono::steady_clock::now(); clockwork(fn/30.f);
    par(H,4,[&](int y0,int y1){ for(int y=y0;y<y1;y++)for(int x=0;x<W;x++){ V3 A=v3(0); float vol=0,sum=0; uint32_t id=hsh(y*W+x+fn*7919u); float r3=h01(id,4);
      for(int s=0;s<S;s++){ Rng R{hsh(id+s*0x9e3779b9u),fr(h01(id,5)+s*.75487766f),fr(h01(id,6)+s*.56984029f),fr(h01(id,7)+s*.81917251f),fr(h01(id,8)+s*.67104361f)}; float px=x+.5f+JX[s],py=y+.5f+JY[s]; SHOT=cl(JT[s]+.5f); float ft=fn+JT[s]*SHUT+(py/H-.5f)*ROLL; Pose p=pose(ft); float sx=(px-W*.5f)/fo,sy=(H*.5f-py)/fo; float r2_=sx*sx+sy*sy; float ds=1-.035f*r2_; V3 dr=norm(rot(p.q,{sx*ds,1,sy*ds})); Hit q; float T=30,sec=ft/30.f; V3 L0=v3(0); float tn=0; At at; bool hit; while((hit=cast(p.p,dr,q,tn))){ at=where(q,p.p,dr); if((at.mat==VEIL||at.copy==4)&&gone(at,sec)){ tn=q.t+2e-4f; continue; } break; } if(hit){ T=std::min(T,q.t); L0=shade(at,q.t/fo,sec,R,0); }
        float m1=std::max(L0.x,std::max(L0.y,L0.z)); if(!sane(L0.x+L0.y+L0.z)) L0=v3(0); else if(m1>40) L0=L0*(40/m1); float wt=1/(1+.8f*lum(L0)); A=A+L0*wt; sum+=wt; if(OPEN>.002f&&WT[0]>0){ float z=T*fr(r3+s*.7320508f); V3 vp=p.p+dr*z,w; if(vp.x>DX) vol+=T*spill(vp,R(),R(),w)*lum(LA[KEY].L)*WT[0]*.17f; } }
      float*o=&im[4*((size_t)y*W+x)]; o[0]=A.x/sum;o[1]=A.y/sum;o[2]=A.z/sum;o[3]=vol/S; } });
    std::string tmp=std::string(nm)+".part"; f=fopen(tmp.c_str(),"wb"); std::vector<_Float16> hf(im.size()); for(size_t i=0;i<im.size();i++)hf[i]=(_Float16)im[i]; fwrite(hf.data(),2,hf.size(),f); fclose(f); rename(tmp.c_str(),nm); printf("%d %.1f\n",fn,std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()); fflush(stdout); } }
