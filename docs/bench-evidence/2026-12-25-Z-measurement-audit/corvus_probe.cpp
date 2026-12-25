// corvus's unary batch kernels, public API, on Z: does the output's offset from the input matter,
// does repeating one input set flatter the cost, are subnormal results slow, does a trim slow them?
#include <corvus/corvus.h>
#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <span>
#include <vector>
using In=std::span<const double>; using Out=std::span<double>;
struct K{const char*name;void(*f)(In,Out) noexcept;double lo,hi;};
static double now(){return std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(){
  SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED|ES_DISPLAY_REQUIRED);
  PROCESS_POWER_THROTTLING_STATE s{1,1,0}; SetProcessInformation(GetCurrentProcess(),ProcessPowerThrottling,&s,sizeof s);
  SetThreadAffinityMask(GetCurrentThread(),1ull<<8);
  const K ks[]={{"erf",corvus::erf,-3,3},{"erfc",corvus::erfc,-6,6},{"lgamma",corvus::lgamma,0.1,50},{"erfinv",corvus::erfinv,-0.999,0.999},{"erfcinv",corvus::erfcinv,0.001,1.999},
   {"digamma",corvus::digamma,0.1,50},{"trigamma",corvus::trigamma,0.1,50},{"i0",corvus::i0,-20,20},{"i1",corvus::i1,-20,20},{"i0e",corvus::i0e,-20,20},{"i1e",corvus::i1e,-20,20},
   {"exp",corvus::exp,-20,20},{"expm1",corvus::expm1,-3,3},{"log",corvus::log,0.01,100},{"log1p",corvus::log1p,-0.9,10},{"log1pmx",corvus::log1pmx,-0.5,3},{"cos",corvus::cos,-10,10},{"sin",corvus::sin,-10,10}};
  constexpr std::size_t n=1024; const std::size_t P=4096;
  auto*mem=(unsigned char*)VirtualAlloc(nullptr,64*P,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE); std::fill(mem,mem+64*P,(unsigned char)1);
  const int ds[]={0,64,128,256,512,1024,2048,3072,4032,8,2056};
  std::mt19937 g(42); double one[2048];
  std::printf("kernel,base_ns,ctl_worst"); for(int d:ds)std::printf(",d%d",d); std::printf(",fresh_over_one,trim_over_warm\n");
  for(const K&k:ks){
    double*in=(double*)mem; std::uniform_real_distribution<double>u(k.lo,k.hi); for(size_t i=0;i<n;++i)in[i]=u(g);
    auto cost=[&](double*out,int reps){double best=1e9;for(int r=0;r<reps;++r){double a=now();k.f(In(in,n),Out(out,n));k.f(In(in,n),Out(out,n));best=std::min(best,(now()-a)/(2*n));}return best;};
    double w[11][32]; for(auto&r:w)std::fill(r,r+32,1e9);
    for(int pass=0;pass<3;++pass)for(int p=0;p<32;++p)for(int d=0;d<11;++d)w[d][p]=std::min(w[d][p],cost((double*)(mem+(4+p)*P+ds[d]),12));
    std::vector<double>b(w[6],w[6]+32); std::sort(b.begin(),b.end()); const double base=b[16];
    std::printf("%s,%.3f,%.2f",k.name,base,b[31]/base); for(int d=0;d<11;++d)std::printf(",%.2f",*std::max_element(w[d],w[d]+32)/base);
    // one repeated input set against 64 sets; every arm copies n values first
    std::vector<std::vector<double>>sets(64,std::vector<double>(n)); for(auto&v:sets)for(double&x:v)x=u(g);
    auto med=[&](bool fresh){std::vector<double>t;for(int i=0;i<600;++i){std::copy(sets[i%64].begin(),sets[i%64].end(),in);if(!fresh)std::copy(sets[0].begin(),sets[0].end(),in);double a=now();k.f(In(in,n),Out((double*)(mem+20*P+2048),n));t.push_back(now()-a);}std::sort(t.begin(),t.end());return t[300]/n;};
    med(true); std::vector<double>q; for(int r=0;r<5;++r){double o=med(false);q.push_back(med(true)/o);} std::sort(q.begin(),q.end());
    double*o=(double*)(mem+20*P+2048); double warm=cost(o,200); EmptyWorkingSet(GetCurrentProcess()); double tr=cost(o,200);
    std::printf(",%.2f,%.2f\n",q[2],tr/warm); std::fflush(stdout);
  }
  double*in=(double*)mem,*o=(double*)(mem+20*P+2048);
  for(auto[lo,hi,w]:{std::tuple{-20.0,20.0,"normal"},{-744.0,-709.0,"subnormal"},{-800.0,-760.0,"zero"}}){std::uniform_real_distribution<double>u(lo,hi);for(size_t i=0;i<n;++i)in[i]=u(g);double b=1e9;for(int r=0;r<2000;++r){double a=now();corvus::exp(In(in,n),Out(o,n));b=std::min(b,(now()-a)/n);}std::printf("exp %s %.3f ns\n",w,b);}
}
