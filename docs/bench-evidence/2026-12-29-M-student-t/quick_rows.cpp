#define LIBSTATS_FULL_INTERFACE
#include "libstats/libstats.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <pthread.h>
#include <random>
#include <vector>
using namespace stats; using C=std::chrono::steady_clock; static detail::PerformanceHint h;
template<class D> void row(const char*nm,const D&d,int op,std::size_t n,double special=0){
 std::vector<double> x(n),r(n); std::mt19937_64 g(1); std::uniform_real_distribution<double> u(-4,4); for(auto&v:x)v=u(g); if(special)x[n/2]=special;
 auto call=[&]{std::span<const double> a(x);std::span<double> b(r); op?d.getLogProbability(a,b,h):d.getProbability(a,b,h);};
 auto t0=C::now();int k=0;while(std::chrono::duration<double>(C::now()-t0).count()<0.02){call();++k;}
 double best=1e9;for(int j=0;j<9;++j){auto a=C::now();for(int i=0;i<k/2+1;++i)call();best=std::min(best,std::chrono::duration<double,std::nano>(C::now()-a).count()/(k/2+1)/double(n));}
 std::printf("%s,%zu,%.5f\n",nm,n,best);}
int main(){pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0);h.strategy=detail::PerformanceHint::PreferredStrategy::FORCE_VECTORIZED;
 for(std::size_t n:{8,64,1024,16384,102400}){StudentTDistribution t(5);
 row("StudentT LogPDF",t,1,n);row("StudentT PDF",t,0,n);row("Cauchy LogPDF",CauchyDistribution(0.5,1.2),1,n);
 row("StudentT LogPDF one 1e200",t,1,n,1e200);row("StudentT(300) LogPDF",StudentTDistribution(300),1,n);}}
