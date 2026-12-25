// The probe's own buffered walk: its stack block stays put; the input's page moves past it.
#include "bench/probes/probe_loops.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <new>
using clk=std::chrono::steady_clock; constexpr std::size_t P=4096,N=1024;
int main(){ auto*m=static_cast<char*>(::operator new(200*P,std::align_val_t{65536})); std::memset(m,0,200*P);
 auto D=[&](std::size_t o){return reinterpret_cast<double*>(m+o);};
 for(std::size_t sh:{0,16}) for(std::size_t off:{1024,2048,2096,2112,2144,2176,2304,3072}){ double v[64],lo=1e18,hi=0; int slow=0; char where[400]=""; 
  for(std::size_t d=0;d<64;++d){ double best=1e18; for(int k=0;k<15;++k){auto t=clk::now(); for(int q=0;q<200;++q) probe::loops_avx512.buffered(D((8+d)*P+sh),D(100*P+off+sh),N); best=std::min(best,std::chrono::duration<double,std::nano>(clk::now()-t).count()/200/N);} v[d]=best; lo=std::min(lo,best); hi=std::max(hi,best);}
  for(int d=0;d<64;++d) if(v[d]>1.3*lo){++slow; char b[12]; std::snprintf(b,12," %d",d); std::strcat(where,b);} 
  std::printf("  shift %zu out-in %4zu: %.3f x%.2f %d/64 at%s\n",sh,off,lo,hi/lo,slow,where);} }
