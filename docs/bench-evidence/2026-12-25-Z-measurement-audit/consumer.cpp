// A consumer: one distribution, public API, fresh process. Prints ns/element as linked, then after
// reading every page of the program's read-only data.
#include "libstats/distributions/HDR"
#include <windows.h>
#include <psapi.h>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include <algorithm>
int main(int argc,char**){
    PROCESS_POWER_THROTTLING_STATE s{1,1,0}; SetProcessInformation(GetCurrentProcess(),ProcessPowerThrottling,&s,sizeof s);
    auto d=stats::MAKE.unwrap();
    std::mt19937 g(42); std::uniform_real_distribution<double> u(1.1,6.0);
    std::vector<double> x(256),y(256); for(auto&v:x)v=u(g);
    auto t=[&]{ double best=1e9; for(int k=0;k<20000;++k){auto a=std::chrono::steady_clock::now(); for(int j=0;j<8;++j)d.OP(std::span<const double>(x),std::span<double>(y)); best=std::min(best,std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-a).count()/2048);} return best;};
    if(argc>1){ t(); EmptyWorkingSet(GetCurrentProcess()); }
    const double a=t();
    auto*b=(const unsigned char*)GetModuleHandleW(nullptr); auto*nt=(const IMAGE_NT_HEADERS*)(b+((const IMAGE_DOS_HEADER*)b)->e_lfanew);
    volatile unsigned char sink=0; for(DWORD i=0;i<nt->OptionalHeader.SizeOfImage;i+=4096)sink=b[i];
    const double e=t();
    std::printf("%-9s as linked %.2f  pages read %.2f ns/elem  %.1fx\n",NAME,a,e,a/e);
}
