// Simulated cells: a cell = 125 blocks of `steps` chain steps with a 2 ms sleep
// between blocks (like timeCellSpaced); cell value = median block ns/step.
// Reports the spread of 60 cell values, with --spinners threads busy.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <cmath>
static volatile std::uint64_t g_sink; static std::atomic<bool> g_stop{false};
static void spinner(){ std::uint64_t a=1; while(!g_stop.load(std::memory_order_relaxed)) for(int i=0;i<100000;++i) a=a*6364136223846793005ULL+1; g_sink=a; }
int main(int argc,char**argv){
  int sp=0; long steps=4096; int gap=1;
  for(int i=1;i<argc;++i){ if(!strcmp(argv[i],"--spinners")) sp=atoi(argv[++i]); else if(!strcmp(argv[i],"--steps")) steps=atol(argv[++i]); else if(!strcmp(argv[i],"--nogap")) gap=0; }
  std::vector<std::thread> th; for(int i=0;i<sp;++i) th.emplace_back(spinner);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  using C=std::chrono::steady_clock; std::vector<double> cells;
  for(int c=0;c<60;++c){ std::vector<double> b;
    for(int k=0;k<125;++k){ std::uint64_t a=g_sink|1; auto t0=C::now();
      for(long i=0;i<steps;++i) a=(a^(a>>29))*0xbf58476d1ce4e5b9ULL;
      auto t1=C::now(); g_sink=a; b.push_back(std::chrono::duration<double,std::nano>(t1-t0).count()/steps);
      if(gap) std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
    std::sort(b.begin(),b.end()); cells.push_back(b[b.size()/2]); }
  g_stop=true; for(auto&t:th) t.join();
  std::vector<double> s=cells; std::sort(s.begin(),s.end());
  double mean=0; for(double x:cells) mean+=x; mean/=cells.size(); double var=0; for(double x:cells) var+=(x-mean)*(x-mean);
  printf("spinners=%d steps=%ld gap=%d cells=60 min=%.4f p10=%.4f p50=%.4f p90=%.4f max=%.4f max/min=%.3f cv=%.4f\n",sp,steps,gap,s[0],s[6],s[30],s[53],s[59],s[59]/s[0],sqrt(var/cells.size())/mean);
}
