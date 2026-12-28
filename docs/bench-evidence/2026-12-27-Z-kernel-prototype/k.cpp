#include <immintrin.h>
#include <cstddef>
namespace {
#if defined(T512)
struct V{ using R=__m512d; using M=__mmask8; static constexpr std::size_t W=8;
 static R load(const double*p){return _mm512_loadu_pd(p);} static void store(double*p,R v){_mm512_storeu_pd(p,v);} static R set(double d){return _mm512_set1_pd(d);}
 static M lt(R a,R b){return _mm512_cmp_pd_mask(a,b,_CMP_LT_OQ);} static M mor(M a,M b){return M(a|b);} static R sel(M m,R a,R b){return _mm512_mask_blend_pd(m,b,a);}
 static R add(R a,R b){return _mm512_add_pd(a,b);} static R mul(R a,R b){return _mm512_mul_pd(a,b);} static M nan(R a){return _mm512_cmp_pd_mask(a,a,_CMP_UNORD_Q);} };
#elif defined(__AVX__)
struct V{ using R=__m256d; using M=__m256d; static constexpr std::size_t W=4;
 static R load(const double*p){return _mm256_loadu_pd(p);} static void store(double*p,R v){_mm256_storeu_pd(p,v);} static R set(double d){return _mm256_set1_pd(d);}
 static M lt(R a,R b){return _mm256_cmp_pd(a,b,_CMP_LT_OQ);} static M mor(M a,M b){return _mm256_or_pd(a,b);} static R sel(M m,R a,R b){return _mm256_blendv_pd(b,a,m);}
 static R add(R a,R b){return _mm256_add_pd(a,b);} static R mul(R a,R b){return _mm256_mul_pd(a,b);} static M nan(R a){return _mm256_cmp_pd(a,a,_CMP_UNORD_Q);} };
#else
struct V{ using R=__m128d; using M=__m128d; static constexpr std::size_t W=2;
 static R load(const double*p){return _mm_loadu_pd(p);} static void store(double*p,R v){_mm_storeu_pd(p,v);} static R set(double d){return _mm_set1_pd(d);}
 static M lt(R a,R b){return _mm_cmplt_pd(a,b);} static M mor(M a,M b){return _mm_or_pd(a,b);} static R sel(M m,R a,R b){return _mm_or_pd(_mm_and_pd(m,a),_mm_andnot_pd(m,b));}
 static R add(R a,R b){return _mm_add_pd(a,b);} static R mul(R a,R b){return _mm_mul_pd(a,b);} static M nan(R a){return _mm_cmpunord_pd(a,a);} };
#endif
}
struct RangeConst{double lo,hi,in,out;};   // uniform pdf, log pdf
struct AffineLo{double lo,c0,c1,out;};     // exponential log pdf; pdf argument
extern "C" void NAME(range_const)(const double*x,double*r,std::size_t n,const RangeConst&p){
 const auto lo=V::set(p.lo),hi=V::set(p.hi),in=V::set(p.in),out=V::set(p.out); std::size_t i=0;
 for(;i+V::W<=n;i+=V::W){ auto v=V::load(x+i); auto o=V::mor(V::lt(v,lo),V::lt(hi,v)); V::store(r+i,V::sel(V::nan(v),v,V::sel(o,out,in))); } }
extern "C" void NAME(affine_lo)(const double*x,double*r,std::size_t n,const AffineLo&p){
 const auto lo=V::set(p.lo),c0=V::set(p.c0),c1=V::set(p.c1),out=V::set(p.out); std::size_t i=0;
 for(;i+V::W<=n;i+=V::W){ auto v=V::load(x+i); V::store(r+i,V::sel(V::lt(v,lo),out,V::add(c0,V::mul(c1,v)))); } }
