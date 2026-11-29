// Independent min-weight decoder for the d x d rotated surface code (X noise, perfect syndromes).
// BFS over all syndromes gives a minimum-weight correction for each: equivalent to exact MWPM.
// Build: c++ -O2 -std=c++17 lab07_surface.cpp -o /path/lab07 && /path/lab07
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include <cmath>
int main(){
  const double ps[]={0.015,0.03,0.045,0.06,0.075,0.09,0.098,0.105,0.12,0.14};
  for(int d: {3,5,7}){
    std::vector<uint32_t> col(d*d,0); int n=0;
    auto add=[&](std::vector<std::pair<int,int>> q){ for(auto&x:q) col[x.first*d+x.second]|=1u<<n; n++; };
    for(int r=0;r<d-1;r++)for(int c=0;c<d-1;c++) if((r+c)%2==0) add({{r,c},{r+1,c},{r,c+1},{r+1,c+1}});
    for(int c=0;c<d-1;c++) if(c%2==1) add({{0,c},{0,c+1}});
    for(int c=0;c<d-1;c++) if((d-1+c)%2==0) add({{d-1,c},{d-1,c+1}});
    std::vector<int8_t> par(1u<<n,-1); std::vector<uint32_t> frontier{0}; par[0]=0;
    while(!frontier.empty()){ std::vector<uint32_t> next;
      for(uint32_t s:frontier) for(int q=0;q<d*d;q++){ uint32_t t=s^col[q];
        if(par[t]<0){ par[t]=par[s]^(q%d==0); next.push_back(t);} }
      frontier.swap(next); }
    printf("d=%d stabilizers=%d\n",d,n);
    std::mt19937_64 g(12345+d); std::uniform_real_distribution<double> U(0,1);
    for(double p:ps){ long N=2000000, f=0;
      for(long i=0;i<N;i++){ uint32_t s=0; int l=0;
        for(int q=0;q<d*d;q++) if(U(g)<p){ s^=col[q]; l^=(q%d==0); }
        f += (l^par[s]); }
      double e=(double)f/N; printf("  p=%.3f pL=%.5f +- %.5f\n",p,e,std::sqrt(e*(1-e)/N)); fflush(stdout); }
  }
}
