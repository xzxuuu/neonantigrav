// Independent 3D Z2 gauge heat-bath Monte Carlo (periodic L^3): plaquette and W(2,2).
// Build: c++ -O3 -std=c++17 lab96_z2_3d.cpp -o /path/lab96 && /path/lab96
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
int main(){
  std::mt19937_64 g(96); std::uniform_real_distribution<double> R(0,1);
  for(int L: {8,16}){
    int V=L*L*L, st[3]={1,L,L*L};
    auto mv=[&](int s,int d,int by){ int c=(s/st[d])%L; return s+(((c+by+L)%L)-c)*st[d]; };
    std::vector<int> fwd(3*V), bwd(3*V);
    for(int s=0;s<V;s++) for(int d=0;d<3;d++){ fwd[3*s+d]=mv(s,d,1); bwd[3*s+d]=mv(s,d,-1); }
    for(double beta: {0.25,0.35,0.55,0.68,0.70,0.74,0.76,0.90,1.15}){
      std::vector<int> U(3*V,1);
      auto l=[&](int s,int d)->int&{ return U[3*s+d]; };
      auto plaq=[&](int s,int a,int b){ return l(s,a)*l(fwd[3*s+a],b)*l(fwd[3*s+b],a)*l(s,b); };
      double ph[13]; for(int k=-6;k<=6;k++) ph[k+6]=1.0/(1+std::exp(-2*beta*k));
      int therm=3000, meas=L==8?20000:5000; double P=0,W=0;
      for(int it=0;it<therm+meas;it++){
        for(int s=0;s<V;s++) for(int m=0;m<3;m++){
          int h=0; for(int n=0;n<3;n++) if(n!=m){
            int xm=fwd[3*s+m], xn=fwd[3*s+n], dn=bwd[3*s+n];
            h+=l(xm,n)*l(xn,m)*l(s,n) + l(fwd[3*dn+m],n)*l(dn,m)*l(dn,n); }
          l(s,m)= R(g)<ph[h+6]?1:-1; }
        if(it>=therm && it%5==0){ double p=0,w=0;
          for(int s=0;s<V;s++) for(int a=0;a<3;a++){ int b=(a+1)%3, sa=fwd[3*s+a], sb=fwd[3*s+b];
            p+=plaq(s,a,b); w+=plaq(s,a,b)*plaq(sa,a,b)*plaq(sb,a,b)*plaq(fwd[3*sa+b],a,b); }
          P+=p/(3*V); W+=w/(3*V); }
      }
      int n=meas/5; printf("L=%2d beta=%.2f  <U_p>=%.4f  W(2,2)=%.4f\n",L,beta,P/n,W/n); fflush(stdout);
    }
  }
}
