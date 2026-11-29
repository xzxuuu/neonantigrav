/* Own check: exhaustive 2-symbol 3-state S(3), Sigma(3); the BB(5) champion run to halt.
   cc -O3 -o "$TMPDIR/l71" lab71_bb.c && "$TMPDIR/l71" */
#include <stdio.h>
#include <string.h>
static int tape[1<<17];
static long run(const int *t,long cap,int *ones){ /* t[state*2+sym]: w | d<<1 | next<<2 (next 7 = halt) */
  int h=1<<16,s=0,lo=h,hi=h; long n=0;
  while(n<cap){int r=t[s*2+tape[h]]; tape[h]=r&1; h+=(r&2)?1:-1; n++; if(h<lo)lo=h; if(h>hi)hi=h; s=r>>2; if(s==7)break;}
  int c=0; for(int i=lo;i<=hi;i++){c+=tape[i]; tape[i]=0;} *ones=c; return s==7?n:-1;
}
int main(void){
  long bestS=0; int bestO=0, onesAtBestS=0;
  for(long m=0;m<(1L<<24);m++){ int t[6]; long x=m;
    for(int i=0;i<6;i++){int v=x&15; x>>=4; int nx=v>>2; t[i]=(v&3)|((nx==3?7:nx)<<2);}
    int o; long n=run(t,200,&o); if(n<0)continue; if(n>bestS){bestS=n;onesAtBestS=o;} if(o>bestO)bestO=o; }
  printf("3 states: S(3)=%ld (that machine leaves %d ones), Sigma(3)=%d\n",bestS,onesAtBestS,bestO);
  /* page BB(5) table: A 1RB 1LC | B 1RC 1RB | C 1RD 0LE | D 1LA 1LD | E 1RH 0LA */
#define T(w,d,n) ((w)|((d)>0?2:0)|((n)<<2))
  int t5[10]={T(1,1,1),T(1,-1,2), T(1,1,2),T(1,1,1), T(1,1,3),T(0,-1,4), T(1,-1,0),T(1,-1,3), T(1,1,7),T(0,-1,0)};
  int o; long n=run(t5,100000000L,&o); printf("BB(5) table: steps=%ld ones=%d\n",n,o); return 0; }
