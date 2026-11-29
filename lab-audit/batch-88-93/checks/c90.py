# usage: python3 c90.py <dir with proofs/>   (lab 90: what degree passes 4 folds; field-size soundness floor)
import sys,random; sys.path.insert(0,sys.argv[1]+'/proofs')
import stark_fri_reed_solomon_lab as m
P=m.P;w=pow(3,(P-1)//64,P);D=[3*pow(w,i,P)%P for i in range(64)];r=random.Random(1)
def fold4(ev,al):
    d,e,oks=D,ev,0
    for a in al: d,e,ok=m.fri_fold_round(d,e,a);oks+=ok
    return len(set(e)),oks
al=[4863,39549,33172,8942]
for deg in (8,12,15,16):
    c=[r.randrange(P) for _ in range(deg)]+[1];print('random deg',deg,'-> distinct terminal values',fold4([m.poly_eval(c,x) for x in D],al)[0])
print('collinearity count on pure random noise:',fold4([r.randrange(P) for _ in D],al)[1],'/ 60')
# word far from low degree that is ACCEPTED when alpha_1 equals one value a0 (prob 1/p per alpha, independent of q)
a0=al[0];inv2=(P+1)//2
k=[r.randrange(P) for _ in range(32)];f=[0]*64
for i in range(32):
    x=D[i];h=7;E=(h+a0*k[i])%P;O=(-k[i])%P;f[i]=(E+x*O)%P;f[i+32]=(E-x*O)%P
deg=m.poly_deg(m.coset_interpolate(f,3,w));print('adversarial word degree',deg,'; distinct terminal values at alpha1=a0:',fold4(f,al)[0],'-> accepted; field floor 1/p = 2^-16, claimed 2^-128')
