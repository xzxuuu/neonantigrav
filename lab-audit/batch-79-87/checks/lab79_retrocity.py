# run: python3 lab-audit/batch-79-87/checks/lab79_retrocity.py
def digs(n,b):
    d=[]
    while n: d.append(n%b); n//=b
    return d[::-1] or [0]
pal=lambda n,b=10: digs(n,b)==digs(n,b)[::-1]
rev=lambda n,b=10: int(''.join('0123456789ABCDEF'[x] for x in digs(n,b)[::-1]),b)
for b in range(6,17):
    P=[(a,c) for a in range(1,b) for c in range(a,b) if pal((a*b+c)*(c*b+a),b)]
    carry=[p for p in P if not p[0]**2+p[1]**2<b]
    print('base',b,'off-diag',[p for p in P if p[0]<p[1]],'| palindromes WITH carry (a,c):',carry)
def orbit(n,b=10,m=500):
    for k in range(1,m+1):
        n+=rev(n,b)
        if pal(n,b): return k,n
    return None,n
res={n:orbit(n)[0] for n in range(1,1001)}
print('no-pal<=1000',len([n for n in res if res[n] is None]),'max',max(v for v in res.values() if v),[n for n in res if res[n]==max(v for v in res.values() if v)])
print('10911 steps',orbit(10911,10,200)[0])
x=22; seq=[]
for k in range(0,25):
    if k%4==0: seq.append(bin(x)[2:])
    x+=rev(x,2)
print('base2 every 4th:',seq[:4])
print('docstring template 10 1^k 01 0^k 00 matches any:',any(s=='10'+'1'*k+'01'+'0'*k+'00' for s in seq for k in range(60)))
print('10 1^k 01 0^k matches:',[any(s=='10'+'1'*k+'01'+'0'*k for k in range(60)) for s in seq])
q=[1]+[0]*7
for n in range(1,8):
    for _ in range(24):
        for i in range(7,n-1,-1): q[i]-=q[i-n]
print('tau1..5',q[:5])
