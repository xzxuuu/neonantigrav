"""Lab 73: own de Bruijn reducer and SK machine; re-derive step counts. Run: python3 lab73_reduce.py"""
import sys; sys.setrecursionlimit(100000)
# terms: ('v',i) ('l',b) ('a',f,x)
def db(t,env=()):
    if isinstance(t,str): return ('v',env.index(t))
    if t[0]=='L': return ('l',db(t[2],(t[1],)+env))
    return ('a',db(t[1],env),db(t[2],env))
def L(*a): 
    t=a[-1]
    for p in reversed(a[:-1]): t=('L',p,t)
    return t
def A(*a):
    t=a[0]
    for x in a[1:]: t=('A',t,x)
    return t
def shift(t,d,c=0):
    if t[0]=='v': return ('v',t[1]+d) if t[1]>=c else t
    if t[0]=='l': return ('l',shift(t[1],d,c+1))
    return ('a',shift(t[1],d,c),shift(t[2],d,c))
def sub(t,j,s):
    if t[0]=='v': return shift(s,j) if t[1]==j else (('v',t[1]-1) if t[1]>j else t)
    if t[0]=='l': return ('l',sub(t[1],j+1,s))
    return ('a',sub(t[1],j,s),sub(t[2],j,s))
def step(t,app):
    if t[0]=='l':
        r=step(t[1],app); return None if r is None else ('l',r)
    if t[0]=='a':
        f,x=t[1],t[2]
        if not app and f[0]=='l': return sub(f[1],0,x)
        r=step(f,app)
        if r is not None: return ('a',r,x)
        r=step(x,app)
        if r is not None: return ('a',f,r)
        if app and f[0]=='l': return sub(f[1],0,x)
    return None
def norm(t,app=False,cap=6000):
    n=0
    while n<cap:
        r=step(t,app)
        if r is None: return t,n
        t,n=r,n+1
    return t,None
def num(n):
    b='x'
    for _ in range(n): b=A('f',b)
    return L('f','x',b)
def val(t):
    assert t[0]=='l' and t[1][0]=='l'; t=t[1][1]; k=0
    while t[0]=='a': assert t[1]==('v',1); t=t[2]; k+=1
    assert t==('v',0); return k
PLUS=L('m','n','f','x',A('m','f',A('n','f','x'))); MULT=L('m','n','f',A('m',A('n','f'))); EXP=L('b','e',A('e','b'))
two,three=num(2),num(3)
for name,t in [('PLUS 2 3',A(PLUS,two,three)),('MULT 2 3',A(MULT,two,three)),('EXP 2 3',A(EXP,two,three)),
               ('CR',A(L('x',A(PLUS,'x','x')),A(MULT,two,two)))]:
    for app in (False,True):
        r,n=norm(db(t),app); print(f"{name:9s} {'applicative' if app else 'normal':11s} steps={n} value={val(r)}")
om=A(L('x',A('x','x')),L('x',A('x','x'))); t=db(A(L('x',two),om))
print("(\\x.2)Omega normal:",norm(t)[1],"applicative within 220:",norm(t,True,220)[1])
FALSE=L('a','b','b'); TRUE=L('a','b','a')
ISZ=L('n',A('n',L('z',FALSE),TRUE))
PRED=L('n','f','x',A('n',L('g','h',A('h',A('g','f'))),L('u','x'),L('u','u')))
Y=L('f',A(L('x',A('f',A('x','x'))),L('x',A('f',A('x','x')))))
F=L('rec','n',A(ISZ,'n',num(1),A(MULT,'n',A('rec',A(PRED,'n')))))
r,n=norm(db(A(Y,F,num(4))),False,6000); print("Y FACT 4:",n,"steps, value",val(r))
# SK
def fv(t):
    if isinstance(t,str): return {t}
    if t[0]=='L': return fv(t[2])-{t[1]}
    return fv(t[1])|fv(t[2])
def br(x,t):
    if x not in fv(t): return A('K',t)
    if t==x: return A('S','K','K')
    return A('S',br(x,t[1]),br(x,t[2]))
def comp(t):
    if isinstance(t,str): return t
    if t[0]=='A': return A(comp(t[1]),comp(t[2]))
    return br(t[1],comp(t[2]))
def sk(t):
    if isinstance(t,str): return None
    f,x=t[1],t[2]
    if not isinstance(f,str):
        if f[1]=='K': return f[2]
        if not isinstance(f[1],str) and f[1][1]=='S': a,b=f[1][2],f[2]; return A(a,x,A(b,x))
    r=sk(f)
    if r is not None: return A(r,x)
    r=sk(x)
    return None if r is None else A(f,r)
t=A(comp(A(PLUS,two,three)),'F','X'); n=0
while (r:=sk(t)) is not None: t,n=r,n+1
k=0
while not isinstance(t,str): assert t[1]=='F'; t=t[2]; k+=1
print("SK PLUS 2 3:",n,"steps, F^",k,"X")
# Peirce in a Boolean algebra (a CCC that is not a topos): 4-element powerset
U=3; imp=lambda a,b:(U&~a)|b
print("Peirce = top in every case of 2^2 Boolean algebra:",all(imp(imp(imp(a,b),a),a)==U for a in range(4) for b in range(4)))
