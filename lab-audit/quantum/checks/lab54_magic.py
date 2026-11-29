# Mermin-Peres game and 15-to-1 distillation, computed independently.
import numpy as np, itertools
I = np.eye(2); X = np.array([[0,1],[1,0]]); Y = np.array([[0,-1j],[1j,0]]); Z = np.diag([1,-1]); k = np.kron
S = [[k(X,I), k(I,X), k(X,X)], [k(I,Y), k(Y,I), k(Y,Y)], [k(X,Y), k(Y,X), k(Z,Z)]]
for i in range(3):
    print('row', i, np.trace(S[i][0]@S[i][1]@S[i][2]).real/4, ' col', i, np.trace(S[0][i]@S[1][i]@S[2][i]).real/4)
# classical: Alice 4^3 x Bob 4^3 deterministic strategies
rows = [t for t in itertools.product([1,-1], repeat=3) if np.prod(t) == 1]
cols = lambda c: [t for t in itertools.product([1,-1], repeat=3) if np.prod(t) == (-1 if c == 2 else 1)]
best = max(sum(A[r][c] == B[c][r] for r in range(3) for c in range(3)) for A in itertools.product(rows, repeat=3) for B in itertools.product(*[cols(c) for c in range(3)]))
print('classical best', best, '/ 9')
phi = np.eye(4)/2   # |Phi+>^2 as a 4x4 coefficient matrix (Alice index, Bob index)
for name, bob in [('Bob measures same operator', lambda O: O), ('Bob measures complex conjugate', np.conj)]:
    E = [[np.vdot(phi, S[r][c]@phi@bob(S[r][c]).T).real for c in range(3)] for r in range(3)]
    print(f'{name}: <A B> per cell = {np.round(E,3).tolist()}, win rate {np.mean((1+np.array(E))/2):.4f}')
f = lambda p: (1-15*(1-2*p)**7+15*(1-2*p)**8-(1-2*p)**15)/(2*(1+15*(1-2*p)**8))
lo, hi = .05, .3
for _ in range(60):
    m = (lo+hi)/2; lo, hi = (m, hi) if f(m) < m else (lo, m)
p = .08; seq = []
for _ in range(3): p = f(p); seq.append(p)
print('15->1 threshold', lo, '| 8% ->', seq)
print('stabilizer-octahedron boundary: H-type (1,0,1)/sqrt2: p =', (1-2**-.5)/2, '| T-type (1,1,1)/sqrt3: p =', (1-3**-.5)/2)
print('BK 2005 thresholds: H-type (15 qubit) 1-0.927^2 =', 1-.927**2, '| T-type (5 qubit) 1-0.910^2 =', 1-.910**2)
