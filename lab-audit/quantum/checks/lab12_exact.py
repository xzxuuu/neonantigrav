# Independent finite-difference diagonalisation and Wigner negativity quadrature.
import numpy as np
from numpy.polynomial.laguerre import lagval
L, N, a, V0 = 12.0, 1500, 1.55, 4.0
x = np.linspace(-L/2, L/2, N); h = x[1]-x[0]
def ham(eps):
    return np.diag(1/h**2 + V0*((x/a)**2-1)**2 + eps*x) - (np.eye(N, k=1)+np.eye(N, k=-1))/(2*h**2)
E, U = np.linalg.eigh(ham(0)); print('levels', np.round(E[:4], 4), 'T_half = pi/(E1-E0) =', np.pi/(E[1]-E[0]))
omega = np.sqrt(8*V0)/a
g = np.exp(-0.5*omega*(x+a)**2); g /= np.linalg.norm(g)
two = U[:, :2]*np.sign(U[N//4, :2]); two = two.sum(1)/2**.5
for name, psi0 in [('page Gaussian start', g), ('script two-level start', two)]:
    for eps in [0, 0.25]:
        e, V = np.linalg.eigh(ham(eps)) if eps else (E, U)
        c = V.T @ psi0; t = np.linspace(0, 60, 2401)
        psi = (V[x > 0][:, :60] @ (c[:60, None]*np.exp(-1j*np.outer(e[:60], t))))
        P = (np.abs(psi)**2).sum(0)
        print(f'{name:24s} eps={eps}: <E>={float(c@(e*c)):.3f} max P_R={100*P.max():.2f}% at t={t[P.argmax()]:.1f}')
g1 = np.linspace(-7, 7, 2001); dg = g1[1]-g1[0]; X, P = np.meshgrid(g1, g1); R = X**2+P**2; al = 1.95; x0 = 2**.5*al
for v in [1, .5, 0]:
    W = (np.exp(-((X-x0)**2+P**2))+np.exp(-((X+x0)**2+P**2))+2*v*np.exp(-R)*np.cos(2*x0*P))/(2*np.pi*(1+v*np.exp(-2*al*al)))
    print(f'cat v={v}: negativity {np.abs(W).sum()*dg*dg-1:.4f} purity {2*np.pi*(W*W).sum()*dg*dg:.4f}')
for n in range(4):
    c = [0]*n+[1]; W = (-1)**n/np.pi*np.exp(-R)*lagval(2*R, c)
    print(f'fock {n}: negativity {np.abs(W).sum()*dg*dg-1:.4f} W(0,0)*pi {(-1)**n:+d}')
