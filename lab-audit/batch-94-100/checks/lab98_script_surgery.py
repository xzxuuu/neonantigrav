"""Lab 98: peak curvature right after the SCRIPT's surgery (it only prints R at the new midpoint 0.06 later),
and resolution check of its neckpinch figures. Imports the project's own functions.
Run: python3 lab-audit/batch-94-100/checks/lab98_script_surgery.py <project root>"""
import sys, math, numpy as np
sys.path.insert(0, (sys.argv[1] if len(sys.argv) > 1 else ".") + "/proofs")
sys.dont_write_bytecode = True
import ricci_flow_perelman_lab as m

def run(M, K):
    ops = m.build_sine_operators(M=M, K_max=K); u, du, ks, kpi, S, C, fwd = ops
    a = fwd @ (1.40*np.sin(math.pi*u)*(1-0.81*np.exp(-((u-0.5)/0.13)**2)))
    L = float(np.sum(a[0::2]*kpi[0::2])); a = m.project_smooth_poles(a, L, ks, kpi); t = 0
    neck = lambda a: float(np.sum(a*np.sin(kpi*0.5)))
    while neck(a) > 0.085 and t < 0.25:
        dt = min(0.08*(L/kpi[-1])**2, 2e-4); a, L, *_ = m.step_3d_warped_ricci(a, L, dt, ops); t += dt
    def Rof(a, L):
        p = a @ S; ps = (a*kpi) @ C / L; pss = -(a*kpi**2) @ S / L**2
        return p, 2*(1-ps**2)/p**2 - 4*pss/p
    p, R = Rof(a, L)
    return ops, a, L, t, neck(a), R, p

for M, K in ((96, 20), (128, 28), (192, 32)):
    ops, a, L, t, nk, R, p = run(M, K)
    mid = len(p)//2
    print(f"M={M} K={K}: t_pinch={t:.5f}  neck={nk:.4f}  R at mid={R[mid]:.1f}  max R={R.max():.1f}  min R={R.min():.1f}")

ops, a, L, t, nk, R, p = run(96, 20); u = ops[0]; mid = 48; cut = mid-5
s_l = np.concatenate(([0.], u[:cut+1]*L)); p_l = np.concatenate(([0.], p[:cut+1]))
Ll, rc = s_l[-1], p_l[-1]; Lp = Ll + 0.5*math.pi*rc
post = np.array([np.interp(sv, s_l, p_l) if sv <= Ll else rc*math.cos(min(math.pi/2, (sv-Ll)/rc)) for sv in u*Lp])
u2, du2, ks2, kpi2, S2, C2, fwd2 = m.build_sine_operators(M=96, K_max=16)
a2 = fwd2 @ post; L2 = float(np.sum(a2[0::2]*kpi2[0::2])); a2 = m.project_smooth_poles(a2, L2, ks2, kpi2)
p2 = a2 @ S2; ps = (a2*kpi2) @ C2 / L2; pss = -(a2*kpi2**2) @ S2 / L2**2
R2 = 2*(1-ps**2)/p2**2 - 4*pss/p2
print(f"script surgery: r_cut={rc:.4f}; immediately after: max R={R2.max():.1f} at index {R2.argmax()}/96 (before: max R={R.max():.1f})")
