"""Lab 99 checks of the script's claims, own code except where it says it imports the project's.
Run: python3 lab-audit/batch-94-100/checks/lab99_script.py <project root>"""
import numpy as np, math, io, sys, contextlib

print("== (a) 'linear probe R^2': targets are an exact linear function of the inputs, whatever the trajectory ==")
M = np.array([[0.85, 0.52], [-0.45, 0.90]])
rng = np.random.default_rng(0)
for name, z in {"pure random noise": rng.normal(size=(2501, 2)),
                "random walk (no model at all)": np.cumsum(rng.normal(size=(2501, 2)), axis=0)}.items():
    h = z @ M.T; n = len(z)//2
    W = np.linalg.lstsq(h[:n], z[:n], rcond=None)[0]; pred = h[n:] @ W
    r2 = 1 - ((z[n:]-pred)**2).sum()/((z[n:]-z[n:].mean(0))**2).sum()
    print(f"  {name:30s} R^2 = {r2:.12f}")

print("\n== (b) 1-step Euler of 1-Rectified flow: v*(x,0) = mean(data) - x, so every point lands on the ring's CENTRE ==")
mus = 3*np.c_[np.cos(np.arange(8)*np.pi/4), np.sin(np.arange(8)*np.pi/4)]
print(f"  mean of modes = {np.round(mus.mean(0),12)} ; distance from centre to any mode = {np.linalg.norm(mus[0]):.4f} (script's '1-step error 3.0000')")

print("\n== (c) module 4 across seeds, models trained as in the script (on (q,p), not on latents) ==")
sys.dont_write_bytecode = True
root = sys.argv[1] if len(sys.argv) > 1 else "."
src = open(root + "/proofs/flow_matching_world_model_lab.py").read()
ratios = []
for seed in [77, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
    s = src.replace("default_rng(77)", f"default_rng({seed})").replace("assert drift_hnn < 0.05", "assert True or drift_hnn < 0.05").replace("assert r2_probe", "assert True or r2_probe").replace("assert max_div_hnn", "assert True or max_div_hnn")
    ns = {"__name__": "x"}; exec(compile(s, "m", "exec"), ns)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): ns["run_module4_mechanistic_world_model"]()
    lines = buf.getvalue().splitlines()
    ode = float([l for l in lines if "Neural ODE max" in l][0].split("=")[1])
    hnn = float([l for l in lines if "HNN World Model max" in l][0].split("=")[1].split()[0])
    ratios.append(ode/hnn); print(f"  seed {seed:2d}: ODE drift {ode:.4f}  HNN drift {hnn:.4f}  ratio {ode/hnn:6.1f}x")
print(f"  median ratio over seeds 0-9: {np.median(ratios[1:]):.1f}x   range {min(ratios[1:]):.1f}-{max(ratios[1:]):.1f}x   (published 25.9x is seed 77)")

print("\n== (d) 'NFE=4' comparison: each method is measured against its OWN 50-step endpoint ==")
ns = {"__name__": "x"}; exec(compile(src, "m", "exec"), ns)
with contextlib.redirect_stdout(io.StringIO()):
    mus_, w_, s1, x0, v_reflow = ns["run_module1_cfm_rectified_flow"]()
def rk(fn, x, n=50):
    h = 1/n
    for k in range(n):
        t = k*h; a = fn(x, t); b = fn(x+h/2*a, t+h/2); c = fn(x+h/2*b, t+h/2); d = fn(x+h*c, t+h); x = x+h/6*(a+2*b+2*c+d)
    return x
def eu(fn, x, n):
    for k in range(n): x = x + fn(x, k/n)/n
    return x
vp = lambda z, t: ns["vp_ddpm_velocity"](z, t, mus_, w_, s1)
cf = lambda z, t: ns["cfm_marginal_density_and_velocity"](z, t, mus_, w_, 1.0, s1)[1]
dm = lambda z: np.mean(np.min(np.linalg.norm(z[:, None, :]-mus_[None], axis=2), axis=1))
ideal = s1*math.sqrt(math.pi/2)
print(f"  mean distance to nearest mode centre; a perfect sample of the target gives about {ideal:.3f}")
for name, fn in (("VP PF-ODE", vp), ("1-Rectified (exact CFM)", cf), ("2-Rectified (RBF fit)", v_reflow)):
    print(f"  {name:24s} 50-step: {dm(rk(fn, x0[:500])):.3f}   4-step Euler: {dm(eu(fn, x0[:500], 4)):.3f}   1-step: {dm(eu(fn, x0[:500], 1)):.3f}")
r50 = rk(v_reflow, x0[:500]); hit = np.bincount(np.argmin(np.linalg.norm(r50[:, None]-mus_[None], axis=2), axis=1), minlength=8)
print(f"  2-Rectified 50-step samples within 3 sigma of a mode: {np.mean(np.min(np.linalg.norm(r50[:,None]-mus_[None],axis=2),axis=1) < 3*s1):.2f}; per-mode counts {hit}")

print("\n== (e) 'transport cost -69.2%': independent pairs vs the same x0 pushed through the exact flow ==")
print("  (a real reduction; the flow is the exact marginal field, nothing is learned)")
