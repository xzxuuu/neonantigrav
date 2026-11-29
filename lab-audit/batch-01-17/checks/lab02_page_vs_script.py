"""Lab 2: run proofs/circumpunct_lab.py with its hardcoded output path redirected to a fresh
temporary folder, then compare every plotted array with the one typed into the page.
Run from repo root: python3 lab-audit/batch-01-17/checks/lab02_page_vs_script.py"""
import contextlib, io, json, os, re, tempfile

out = os.path.join(tempfile.mkdtemp(prefix='lab02-'), 'lab_results.json')
src = open('proofs/circumpunct_lab.py').read()
src, n = re.subn(r'^out_path = .*$', 'out_path = %r' % out, src, flags=re.M)
assert n == 1, 'output path line not found; refusing to run'
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, 'circumpunct_lab', 'exec'), {})
res = json.load(open(out))
page = open('labs/circumpunct_lab_viz.html').read()
for key, vals in res['data'].items():
    typed = [float(x) for x in re.search(r'\b%s: \[(.*?)\]' % key, page, re.S).group(1).split(',')]
    diff = [(i, a, b) for i, (a, b) in enumerate(zip(typed, vals)) if abs(a - b) > 1e-3]
    for i, a, b in diff:
        print('%s at tau=%s: page %s, script %s' % (key, res['data']['taus'][i], a, b))
    if not diff:
        print('%s: identical' % key)
print('script r =', res['sff_ramp_correlation_zeta_vs_gue'])
