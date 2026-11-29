"""Lab 73: typed 'verified' strings, and which lift endpoints the helix panel can draw.
Run from repo root: python3 lab-audit/batch-71-78/checks/lab73_static_and_helix.py [repo_root]"""
import sys
s=open((sys.argv[1] if len(sys.argv)>1 else '.')+'/labs/lambda_hott_viz.html').read()
for pat in ["BOUNDARY ERR = 0.00e+00","Fixed Boundary Err = 0.00e+00","TYPE-CHECKED ✓","for (let z = -4; z <= 4; z++)"]:
    print(f"literal in page: {pat!r} x{s.count(pat)}")
sums=[(m,n) for m in range(-4,5) for n in range(-4,5)]
print("slider settings whose endpoint m+n has no violet dot (|m+n|>4):",sum(abs(m+n)>4 for m,n in sums),"of",len(sums))
