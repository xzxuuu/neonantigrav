# Checks for labs 1–6 and 14–17

All paths are relative to the repository root. Run them on a copy of the repository if you
want to be sure nothing is touched. Needs Node and Python with numpy, scipy and mpmath.
These scripts print findings; they do not assert pass or fail.

| Lab | Command |
|---|---|
| 1 | `node lab-audit/batch-01-17/checks/lab01.js` (zero values checked separately with `mpmath.zetazero`) |
| 2 | `python3 lab-audit/batch-01-17/checks/lab02.py` (about a minute: 900 zeros) and `python3 lab-audit/batch-01-17/checks/lab02_page_vs_script.py` |
| 3, 4, 5, 6, 15, 16, 17 | `node lab-audit/batch-01-17/checks/labNN.js` (two digits: `lab03.js`) |
| 14 | `node lab-audit/batch-01-17/checks/lab14.js dump.json` then `python3 lab-audit/batch-01-17/checks/lab14.py dump.json` |

`harness.js` loads a page's inline script into Node with a stub DOM.
`browser-sweep.js` is pasted into the browser console on each served lab page.
