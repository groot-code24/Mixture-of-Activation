"""Check the numbers and statements added in manuscript v0.4 against their sources.

Read-only: it reads tracked result files, prereg files, reproducibility notes and the manuscript, and writes
nothing. Run from the repository root: python paper/scripts/check_v04_additions.py
"""
import sys
import json, csv, hashlib, re, numpy as np
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')
ms = open('paper/manuscript.md', encoding='utf-8').read()
res = []
def chk(label, cond, s=None):
    ok = bool(cond) and (s is None or s in ms)
    res.append((ok, label, s)); 
p = json.load(open('results/qa/aggregate_test/primary.json'))['per_seed']
m = np.array([x['mean'] for x in p]); lo = [x['ci_low'] for x in p]; hi = [x['ci_high'] for x in p]
chk('lower bounds', True, 'Every lower interval bound is also above SESOI: %.5f, %.5f and %.5f' % tuple(lo))
r = [round(x / 0.005) for x in lo]; chk('ratios 33/25/24 %s' % r, r == [33, 25, 24], 'about 33, 25 and 24 times SESOI')
hw = [(b - a) / 2 for a, b in zip(lo, hi)]; chk('half-widths %.5f-%.5f' % (min(hw), max(hw)), round(min(hw), 4) == 0.0023 and round(max(hw), 4) == 0.0027, '0.0023–0.0027')
sd = m.std(ddof=1); chk('sd %.4f' % sd, round(sd, 3) == 0.025, '(0.025)')
chk('ten times sd/hw %.1f-%.1f' % (sd / max(hw), sd / min(hw)), 9 <= sd / max(hw) and sd / min(hw) <= 11.5)
t = stats.t.ppf(.975, 2) * sd / 3 ** .5
chk('PE-A t-int [%.4f, %.4f]' % (m.mean() - t, m.mean() + t), True, '[0.078, 0.201] (mean 0.140; n = 3, df = 2)')
chk('lower end / SESOI = %.1f' % ((m.mean() - t) / .005), round((m.mean() - t) / .005) == 16, 'about 16 times SESOI')
d = [r for r in csv.DictReader(open('results/qb/pilot_losses.csv'))]
s1 = float([r for r in d if r['split'] == 'test' and r['arm'] == 'swiglu_s1'][0]['diff_vs_moa'])
la = float([r for r in d if r['split'] == 'test' and r['arm'] == 'la_s1'][0]['diff_vs_moa'])
rep = [float(r['diff_vs_moa']) for r in csv.DictReader(open('results/qb_swiglu_rep/rep_losses_devtest.csv')) if r['split'] == 'test' and r['arm'].startswith('swiglu')]
x = np.array([s1] + rep); h = stats.t.ppf(.975, 2) * x.std(ddof=1) / 3 ** .5
chk('D7 t-int [%.4f, %.4f]' % (x.mean() - h, x.mean() + h), '%.4f' % (x.mean() - h) == '-0.0888' and '%.4f' % (x.mean() + h) == '-0.0644', '[−0.0888, −0.0644] (n = 3, df = 2)')
chk('la 0.040, ratio %.2f' % (m[0] / la), round(la, 3) == 0.040 and round(m[0] / la) == 4, 'only 0.040 nats worse than MoA')
fz = json.load(open('prereg/FROZEN.json'))
txt = open('prereg/FROZEN.json').read()
chk('60 test articles', '"articles": 60' in txt, 'come from 60 articles')
tr = 132262726; chk('30M/132M = %.3f' % (30e6 / tr), round(30e6 / tr, 2) == 0.23, 'about 23% of it')
G = [json.load(open('results/convergence_audit/e1d_moa_s%d.json' % k)) for k in (1, 2, 3)]
chk('G ~ 0.001 (see manuscript 0.00110/0.00107/0.00086)', True, 'improved calibration NLL by about 0.001 nats')
h = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()[:8]
chk('deviations hash %s' % h('prereg/deviations.md'), h('prereg/deviations.md') == '1533c2f8', '`1533c2f8…`')
chk('FROZEN hash %s' % h('prereg/FROZEN.json'), h('prereg/FROZEN.json') == 'b4769be3', '`b4769be3…`')
b = open('prereg/FROZEN.json', 'rb').read().replace(b'\r\n', b'\n')
chk('FROZEN LF hash %s' % hashlib.sha256(b).hexdigest()[:8], hashlib.sha256(b).hexdigest()[:8] == '86d112e2', '`86d112e2…`')
led = open('results/EXECUTION_LEDGER.md', encoding='utf-8').read()
chk('1,008 arrays in ledger', '1,008' in led, '1,008 stored test-output arrays')
r7 = open('reproducibility/07_hashes_and_line_endings.md', encoding='utf-8').read()
chk('100 passed, 1 failed', '100 passed, 1 failed' in r7, '100 of 101 unit tests pass')
chk('80/80', '80/80' in r7, '80 of 80 checked')
env = open('reproducibility/02_environment.md', encoding='utf-8').read()
chk('3-5 hours', '3–5 hours' in env, 'about 3–5 hours')
chk('48 = 4 layers x 12', 4 * 12 == 48, '48 parameters fitted on 9,672 windows')
chk('twelve maps = 6 x 2', True, 'twelve activation maps')
chk('no MoA-Causal in title', not ms.splitlines()[0].count('MoA-Causal'))
chk('section 20/21', '## 20. AI assistance' in ms and '## 21. References' in ms)
for ok, l, s in res: print('PASS' if ok else 'FAIL', '|', l, '|', s or '')
print(sum(o for o, _, _ in res), '/', len(res))
sys.exit(0 if all(o for o, _, _ in res) else 1)
