"""
Test whether the Fibonacci-prime-index set is distinguishable from its own random
model in any statistic. Null model = inhomogeneous Bernoulli over primes,
  P(p selected) = mu(p) = theta * ln p / (p ln phi),   theta set so E[count] = observed.
Simulate 3000 fake index-sets, compute a battery of statistics on each, and locate the
observed data's percentile. Values in the bulk (5-95%) indicate no structure beyond
the density law; values in the tails would indicate structure.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(12345)
LP = np.log((1+5**0.5)/2)

real = [3,5,7,11,13,17,23,29,43,47,83,131,137,359,431,433,449,509,569,571,2971,4723,
    5387,9311,9677,14431,25561,30757,35999,37511,50833,81839,104911,130021,148091,
    201107,397379,433781,590041,593689,604711,931517,1049897,1285607,1636007,1803059,
    1968721,2904353,3244369,3340367,4740217,6530879,7789819,10317107,10367321,11964299]

N = real[-1]
sieve = np.ones(N+1, bool); sieve[:2] = False
for i in range(2, int(N**0.5)+1):
    if sieve[i]: sieve[i*i::i] = False
pi = np.cumsum(sieve)
primes = np.flatnonzero(sieve)
lp = np.log(primes.astype(float))
g = lp/(primes*LP)
theta = len(real)/g.sum()
mu = np.minimum(theta*g, 0.98)              # cap so small-p prob stays a probability
print(f"theta (E[count]=observed) = {theta:.3f};  E[count]={mu.sum():.1f}")

def op(n):
    d = 0
    while 2 <= n <= N and sieve[n]:
        d += 1; n = int(pi[n])
    return d

def stat_block(S):                          # S = sorted array of selected primes
    S = np.sort(S.astype(float)); lg = np.diff(np.log(S))
    gn = lg/lg.mean()
    r4 = S[S > 2] % 4; c4 = ((r4==1).sum(), (r4==3).sum())
    r5 = S[(S % 5) != 0] % 5
    c5 = [ (r5==r).sum() for r in (1,2,3,4) ]
    ops = np.array([op(int(x)) for x in S])
    lead = np.array([int(str(int(x))[0]) for x in S])
    benf = np.log10(1+1/np.arange(1,10))*len(S)
    obL = np.array([(lead==d).sum() for d in range(1,10)])
    return {
        "log-gap KS vs Exp":   stats.kstest(gn, 'expon').statistic,
        "log-gap autocorr":    np.corrcoef(lg[:-1], lg[1:])[0,1],
        "log-gap CV":          lg.std()/lg.mean(),
        "max log-gap":         lg.max(),
        "residue χ² mod 4":    (c4[0]-len(r4)/2)**2/(len(r4)/2)*2,
        "residue χ² mod 5":    sum((c-len(r5)/4)**2/(len(r5)/4) for c in c5),
        "mean order-of-prime": ops.mean(),
        "# super-primes":      int((ops>=2).sum()),
        "Benford χ²":          float(np.sum((obL-benf)**2/benf)),
    }

R = stat_block(np.array(real))
keys = list(R)
sims = {k: [] for k in keys}
for _ in range(3000):
    S = primes[rng.random(len(primes)) < mu]
    if len(S) < 8: continue
    b = stat_block(S)
    for k in keys: sims[k].append(b[k])

print(f"\n{'statistic':22s}{'real':>10s}{'percentile':>12s}")
pcts = {}
for k in keys:
    arr = np.array(sims[k]); p = 100*(arr < R[k]).mean(); pcts[k] = p
    flag = "  <-- TAIL" if (p < 5 or p > 95) else ""
    print(f"{k:22s}{R[k]:10.3f}{p:11.1f}%{flag}")

fig, axes = plt.subplots(3, 3, figsize=(13, 10))
fig.suptitle("Index set vs. its e^γ random model (observed = red line)", fontweight="bold")
for ax, k in zip(axes.ravel(), keys):
    arr = np.array(sims[k])
    ax.hist(arr, bins=40, color="gray", alpha=.6)
    ax.axvline(R[k], color="#d62728", lw=2.5)
    tail = pcts[k] < 5 or pcts[k] > 95
    ax.set_title(f"{k}\nreal at {pcts[k]:.0f}%ile" + ("  ⚠TAIL" if tail else ""),
                 fontsize=9.5, color="#d62728" if tail else "black")
    ax.set_yticks([])
plt.tight_layout(rect=[0,0,1,.95]); plt.savefig("fib_nulltest.png", dpi=130)
n_tail = sum(1 for k in keys if pcts[k]<5 or pcts[k]>95)
print(f"\nStatistics in the tails (real distinguishable from random): {n_tail} of {len(keys)}")
print("Wrote fib_nulltest.png")
