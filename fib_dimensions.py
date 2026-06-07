"""
New dimensions for the indices p: rank of apparition z(p), cofactor, 2-adic depth,
and the short-range structure where a Soundararajan-style effect could even exist.

For a prime p != 5:  z(p) = smallest m with p | F_m  divides  M = p - (5/p),
  where (5/p)=+1 if p≡±1 mod5 (so z(p)|p-1) and -1 if p≡±2 mod5 (so z(p)|p+1).
  cofactor beta(p) = M / z(p)  measures how "maximal" the Fibonacci period of p is.
2-adic: v2(p-1), v2(p+1); exactly one of p±1 is divisible by 4, with geometric depth.

KEY POINT on Soundararajan: LO-S bias is a SHORT-RANGE effect among consecutive
*primes* (gap ~ log p). Our consecutive *positions* grow geometrically (gap ~ n_k),
so they are maximally LONG-RANGE -> the k-tuple correlation that creates LO-S bias
simply has nothing to act on. Panel D shows the handful of position-pairs that are
actually close (twin-prime positions) -- the ONLY place the effect could bite.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

proven = [3,4,5,7,11,13,17,23,29,43,47,83,131,137,359,431,433,449,509,569,571,
          2971,4723,5387,9311,9677,14431,25561,30757,35999,37511,50833,81839,
          104911,130021,148091,201107]
prp = [397379,433781,590041,593689,604711,931517,1049897,1285607,1636007,1803059,
       1968721,2904353,3244369,3340367,4740217,6530879,7789819,10317107,10367321,11964299]
idx = sorted(proven + prp)

def fibmod(n, m):
    def fd(n):
        if n == 0: return (0, 1)
        a, b = fd(n >> 1); c = (a*((2*b - a) % m)) % m; d = (a*a + b*b) % m
        return (d, (c+d) % m) if (n & 1) else (c, d)
    return fd(n)[0]

def factor(m):
    f = {}; d = 2
    while d*d <= m:
        while m % d == 0: f[d] = f.get(d, 0)+1; m //= d
        d += 1
    if m > 1: f[m] = f.get(m, 0)+1
    return f

def divisors(m):
    ds = [1]
    for pr, e in factor(m).items():
        ds = [d*pr**k for d in ds for k in range(e+1)]
    return sorted(ds)

def v2(x):
    v = 0
    while x % 2 == 0: x //= 2; v += 1
    return v

rows = []  # (p, z, beta, e2)
for p in idx:
    if p == 4:        # composite index, not a prime apparition
        continue
    if p == 5:
        z, M = 5, 5
    else:
        leg = 1 if p % 5 in (1, 4) else -1
        M = p - leg
        z = next(d for d in divisors(M) if fibmod(d, p) == 0)
    beta = M // z
    e2 = max(v2(p-1), v2(p+1))
    rows.append((p, z, beta, e2))

P = np.array([r[0] for r in rows]); Z = np.array([r[1] for r in rows])
Bta = np.array([r[2] for r in rows]); E2 = np.array([r[3] for r in rows])
Mv = P - np.where(np.isin(P % 5, [1, 4]), 1, -1)
print(f"cofactor beta=1 (maximal period): {(Bta==1).sum()}/{len(Bta)}; "
      f"beta distribution head: {dict(zip(*np.unique(Bta, return_counts=True)))}")

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("New dimensions of the indices: rank of apparition, cofactor, 2-adic, and short range",
             fontweight="bold")

# A. z(p) vs M=p-(5/p), log-log, with cofactor lines beta=1,2,3
ax[0,0].loglog(Mv, Z, "o", color="#2ca02c", ms=5)
xs = np.array([Mv.min(), Mv.max()])
for b, st in [(1,"-"),(2,"--"),(3,":")]:
    ax[0,0].loglog(xs, xs/b, st, color="gray", lw=1, label=f"β={b} (z=M/{b})")
ax[0,0].set_xlabel("M = p − (5/p)"); ax[0,0].set_ylabel("z(p) = rank of apparition")
ax[0,0].set_title("A · rank of apparition vs its max"); ax[0,0].legend(fontsize=8)

# B. cofactor beta histogram
vals, cnts = np.unique(Bta, return_counts=True)
ax[0,1].bar(range(len(vals)), cnts, color="#9467bd")
ax[0,1].set_xticks(range(len(vals))); ax[0,1].set_xticklabels(vals)
ax[0,1].set_title(f"B · cofactor β = M/z(p)   ({(Bta==1).sum()} have β=1, max period)")
ax[0,1].set_xlabel("cofactor β"); ax[0,1].set_ylabel("# indices")

# C. 2-adic depth of the even neighbour vs geometric(1/2) null
de, dc = np.unique(E2, return_counts=True)
nullp = 0.5**(de-1)                       # P(e2=k)= (1/2)^{k-1}, k>=2 -> normalize
nullp = nullp/nullp.sum()*len(E2)
chi = stats.chisquare(dc, nullp*dc.sum()/nullp.sum())
ax[1,0].bar(de-0.18, dc, 0.36, color="#ff7f0e", label="observed")
ax[1,0].bar(de+0.18, nullp, 0.36, color="gray", alpha=.6, label="geometric null")
ax[1,0].set_title(f"C · 2-adic depth max(v₂(p−1),v₂(p+1))\nχ²={chi.statistic:.2f}, p={chi.pvalue:.2f}")
ax[1,0].set_xlabel("2-adic depth"); ax[1,0].set_ylabel("# indices"); ax[1,0].legend(fontsize=8)
print(f"C. 2-adic depth: {dict(zip(de,dc))}  chi2={chi.statistic:.2f} p={chi.pvalue:.3f}")

# D. consecutive-POSITION integer gaps; flag the close (twin) pairs
allp = sorted(proven + prp)
g = np.diff(allp); mid = np.arange(1, len(allp))
ax[1,1].semilogy(mid, g, "o-", color="#1f77b4", ms=3)
close = g <= 10
ax[1,1].scatter(mid[close], g[close], color="#d62728", s=60, zorder=5,
                label=f"gap ≤ 10 ({close.sum()} pairs)")
twins = [(allp[i], allp[i+1]) for i in range(len(allp)-1) if g[i] == 2]
ax[1,1].set_title(f"D · gaps between consecutive POSITIONS\n"
                  f"twin-prime positions (gap 2): {twins}")
ax[1,1].set_xlabel("position-pair index"); ax[1,1].set_ylabel("n(k+1) − n(k)  (log)")
ax[1,1].legend(fontsize=8, loc="lower right")
print(f"D. twin-prime POSITION pairs (only place LO-S could act): {twins}")
print(f"   of {len(g)} consecutive-position pairs, only {close.sum()} have gap ≤ 10; "
      f"median gap = {np.median(g):,.0f}")

plt.tight_layout(rect=[0,0,1,.95]); plt.savefig("fib_dimensions.png", dpi=130)
print("Wrote fib_dimensions.png")
