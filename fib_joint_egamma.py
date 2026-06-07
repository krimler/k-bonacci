"""
Is the primality-boost constant e^gamma shared across prime families?

Pool four families that each share the heuristic
    P(prime at index p) ~ theta * ln p / (p * ln base),   count ~ (theta/ln base) ln x,
with ONE shared theta:
    Fibonacci  F_n     base phi    (A001605)
    Lucas      L_n     base phi    (A001606)
    Mersenne   2^p-1   base 2      (A000043)
    Wagstaff   (2^p+1)/3  base 2   (A000978)
All index lists are the real OEIS b-files (fetched this session).

Per family:  theta_hat = N / G,  G = sum_{cut<=p<=X} ln p/(p ln base)  (Mertens, exact head).
Pooled:      theta_hat = (sum N) / (sum G),  relative SE = 1/sqrt(sum N).
Then ask which famous constants near the answer the pooled CI can EXCLUDE.
"""
import numpy as np
import matplotlib.pyplot as plt

GAMMA = 0.5772156649; EG = np.exp(GAMMA)
E1 = -1.3325822757                          # sum_{p<=x} ln p/p = ln x + E1
PHI = (1+5**0.5)/2

def isprime(n):
    if n < 2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n % p == 0: return n == p
    d, r = n-1, 0
    while d % 2 == 0: d //= 2; r += 1
    for a in (2,3,5,7,11,13,17,19,23,29,31,37):
        x = pow(a, d, n)
        if x in (1, n-1): continue
        for _ in range(r-1):
            x = x*x % n
            if x == n-1: break
        else: return False
    return True

def head(cut):                               # exact sum_{p<cut} ln p / p
    s = np.ones(max(cut,3), bool); s[:2] = False
    for i in range(2, int(len(s)**0.5)+1):
        if s[i]: s[i*i::i] = False
    pr = np.flatnonzero(s)
    return float(np.sum(np.log(pr)/pr))

def load(fn):
    with open(fn) as f:
        return [int(x) for x in f.read().split()]

families = [
    ("Fibonacci", "oeis_001605.txt", PHI, "#1f77b4"),
    ("Lucas",     "oeis_001606.txt", PHI, "#2ca02c"),
    ("Mersenne",  "oeis_000043.txt", 2.0, "#ff7f0e"),
    ("Wagstaff",  "oeis_000978.txt", 2.0, "#d62728"),
]
CUT = 1000
print(f"target e^gamma = {EG:.4f}   (cutoff p>={CUT})\n")
print(f"{'family':10s}{'base':>6s}{'N':>5s}{'G':>8s}{'theta_hat':>11s}{'95% CI':>20s}")
rows = []; sumN = 0; sumG = 0.0
for name, fn, base, col in families:
    idxs = [p for p in load(fn) if p >= CUT and isprime(p)]
    X = max(idxs); N = len(idxs)
    G = ((np.log(X) + E1) - head(CUT)) / np.log(base)
    th = N/G; ci = 1.96*th/np.sqrt(N)
    rows.append((name, base, N, G, th, ci, col))
    sumN += N; sumG += G
    print(f"{name:10s}{base:6.3f}{N:5d}{G:8.2f}{th:11.3f}   [{th-ci:.3f}, {th+ci:.3f}]")

th_pool = sumN/sumG; se_pool = th_pool/np.sqrt(sumN); ci_pool = 1.96*se_pool
print(f"\nPOOLED ({sumN} primes across 4 families):  theta_hat = {th_pool:.4f}  "
      f"+- {ci_pool:.4f}   95% CI [{th_pool-ci_pool:.3f}, {th_pool+ci_pool:.3f}]")

consts = [("e^γ", EG), ("√π", np.sqrt(np.pi)), ("7/4", 1.75),
          ("π²/6", np.pi**2/6), ("2C₂ (twin)", 1.3203236),
          ("φ", PHI), ("2", 2.0)]
print(f"\nHow many σ is each famous constant from the pooled estimate (SE={se_pool:.3f})?")
for nm, c in consts:
    z = (th_pool - c)/se_pool
    print(f"  {nm:12s}={c:.4f}:  {z:+.2f}σ   {'(EXCLUDED >2σ)' if abs(z)>2 else '(consistent)'}")

# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6.2))
fig.suptitle("Is the primality boost constant universal? — joint fit over 4 prime families",
             fontweight="bold", y=0.97)
xs = np.arange(len(rows))
for x, (name, base, N, G, th, ci, col) in zip(xs, rows):
    ax.errorbar(x, th, yerr=ci, fmt="o", ms=10, capsize=7, lw=2, color=col)
    ax.annotate(f"{name}\nθ̂={th:.2f} (n={N})", (x, th), textcoords="offset points",
                xytext=(0, 14 if x % 2 == 0 else -28), ha="center", fontsize=8.5)
# pooled band
ax.axhspan(th_pool-ci_pool, th_pool+ci_pool, color="purple", alpha=.12)
ax.axhline(th_pool, color="purple", lw=2, label=f"pooled θ̂={th_pool:.3f} ± {ci_pool:.3f} (n={sumN})")
# candidate constants
for nm, c in [("e^γ", EG), ("√π", np.sqrt(np.pi)), ("π²/6", np.pi**2/6), ("2C₂", 1.3203236)]:
    ax.axhline(c, ls="--", lw=1.2, alpha=.8)
    ax.text(len(rows)-0.45, c, f" {nm}={c:.3f}", va="center", fontsize=9)
ax.set_xticks(xs); ax.set_xticklabels([r[0] for r in rows])
ax.set_ylabel("ML boost constant  θ̂"); ax.set_xlim(-0.6, len(rows)+0.4)
ax.set_title("each family fit independently (points) vs the shared pooled fit (purple band)",
             fontsize=10)
ax.legend(loc="lower left")
plt.tight_layout(rect=[0,0,1,.94]); plt.savefig("fib_joint_egamma.png", dpi=130)
print("\nWrote fib_joint_egamma.png")
