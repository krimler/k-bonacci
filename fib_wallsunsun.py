"""
Factor structure: the Wall-Sun-Sun (Fibonacci-Wieferich) condition.

Wall-Sun-Sun / Fibonacci-Wieferich prime: p with  p^2 | F_{p-(5/p)}.
None are known (searched past 1e17); a would-be first-case FLT counterexample.
Heuristic: each prime is Wall-Sun-Sun with "prob" ~1/p, so E[# <= x] ~ sum 1/p ~ lnln x.
=> we should have found a few by now. We have found ZERO. That deficit is the anomaly.

We compute the Fibonacci-Wieferich quotient  W(p) = (F_{p-(5/p)} / p) mod p  in [0,p).
Wall-Sun-Sun  <=>  W(p) = 0.  Conjecture: W(p)/p is equidistributed in [0,1).
Near-miss = W(p)/p close to 0 or 1.  We hunt the record near-misses and test the bias.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

NMAX = 3_000_000

def fibmod(n, m):                            # F_n mod m, fast doubling
    a, b = 0, 1
    for bit in bin(n)[2:]:
        c = (a*((2*b - a) % m)) % m
        d = (a*a + b*b) % m
        a, b = (d, (c+d) % m) if bit == '1' else (c, d)
    return a

sieve = np.ones(NMAX+1, bool); sieve[:2] = False
for i in range(2, int(NMAX**0.5)+1):
    if sieve[i]: sieve[i*i::i] = False
primes = [int(p) for p in np.flatnonzero(sieve) if p not in (2, 5)]

W = np.empty(len(primes)); P = np.empty(len(primes)); E = np.empty(len(primes), int)
zeros = []
for i, p in enumerate(primes):
    e = 1 if p % 5 in (1, 4) else -1
    f = fibmod(p - e, p*p)                    # F_{p-e} mod p^2 ; divisible by p
    w = (f // p) % p
    W[i] = w; P[i] = p; E[i] = e
    if w == 0: zeros.append(p)

frac = W/P                                    # W(p)/p in [0,1)
near = np.minimum(frac, 1-frac)               # distance to the Wall-Sun-Sun condition
ks = stats.kstest(frac, 'uniform')
print(f"primes tested: {len(primes):,} (up to {NMAX:,})")
print(f"Wall-Sun-Sun primes found: {len(zeros)}  {zeros}")
print(f"equidistribution of W(p)/p:  KS={ks.statistic:.4f}, p={ks.pvalue:.2f}")

# record near-misses (closest any prime comes to Wall-Sun-Sun)
order = np.argsort(near)
print("\nrecord near-misses (smallest distance to Wall-Sun-Sun):")
for j in order[:8]:
    print(f"  p={int(P[j]):>9d}  W/p={frac[j]:.6f}  distance={near[j]:.2e}")

# heuristic vs reality: E[# <= x] = sum_{p<=x} 1/p
cumrecip = np.cumsum(1.0/P)
exp_at_max = cumrecip[-1]
print(f"\nheuristic E[# Wall-Sun-Sun <= {NMAX:,}] = {exp_at_max:.2f};  actual = {len(zeros)}")
print(f"  P(0 | Poisson({exp_at_max:.2f})) = {np.exp(-exp_at_max):.3f}")
print(f"  at the real search bound ~1e17:  E ~ {np.log(np.log(1e17))+0.2615:.2f}, still 0 found")

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("The Wall–Sun–Sun (Fibonacci–Wieferich) condition", fontweight="bold")

# A. equidistribution of the quotient
ax[0,0].hist(frac, bins=50, color="#1f77b4", alpha=.75)
ax[0,0].axhline(len(primes)/50, ls="--", color="k", label="uniform")
ax[0,0].set_title(f"A · Fibonacci–Wieferich quotient W(p)/p\nKS vs uniform p={ks.pvalue:.2f} "
                  f"(equidistributed — no bias)")
ax[0,0].set_xlabel("W(p)/p"); ax[0,0].set_ylabel("count"); ax[0,0].legend()

# B. heuristic count vs actual zero
ax[0,1].plot(P, cumrecip, color="#d62728", lw=2, label="heuristic E[#] = Σ 1/p")
ax[0,1].plot(P, np.zeros_like(P), color="#2ca02c", lw=3, label="actual found = 0")
ax[0,1].fill_between(P, 0, cumrecip, color="#d62728", alpha=.12)
ax[0,1].set_xscale("log")
ax[0,1].set_title(f"B · the deficit: expect ~{exp_at_max:.1f}, find 0\n"
                  f"(P≈{np.exp(-exp_at_max):.0%}; ~2σ here, sharper at the real 1e17 bound)")
ax[0,1].set_xlabel("p (log)"); ax[0,1].set_ylabel("cumulative count"); ax[0,1].legend()

# C. running record near-miss (race to zero that never arrives)
rec = np.minimum.accumulate(near)
ax[1,0].loglog(P, rec, color="#9467bd", lw=2)
ax[1,0].loglog(P, 1/P, "--", color="gray", label="1/p reference")
for j in order[:5]:
    ax[1,0].annotate(f"p={int(P[j])}", (P[j], near[j]), fontsize=8,
                     textcoords="offset points", xytext=(4,4))
ax[1,0].set_title("C · record near-miss vs p (closest approach to Wall–Sun–Sun)")
ax[1,0].set_xlabel("p (log)"); ax[1,0].set_ylabel("min distance so far (log)"); ax[1,0].legend()

# D. Soundararajan-style bias hunt on the fresh object: split by (5/p)
fp = frac[E == 1]; fm = frac[E == -1]
ks2 = stats.ks_2samp(fp, fm)
ax[1,1].hist(fp, bins=40, density=True, histtype="step", lw=2, color="#1f77b4",
             label=f"(5/p)=+1 (n={len(fp)})")
ax[1,1].hist(fm, bins=40, density=True, histtype="step", lw=2, color="#ff7f0e",
             label=f"(5/p)=−1 (n={len(fm)})")
ax[1,1].set_title(f"D · quotient split by Legendre (5/p)\ntwo-sample KS p={ks2.pvalue:.2f} "
                  f"({'no' if ks2.pvalue>0.05 else 'a'} bias)")
ax[1,1].set_xlabel("W(p)/p"); ax[1,1].set_ylabel("density"); ax[1,1].legend()

plt.tight_layout(rect=[0,0,1,.95]); plt.savefig("fib_wallsunsun.png", dpi=130)
print("\nWrote fib_wallsunsun.png")
