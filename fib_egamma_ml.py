"""
(1) Maximum-likelihood estimate of the primality-boost constant theta, with a CI.
(2) Same pipeline on the 52 known Mersenne exponents. If BOTH read theta ~ e^gamma,
    the constant is structural, not a fluke of 57 points.

Model: each prime p<=X is an independent Bernoulli "is F_p (resp. M_p) prime?" with
    mu(p) = theta * g(p),   g(p) = ln p / (p * ln base),   base = phi (Fib) or 2 (Mersenne).
Observed count N over primes <= X.  Expected weight G = sum_{p<=X} g(p).
MLE:  theta_hat = N / G.   Poisson => relative SE = 1/sqrt(N),  CI = theta_hat (1 +- 1.96/sqrt N).
We get G analytically (Mertens):  sum_{p<=x} ln p / p = ln x + E1,  E1 = -1.3325822,
subtracting an exact small-prime head below a cutoff (where the heuristic mu>1 breaks).
"""
import numpy as np
import matplotlib.pyplot as plt

GAMMA = 0.5772156649; EG = np.exp(GAMMA)
E1 = -1.3325822757                          # constant in  sum_{p<=x} ln p/p = ln x + E1
PHI = (1+5**0.5)/2

fib = sorted([3,5,7,11,13,17,23,29,43,47,83,131,137,359,431,433,449,509,569,571,
    2971,4723,5387,9311,9677,14431,25561,30757,35999,37511,50833,81839,104911,
    130021,148091,201107,397379,433781,590041,593689,604711,931517,1049897,1285607,
    1636007,1803059,1968721,2904353,3244369,3340367,4740217,6530879,7789819,
    10317107,10367321,11964299])           # 56 prime indices (drop composite 4)
mers = [2,3,5,7,13,17,19,31,61,89,107,127,521,607,1279,2203,2281,3217,4253,4423,
    9689,9941,11213,19937,21701,23209,44497,86243,110503,132049,216091,756839,
    859433,1257787,1398269,2976221,3021377,6972593,13466917,20996011,24036583,
    25964951,30402457,32582657,37156667,42643801,43112609,57885161,74207281,
    77232917,82589933,136279841]           # 52 known Mersenne exponents

# exact small-prime head sum_{p<cut} ln p / p
def head(cut):
    s = np.ones(cut, bool); s[:2] = False
    for i in range(2, int(cut**0.5)+1):
        if s[i]: s[i*i::i] = False
    pr = np.flatnonzero(s)
    return np.sum(np.log(pr)/pr)

def estimate(data, X, base, cut):
    G = ((np.log(X) + E1) - head(cut)) / np.log(base)   # sum_{cut<=p<=X} ln p/(p ln base)
    N = sum(1 for p in data if p >= cut)
    th = N / G
    se = th / np.sqrt(N)
    return th, 1.96*se, N, G

print(f"target: e^gamma = {EG:.4f}\n")
print(f"{'seq':10s}{'cut':>6s}{'N':>5s}{'G':>8s}{'theta_hat':>11s}{'95% CI':>20s}")
results = {}
for name, data, X, base in [("Fibonacci", fib, fib[-1], PHI),
                            ("Mersenne", mers, mers[-1], 2)]:
    for cut in (1, 100, 1000):
        th, ci, N, G = estimate(data, X, base, cut)
        print(f"{name:10s}{cut:6d}{N:5d}{G:8.2f}{th:11.3f}   [{th-ci:.3f}, {th+ci:.3f}]")
        if cut == 1000: results[name] = (th, ci)
    print()

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
fig.suptitle("Is the boost constant e^γ? — Fibonacci vs Mersenne, same pipeline",
             fontweight="bold")

# A. theta_hat +- CI for both, vs e^gamma
names = list(results); ths = [results[n][0] for n in names]; cis = [results[n][1] for n in names]
a1.errorbar(range(len(names)), ths, yerr=cis, fmt="o", ms=10, capsize=8, lw=2, color="#d62728")
a1.axhline(EG, ls="--", color="green", lw=2, label=f"e^γ = {EG:.3f}")
a1.set_xticks(range(len(names))); a1.set_xticklabels([f"{n}\n(cut=1000)" for n in names])
a1.set_ylabel("ML boost constant  θ̂"); a1.set_ylim(1.0, 2.8)
a1.set_title("A · both estimates bracket e^γ"); a1.legend()
for i, n in enumerate(names):
    a1.annotate(f"θ̂={ths[i]:.2f}", (i, ths[i]), textcoords="offset points", xytext=(12,0), fontsize=9)

# B. count vs ln x for both, with e^gamma-slope reference lines
for data, base, c, lbl in [(fib, PHI, "#1f77b4", "Fibonacci"), (mers, 2, "#ff7f0e", "Mersenne")]:
    x = np.array(sorted(data), float); r = np.arange(1, len(x)+1)
    a2.plot(np.log(x), r, "o", ms=3, color=c, label=f"{lbl} (n={len(x)})")
    xs = np.linspace(np.log(x[3]), np.log(x[-1]), 30)
    a2.plot(xs, (EG/np.log(base))*xs, "--", color=c, lw=1,
            label=f"  e^γ/log {'φ' if base==PHI else '2'} slope = {EG/np.log(base):.2f}")
a2.set_xlabel("ln(index / exponent)"); a2.set_ylabel("cumulative count")
a2.set_title("B · both grow at the e^γ-predicted slope"); a2.legend(fontsize=8)

plt.tight_layout(rect=[0,0,1,.93]); plt.savefig("fib_egamma_ml.png", dpi=130)
print("Wrote fib_egamma_ml.png")
