"""
Variants of Graph B + rigorous tests of the growth law, on all 57 known indices.

We probe four things:
  A. Graph B with a constant-rate fit -- how straight, really? (R^2)
  B. Reparametrize by the *prime clock*: rank vs log(pi(n)). The candidates ARE
     primes, so "which prime is it" may be the natural x-axis, not "which integer".
  C. Is the process truly MEMORYLESS? Normalized log-gaps vs Exponential(1) (KS test).
  D. Are consecutive gaps INDEPENDENT? Return map g_k vs g_{k+1} (correlation test).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

proven = [3,4,5,7,11,13,17,23,29,43,47,83,131,137,359,431,433,449,509,569,571,
          2971,4723,5387,9311,9677,14431,25561,30757,35999,37511,50833,81839,
          104911,130021,148091,201107]
prp = [397379,433781,590041,593689,604711,931517,1049897,1285607,1636007,1803059,
       1968721,2904353,3244369,3340367,4740217,6530879,7789819,10317107,10367321,11964299]
full = np.array(proven + prp, float)
logn = np.log(full)
rank = np.arange(1, len(full)+1)

# prime-counting pi(n) via a sieve up to the largest index
N = int(full[-1])
sieve = np.ones(N+1, bool); sieve[:2] = False
for i in range(2, int(N**0.5)+1):
    if sieve[i]: sieve[i*i::i] = False
pi = np.cumsum(sieve)                      # pi[n] = #primes <= n
pin = np.array([pi[int(n)] for n in full])

def r2(x, y):
    b, a = np.polyfit(x, y, 1)
    yhat = a + b*x
    return 1 - np.sum((y-yhat)**2)/np.sum((y-y.mean())**2), (a, b)

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Variants & stress-tests of Graph B  (57 known Fibonacci-prime indices)",
             fontweight="bold")

# --- A. integer clock ---
R2n, (an, bn) = r2(rank, logn)
ax[0,0].plot(rank, logn, "o", color="#2ca02c", ms=5)
ax[0,0].plot(rank, an + bn*rank, "--", color="gray")
ax[0,0].set_title(f"A · rank vs ln(n)   R²={R2n:.4f}   (rate μ={bn:.3f}/rank)")
ax[0,0].set_xlabel("rank"); ax[0,0].set_ylabel("ln(index n)")

# --- B. prime clock: rank vs ln(pi(n)) ---
R2p, (ap, bp) = r2(rank, np.log(pin))
ax[0,1].plot(rank, np.log(pin), "s", color="#1f77b4", ms=5)
ax[0,1].plot(rank, ap + bp*rank, "--", color="gray")
ax[0,1].set_title(f"B · rank vs ln(π(n))  [prime clock]   R²={R2p:.4f}")
ax[0,1].set_xlabel("rank"); ax[0,1].set_ylabel("ln(π(index))")
print(f"Straightness of Graph B:  integer clock R²={R2n:.4f}   prime clock R²={R2p:.4f}")
print(f"  -> the {'prime' if R2p>R2n else 'integer'} clock is (marginally) straighter")

# --- C. memoryless? normalized log-gaps vs Exponential(1) ---
g = np.diff(logn); g = g/g.mean()          # normalized log-gaps, mean 1
ks = stats.kstest(g, 'expon')
m = len(g); theo = -np.log(1 - (np.arange(1, m+1)-0.5)/m)   # expon quantiles
ax[1,0].plot(np.sort(theo), np.sort(g), "o", color="#9467bd", ms=5)
lim = max(theo.max(), g.max())
ax[1,0].plot([0,lim],[0,lim], "k--", lw=1)
ax[1,0].set_title(f"C · log-gap QQ vs Exponential(1)\nKS={ks.statistic:.3f}, p={ks.pvalue:.2f} "
                  f"(p>0.05 ⇒ can't reject memoryless)")
ax[1,0].set_xlabel("theoretical Exp(1) quantile"); ax[1,0].set_ylabel("observed normalized gap")
print(f"Memoryless test (KS vs Exponential): stat={ks.statistic:.3f}, p={ks.pvalue:.3f}")

# --- D. independence? return map g_k vs g_{k+1} ---
gk, gk1 = g[:-1], g[1:]
pr = stats.pearsonr(gk, gk1)
ax[1,1].plot(gk, gk1, "o", color="#d62728", ms=5)
ax[1,1].set_title(f"D · gap return map gₖ vs gₖ₊₁\nPearson r={pr.statistic:+.3f}, p={pr.pvalue:.2f} "
                  f"({'no' if pr.pvalue>0.05 else 'some'} correlation)")
ax[1,1].set_xlabel("gap k"); ax[1,1].set_ylabel("gap k+1")
print(f"Independence test (consecutive gaps): r={pr.statistic:+.3f}, p={pr.pvalue:.3f}")

plt.tight_layout(rect=[0,0,1,.95]); plt.savefig("fib_growth.png", dpi=130)
print("Wrote fib_growth.png")
