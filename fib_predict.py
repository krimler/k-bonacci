"""
Experiment: can we extrapolate Graph B to predict the NEXT Fibonacci-prime index?

The straight line in Graph B says: count of prime indices below x grows ~ linearly
in log x  <=>  the indices form a roughly constant-rate process in log n.
A constant-rate (Poisson) process is MEMORYLESS, so the gaps in log-space are ~iid
Exponential. That lets us put a predictive *distribution* on the next index --
which gives a search WINDOW, never an exact value.
"""
import numpy as np
import matplotlib.pyplot as plt

IDX = [3, 4, 5, 7, 11, 13, 17, 23, 29, 43, 47, 83, 131, 137, 359, 431, 433,
       449, 509, 569, 571, 2971, 4723, 5387, 9311, 9677, 14431, 25561, 30757,
       35999, 37511, 50833, 81839, 104911, 130021, 148091, 201107]
idx = np.array(IDX, float)
rank = np.arange(1, 38)

# --- Model the log-gaps between consecutive indices -------------------------
loggaps = np.diff(np.log(idx))          # 36 gaps
mu = loggaps.mean()                     # MLE rate^-1 for Exponential
last = IDX[-1]
print(f"mean log-gap = {mu:.4f}  (rate lambda = {1/mu:.3f} indices per unit log n)")

# Predictive quantiles for the next index = last * exp(g),  g ~ Exp(mean=mu)
def q(p): return last * np.exp(-mu * np.log(1 - p))   # inverse-CDF of Exponential
lo, med, hi = q(0.05), q(0.50), q(0.95)
print(f"\nNEXT index prediction (from the memoryless model):")
print(f"  median estimate : ~{med:,.0f}")
print(f"  90% window      : ~{lo:,.0f}  ..  ~{hi:,.0f}")
print(f"  (width spans a factor of {hi/lo:.1f}x -- that's the irreducible uncertainty)")

# --- How many candidate indices live in that window? (indices must be prime) -
N = int(hi) + 10
sieve = np.ones(N + 1, bool); sieve[:2] = False
for i in range(2, int(N**0.5) + 1):
    if sieve[i]: sieve[i*i::i] = False
cand = np.flatnonzero(sieve)
in_window = cand[(cand > last) & (cand <= hi)]
print(f"\nPrime indices to actually primality-test in the 90% window: {in_window.size}")
print(f"  first few candidates just past {last}: {list(in_window[:6])}")
print("  ...each requires a primality test on a number with tens of thousands of digits.")

# ---------------------------------------------------------------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.5))
fig.suptitle("Extrapolating Graph B: a search window, not a value", fontweight="bold")

# Left: Graph B extended with the predicted point + 90% band
axL.semilogy(rank, idx, "o-", color="#2ca02c", ms=5, label="37 known indices")
axL.errorbar([38], [med], yerr=[[med-lo], [hi-med]], fmt="s", color="#d62728",
             ms=9, capsize=6, lw=2, label="predicted 38th (median + 90%)")
axL.axhline(last, ls=":", color="gray", lw=1)
axL.set_xlabel("rank"); axL.set_ylabel("index n (log)")
axL.set_title("predicted next index = 201107 · exp(Exp-gap)")
axL.legend(loc="upper left", frameon=False); axL.grid(True, which="both", alpha=0.25)

# Right: are the log-gaps actually exponential? (justifies the model)
axR.hist(loggaps, bins=10, density=True, color="#9467bd", alpha=0.7,
         label="observed 36 log-gaps")
xs = np.linspace(0, loggaps.max(), 200)
axR.plot(xs, (1/mu)*np.exp(-xs/mu), "k--", lw=2,
         label=f"Exponential(mean={mu:.3f}) fit")
axR.set_xlabel("gap in log n between consecutive indices")
axR.set_ylabel("density"); axR.set_title("memoryless check: gaps look ~Exponential")
axR.legend(frameon=False)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("fib_predict.png", dpi=130)
print("\nWrote fib_predict.png")
