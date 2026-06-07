"""
Honest out-of-sample backtest of the memoryless (Exp log-gap) model, now that we
have 20 NEW probable-prime indices beyond F_201107 (up to F_11964299, Propper 2025).

Question: when the model saw only the first k indices and predicted a 90% window
for the (k+1)-th, how often did the TRUE next index actually land inside?
A well-calibrated 90% interval should contain the truth ~90% of the time.
"""
import numpy as np
import matplotlib.pyplot as plt

proven = [3,4,5,7,11,13,17,23,29,43,47,83,131,137,359,431,433,449,509,569,571,
          2971,4723,5387,9311,9677,14431,25561,30757,35999,37511,50833,81839,
          104911,130021,148091,201107]
prp = [397379,433781,590041,593689,604711,931517,1049897,1285607,1636007,1803059,
       1968721,2904353,3244369,3340367,4740217,6530879,7789819,10317107,10367321,11964299]
full = np.array(proven + prp, float)           # 57 indices, ascending
logn = np.log(full)
rank = np.arange(1, len(full) + 1)
print(f"Total known indices now: {len(full)}  (37 proven + {len(prp)} probable)")

# --- one-step-ahead backtest -------------------------------------------------
# at each k, fit mean log-gap on indices 1..k, predict 90% window for index k+1.
def q(last_log, mu, p): return np.exp(last_log - mu*np.log(1-p))  # Exp inverse-CDF
START = 10
inside, lows, highs, actual, meds = [], [], [], [], []
for k in range(START, len(full)-1):
    mu = (logn[k-1] - logn[0]) / (k-1)         # mean log-gap over first k
    lo, md, hi = q(logn[k-1], mu, .05), q(logn[k-1], mu, .50), q(logn[k-1], mu, .95)
    a = full[k]                                # true next index
    inside.append(lo <= a <= hi)
    lows.append(lo); highs.append(hi); meds.append(md); actual.append(a)
inside = np.array(inside)
cov = 100*inside.mean()
print(f"One-step-ahead 90% interval coverage: {cov:.0f}%  "
      f"({inside.sum()}/{len(inside)} landed inside) -- target 90%")

# the specific prediction from the previous step (proven-only -> next index):
mu37 = (logn[36]-logn[0])/36
print(f"\nProven-only model predicted next index: median ~{q(logn[36],mu37,.5):,.0f}, "
      f"90% [{q(logn[36],mu37,.05):,.0f}, {q(logn[36],mu37,.95):,.0f}]")
print(f"ACTUAL next index (1st PRP past 201107): {prp[0]:,}  -> "
      f"{'INSIDE the 90% window' if q(logn[36],mu37,.05)<=prp[0]<=q(logn[36],mu37,.95) else 'OUTSIDE'}")

# did the growth RATE stay constant once we add the 20 new points?
mu_all = (logn[-1]-logn[0])/(len(full)-1)
print(f"\nMean log-gap: proven-only={mu37:.4f}  vs  full 57={mu_all:.4f}  "
      f"(rate {'rose' if mu_all<mu37 else 'fell'} -> indices slightly {'denser' if mu_all<mu37 else 'sparser'} than predicted)")

# ---------------------------------------------------------------------------
idx = np.arange(START, len(full)-1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
fig.suptitle("Backtesting the memoryless model on 20 new out-of-sample indices",
             fontweight="bold")

# Left: actual next index vs predicted 90% band, over the backtest
a1.fill_between(idx+1, lows, highs, color="#9467bd", alpha=.25, label="predicted 90% window")
a1.plot(idx+1, meds, "--", color="#9467bd", lw=1, label="predicted median")
ok = inside; a1.scatter((idx+1)[ok], np.array(actual)[ok], c="#2ca02c", s=28, zorder=3, label="actual (inside)")
a1.scatter((idx+1)[~ok], np.array(actual)[~ok], c="#d62728", s=40, marker="X", zorder=3, label="actual (outside)")
a1.axvline(38, ls=":", color="k", lw=1); a1.text(38.3, full[-1]*0.5, "first PRP\n(rank 38)", fontsize=8)
a1.set_yscale("log"); a1.set_xlabel("rank being predicted"); a1.set_ylabel("index n (log)")
a1.set_title(f"one-step-ahead 90% coverage = {cov:.0f}%"); a1.legend(fontsize=8, frameon=False, loc="upper left")

# Right: full Graph B extended, proven vs PRP, with the constant-rate line
a2.semilogy(rank[:37], full[:37], "o-", color="#2ca02c", ms=4, label="37 proven")
a2.semilogy(rank[37:], full[37:], "s-", color="#1f77b4", ms=4, label="20 probable (new)")
a2.semilogy(rank, np.exp(logn[0] + mu_all*(rank-1)), "--", color="gray",
            label=f"constant-rate fit (μ={mu_all:.3f})")
a2.set_xlabel("rank"); a2.set_ylabel("index n (log)")
a2.set_title("Graph B extended to F_11964299 — still ~straight")
a2.legend(fontsize=9, frameon=False, loc="upper left"); a2.grid(True, which="both", alpha=.25)

plt.tight_layout(rect=[0,0,1,.94]); plt.savefig("fib_backtest.png", dpi=130)
print("\nWrote fib_backtest.png")
