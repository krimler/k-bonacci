"""
Signal vs noise: did the residue leans survive as the list grew from 37 -> 57?

A real bias keeps pace with the data; noise regresses inside the binomial band.
For a class with null probability 1/2, after k indices the count is Binomial(k,1/2):
mean k/2, sd (1/2)sqrt(k). We plot (observed count - k/2) with +-2sd = +-sqrt(k) bands.
  - mod 4: count of p ≡ 3 (mod 4)   [Chebyshev-race direction]
  - mod 5: count of (5/p)=+1, i.e. p ≡ ±1 (mod 5)   [Fibonacci-natural split]
We also draw the AMBIENT prime bias (fraction among all primes < 12M) -- if the index
lean were "inherited Chebyshev", it would track that line, not 1/2.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

proven = [3,4,5,7,11,13,17,23,29,43,47,83,131,137,359,431,433,449,509,569,571,
          2971,4723,5387,9311,9677,14431,25561,30757,35999,37511,50833,81839,
          104911,130021,148091,201107]
prp = [397379,433781,590041,593689,604711,931517,1049897,1285607,1636007,1803059,
       1968721,2904353,3244369,3340367,4740217,6530879,7789819,10317107,10367321,11964299]
idx = proven + prp

# ambient prime residue fractions up to the largest index (the "real" Chebyshev size)
N = idx[-1]
sieve = np.ones(N+1, bool); sieve[:2] = False
for i in range(2, int(N**0.5)+1):
    if sieve[i]: sieve[i*i::i] = False
primes = np.flatnonzero(sieve)
amb4 = np.mean(primes % 4 == 3)                      # ambient fraction ≡3 mod4
amb5 = np.mean(np.isin(primes % 5, [1, 4]))          # ambient fraction (5/p)=+1
print(f"Ambient prime fractions up to {N:,}:  P(≡3 mod4)={amb4:.5f}   P((5/p)=+1)={amb5:.5f}")

def running(vals, hit, drop):
    seq = [hit(x) for x in vals if x not in drop]
    k = np.arange(1, len(seq)+1)
    cum = np.cumsum(seq)
    return k, cum - k/2                              # deviation from the 1/2 null

k4, dev4 = running(idx, lambda x: x % 4 == 3, drop={4})
k5, dev5 = running(idx, lambda x: x % 5 in (1, 4), drop={4, 5})

# final significance
def z_p(dev, k):
    z = dev[-1] / (0.5*np.sqrt(k[-1])); return z, 2*(1-stats.norm.cdf(abs(z)))
z4, p4 = z_p(dev4, k4); z5, p5 = z_p(dev5, k5)
print(f"mod4 final: count≡3 is {int(dev4[-1]+k4[-1]/2)}/{k4[-1]}  -> z={z4:+.2f}, p={p4:.2f}")
print(f"mod5 final: count(5/p)=+1 is {int(dev5[-1]+k5[-1]/2)}/{k5[-1]} -> z={z5:+.2f}, p={p5:.2f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
fig.suptitle("Did the residue leans survive list growth? (running imbalance vs binomial noise band)",
             fontweight="bold")
for ax, (k, dev, amb, lbl, zz, pp) in zip(
        (a1, a2),
        [(k4, dev4, amb4, "p ≡ 3 (mod 4)", z4, p4),
         (k5, dev5, amb5, "(5/p)=+1  [p ≡ ±1 mod 5]", z5, p5)]):
    band = np.sqrt(k)                                # ±2σ
    ax.fill_between(k, -band, band, color="gray", alpha=.18, label="±2σ noise band")
    ax.fill_between(k, -band/2, band/2, color="gray", alpha=.18, label="±1σ")
    ax.plot(k, dev, "o-", color="#d62728", ms=3, label="observed imbalance")
    ax.plot(k, (amb-0.5)*k, "--", color="#1f77b4", lw=1.5,
            label=f"ambient prime bias ({amb:.4f})")
    ax.axhline(0, color="k", lw=.8)
    ax.axvline(37, ls=":", color="green"); ax.text(37.3, ax.get_ylim()[1]*.7, "37 proven\n→ +20 PRP", fontsize=8, color="green")
    ax.set_title(f"{lbl}\nfinal z={zz:+.2f}, p={pp:.2f}  "
                 f"({'NOISE' if pp>0.05 else 'signal'})")
    ax.set_xlabel("# indices included"); ax.set_ylabel("count − k/2  (excess)")
    ax.legend(fontsize=7, loc="upper left")
plt.tight_layout(rect=[0,0,1,.93]); plt.savefig("fib_evolution.png", dpi=130)
print("Wrote fib_evolution.png")
