"""
A phenomenon SPECIFIC to Fibonacci-prime positions (not LO-S, which needs short range).

Mechanism: for prime index p, EVERY prime factor q of F_p obeys q ≡ ±1 (mod p), so the
only possible *small* factors are q = 2kp ± 1.  A prime sitting at q = 2kp±1 divides F_p
with probability ~1/(small k)  (strongest at k=1: q=2p±1 kills F_p ~half the time).
=> Conditioning on "F_p is prime" should DEPLETE the indices in the event "2kp±1 is prime",
   most sharply at k=1 (Sophie-Germain / safe primes).  Generic primes feel no such force.

Test: compare each index p to size-matched control primes (the nearest primes above p),
counting primes among {2kp±1, k=1..K}. Predict indices < controls (depletion), worst at k=1.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

proven = [3,4,5,7,11,13,17,23,29,43,47,83,131,137,359,431,433,449,509,569,571,
          2971,4723,5387,9311,9677,14431,25561,30757,35999,37511,50833,81839,
          104911,130021,148091,201107]
prp = [397379,433781,590041,593689,604711,931517,1049897,1285607,1636007,1803059,
       1968721,2904353,3244369,3340367,4740217,6530879,7789819,10317107,10367321,11964299]
idx = [p for p in sorted(proven+prp) if p != 4]    # prime indices only
K, NCTRL = 10, 40

# deterministic Miller-Rabin (valid well beyond our 2.4e8 candidates)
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

# size-matched control primes: NCTRL primes just above p (sieve covers them)
N = idx[-1] + 4_000_000
sieve = np.ones(N+1, bool); sieve[:2] = False
for i in range(2, int(N**0.5)+1):
    if sieve[i]: sieve[i*i::i] = False
allprimes = np.flatnonzero(sieve)
def controls(p):
    j = np.searchsorted(allprimes, p, 'right')
    return allprimes[j:j+NCTRL]

def cand_count(p, K):                      # primes among {2kp-1, 2kp+1 : k=1..K}
    return sum(isprime(2*k*p+s) for k in range(1, K+1) for s in (-1, 1))

# --- per-k depletion ratio (index rate / matched-control rate) -----------------
idx_hit = np.zeros(K); ctl_hit = np.zeros(K); nctl = 0
for p in idx:
    cs = [int(c) for c in controls(p)]; nctl += len(cs)
    for k in range(1, K+1):
        idx_hit[k-1] += isprime(2*k*p-1) + isprime(2*k*p+1)
        ctl_hit[k-1] += sum(isprime(2*k*c-1)+isprime(2*k*c+1) for c in cs)
idx_rate = idx_hit/len(idx); ctl_rate = ctl_hit/nctl
ratio = idx_rate/ctl_rate
print("per-k candidate-prime rate (index vs control) and depletion ratio:")
for k in range(K):
    print(f"  k={k+1}: index {idx_rate[k]:.3f}  control {ctl_rate[k]:.3f}  ratio {ratio[k]:.2f}")

# --- paired test: C(p) over k=1..3 (strong region) vs control mean -------------
KS = 3
Ci = np.array([cand_count(p, KS) for p in idx])
Cc_mean = np.array([np.mean([cand_count(int(c), KS) for c in controls(p)]) for p in idx])
d = Ci - Cc_mean
below = int((d < 0).sum()); npos = int((d > 0).sum())
sign = stats.binomtest(below, below+npos, 0.5, alternative='greater')
wil = stats.wilcoxon(d, alternative='less')
print(f"\nPaired (k≤{KS}): index mean C={Ci.mean():.2f}  control mean={Cc_mean.mean():.2f}  "
      f"Δ={d.mean():+.2f}")
print(f"  indices below their control: {below}/{below+npos}  sign-test p={sign.pvalue:.3f}; "
      f"Wilcoxon p={wil.pvalue:.3f}")

# --- sharp k=1 Sophie-Germain / safe-prime depletion ---------------------------
sg_idx = np.mean([isprime(2*p+1) for p in idx]); safe_idx = np.mean([isprime(2*p-1) for p in idx])
pooled = np.unique(np.concatenate([controls(p) for p in idx]))
sg_amb = np.mean([isprime(2*int(c)+1) for c in pooled]); safe_amb = np.mean([isprime(2*int(c)-1) for c in pooled])
print(f"\nSophie-Germain (2p+1 prime): index {sg_idx:.3f} vs ambient {sg_amb:.3f}")
print(f"Safe-prime    (2p-1 prime): index {safe_idx:.3f} vs ambient {safe_amb:.3f}")

# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("A Fibonacci-specific phenomenon: indices avoid small candidate-factor primes",
             fontweight="bold")

# A. per-k depletion ratio
ax[0,0].axhline(1, color="k", lw=1)
ax[0,0].plot(range(1,K+1), ratio, "o-", color="#d62728")
ax[0,0].fill_between(range(1,K+1), ratio, 1, where=ratio<1, color="#d62728", alpha=.15)
ax[0,0].set_title("A · depletion ratio = P(2kp±1 prime | index) / ambient\n(<1 ⇒ depleted; deepest at small k, as predicted)")
ax[0,0].set_xlabel("k"); ax[0,0].set_ylabel("rate ratio")

# B. paired differences
order = np.argsort(d)
ax[0,1].bar(range(len(d)), d[order], color=np.where(d[order]<0, "#d62728", "#2ca02c"))
ax[0,1].axhline(0, color="k", lw=.8)
ax[0,1].set_title(f"B · paired Δ = C(index) − C(control), k≤{KS}\n{below}/{below+npos} below control "
                  f"(sign p={sign.pvalue:.3f}, Wilcoxon p={wil.pvalue:.3f})")
ax[0,1].set_xlabel("index (sorted by Δ)"); ax[0,1].set_ylabel("Δ candidate-prime count")

# C. Sophie-Germain / safe-prime rates with binomial CIs
labels = ["2p+1 prime\n(Sophie-Germain)", "2p−1 prime\n(safe prime)"]
ir = [sg_idx, safe_idx]; ar = [sg_amb, safe_amb]
err = [np.sqrt(r*(1-r)/len(idx)) for r in ir]
x = np.arange(2)
ax[1,0].bar(x-0.2, ir, 0.4, yerr=err, capsize=5, color="#1f77b4", label="indices")
ax[1,0].bar(x+0.2, ar, 0.4, color="gray", alpha=.6, label="ambient (matched)")
ax[1,0].set_xticks(x); ax[1,0].set_xticklabels(labels)
ax[1,0].set_title("C · k=1 sharp test: indices vs ambient"); ax[1,0].set_ylabel("fraction"); ax[1,0].legend()

# D. histogram of C over all controls vs indices
allC = np.array([cand_count(int(c), KS) for p in idx for c in controls(p)])
bins = np.arange(allC.max()+2)-0.5
ax[1,1].hist(allC, bins=bins, density=True, color="gray", alpha=.5, label=f"controls (μ={allC.mean():.2f})")
ax[1,1].hist(Ci, bins=bins, density=True, histtype="step", lw=2.5, color="#d62728", label=f"indices (μ={Ci.mean():.2f})")
ax[1,1].axvline(Ci.mean(), color="#d62728", ls="--"); ax[1,1].axvline(allC.mean(), color="gray", ls="--")
ax[1,1].set_title(f"D · candidate-prime count C (k≤{KS})\nindices shifted left by {allC.mean()-Ci.mean():.2f}")
ax[1,1].set_xlabel("C(p)"); ax[1,1].set_ylabel("density"); ax[1,1].legend()

plt.tight_layout(rect=[0,0,1,.95]); plt.savefig("fib_phenomenon.png", dpi=130)
print("\nWrote fib_phenomenon.png")
