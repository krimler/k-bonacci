"""
The 57 positions are (almost all) primes, so each is the pi(p)-th prime.
Is THAT index prime too? And its index? Iterate p -> pi(p) -> pi(pi(p)) -> ...
This is the "order of primeness" (OEIS A078442): op(n)=0 if n composite, else 1+op(pi(n)).
op>=2 = super-prime (prime-indexed prime), op>=3 = super-super-prime, ...

Question: are Fibonacci-prime indices DEEPER in this prime tower than generic primes?
(Our earlier hint: rank vs ln(pi(n)) was straighter than rank vs ln(n).)
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

proven = [3,4,5,7,11,13,17,23,29,43,47,83,131,137,359,431,433,449,509,569,571,
          2971,4723,5387,9311,9677,14431,25561,30757,35999,37511,50833,81839,
          104911,130021,148091,201107]
prp = [397379,433781,590041,593689,604711,931517,1049897,1285607,1636007,1803059,
       1968721,2904353,3244369,3340367,4740217,6530879,7789819,10317107,10367321,11964299]
idx = sorted(proven+prp)

N = idx[-1] + 200_000
sieve = np.ones(N+1, bool); sieve[:2] = False
for i in range(2, int(N**0.5)+1):
    if sieve[i]: sieve[i*i::i] = False
pi = np.cumsum(sieve)                       # pi[n] = #primes <= n

def op(n):                                   # order of primeness
    d = 0
    while 2 <= n <= N and sieve[n]:
        d += 1; n = int(pi[n])
    return d

ops = np.array([op(p) for p in idx])
print("order-of-primeness of the 57 positions:")
for d in range(0, ops.max()+1):
    print(f"  op = {d}: {(ops==d).sum():2d}  (op>={d}: {(ops>=d).sum()})")
deep = [(p, op(p)) for p in idx if op(p) >= 4]
print(f"deepest positions (op>=4): {deep}")

# size-matched control: nearest 60 primes above each index
allp = np.flatnonzero(sieve)
def ctrl_ops(p):
    j = np.searchsorted(allp, p, 'right')
    return np.array([op(int(c)) for c in allp[j:j+60]])

paired = np.array([(op(p), ctrl_ops(p).mean()) for p in idx if p != 4])
d = paired[:,0] - paired[:,1]
hi = int((d > 0).sum()); lo = int((d < 0).sum())
sgn = stats.binomtest(hi, hi+lo, 0.5)
print(f"\nindex op vs matched-control op:  index mean={paired[:,0].mean():.3f}  "
      f"control mean={paired[:,1].mean():.3f}  Δ={d.mean():+.3f}")
print(f"  indices deeper than control: {hi}/{hi+lo}  sign-test p={sgn.pvalue:.3f}")

# expected super-prime fraction for random primes ~ 1/ln(pi(p))
exp_super = np.mean([1/np.log(max(pi[p],3)) for p in idx if p != 4])
obs_super = np.mean([op(p) >= 2 for p in idx if p != 4])
print(f"super-prime fraction (op>=2): observed {obs_super:.3f} vs expected ~{exp_super:.3f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
fig.suptitle("Climbing the prime tower: order-of-primeness of the 57 Fibonacci-prime positions",
             fontweight="bold")

# A. op distribution: observed vs matched-control expectation
ks = np.arange(0, ops.max()+1)
obs = np.array([(ops==k).sum() for k in ks])
ctl = np.array([np.mean([(ctrl_ops(p)==k).mean() for p in idx]) for k in ks])*len(idx)
a1.bar(ks-0.2, obs, 0.4, color="#2ca02c", label="57 positions")
a1.bar(ks+0.2, ctl, 0.4, color="gray", alpha=.6, label="matched random primes")
a1.set_xlabel("order of primeness  op(p)"); a1.set_ylabel("# positions")
a1.set_title(f"A · how deep in the prime tower?\n(op≥2 = super-prime: {int((ops>=2).sum())} of 57)")
a1.legend()

# B. one concrete tower per a few example indices
ex = [201107, 11964299, 433, 130021]
a2.axis("off"); y = 0.92
a2.text(0.02, 0.99, "B · example towers  p → π(p) → π(π(p)) → …  (bold while prime)",
        transform=a2.transAxes, fontsize=11, va="top", fontweight="bold")
for p in ex:
    chain = []; n = p
    while 2 <= n <= N:
        chain.append((n, bool(sieve[n])));
        if not sieve[n]: break
        n = int(pi[n])
    s = "  →  ".join((f"[{v}]" if pr else f"{v}") for v, pr in chain)
    a2.text(0.02, y, f"{p}:  op={op(p)}", transform=a2.transAxes, fontsize=9.5, va="top", fontweight="bold")
    a2.text(0.02, y-0.05, f"   {s}", transform=a2.transAxes, fontsize=8.5, va="top", family="monospace")
    y -= 0.13
a2.text(0.02, y-0.02, f"Δ(index−control)={d.mean():+.3f}, sign-test p={sgn.pvalue:.2f}  "
        f"→ {'deeper than typical' if sgn.pvalue<0.05 else 'same depth as typical primes'}",
        transform=a2.transAxes, fontsize=9.5, va="top",
        bbox=dict(boxstyle="round", fc="#fff3cd"))
plt.tight_layout(rect=[0,0,1,.93]); plt.savefig("fib_primetower.png", dpi=130)
print("\nWrote fib_primetower.png")
