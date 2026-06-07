"""
Pure number-theoretic properties of the 57 indices, Lemke Oliver-Soundararajan style.

The indices (except n=4) are PRIMES. So we can ask the same kinds of questions LO-S
asked about primes:
  A. p mod 5  -- the Fibonacci-NATURAL split: (5/p)=(p/5) decides whether the rank of
     apparition z(p) divides p-1 (p≡±1 mod5) or p+1 (p≡±2 mod5). Any bias here is
     mechanistically tied to Fibonacci structure (unlike LO-S).
  B. p mod 4, mod 3, and last digit -- generic residue biases vs Dirichlet-uniform.
  C. LO-S consecutive-residue transition matrix on last digits. NOTE: our indices are
     a SPARSE (non-consecutive) prime subsequence, so theory predicts ~NO LO-S bias.
     This panel is the empirical confirmation that LO-S does not transfer here.
  D. Benford leading-digit law of the indices themselves.
With only ~55 points everything is suggestive at best; we report chi-square anyway.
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

def residue_counts(vals, m, drop):
    v = [x for x in vals if x not in drop]
    classes = [r for r in range(1, m) if np.gcd(r, m) == 1]
    obs = np.array([sum(x % m == r for x in v) for r in classes])
    exp = np.full(len(classes), len(v)/len(classes))
    chi = stats.chisquare(obs, exp)
    return classes, obs, exp, chi, len(v)

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Pure-number properties of the 57 indices (Soundararajan-style probes)",
             fontweight="bold")

# --- A. p mod 5 : the Fibonacci-natural Legendre split ---
cl5, ob5, ex5, chi5, n5 = residue_counts(idx, 5, drop={4, 5})  # drop composite 4 & ramified 5
ax[0,0].bar([str(c) for c in cl5], ob5, color=["#1f77b4" if c in (1,4) else "#d62728" for c in cl5])
ax[0,0].axhline(ex5[0], ls="--", color="k", label=f"Dirichlet-uniform ({ex5[0]:.1f})")
plus = ob5[[cl5.index(1), cl5.index(4)]].sum(); minus = ob5[[cl5.index(2), cl5.index(3)]].sum()
ax[0,0].set_title(f"A · p mod 5   (blue=(5/p)=+1: {plus},  red=(5/p)=−1: {minus})\n"
                  f"χ²={chi5.statistic:.2f}, p={chi5.pvalue:.2f}  [n={n5}]")
ax[0,0].set_xlabel("p mod 5"); ax[0,0].set_ylabel("count"); ax[0,0].legend(fontsize=8)
print(f"A. p mod 5: counts {dict(zip(cl5,ob5))}  (5/p)=+1 -> {plus}, -1 -> {minus}; "
      f"chi2={chi5.statistic:.2f} p={chi5.pvalue:.3f}")

# --- B. p mod 4 and last digit ---
cl4, ob4, ex4, chi4, n4 = residue_counts(idx, 4, drop={4})
cl10, ob10, ex10, chi10, n10 = residue_counts(idx, 10, drop={3, 4, 5})
x = np.arange(len(cl4))
ax[0,1].bar(x-0.2, ob4, 0.4, color="#2ca02c", label=f"mod 4 (χ²={chi4.statistic:.2f},p={chi4.pvalue:.2f})")
ax[0,1].axhline(ex4[0], ls="--", color="#2ca02c", alpha=.6)
ax[0,1].set_xticks(x); ax[0,1].set_xticklabels([f"≡{c}" for c in cl4])
ax2 = ax[0,1].twiny(); ax2.bar(np.arange(len(cl10))+0.0, ob10, 0.0)  # keep scale; plot below
ax[0,1].set_title(f"B · p mod 4   [n={n4}]   and last-digit below")
ax[0,1].set_ylabel("count"); ax[0,1].legend(fontsize=8, loc="upper center")
# overlay last-digit as text
ax[0,1].text(0.02, 0.98, "last digit (mod 10): " +
             ", ".join(f"{c}:{o}" for c,o in zip(cl10,ob10)) +
             f"\nχ²={chi10.statistic:.2f}, p={chi10.pvalue:.2f}, n={n10}",
             transform=ax[0,1].transAxes, va="top", fontsize=8,
             bbox=dict(boxstyle="round", fc="white", alpha=.8))
print(f"B. p mod 4: {dict(zip(cl4,ob4))} chi2={chi4.statistic:.2f} p={chi4.pvalue:.3f}")
print(f"   last digit mod10: {dict(zip(cl10,ob10))} chi2={chi10.statistic:.2f} p={chi10.pvalue:.3f}")

# --- C. LO-S transition matrix on last digit (sparse subsequence => expect no bias) ---
last = [x % 10 for x in idx if x not in (3,4,5)]
digs = [1,3,7,9]; T = np.zeros((4,4))
for u,v in zip(last[:-1], last[1:]):
    T[digs.index(u), digs.index(v)] += 1
im = ax[1,0].imshow(T, cmap="Purples")
for i in range(4):
    for j in range(4):
        ax[1,0].text(j, i, int(T[i,j]), ha="center", va="center",
                     color="white" if T[i,j]>T.max()/2 else "black")
ax[1,0].set_xticks(range(4)); ax[1,0].set_xticklabels(digs)
ax[1,0].set_yticks(range(4)); ax[1,0].set_yticklabels(digs)
ax[1,0].set_xlabel("next index last digit"); ax[1,0].set_ylabel("this index last digit")
diag = np.trace(T); off = T.sum()-diag
ax[1,0].set_title(f"C · LO–S transitions (last digit)\ndiagonal/repeat={int(diag)}  off-diag={int(off)} "
                  f"(no avoidance ⇒ LO–S absent, as predicted)")
plt.colorbar(im, ax=ax[1,0], fraction=.046)
print(f"C. LO-S transition: repeats(diag)={int(diag)}, non-repeats={int(off)} of {int(T.sum())}")

# --- D. Benford leading digit ---
lead = [int(str(x)[0]) for x in idx]
obL = np.array([lead.count(d) for d in range(1,10)])
benf = np.log10(1 + 1/np.arange(1,10)) * len(idx)
ax[1,1].bar(range(1,10), obL, color="#ff7f0e", alpha=.8, label="observed")
ax[1,1].plot(range(1,10), benf, "ko-", label="Benford")
chiB = stats.chisquare(obL, benf)
ax[1,1].set_title(f"D · leading digit vs Benford\nχ²={chiB.statistic:.2f}, p={chiB.pvalue:.2f}")
ax[1,1].set_xlabel("leading digit"); ax[1,1].set_ylabel("count"); ax[1,1].legend(fontsize=8)
print(f"D. Benford: observed {list(obL)} chi2={chiB.statistic:.2f} p={chiB.pvalue:.3f}")

plt.tight_layout(rect=[0,0,1,.95]); plt.savefig("fib_numbertheory.png", dpi=130)
print("Wrote fib_numbertheory.png")
