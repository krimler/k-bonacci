"""
A small experiment: visualize the positions of the 37 known Fibonacci primes.

We don't plot the primes themselves (F_201107 has ~42000 digits). Instead we
plot the *indices* n for which F_n is a known (probable-)prime. These indices
carry the interesting structure.

Known prime indices (OEIS A001605), n such that F_n is prime, ascending:
"""
import numpy as np
import matplotlib.pyplot as plt

def isprime(n):  # trial division is plenty: largest index is ~201107
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True

# OEIS A001605 — the 37 known indices n with F_n prime (F_1=F_2=1).
IDX = [3, 4, 5, 7, 11, 13, 17, 23, 29, 43, 47, 83, 131, 137, 359, 431, 433,
       449, 509, 569, 571, 2971, 4723, 5387, 9311, 9677, 14431, 25561, 30757,
       35999, 37511, 50833, 81839, 104911, 130021, 148091, 201107]

assert len(IDX) == 37
idx = np.array(IDX)

# --- Observation 1: with the single exception n=4, every index is itself prime.
prime_index = np.array([isprime(n) for n in IDX])
exceptions = [n for n, p in zip(IDX, prime_index) if not p]
print(f"{len(IDX)} known Fibonacci-prime indices.")
print(f"Indices that are NOT themselves prime: {exceptions}")
print(f"  (F_p prime => p prime, for p>4; n=4 is the lone composite, F_4=3.)")

# --- Observation 2: ratio between consecutive indices hovers near a constant,
#     i.e. they grow roughly geometrically -> roughly linear in log scale.
ratios = idx[1:] / idx[:-1]
print(f"Median consecutive-index ratio: {np.median(ratios):.3f}")
print(f"Indices span {IDX[0]} .. {IDX[-1]} (~{np.log10(IDX[-1]/IDX[0]):.1f} decades)")

# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(11, 9))
fig.suptitle("Positions of the 37 known Fibonacci primes (by index n, F_n prime)",
             fontsize=13, fontweight="bold")

# Panel A: number line, log scale, colored by whether n itself is prime.
ax = axes[0]
ax.scatter(idx[prime_index], np.zeros(prime_index.sum()),
           c="#1f77b4", s=60, zorder=3, label="n is prime")
ax.scatter(idx[~prime_index], np.zeros((~prime_index).sum()),
           c="#d62728", s=120, marker="X", zorder=4, label="n composite (n=4)")
ax.set_xscale("log")
ax.set_yticks([])
ax.set_xlabel("index n  (log scale)")
ax.set_title("A · the 37 indices on a log number line — note the thinning at the top")
ax.legend(loc="upper left", frameon=False)
ax.grid(True, which="both", axis="x", alpha=0.25)

# Panel B: rank vs index on a log y-axis. Near-straight line => geometric growth.
ax = axes[1]
rank = np.arange(1, 38)
ax.semilogy(rank, idx, "o-", color="#2ca02c", ms=5)
# reference exponential fit through the cloud
coef = np.polyfit(rank, np.log(idx), 1)
ax.semilogy(rank, np.exp(np.polyval(coef, rank)), "--", color="gray",
            label=f"exp fit: n ≈ {np.exp(coef[1]):.2f}·{np.exp(coef[0]):.3f}^rank")
ax.set_xlabel("rank (1st..37th known)")
ax.set_ylabel("index n (log)")
ax.set_title("B · rank vs index — roughly straight on a log axis ⇒ ~geometric growth")
ax.legend(loc="upper left", frameon=False)
ax.grid(True, which="both", alpha=0.25)

# Panel C: gaps between consecutive indices (log) — how sparse they get.
ax = axes[2]
gaps = np.diff(idx)
ax.bar(rank[1:], gaps, color="#9467bd")
ax.set_yscale("log")
ax.set_xlabel("rank of the gap (between k-th and (k+1)-th index)")
ax.set_ylabel("gap in n (log)")
ax.set_title("C · gaps between consecutive indices grow by orders of magnitude")
ax.grid(True, which="both", axis="y", alpha=0.25)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig("fib_primes.png", dpi=130)
print("\nWrote fib_primes.png")
