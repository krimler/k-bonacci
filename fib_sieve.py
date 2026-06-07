"""
Does a *bias* shorten the Fibonacci-prime search?

- Lemke Oliver-Soundararajan bias: about residues of CONSECUTIVE PRIMES. It does
  NOT connect to "is F_p prime", so it cannot prune our candidate list.
- The bias that DOES apply: the rank-of-apparition law. For prime index p,
      q | F_p  <=>  alpha(q) = p  =>  q = ±1 (mod p).
  So we can find small prime factors q of F_p and KILL candidate p for free.

Concretely: every prime q has a unique rank of apparition alpha(q) = smallest m
with q | F_m. If alpha(q) is a prime p in our search window, then F_p is divisible
by q -> composite -> eliminate p, with NO primality test on the 50000-digit F_p.

Trick to make it cheap: if q | F_p with p >= 201107 then p | (q -+ 1), and the
cofactor (q -+ 1)/p < B/201107 is tiny, so its prime factors are all <= 23.
=> strip primes <= 23 from M = q -+ 1; if the core is a prime in the window, test
   q | F_p by fast-doubling.  No factoring needed.
"""
import numpy as np
import matplotlib.pyplot as plt

LO, HI = 201107, 507046          # the 90% predicted window from the previous step
B = 10_000_000                   # sieve factor primes q up to here

# Fibonacci F_n mod m by fast doubling (F_0=0, F_1=1)
def fibmod(n, m):
    def fd(n):
        if n == 0:
            return (0, 1)
        a, b = fd(n >> 1)
        c = (a * ((2 * b - a) % m)) % m
        d = (a * a + b * b) % m
        return (d, (c + d) % m) if (n & 1) else (c, d)
    return fd(n)[0]

# sieve of primes up to B (used both as the q-list and as isprime(core))
is_p = np.ones(B + 1, bool); is_p[:2] = False
for i in range(2, int(B**0.5) + 1):
    if is_p[i]:
        is_p[i*i::i] = False

SMALL = [2, 3, 5, 7, 11, 13, 17, 19, 23]    # B/LO < 50, so cofactor primes are <= 23
cand = set(int(p) for p in np.flatnonzero(is_p[LO:HI+1]) + LO)   # prime indices in window
n_cand = len(cand)
print(f"Candidates in window [{LO}, {HI}]: {n_cand} prime indices")

death = {}                       # candidate p -> smallest factor q found (its "death bound")
qs = np.flatnonzero(is_p[LO:B+1]) + LO    # factor primes q must be >= LO (since q >= 2p-1)
for q in qs:
    q = int(q)
    d5 = 1 if (q % 5 in (1, 4)) else -1     # (5/q) via reciprocity = (q/5)
    M = q - d5                               # alpha(q) divides M
    core = M
    for s in SMALL:
        while core % s == 0:
            core //= s
    if LO <= core <= HI and is_p[core]:      # core is the only possible prime index here
        p = core
        if p in death:                       # already killed by a smaller q
            continue
        if fibmod(p, q) == 0:                # confirm q | F_p  => alpha(q)=p
            death[p] = q

killed = len(death)
print(f"Eliminated by trial-factoring F_p up to q <= {B:,}: {killed} "
      f"({100*killed/n_cand:.1f}% of candidates) -- with NO 50000-digit PRP test")
print(f"Survivors still needing a full primality test: {n_cand - killed}")
print(f"Example kills (p : smallest Fibonacci factor q):")
for p in sorted(death)[:6]:
    print(f"   F_{p} divisible by {death[p]}  (q mod p = {death[p] % p})  -> composite")

# survival curve: fraction not yet eliminated as the sieve bound grows
bounds = np.unique(np.linspace(2*LO, B, 400).astype(int))
dq = np.array(sorted(death.values()))
surv = np.array([1 - np.searchsorted(dq, b, 'right')/n_cand for b in bounds])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Rank-of-apparition sieve: a real bias that prunes candidates "
             "(LO-S does not apply)", fontweight="bold")
a1.bar(["candidates", "survivors\n(need PRP)"], [n_cand, n_cand - killed],
       color=["#9467bd", "#2ca02c"])
a1.set_title(f"sieving to q<={B:,} removes {killed} of {n_cand}")
for i, v in enumerate([n_cand, n_cand - killed]):
    a1.text(i, v, f"{v:,}", ha="center", va="bottom")

a2.plot(bounds, 100*surv, color="#d62728", lw=2)
a2.set_xscale("log"); a2.set_xlabel("sieve factor bound B  (log)")
a2.set_ylabel("% candidates surviving")
a2.set_title("diminishing returns: survival ~ 1 - c·ln ln B")
a2.grid(True, which="both", alpha=0.25)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("fib_sieve.png", dpi=130)
print("\nWrote fib_sieve.png")
