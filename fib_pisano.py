"""
Rank of apparition z(p) and Pisano period pi(p): a nontrivial proven density,
not just equidistribution.

z(p) = smallest m with p | F_m;  divides p-(5/p).
THEOREM (Lagarias 1985): p divides some Lucas number  <=>  z(p) is EVEN, and the density
of such primes is exactly 2/3.  (Proven, not conjectural.)  We confirm it from data.

Period structure (clean, via Cassini): with c = F_{z-1} mod p, c^2 = (-1)^z, so the
multiplier k(p) = pi(p)/z(p) in {1,2,4} satisfies:
   z odd  -> c^2=-1 -> ord(c)=4 -> k=4   (<=> divides NO Lucas number, density 1/3)
   z even -> c=+-1  -> k in {1,2}                                  (density 2/3)
We also measure the Artin-type density of MAXIMAL rank z(p)=p-(5/p).
"""
import numpy as np
import matplotlib.pyplot as plt

NMAX = 2_000_000

def fibmod(n, m):
    a, b = 0, 1
    for bit in bin(n)[2:]:
        c = (a*((2*b - a) % m)) % m
        d = (a*a + b*b) % m
        a, b = (d, (c+d) % m) if bit == '1' else (c, d)
    return a

# smallest-prime-factor sieve for instant factorization of p-(5/p)
spf = np.arange(NMAX+1)
for i in range(2, int(NMAX**0.5)+1):
    if spf[i] == i:
        seg = np.arange(i*i, NMAX+1, i)
        upd = spf[seg] == seg
        spf[seg[upd]] = i

def divisors(M):
    f = {}
    while M > 1:
        p = int(spf[M]); f[p] = f.get(p, 0)+1; M //= p
    ds = [1]
    for p, e in f.items():
        ds = [d*p**k for d in ds for k in range(e+1)]
    return sorted(ds)

def v2(x):
    v = 0
    while x % 2 == 0: x //= 2; v += 1
    return v

primes = [int(p) for p in range(3, NMAX+1) if spf[p] == p and p != 5]
zeven = np.empty(len(primes), bool); V2 = np.empty(len(primes), int)
K = np.empty(len(primes), int); maximal = np.empty(len(primes), bool)
for i, p in enumerate(primes):
    e = 1 if p % 5 in (1, 4) else -1
    M = p - e
    z = next(d for d in divisors(M) if fibmod(d, p) == 0)
    c = fibmod(z-1, p)
    K[i] = 1 if c == 1 else (2 if c == p-1 else 4)
    zeven[i] = (z % 2 == 0); V2[i] = v2(z); maximal[i] = (z == M)

p_even = zeven.mean(); p_k4 = (K == 4).mean(); p_max = maximal.mean()
print(f"primes tested: {len(primes):,}")
print(f"P(z even)  = {p_even:.5f}   vs Lagarias 2/3 = {2/3:.5f}   (proven)")
print(f"P(k=4)     = {p_k4:.5f}   (= P(z odd), should be 1/3 = {1/3:.5f})")
print(f"multiplier k densities: k=1 {np.mean(K==1):.4f}, k=2 {np.mean(K==2):.4f}, k=4 {np.mean(K==4):.4f}")
print(f"v2(z) dist: " + ", ".join(f"{j}:{np.mean(V2==j):.3f}" for j in range(0, 6)))
print(f"P(maximal z = p-(5/p)) = {p_max:.5f}   (an Artin-type density)")

fig, ax = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Rank of apparition & Pisano period: a PROVEN 2/3 density (Lagarias) confirmed from data",
             fontweight="bold")

# A. running estimate of P(z even) -> 2/3
run = np.cumsum(zeven)/np.arange(1, len(zeven)+1)
n = np.arange(1, len(zeven)+1)
band = 2*np.sqrt((2/3)*(1/3)/n)
ax[0,0].plot(primes, run, color="#1f77b4", lw=1.2, label="running P(z even)")
ax[0,0].fill_between(primes, 2/3-band, 2/3+band, color="gray", alpha=.2, label="±2σ around 2/3")
ax[0,0].axhline(2/3, ls="--", color="#d62728", lw=2, label="Lagarias 2/3 (exact)")
ax[0,0].set_xscale("log"); ax[0,0].set_ylim(0.6, 0.73)
ax[0,0].set_title(f"A · density of z(p) even → 2/3   (final {p_even:.4f})")
ax[0,0].set_xlabel("p (log)"); ax[0,0].set_ylabel("fraction"); ax[0,0].legend(fontsize=8)

# B. multiplier k = pi/z in {1,2,4}
ks, kc = np.unique(K, return_counts=True); kd = kc/len(K)
ax[0,1].bar([str(k) for k in ks], kd, color=["#2ca02c","#ff7f0e","#9467bd"])
ax[0,1].axhline(1/3, ls="--", color="k", label="1/3")
ax[0,1].set_title(f"B · Pisano multiplier k=π(p)/z(p)\nk=4 ⇔ z odd ⇔ divides no Lucas ({np.mean(K==4):.3f}≈1/3)")
ax[0,1].set_xlabel("k"); ax[0,1].set_ylabel("density"); ax[0,1].legend()
for x, d in zip(range(len(ks)), kd): ax[0,1].text(x, d, f"{d:.3f}", ha="center", va="bottom")

# C. 2-adic valuation of z(p)
js = np.arange(0, V2.max()+1); jd = np.array([np.mean(V2 == j) for j in js])
ax[1,0].bar(js, jd, color="#1f77b4")
ax[1,0].axhline(1/3, ls="--", color="#d62728", label="1/3 (v2=0 ⇔ z odd, Lagarias)")
ax[1,0].set_title("C · 2-adic valuation v₂(z(p))")
ax[1,0].set_xlabel("v₂(z(p))"); ax[1,0].set_ylabel("density"); ax[1,0].legend()
for x, d in zip(js, jd): ax[1,0].text(x, d, f"{d:.3f}", ha="center", va="bottom", fontsize=8)

# D. cofactor beta = (p-(5/p))/z(p): how maximal is the rank
beta = np.array([( (p - (1 if p%5 in (1,4) else -1)) ) for p in primes])  # placeholder
# recompute beta properly
beta = []
for p in primes:
    e = 1 if p % 5 in (1, 4) else -1; M = p - e
    z = next(d for d in divisors(M) if fibmod(d, p) == 0); beta.append(M//z)
beta = np.array(beta)
bv, bc = np.unique(beta, return_counts=True)
ax[1,1].bar([str(b) for b in bv[:10]], (bc/len(beta))[:10], color="#9467bd")
ax[1,1].set_title(f"D · cofactor β=(p−(5/p))/z(p)\nβ=1 (maximal rank): {p_max:.3f}  [Artin-type density]")
ax[1,1].set_xlabel("β"); ax[1,1].set_ylabel("density")

plt.tight_layout(rect=[0,0,1,.95]); plt.savefig("fib_pisano.png", dpi=130)
print("\nWrote fib_pisano.png")
