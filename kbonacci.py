"""
k-bonacci: what generalizes from Fibonacci, and what changes.

Fibonacci (k=2) is a DIVISION sequence -> rank of apparition, e^gamma boost, the 2/3 law.
k-bonacci (k>=3) is not, so the relevant object is the Galois group of the char polynomial
   x^k - x^{k-1} - ... - 1.  The period of T_n mod p is governed by how this splits mod p,
   and Chebotarev says the splitting types occur with the cycle-type densities of S_k.

We check: (1) dominant root alpha_k -> 2 (k-bonacci interpolates Fibonacci -> Mersenne);
(2) Tribonacci splitting densities = S_3 cycle types (1/6, 1/2, 1/3);
(3) Tetranacci splitting densities = S_4 cycle types (1/24, 1/4, 1/8, 1/3, 1/4).
"""
import numpy as np
from fractions import Fraction

GAMMA = 0.5772156649; EG = np.exp(GAMMA)

# (1) dominant root alpha_k. NOTE: the e^gamma numerator is ONLY valid at the endpoints
# k=2 (Fibonacci) and k=inf (Mersenne) -- both DIVISION sequences (prime index forced,
# factors of the p-th term are ≡ ±1 mod p > p, so Mertens injects e^gamma). For 3<=k<inf
# k-bonacci is NOT a division sequence: composite indices give primes, factors are not
# constrained mod n, the e^gamma mechanism dies. The middle rows' true constant is G-G's
# general-recurrence delta_u (period-ordered Euler product) -- see tribonacci_delta.py.
print("k :  alpha_k   e^gamma/log(alpha_k)   [numerator e^gamma valid ONLY at k=2, k=inf]")
for k in range(2, 9):
    r = np.roots([1] + [-1]*k)              # x^k - x^{k-1} - ... - 1
    a = max(x.real for x in r if abs(x.imag) < 1e-9)
    tag = "" if k in (2,) else "  <- log denom interpolates; e^gamma numerator does NOT"
    print(f"{k} :  {a:.5f}    {EG/np.log(a):.4f}{tag}")
print(f"(endpoints only: k=2 phi=1.618 -> 3.70; k->inf -> 2 -> e^gamma/log2={EG/np.log(2):.3f} Mersenne)\n")

def companion(k):                            # multiply-by-x map mod (x^k - ... - 1)
    M = np.zeros((k, k), dtype=np.int64)
    M[0, k-1] = 1
    for j in range(1, k):
        M[j, j-1] += 1; M[j, k-1] += 1
    return M

def matpow(M, e, p):
    R = np.eye(len(M), dtype=np.int64); M = M % p
    while e:
        if e & 1: R = (R @ M) % p
        M = (M @ M) % p; e >>= 1
    return R

def polymod(a, b, p):
    a = [x % p for x in a]; b = [x % p for x in b]
    while len(b) > 1 and b[-1] == 0: b.pop()
    if len(b) == 1: return [0]
    inv = pow(b[-1], p-2, p)
    while True:
        while len(a) > 1 and a[-1] % p == 0: a.pop()
        if len(a)-1 < len(b)-1: break
        coef = (a[-1]*inv) % p; sh = len(a)-len(b)
        for i in range(len(b)): a[sh+i] = (a[sh+i] - coef*b[i]) % p
        a.pop()
    return [x % p for x in a]

def pgcd(a, b, p):
    while any(x % p for x in b): a, b = b, polymod(a, b, p)
    while len(a) > 1 and a[-1] % p == 0: a.pop()
    return a

def roots_in_Fpj(M, e0, f, p, j):            # # distinct roots of f in F_{p^j}
    Mp = matpow(M, p**j, p)
    v = [int(x) for x in Mp[:, 0]]            # coeffs of x^{p^j} mod f
    v[1] = (v[1] - 1) % p                      # x^{p^j} - x
    return len(pgcd(f[:], v, p)) - 1

def splitting_density(k, NMAX, disc_primes):
    f = [-1]*k + [1]; M = companion(k); e0 = None
    sieve = np.ones(NMAX+1, bool); sieve[:2] = False
    for i in range(2, int(NMAX**0.5)+1):
        if sieve[i]: sieve[i*i::i] = False
    counts = {}
    for p in np.flatnonzero(sieve):
        p = int(p)
        if p in disc_primes or p < 5: continue
        r1 = roots_in_Fpj(M, e0, f, p, 1)
        if k == 3:
            t = {3: "1+1+1", 1: "1+2", 0: "3"}[r1]
        else:                                 # k==4
            if r1 == 4: t = "1+1+1+1"
            elif r1 == 2: t = "1+1+2"
            elif r1 == 1: t = "1+3"
            else:
                r2 = roots_in_Fpj(M, e0, f, p, 2)
                t = "2+2" if r2 == 4 else "4"
        counts[t] = counts.get(t, 0) + 1
    tot = sum(counts.values())
    return {t: c/tot for t, c in counts.items()}, tot

# (2) Tribonacci, Galois group S_3 (PROVEN: S_k holds for k even or prime; k=3 prime)
print("Tribonacci  x^3 - x^2 - x - 1   (disc = -44, Galois S_3 -- proven, k prime):")
d3, n3 = splitting_density(3, 200000, {2, 11})
s3 = {"1+1+1": Fraction(1,6), "1+2": Fraction(1,2), "3": Fraction(1,3)}
for t in ["1+1+1", "1+2", "3"]:
    print(f"  {t:8s}: data {d3.get(t,0):.4f}   S_3 predicts {float(s3[t]):.4f} ({s3[t]})")
print(f"  (n={n3} primes)\n")

# (3) Tetranacci, Galois group S_4 (PROVEN: S_k holds for k even; k=4 even)
print("Tetranacci  x^4 - x^3 - x^2 - x - 1   (Galois S_4 -- proven, k even):")
d4, n4 = splitting_density(4, 200000, {563})
s4 = {"1+1+1+1": Fraction(1,24), "1+1+2": Fraction(1,4), "2+2": Fraction(1,8),
      "1+3": Fraction(1,3), "4": Fraction(1,4)}
for t in ["1+1+1+1", "1+1+2", "2+2", "1+3", "4"]:
    print(f"  {t:9s}: data {d4.get(t,0):.4f}   S_4 predicts {float(s4[t]):.4f} ({s4[t]})")
print(f"  (n={n4} primes)")
