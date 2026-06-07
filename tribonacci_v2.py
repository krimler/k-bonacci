"""
PATH 2, step 1: the numerical target for the Perucca-Sgobba density.

Tribonacci period pi_p = order of the companion matrix M in GL_3(F_p) (M is a companion
matrix, hence non-derogatory, so the period of the sequence = ord(M) exactly).
We want the joint distribution of  (Frobenius class in S_3 = splitting type of x^3-x^2-x-1
mod p,  v_2(pi_p))  -- the analog of Fibonacci's "z(p) even has density 2/3".

v_2(pi_p) is computed WITHOUT factoring: E = lcm(p^2-1, p^2+p+1) is a multiple of ord(M)
in every splitting type, and v_2(ord M) <= v_2(E) = v_2(p^2-1).  So raise M to the ODD
part of E to kill the odd part of the order, then count squarings to the identity.
"""
import numpy as np
from math import gcd
from fractions import Fraction

def companion():
    M = np.zeros((3, 3), dtype=object)        # python ints -> exact, p^2 fits easily
    M[0, 2] = 1
    for j in (1, 2): M[j, j-1] += 1; M[j, 2] += 1
    return M

M0 = companion(); I3 = np.eye(3, dtype=object)

def matpow(M, e, p):
    R = np.eye(len(M), dtype=object); M = M % p
    while e:
        if e & 1: R = (R @ M) % p
        M = (M @ M) % p; e >>= 1
    return R

def v2(n):
    v = 0
    while n % 2 == 0: n //= 2; v += 1
    return v

def split_type(p):                            # roots of x^3-x^2-x-1 in F_p
    xp = matpow(M0, p, p)[:, 0]               # coeffs of x^p mod f
    g = [int(xp[0]), (int(xp[1]) - 1) % p, int(xp[2])]   # x^p - x
    # number of roots = deg gcd(f, x^p - x); cheap by counting common roots via gcd
    f = [-1, -1, -1, 1]
    def pmod(a, b):
        a = [x % p for x in a]; b = [x % p for x in b]
        while len(b) > 1 and b[-1] == 0: b.pop()
        if len(b) == 1: return [0]
        inv = pow(b[-1], p-2, p)
        while len(a) >= len(b):
            while len(a) > 1 and a[-1] % p == 0: a.pop()
            if len(a) < len(b): break
            c = (a[-1]*inv) % p; s = len(a)-len(b)
            for i in range(len(b)): a[s+i] = (a[s+i]-c*b[i]) % p
            a.pop()
        return a
    A, B = f[:], g[:]
    while any(x % p for x in B): A, B = B, pmod(A, B)
    while len(A) > 1 and A[-1] % p == 0: A.pop()
    r = len(A) - 1                            # #distinct roots in F_p
    return {3: "split", 1: "lin*quad", 0: "inert"}[r]

def v2_period(p):
    E = (p*p-1) * (p*p+p+1) // gcd(p*p-1, p*p+p+1)   # multiple of ord(M)
    oddE = E >> v2(E)
    B = matpow(M0, oddE, p)
    k = 0
    while not np.array_equal(B % p, I3):
        B = (B @ B) % p; k += 1
    return k

NMAX = 50000
sieve = np.ones(NMAX+1, bool); sieve[:2] = False
for i in range(2, int(NMAX**0.5)+1):
    if sieve[i]: sieve[i*i::i] = False

from collections import Counter
joint = Counter(); typecount = Counter(); v2count = Counter()
for p in np.flatnonzero(sieve):
    p = int(p)
    if p in (2, 11): continue                 # ramified (disc = -44)
    t = split_type(p); v = v2_period(p)
    joint[(t, v)] += 1; typecount[t] += 1; v2count[v] += 1
N = sum(typecount.values())
print(f"primes tested: {N} (up to {NMAX})\n")

print("splitting-type marginals (should match S_3 cycle densities):")
for t, d in [("split", "1/6"), ("lin*quad", "1/2"), ("inert", "1/3")]:
    print(f"  {t:9s}: {typecount[t]/N:.4f}   (S_3: {d})")

print("\nv_2(pi_p) marginal density:")
for v in sorted(v2count):
    f = Fraction(v2count[v], N).limit_denominator(48)
    print(f"  v2={v}: {v2count[v]/N:.4f}   ~ {f}")
print(f"  P(pi_p even) = P(v2>=1) = {sum(c for v,c in v2count.items() if v>=1)/N:.4f}  "
      f"[Fibonacci analog of Lagarias 2/3]")

print("\njoint (type, v2) density:")
for t in ["split", "lin*quad", "inert"]:
    row = {v: joint[(t, v)] for v in sorted(v2count) if joint[(t, v)]}
    tot = typecount[t]
    cells = "  ".join(f"v2={v}:{c/N:.3f}({Fraction(c,N).limit_denominator(48)})" for v, c in row.items())
    print(f"  {t:9s} [{tot/N:.3f}]: {cells}")
