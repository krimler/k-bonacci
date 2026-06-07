"""
PATH 1 closure = PATH 2 engine: G-G's general-recurrence constant for Tribonacci.

For a non-division recurrence the count is  #{n<=N : T_n prime} ~ c3 * log N,
with  c3 = delta3 / log(alpha3),  and the local "constant"
      delta3 = PROD_p (1 - z_p/pi_p) / (1 - 1/p),
where pi_p = period of T_n mod p and z_p = #zeros in one period (density of n with p|T_n).
This is G-G's period-ordered Euler product (they flag its convergence as open). delta3 has
never been computed; for a DIVISION sequence it would equal e^gamma=1.781, but Tribonacci
is not one, so we expect a different value. We then TEST c3*log N against the actual
Tribonacci prime counts (self-computed) -- a data point outside G-G's own tables.
"""
import numpy as np

GAMMA = 0.5772156649; EG = np.exp(GAMMA)
r = np.roots([1, -1, -1, -1]); ALPHA = max(x.real for x in r if abs(x.imag) < 1e-9)

# ---- delta3 : period-ordered Euler product over the period statistics of T_n mod p ----
def period_zeros(p):                      # iterate ONE full period of T_n mod p (start 0,0,1)
    a, b, c = 0, 0, 1
    zeros, n = 0, 0
    while True:
        if a == 0: zeros += 1
        a, b, c = b, c, (a + b + c) % p
        n += 1
        if (a, b, c) == (0, 0, 1):
            return n, zeros               # pi_p, z_p

def primes_upto(B):
    s = np.ones(B+1, bool); s[:2] = False
    for i in range(2, int(B**0.5)+1):
        if s[i]: s[i*i::i] = False
    return [int(x) for x in np.flatnonzero(s)]

prod = 1.0
print(f"alpha3 = {ALPHA:.5f}   (bare division-sequence guess e^gamma/log a3 = {EG/np.log(ALPHA):.3f})")
print("\nrunning Euler product delta3 (period-ordered, size-order partial) -- watch convergence:")
B = 2000; checkpoints = [101, 251, 503, 997, 1499, 1999]; ci = 0
for p in primes_upto(B):
    pi_p, z_p = period_zeros(p)
    prod *= (1 - z_p/pi_p) / (1 - 1/p)
    if ci < len(checkpoints) and p >= checkpoints[ci]:
        print(f"  p<= {p:4d}:  delta3 ~ {prod:.4f}   (c3 = delta3/log a3 = {prod/np.log(ALPHA):.4f})")
        ci += 1
delta3 = prod; c3_theory = delta3/np.log(ALPHA)
print(f"\ndelta3 (to p<={B}) ~ {delta3:.4f}   ->  c3_theory ~ {c3_theory:.4f}")
print("(NOT e^gamma=1.781 -- Tribonacci is not a division sequence; convergence is G-G's open point)")

# ---- actual Tribonacci prime indices (self-computed, PRP) ----
def isprime(n):
    if n < 2: return False
    for q in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n % q == 0: return n == q
    d, s = n-1, 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2,3,5,7,11,13,17,19,23,29,31,37):
        x = pow(a, d, n)
        if x in (1, n-1): continue
        for _ in range(s-1):
            x = x*x % n
            if x == n-1: break
        else: return False
    return True

NMAX = 2500
T = [0, 0, 1]                              # T_0=0, T_1=0, T_2=1
for n in range(3, NMAX+1):
    T.append(T[-1]+T[-2]+T[-3])
idx = [n for n in range(2, NMAX+1) if isprime(T[n])]
print(f"\nTribonacci prime indices <= {NMAX}: {len(idx)} found")
print(f"  first few: {idx[:12]}")

# ---- compare prediction c3*log N to the actual count ----
print(f"\n{'N':>7s}{'actual':>8s}{'c3·logN (delta3 model)':>24s}{'bare e^gamma model':>20s}")
for N in (50, 100, 300, 1000, 2000, NMAX):
    act = sum(1 for n in idx if n <= N)
    pred = c3_theory*np.log(N)
    bare = (EG/np.log(ALPHA))*np.log(N)
    print(f"{N:7d}{act:8d}{pred:18.1f}{bare:24.1f}")
c3_emp = len(idx)/np.log(NMAX)
print(f"\nempirical c3 = count/log N = {c3_emp:.4f}   vs  theory delta3/log a3 = {c3_theory:.4f}")
print(f"(bare-e^gamma model gives c3 = {EG/np.log(ALPHA):.4f} -- wrong, as expected for a non-division sequence)")
