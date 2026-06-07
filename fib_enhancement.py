"""
F_p is prime more often than a random number of its size, by a factor
~ e^gamma * log(p), and that constant e^gamma falls out of the
57 indices' growth law.  (This is the Fibonacci analog of the Mersenne/Wagstaff boost.)

Why it must be there:
  A random number of size F_p ~ phi^p is prime with prob ~ 1/log(F_p) = 1/(p*log phi).
  If that were the whole story, the count up to x would be  sum_{p<=x} 1/(p log phi)
  ~ (1/log phi) * loglog(x)  -- so indices would grow DOUBLY exponentially and Graph B
  would curve up hard.  Instead Graph B is straight: count ~ log(x).  The only way to
  turn loglog into log is an enhancement factor ~ log(p):
        P(F_p prime) ≈ E * log(p) / (p * log phi),     and  Mertens: sum log p / p ~ log x.
  The slope of "rank vs ln(index)" measures  b = E/log phi, so  E = b * log phi.
  Empirically E comes out at e^gamma -- the same constant as the Mersenne heuristic.
"""
import numpy as np
import matplotlib.pyplot as plt

proven = [3,4,5,7,11,13,17,23,29,43,47,83,131,137,359,431,433,449,509,569,571,
          2971,4723,5387,9311,9677,14431,25561,30757,35999,37511,50833,81839,
          104911,130021,148091,201107]
prp = [397379,433781,590041,593689,604711,931517,1049897,1285607,1636007,1803059,
       1968721,2904353,3244369,3340367,4740217,6530879,7789819,10317107,10367321,11964299]
full = np.array(sorted(proven+prp), float)
rank = np.arange(1, len(full)+1)

GAMMA = 0.5772156649; EG = np.exp(GAMMA); LP = np.log((1+5**0.5)/2)   # log phi
print(f"e^gamma = {EG:.4f}   log phi = {LP:.4f}")

# --- slope of rank vs ln(index)  -> enhancement constant E = b*log phi ---------
b, a = np.polyfit(np.log(full), rank, 1)
yhat = a + b*np.log(full)
R2 = 1 - np.sum((rank-yhat)**2)/np.sum((rank-rank.mean())**2)
E = b*LP
print(f"\nrank ≈ {b:.3f}·ln(index) + {a:.2f}   R²={R2:.4f}")
print(f"enhancement constant  E = b·log φ = {E:.4f}   vs   e^gamma = {EG:.4f}   "
      f"(match to {100*abs(E-EG)/EG:.1f}%)")

# --- the heuristic count H(x) = sum_{p<=x} e^gamma * ln p /(p log phi) ---------
N = int(full[-1])
sieve = np.ones(N+1, bool); sieve[:2] = False
for i in range(2, int(N**0.5)+1):
    if sieve[i]: sieve[i*i::i] = False
pr = np.flatnonzero(sieve).astype(float)
Hcum = np.cumsum(EG*np.log(pr)/(pr*LP))            # enhanced heuristic
Ncum = np.cumsum(1.0/(pr*LP))                       # NO-enhancement null (loglog growth)
def at(c, x): return c[np.searchsorted(pr, x, 'right')-1]
print(f"\nHeuristic predicts ~{at(Hcum, N):.1f} Fibonacci primes with index ≤ {N:,};  actual = {len(full)}")
print(f"No-enhancement null would predict only ~{at(Ncum, N):.1f}  (and the wrong shape)")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4))
fig.suptitle("The Fibonacci primality boost:  P(Fₚ prime) ≈ e^γ·log p / log(Fₚ)",
             fontweight="bold")

# A. rank vs ln(index): straight line, slope -> e^gamma
a1.plot(np.log(full), rank, "o", color="#2ca02c", ms=5, label="57 indices")
xs = np.linspace(np.log(full[0]), np.log(full[-1]), 50)
a1.plot(xs, a + b*xs, "--", color="gray",
        label=f"fit slope b={b:.2f}  (R²={R2:.4f})")
a1.set_xlabel("ln(index n)"); a1.set_ylabel("rank = count of Fib-primes ≤ n")
a1.set_title(f"A · count ~ ln(n)  ⇒  enhancement E = b·log φ = {E:.3f} ≈ e^γ ({EG:.3f})")
a1.legend(loc="upper left", frameon=False)

# B. actual count vs the e^gamma heuristic and the no-enhancement null
a2.step(full, rank, where="post", color="#2ca02c", lw=2, label="actual count")
xg = pr[pr >= full[0]]
a2.plot(xg, at(Hcum, xg), "-", color="#d62728", lw=1.8,
        label=f"e^γ·log p heuristic → {at(Hcum,N):.0f}")
# rescale null to share the start, to expose its WRONG shape (loglog, flattens out)
nl = at(Ncum, xg); nl = nl - nl[0] + 1
a2.plot(xg, nl*(rank[-1]/nl[-1]), ":", color="#1f77b4", lw=1.8,
        label="no-boost null (loglog shape, rescaled)")
a2.set_xscale("log"); a2.set_xlabel("index n (log)"); a2.set_ylabel("cumulative count")
a2.set_title("B · data track the e^γ·log p boost, not the flat no-boost shape")
a2.legend(loc="upper left", frameon=False)

plt.tight_layout(rect=[0,0,1,.93]); plt.savefig("fib_enhancement.png", dpi=130)
print("\nWrote fib_enhancement.png")
