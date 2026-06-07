# Fibonacci & $k$-bonacci Prime Statistics — code

A computational study of the statistics of Fibonacci (and $k$-bonacci) prime indices.
Every mathematical result here is already established; the contribution is an
inferential and visualization methodology with a provenance map. This repository holds
the code only; a companion write-up is maintained separately.

## Contents

A reproduction of the Grantham–Granville density heuristic
($\#\{n\le N: F_n \text{ prime}\}\sim e^\gamma\log_\varphi N$), with two additions
absent from the reference literature: an uncertainty-quantified prediction window
validated by an out-of-sample **coverage test (87%)**, and a **null-model battery**
under which the indices' residue statistics match the heuristic's own random model
(0/9 statistics distinguishable). Includes numerical confirmation of the
divisibility-layer theorems (Lagarias 2/3; $S_k$ Chebotarev splitting; Klaška–Skula
Tribonacci periods). There is no new theorem; the underlying mathematics is mapped by
specialists (see the provenance table in the paper).

## Key findings (all reproductions / confirmations)

| Layer | Result | Owner |
|---|---|---|
| Density | count $\sim e^\gamma\log_\varphi N$; Fib-only $\hat\theta\approx1.83$ | Grantham–Granville |
| Prediction | 90% window contained next index 397379; 87% coverage | *this study (method)* |
| Positions | 0/9 statistics distinguishable from random model | *this study (method)* |
| Divisibility | $P(z(p)\text{ even})=2/3$ confirmed (0.66684) | Lagarias |
| $k$-bonacci | $S_3$: 1/6,1/2,1/3 · $S_4$: 1/24,1/4,1/8,1/3,1/4 | Chebotarev |
| Tribonacci | inert $\Rightarrow$ period odd; $P(\text{even})\approx0.603$ | Vince; Klaška–Skula |

## Data

OEIS $b$-files, fetched and cached as `oeis_*.txt`:
A001605 (Fibonacci, 57), A001606 (Lucas, 64), A000043 (Mersenne), A000978 (Wagstaff).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy matplotlib
```

## Scripts

Each `*.py` writes a matching `*.png`.

**Density & prediction**
- `fib_primes.py` — positions of the 37 (now 57) known indices
- `fib_predict.py` — memoryless model → 90% prediction window for the next index
- `fib_backtest.py` — out-of-sample coverage test (87%)
- `fib_enhancement.py` — the $e^\gamma\log p$ boost, count vs $\log N$
- `fib_egamma_ml.py` / `fib_joint_egamma.py` — ML estimate of the boost constant; 4-family pool

**Positions — null battery**
- `fib_growth.py` — memorylessness (KS) and gap-independence tests
- `fib_numbertheory.py`, `fib_evolution.py`, `fib_dimensions.py` — residue/Soundararajan probes
- `fib_phenomenon.py` — Sophie-Germain depletion (null)
- `fib_primetower.py` — order-of-primeness / super-primes (null)
- `fib_nulltest.py` — **decisive null-model Turing test (0/9)**
- `fib_sieve.py` — rank-of-apparition factor sieve
- `fib_wallsunsun.py` — Fibonacci–Wieferich quotient, near-misses

**Divisibility & $k$-bonacci**
- `fib_pisano.py` — rank of apparition / Pisano period: Lagarias 2/3, multiplier, $v_2$
- `kbonacci.py` — $\alpha_k\to2$; $S_3$/$S_4$ Chebotarev splitting densities
- `tribonacci_delta.py` — Grantham–Granville general-recurrence constant $\delta_3$
- `tribonacci_v2.py` — Tribonacci period $v_2$ density, by splitting type

## Status

An expository / verification artifact (Fibonacci-Quarterly or `math.HO` register). It
revises two claims made during development: "provably featureless" is weakened to
"undetectable at $N=57$", and the entry-point density (earlier called open) is
computable by Ballot's method. Verify any constant against the cited sources before
reuse.

## References

Grantham–Granville (arXiv:2307.07894) · Lagarias (Pacific J. Math. 1985) ·
Cubre–Rouse (Proc. AMS 2014) · Klaška–Skula (Fib. Quart. 2010) · Ballot (Mem. AMS 551,
1995) · Perucca–Sgobba (Int. J. Number Theory 2019; arXiv:2110.08911) · Lengyel
(JIS 2014) · Wagstaff (Math. Comp. 1983).
