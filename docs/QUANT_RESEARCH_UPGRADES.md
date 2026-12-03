# Quant research upgrades

This document records what a four-topic research pass found when it was checked against the current code, what survived an adversarial second check, and what is worth building. The four topics were:

1. the options density and the Q-to-P change of measure;
2. order-book microstructure and intra-hour information;
3. LS-LMSR execution, joint Kelly sizing and calibration;
4. the Glimpse venue, the SDK, recording and replay.

Where the first and second checks disagreed, the second wins and the original figure is dropped. Measurements date from 2026-12-02/03 and use public data only: Deribit, Binance, Coinbase and Kraken public endpoints, and the Glimpse public docs and whitepaper. No authenticated, wallet, portfolio or trade request was made to Glimpse.

Labels used throughout:

- **[measured]**: reproduced numerically in this pass, on the cached public data named in the text.
- **[derived]**: derivation shown here.
- **[paper]**: read in the cited source during this research run.
- **[unverified]**: not checked; the reason is given.

Contents: [1 Summary](#1-summary) · [2 Gap table](#2-gap-table) · [3 Topics](#3-topics) · [4 Bugs and mis-specifications](#4-bugs-and-mis-specifications) · [5 Ranked blueprint](#5-ranked-implementation-blueprint) · [6 Not recommended](#6-explicitly-not-recommended) · [7 Measure before trusting](#7-what-must-be-measured-before-trusting-each-upgrade) · [8 References](#8-references)

## 1. Summary

**What the brief asked for.**
- An arbitrage-free options density (SVI/SSVI) and a better Q-to-P measure change, including a learned tilt.
- Stoikov micro-price, Cont-Kukanov-Stoikov OFI, Hawkes intensity and liquidation cascades.
- An exact joint Kelly sizing over LS-LMSR buckets with estimation-uncertainty shrinkage, and better calibration.
- Venue forensics: schemas, settlement source, recording fidelity and latency.

**What already exists.** Most of the techniques the brief named are already in the code:
- Breeden-Litzenberger on a smoothed smile (`options_density.py`).
- An exponential-quadratic kernel (`pricing_kernel.py`).
- Multi-level OFI with PCA and VPIN (`flow_toxicity.py`).
- A KL-robust joint basket on the LS-LMSR (`robust_kelly.py`).
- Fixed-share weights plus temperature scaling (`calibration.py`).
- An exact cost-function replica (`lmsr.py`).

The brief was written without reading the code. Several of its items are duplicates, and several do not pay on a path-independent AMM whose quotes change only on trades, under 60 requests per minute, at horizons of 1 h to 30 h.

**What is genuinely missing.** Few new models. The gaps are mostly mis-measured inputs, a surface that is not arbitrage-free, and the inability to measure anything on recorded data:

1. `calibration.py` fits the temperature on forecasts that were already tempered. The applied temperature converges to about sqrt(tau*) instead of tau* [measured].
2. The spot median mixes Binance **USDT** quotes with Coinbase and Kraken **USD** quotes. They were 8.5 to 17.4 bp apart on 2026-12-03 [measured]. The settlement venue is undocumented.
3. The quadratic smile with Lee-capped linear wings violates butterfly no-arbitrage on 14 of 16 live Deribit slices. Flooring the density at zero hides 0.02-0.96% negative mass [measured].
4. `record` stops at the first 5-second lull in the feed. It stores neither share vectors nor Deribit chains. The backtester runs neither the options component nor any flow signal (`backtester.py:427`). None of the forecast upgrades can be validated today.
5. Several live-path state errors:
   - a 5xx on a trade-mutating POST is treated as a clean rejection;
   - an unparsable 2xx crashes the runner;
   - an exit is booked on any HTTP 200;
   - an unparsed wallet silently falls back to the paper bankroll.

**Top five actions** (the first five steps of the build order in §5; group A first, then group B):

1. Live safety before any further live session: in live mode only, treat 5xx and unparsable 2xx responses on mutating calls as ambiguous (#4), and harden wallet and exit parsing (#8).
2. Fit the temperature on the raw pool (#1; about 25 LOC, a confirmed bug with a clean fix).
3. Make measurement possible: paginated resolution lookup (#9), a `record` loop that survives lulls (#2), replay fixes (#6), recorder v2 with share vectors, Deribit chains and 1-minute klines (#16), and scoring telemetry with log score, Brier, RPS and reliability (#21).
4. The first forecast upgrade: identify the settlement source from resolved topics (#7), and put every spot venue in one quote currency (#3).
5. Then the remaining forecast upgrades in group B order: log-score pool weights (#10), the variance clock (#13), the intra-hour nowcast (#14) and the ATM-anchored SSVI smile (#12), each behind a flag and enabled only after §7. SSVI's Step 0 diagnostic (floored mass and min g) ships in group A.

**Where the brief was wrong or overstated** (details in §6):
- The micro-price is worth at most 0.3 points (BTC) to 1 point (PAXG) at 1 h, against a 3-point minimum edge.
- A Hawkes-to-Student-t mapping is dominated by the existing bar-kurtosis rule.
- A learned Q-to-P tilt is not identifiable within a year of hourly data, except for one scalar that `tau` already absorbs.
- The joint basket's extra profit (+48% on a fixture) comes from contracts with 0-3 points of edge that the single path deliberately refuses.
- Latency work does not pay on this venue.

## 2. Gap table

| Requested item | Already implemented? (module) | Real gap found | Decision |
|---|---|---|---|
| Arbitrage-free smile (SVI/SSVI) | Partly: weighted quadratic in z, Lee-capped linear-variance wings, density floored then renormalised (`options_density.py`) | g(k) < 0 on 14/16 live slices; 0.02-0.96% of mass floored away; the quadratic misfits V-shaped short smiles (BTC 10.7 h RMSE 2.95 vol pts vs 1.29 SSVI) | **Do**: SSVI behind `options_smile_model`, off by default until A/B |
| Raw SVI | No | Fits ETH better (1.23 vs 2.47 vol pts) but has no butterfly guarantee and takes about 250 ms per slice in the scratch code | **Maybe**, ETH only, behind a g >= 0 accept rule |
| Short-end term structure | Yes: fixed-z, flat forward vol below the first slice | No intraday or weekend seasonality; Deribit's settlement TWAP ignored for 0.5-2 h slices | **Do** both, behind flags |
| Q-to-P pricing kernel | Yes (`pricing_kernel.py`) | The variance target uses the tail-sensitive full Var_Q (about 0.6 pt effect at 1 h); the asymmetry magnitude a = 0.3 is unvalidated at 1-30 h (its direction is supported at 2-27 days) | **Maybe**: ATM variance target after SSVI; docstring fix |
| Learned Q-to-P tilt | No | Only the variance ratio is identifiable (ln-ratio SD 0.063-0.079 at n = 720), and it is collinear with `tau` | **Skip** |
| Stoikov micro-price | No | Bounded by about half the anchor venue's spread: at most 0.26 pt (BTC) and about 1 pt (PAXG) at 1 h | **Skip** |
| Multi-level OFI | Yes (`flow_toxicity.py`) | A snapshot proxy, not CKS OFI; cross-venue pairing bug; noise drift up to about 4 bp; no significance gate | **Do**: hygiene only, no more modelling |
| Hawkes intensity | No | The useful information is intra-hour realised activity, not Hawkes structure; a kline-based ratio captures it | **Do**: intra-hour nowcast in shadow mode. **Skip**: aggTrade tracker |
| Liquidation cascades | No | `!forceOrder@arr` is censored to one order per symbol per second; no link found to 1-30 h tails | **Skip** |
| VPIN variance bump and tail channel | Yes (`forecaster.py:612-620`; tail: `forecaster.py:395`, `flow_toxicity.py:274-278`) | Variance bump: no out-of-sample value (dQLIKE between -0.009 and +0.009, unstable sign). Tail channel (`toxicity_tail_kappa = 1.0`, `config.py:104`): never measured; QLIKE cannot see it | **Do**: both kappas default 0, with a paired log-score shadow test |
| Joint Kelly basket | Yes (`robust_kelly.py`), off by default | Fee deducted twice, bucket cap not a bound, ray-scaled budget, holdings ignored, one-leg optima dropped; never replayed | **Do** the small fixes. **Maybe** route singles through it, only after belief shrinkage |
| Estimation-uncertainty shrinkage | KL ball on the stake | Inert at live depth: a 3,353-sat Kelly budget against a 254-sat trade | **Do**: shrink the belief toward the market, behind a flag |
| Baker-McHale stake shrinkage | No (the brief asked for it inside the convex Kelly) | Applied as today's `kelly_fraction` is, to the budget cap (`lmsr_optimizer.py:273-274`), it is inert for the same reason as the row above. Applied to the contract count or the target move it would bind, but under linear impact scaling the move toward belief by k is the same as belief shrinkage with lambda = k (§3.3.3) [derived]. The Baker-McHale closed form itself was not read [unverified] | **Replaced** by belief shrinkage (#15), whose factor can be learned on the log score |
| Calibration | Yes (`calibration.py`) | `tau` fitted on the tempered pool (bug); Brier weights frozen at about 1/3 each; scored at a 10-minute lead while trading at 4 min to 30 h | **Do** |
| Beta / Dirichlet / isotonic recalibration | No | Dirichlet needs 250,500 parameters; isotonic creates zero-mass buckets | **Maybe** beta; **skip** the others |
| Vectorised 500-bucket screen | No | The production screen takes 0.4 ms against a REST round trip of about 100 ms | **Skip** |
| Spot anchor and settlement source | Median of Binance, Coinbase and Kraken | USDT and USD mixed in one median; oracle unknown (README.md:222) | **Do** |
| Recorder and backtest parity | Partly | `record` dies at a 5 s lull; no share vectors; no options and no flow in replay; SOL alpha wrong; one b for all batches, while b(q) = alpha sum(q) differs by topic and grows within each topic's life; stale settlement | **Do** (#6 stopgap, #16 exact b(q) from stored q) |
| Live order path | Yes | 5xx, ValidationError, exit inference and wallet fallback (§4); a book update between estimate and send is possible on the tick path (§3.4.2) | **Do** |
| SDK schema verification | No | Symptoms found one by one (fractional millisats fail `Millisats` int fields; untyped wallet and exit responses; `page`/`page_size` ignored by active-markets), but `glimpse_markets` 0.2.0 models were never diffed against the API reference. Example: `EnterMultiTopicMultiLegResponse.results[].total_cost_millisats` is `Millisats \| None` (`models.py:296-314`) | **Do**: read-only contract test (#26) |
| Scoring telemetry (log, Brier, RPS, reliability) | Partly: component Brier EWMA and tau in `calibration.json` | No log score per component or for the pool, no RPS, no reliability table, no PIT | **Do** (#21), required before any flag is enabled |
| Hosting near the API | No | The operator's RTT is unknown; quotes change only on trades | **Measure first** |
| `quote_mode == "active"` markets | No | Undefined in the docs | **Measure first** |

## 3. Topics

### 3.1 Options density and the Q-to-P measure change

#### 3.1.1 What the code does

The code was checked against these line ranges:
- Smile: `options_density.py:139-190`.
- Wings: `options_density.py:110-128` and `:249`.
- Term structure: `options_density.py:201-256`.
- Density: `options_density.py:297-333`.
- Kernel: `pricing_kernel.py`, with `config.py:89-93`.

**Smile.** The fit keeps OTM marks with |z| <= 4, where z = ln(K/F) / (sigma_atm sqrt T). It fits sigma(z) = a + b z + c z^2 by least squares with weights exp(-z^2/8), and refits as a line if c < 0. With fewer than 5 strikes, or a z-range under 0.5, it uses a flat smile at the mean IV.

**Wings.** Outside the quoted range, sigma^2 continues linearly in z with the edge slope. The slope is capped at the equivalent of |dw/dk| <= 1.9.

**Below the first slice.** The first slice's shape is reused at fixed z with flat forward volatility. Slices under 30 minutes from expiry are dropped.

**Density.** The code builds Black-76 calls on an 8,001-point grid, takes a 3-point second difference, applies max(., 0), and renormalises.

**Kernel.**

```text
f_P(k) ∝ f_Q(k) exp(gamma k - xi_a(k) k^2)
xi_a(k) = xi (1 + a) for k < 0,   xi (1 - a) for k >= 0
Var_P*  = Var_HAR^lambda (Var_Q / rho0)^(1 - lambda),   Var_Q / Var_P in [1, 3]
defaults lambda = 0.5, rho0 = 1.25, a = 0.3
```

The docs do **not** claim that Lee's cap makes the surface arbitrage-free:
- `options_density.py:24-25` states the true necessary condition.
- `options_density.py:35-36` admits butterfly breaches.

What the docs understate is how large the floored mass is.

#### 3.1.2 Finding: butterfly arbitrage at the quadratic-to-linear junction [measured, derived]

Gatheral and Jacquier (2014) give the butterfly function and the density [paper: eq. (2.1), Lemma 2.2 and its proof]:

```text
w(k)  = sigma_BS(k)^2 T                                   total implied variance
g(k)  = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2    (GJ eq. 2.1)
p(k)  = g(k) / sqrt(2 pi w) * exp(-d_-^2 / 2)              density of k (GJ proof of Lemma 2.2)
d_-   = -k/sqrt(w) - sqrt(w)/2,     f_K(K) = p(k) / K
```

A slice is free of butterfly arbitrage if and only if g >= 0 everywhere and d_+ -> -infinity as k -> +infinity (GJ Lemma 2.2).

**Why the junction fails [derived].** In the repo's wing w is linear in k, so w'' = 0 just outside the edge k0. Substituting:

```text
g(k0+) = (1 - k0 beta / (2 w0))^2 - beta^2/(4 w0) - beta^2/16,     beta = dw/dk at the edge
```

This becomes negative once |beta| exceeds roughly 2 sqrt(w0) when k0 is small. On the BTC 10.7 h slice (k0 = -0.0596, w0 = 9.48e-4) it turns negative for |beta| > 0.021. The fitted edge slope is 0.0273, giving g(k0) ≈ -0.18. Lee's cap of 1.9 never binds: measured wing slopes were 0.015-0.31.

For comparison, for an SSVI slice GJ Theorem 4.2 condition 2 gives the analogous bound (1 + |rho|) psi / 2 <= sqrt(theta (1 + |rho|)) [derived]. That is about 0.0175 here. It is an SSVI-specific sufficient bound, not a constraint on the repo's wing.

**Live effect** (Deribit snapshot 2026-12-02 21:16:35 UTC) [measured]:
- g < 0 on 14 of 16 slices (8 BTC, 8 ETH). Only the 370.7 h slices are clean.
- Floored negative mass is 0.02% to 0.96%: 0.41% on BTC 10.7 h and 0.80% on ETH 10.7 h.
- On BTC 10.7 h the density is exactly zero for z in about [-5.9, -4]. A spurious left hump holds 0.34% of the mass at 6-12 ATM standard deviations, where the extrapolated IV is 125-190%. A smaller zero band and hump (about 0.05%) sit near z = +4.
- Some violations sit at or just inside the quoted edge (BTC 82.7 h, z in [-3.4, -2.8]; ETH 58.7 h, z in [-2.7, 4.3]). Repairing the wing alone is therefore not enough.

**Fit quality on the 10.7 h slice** (IV RMSE, vol points) [measured]:

| Model | BTC | ETH |
|---|---:|---:|
| Quadratic (repo) | 2.95 (left-edge residual +8.4) | 3.05 |
| 3-parameter SSVI | 1.29 | 2.47 |
| Raw SVI (GJ eq. 3.1) | 0.91 | 1.23 |

On BTC, the quadratic's Q has skew -3.2 and excess kurtosis 43. Raw SVI gives -1.06 and 6.7.

Bucket probabilities ($200 BTC buckets) differ from the arbitrage-free densities as follows [measured]:

| Horizon | Raw SVI | SSVI |
|---|---:|---:|
| 10.7 h | 1.95 pts | 2.57 pts |
| 1 h | 5.37 pts | 7.13 pts |

At 1 h about 1.7 of the 7.1 points comes from the ATM level. The unanchored SSVI fit sat 1.3 vol points below the market ATM. That is why §3.1.3 anchors theta.

The ETH bucket figures from the first pass used $200 buckets on a $1,667 forward and are void. The out-of-sample sign of the change is **not** proven. Empirical 1 h excess kurtosis is about 16, so fat artifact tails are not obviously worse for P.

#### 3.1.3 Upgrade: ATM-anchored SSVI slice

SSVI slice, from GJ eq. (4.1) [paper], with phi = psi/theta:

```text
w(k)  = theta/2 * (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2))
x     = phi k + rho,     R = sqrt(x^2 + 1 - rho^2)
w'(k) = theta phi / 2 * (rho + x / R)                        [derived]
w''(k)= theta phi^2 / 2 * (1 - rho^2) / R^3                  [derived]
```

**Butterfly-free parameter set.** GJ Theorem 4.2 gives two sufficient conditions: (1) theta phi (1 + |rho|) < 4 and (2) theta phi^2 (1 + |rho|) <= 4. Lemma 4.2 adds that condition 1 is necessary and condition 2 is tight. In (theta, psi) form [derived]:

```text
psi_max(theta, rho) = (1 - 1e-9) * min( 4 / (1 + |rho|),  2 sqrt(theta / (1 + |rho|)) )
psi = u * psi_max,   u in [1e-4, 1 - 1e-6]        (box bound, so every iterate is feasible)
```

**ATM anchoring.** From Corbetta, Cohort, Laachir and Martini (2019) [paper, §3]:

```text
theta = theta* - rho psi k*
```

Here (k*, theta*) is the log-moneyness and total variance of the market ATM, interpolated from the two nearest strikes. This removes the level error noted in §3.1.2, and leaves (rho, u) to the fit.

**Closed-form CDF [derived, checked to 4e-10].** With C/F = N(d_+) - e^k N(d_-) and F phi(d_+) = K phi(d_-), dC/dK = -N(d_-) + phi_pdf(d_-) w'/(2 sqrt w). Hence:

```text
CDF(k) = 1 + dC/dK = N(-d_-) + phi_pdf(d_-) * w'(k) / (2 sqrt(w(k)))
```

Buckets are CDF differences at the edges. No grid, no floor and no renormalisation are needed.

**Term-structure exponent.** Under the power law phi = eta theta^(-gamma), psi = eta theta^(1 - gamma), so gamma = 1 - slope of ln psi on ln theta [derived].
- Measured on live fits: gamma = 0.53 (BTC) and 0.54 (ETH); rho from -0.21 to -0.32 (BTC) and -0.10 to -0.22 (ETH); eta from 0.90 to 1.29.
- GJ Remark 4.4: for gamma > 1/2, condition 2 fails as theta -> 0, so psi must be capped at psi_max. That is the reason for the min() in every extrapolated psi below.
- The repo's fixed-z rule is gamma = 1/2. The live estimate favours it over Corbetta §5.2's fixed-k rule; the two differ by 7.4 points per bucket at 1 h. All gamma estimates come from slices of 10.7 h and longer, so behaviour at 1 h is extrapolated.

**Fit.**
- Data: the same OTM marks with |z| <= 4.
- Solver: scipy `least_squares(method="trf")` on (rho, u) in [-0.95, 0.95] x [1e-4, 1 - 1e-6], with theta from the anchor.
- Residuals: sqrt(exp(-z_i^2/8)) * (sqrt(w(k_i)/T) - iv_i).
- Acceptance: success, RMSE <= 5 vol points, and min g >= 0 on a grid over +/- 30 sqrt(theta). Measured live: 7 function evaluations, 5.0-8.5 ms per slice.

**Fallbacks, in order.**
1. n >= 5 and the fit is accepted: use it.
2. 2 <= n < 5, or the fit is rejected: theta from the anchor, (rho, eta) borrowed from the nearest accepted slice of the same asset, psi = min(eta sqrt(theta), psi_max).
3. 0-1 quotes: drop the options component for that horizon; the pool renormalises as today.

Live chains had 13-23 strikes within |z| <= 4 at the first four expiries, so fallback 2 is rare.

**Numerical stability.**
- R >= sqrt(1 - rho^2) >= 0.31 for |rho| <= 0.95, so w'' is bounded.
- w > 0 everywhere, because theta > 0 and 1 + rho phi k + R > 0 (GJ eq. 4.1).
- Evaluate phi_pdf(d_-) through exp(-d_-^2/2) with d_- clipped to +/- 38, which underflows cleanly.
- The CDF is exactly monotone when g >= 0.
- CDF(+30 sd) = 1 to 1e-9. CDF(-30 sd) < 1e-8 holds only for theta < about 0.005: at theta = 0.03 (about one month) it is 6.8e-6. Tests must respect this.

**Latency.** 56 µs for 501 bucket edges, against 2.4-3.6 ms for today's `risk_neutral_distribution` [measured]. End to end, the gain is about 5-6x, because the kernel still needs a density grid (about 0.4 ms). This is irrelevant at 60 requests per minute.

**Calendar consistency between slices.** Corbetta §5.1 interpolates linearly in theta, psi and rho psi. Corbetta calls its §2.2 condition |rho2 psi2 - rho1 psi1| <= psi2 - psi1 "necessary and sufficient". Numerically it is not: 105 of 2,729 butterfly-valid pairs that satisfy it still have crossing total variance, with a worst relative undershoot of 53% [measured]. Adding psi2 <= psi1 theta2/theta1 gave 0 crossings in 9,841 pairs. That is numerical evidence, not a proof. Interpolate only when both hold; otherwise use the nearer slice.

#### 3.1.4 Upgrade: variance clock (seasonality)

**Measurement** [measured; 2,000 Binance BTCUSDT 1 h bars, 2026-09-10 to 2026-12-02]:
- The weekday Garman-Klass variance profile runs from 0.46x to 2.94x the mean. The peak is 14:00 UTC and the troughs are 06:00 and 10:00 UTC.
- Weekend variance is 0.675x weekday.
- The next-hour true-to-flat variance ratio r runs from 0.45 to 2.96.
- In-sample Gaussian log-score loss, E[0.5 (r - 1 - ln r)] [derived: KL between zero-mean Gaussians with variance ratio r], is 0.070 nats per observation.
- Per-hour standard errors reach 0.42, so the out-of-sample gain is smaller.
- `forecaster.py:208-222` iterates HAR bar by bar with no hour-of-day term. The options short end is flat-forward.

**Model.**

```text
y_h        = ln(GK variance of bar h + floor)
y_h        ~ c0 + sum_{j=1..3} [a_j cos(2 pi j hod/24) + b_j sin(2 pi j hod/24)] + d * weekend     (ridge, lambda = 1)
v(hod, we) = exp(fitted) / mean_weekday(exp(fitted))
v         <- 1 + n/(n + n0) * (v - 1),   n0 = 500 hours                                          (shrinkage)
V(t0, t1)  = integral of v over [t0, t1], piecewise constant per clock hour, fractional ends
```

V is additive and V(t, t) = 0 by construction [derived].

**Use in options.**

```text
lambda   = V(now, now + t) / V(now, T1_eff)                        (variance-time fraction)
theta_t  = lambda * theta1
psi_t    = min(psi1 * lambda^(1 - gamma), psi_max(theta_t, rho1)),   rho_t = rho1
```

Between slices, the Corbetta interpolation weight is taken in variance time, alpha = (V(now, t) - V(now, T_i)) / (V(now, T_{i+1}) - V(now, T_i)). The calendar check of §3.1.3 still applies.

**Use in HAR.** Each bar's forecast variance is multiplied by v(hod_b) / mean_day(v). This preserves the daily total.

**Effect on daily topics.** A daily topic settling at 00:00 and viewed from 10:00 UTC has a variance share of 0.727, against 0.636 under flat time: a 7% volatility understatement [measured].

**Limitations.**
- The options component is one leg of a 50/30/20 pool, so the pooled gain is smaller than the component gain.
- The profile is non-stationary: macro release times and DST shift the US open.

**Interaction with §3.2.4.** The intra-hour activity ratio contains the same seasonality. If both are enabled, R must be measured against the seasonal expectation (see §3.2.4), or it double counts.

#### 3.1.5 Upgrade: Deribit settlement TWAP correction

**Derivation** [derived, Monte Carlo 0.669 vs 0.667]. If the settlement is the average of B over [T - tau, T]:

```text
Var(ln TWAP) = sigma^2 [ (T - tau) + tau/3 ] = sigma^2 (T - 2 tau / 3)
T_eff        = T - 2 tau / 3
```

With tau = 30 min, the slice's point variance rate is understated by T/T_eff:

| T | 0.75 h | 1 h | 2 h | 4 h | 10.7 h |
|---|---:|---:|---:|---:|---:|
| Variance factor | 1.80 | 1.50 | 1.20 | 1.09 | 1.032 |

Fitted slices are converted to point variance before use:

```text
theta_pt = theta * T / T_eff
psi_pt   = min(psi * (T/T_eff)^(1 - gamma), psi_max(theta_pt, rho))
```

With the quadratic smile, scale sigma by sqrt(T/T_eff).

**Venue facts are [unverified].** The Deribit support pages returned HTTP 403. Two points come from search snippets and memory only:
- that settlement is a 30-minute index TWAP from 07:30 to 08:00 UTC;
- that mark IV is quoted with T measured to 08:00.

**Where it matters.** A 0.5-2 h slice exists only between 06:00 and 07:30 UTC, about 6% of hours. There, hourly topics' options volatility is understated by 9-34%. Elsewhere the error is 1-4%.

#### 3.1.6 Kernel: what changes and what does not

**The variance target.** `pricing_kernel.py:143-148, 185, 242` matches the full-density Var_Q of log-moneyness. On BTC 10.7 h, the artifact tail inflates Var_Q by 24% (3.73e-4 vs 3.01e-4), and the fitted ratio becomes 1.54 instead of 1.39 [measured]. But the P-bucket difference at 1 h is mostly the Q shape (5.37 points in Q alone); the kernel target adds only about 0.6 points. Once SSVI removes the artifact tails, most of the inflation disappears.

The robust alternative [derived from the code's own target] replaces Var_Q in the target with the ATM total variance theta_t:

```text
Var_P* = Var_HAR^lambda (theta_t / rho0)^(1 - lambda)
r*     = theta_t / Var_P* = (theta_t / Var_HAR)^lambda * rho0^(1 - lambda),   clipped to [1, kernel_max_ratio]
solve xi (existing brentq + Newton on gamma) so that Var_P(full) / Var_Q(full) = 1 / r*
```

For a Gaussian Q this reduces to the existing closed form xi = (r - 1)/(2 s^2) (`pricing_kernel.py` docstring).

**Asymmetry a = 0.3.**

Its *direction* is supported at 2-27 days [paper]:
- Almeida, Grith, Miftachov and Wang find a kernel above 1 for returns below -20% and below 1 above +20%.
- Winkel and Härdle say the premium is paid "to insure themselves against falling prices", and only to a lesser degree against rises.

Its *magnitude*, and any transfer to 1-30 h, is unsupported. It is also not identifiable from Glimpse outcomes. In an idealised simulation with known Q and a correctly specified tilt, the SD of a-hat is 0.43 at 720 hourly outcomes, 0.24 at 2,160 and 0.11 at 8,640 (one year) [measured]. Keep it as a documented prior. Do not zero it on literature grounds: the first pass's argument for zeroing misread Almeida's 52.3% as a variance-premium share, when it decomposes the first-moment return premium.

Almeida's regime figures [paper]:

| Regime | Var_Q / Var_P |
|---|---:|
| Overall | 0.72/0.58 = 1.24 |
| High volatility | 1.16 |
| Low volatility | 1.59 |

The overall ratio supports `kernel_prior_ratio = 1.25`. The ordering by volatility level is a caution against the "fear strengthens the kernel" narrative in the docstring (`pricing_kernel.py:38-42`), not a contradiction of it: that narrative describes IV spiking relative to RV, not the volatility level. The docstring should state the horizon mismatch. Its Christoffersen-Heston-Jacobs citation is [unverified, from memory].

**Learned tilt: skip.**
- Only ln rho0 is identifiable: SD 0.063 (nu = 8) to 0.079 (nu = 4.5) at n = 720, in the best case [measured].
- It is collinear with the pool-level `tau`.
- Most apparent miscalibration is structural (smile model, seasonality, TWAP), which a tilt would absorb noisily.

#### 3.1.7 Smaller density items

- **Carry** is ln(F_deribit / spot_bot) / T (`options_density.py:233-239`), so any venue basis leaks into it. The parser drops `estimated_delivery_price` and the bid/ask fields (`external_feeds.py:392-412`).
- `get_book_summary` rows have `bid_price` and `ask_price` in coin, but no `bid_iv` or `ask_iv`. Spread weights need IV inversion.
- **Mean-IV fallback** (`:168-172`): rare, biased upward for a convex smile.
- **VOL_FLOOR kink** (`:176-180`): needs a - 4|b| < 0.03, practically unreachable.
- **Tests are tautological.** `tests/test_options_density.py` generates chains from the quadratic family it fits (`:32-53`, `:145-152`) and never checks g.

### 3.2 Spot anchor, microstructure and intra-hour variance

#### 3.2.1 The quote-currency bug [measured]

`MarketDataHub._spot` (`external_feeds.py:539-559`) takes `statistics.median` over Binance `*USDT` quotes (`:189-193`) and Coinbase/Kraken USD quotes (`:251-255`, `:299-303`). The 1% outlier filter (`:554`, tolerance `:478`) cannot see a 13 bp gap.

Public tickers on 2026-12-03:

| Asset | Binance vs Coinbase | Binance vs Kraken |
|---|---:|---:|
| BTC | +17.4 bp | +12.0 bp |
| ETH | +13.2 bp | +8.5 bp |
| SOL | +11.2 bp | +12.5 bp |
| PAXG | +12.7 bp | +13.3 bp |

Kraken USDT/USD was 0.99873 (+12.7 bp). The two USD venues themselves differed by up to 5 bp.

**What the median returns:**
- All three venues healthy: the higher USD venue.
- One USD venue down: the mean of Binance and the other USD venue, about 6.5 bp high.
- Only Binance up: about 13 bp high.

**Cost of a location error** delta, against a Gaussian with the same sigma [derived]:

```text
KL = 0.5 (delta / sigma)^2   nats
```

For delta = 13 bp, with sigma_1h = 49 bp (BTC) and 25 bp (PAXG) measured from 60 days of 1 m bars:

| Case | Max bucket move | KL |
|---|---:|---:|
| BTC 1 h, $200 buckets | 4.2 pts (7.4 at the mean 33 minutes left) | 0.035 nats |
| PAXG 1 h, $10 buckets | 12.3 pts | 0.135 nats |
| BTC 24 h, $1,000 buckets | 0.87 pts | — |

The full range across assets is 0.017-0.135 nats per forecast. Today this cost is paid only during venue outages, unless Glimpse settles on a USDT venue, in which case it is paid all the time.

#### 3.2.2 Settlement-source identification

The whitepaper says only that a market settles at the close of the hourly candle ending at its scheduled end time; no venue is named [paper]. The resolved-markets page gives `resolved_option_id` but no settlement price [paper].

The direct test uses the winning bucket. For each resolved topic and each candidate (source s, convention c), check whether the candidate's price falls in the winning bucket. Let pi_j be the posterior of candidate j:

```text
in_j        = 1{ lo_win < P_j(end_time) <= hi_win }
log pi_j   += log(1 - eps) if in_j else log(eps),       eps = 0.02 (convention noise, prints near an edge)
discriminating resolution: in_j differs across candidates
LR per discriminating resolution = (1 - eps)/eps = 49  (ln 49 = 3.9 nats)                           [derived]
fraction discriminating ≈ |basis| / bucket width                                                   [derived]
```

For a $77 basis, the fraction discriminating is 38.5% on BTC hourly ($200), 7.7% on BTC daily ($1,000), and about 48% on gold hourly (13 bp against 27 bp buckets).

With a uniform prior over m candidates, a 0.99 posterior needs ln(99 (m - 1)) / 3.9 discriminating resolutions: two for m = 3 [derived]. The blueprint gate (posterior > 0.99 **and** at least 20 discriminating resolutions **and** a candidate hit rate >= 0.95) is deliberately conservative, because:
- (source, convention) pairs multiply the candidates;
- Coinbase and Kraken (about 1 bp apart) will almost never discriminate.

If no candidate reaches a hit rate of 0.95, the oracle is probably a proprietary index. Report the residual basis distribution instead.

This direct test is far more powerful than a log-score comparison of shifted forecasts. That comparison needs about 250 (2 sigma) to 560 (3 sigma) BTC hourly resolutions, because its per-topic SD is 0.26 nats against a mean difference of 0.033 [measured].

**Unverified:** whether Glimpse "Gold" settles on PAXG or on XAU. A PAXG-XAU basis would be a second anchor problem of the same kind.

#### 3.2.3 Micro-price, OFI and VPIN: what pays and what does not

**Micro-price** (Stoikov 2018: P_micro = M + sum_i g^i(I, S), with g^1 = (1 - Q)^-1 R^1 K and B = (1 - Q)^-1 R^2) [unverified in this run; the slides were read by the first pass]. It is bounded by about half the anchor venue's spread.

Half-spreads [measured]:

| Venue | Asset | Half-spread |
|---|---|---:|
| Binance | BTC | 0.00084 bp |
| Binance | ETH | 0.030 bp |
| Binance | SOL | 0.70 bp |
| Binance | PAXG | 0.0137 bp |
| Kraken | BTC | about 0.79 bp |
| Coinbase | PAXG | about 1.07 bp |

The median anchor is a USD venue. The 1 h bound is therefore 0.26 points (BTC, 1.3e-4 nats) and about 1 point (PAXG). That is 0.5-2 orders of magnitude below the 3-point minimum edge. Estimating it would also need event-level top-of-book data, which 15 s REST snapshots are not. **Skip.**

**OFI.** Cont, Kukanov and Stoikov define a per-event flow and sum it over Delta t = 10 s [paper, §2-3]:

```text
e_n   = q^B_n 1{P^B_n >= P^B_{n-1}} - q^B_{n-1} 1{P^B_n <= P^B_{n-1}}
      - q^A_n 1{P^A_n <= P^A_{n-1}} + q^A_{n-1} 1{P^A_n >= P^A_{n-1}}           (CKS §2)
OFI_k = sum_{n in k} e_n                                                        (CKS §2, Delta t = 10 s)
dP_k  = beta OFI_k + eps_k,   beta = c / AD^lambda + nu                          (CKS eqs. 2-3)
```

The contemporaneous R^2 averages 65% (35-60% with price-changing events excluded) [paper, §3.2].

`flow_toxicity.py:95-100` reproduces e_n symbol by symbol, but applies it once to REST snapshots at least 15 s apart (`forecaster.py:885-888`, `config.py:81`). It is a coarse proxy.

Its value at this venue's horizons:
- A 1 bp drift is worth at most 0.33 points at BTC 1 h (2e-4 nats) [measured].
- The noise drift is about 0.2 bp when phi ≈ 0. It reaches about 4 bp near the phi = 0.95 clip, because `ofi_drift` multiplies by (1 - phi^n)/(1 - phi), which can reach 20 (`flow_toxicity.py:207-213`).

**Hygiene, not more modelling:**
- Tag venues and reset state on a venue change (§4).
- Bound the drift absolutely at 3 bp.
- Gate it on the t-statistic of the EW ridge beta, se = sqrt(s2 / n_eff / (S_xx + ridge)).

**VPIN.** Out of sample on 60 days, across BTC, ETH and PAXG and horizons of 1 h, 4 h and 24 h, the repo's VPIN excess changed QLIKE by between -0.009 and +0.009, with an unstable sign [measured]. The `toxicity_variance_kappa = 0.15` bump (`config.py:105`, `forecaster.py:617-619`) has no measured value. Set it to 0.

#### 3.2.4 Intra-hour variance nowcast

**The gap.** HAR and GJR-GARCH see only closed hourly bars (`external_feeds.py:236`, `forecaster.py:839-848`). Up to 59 minutes of the current hour is invisible, and for hourly markets that is the whole horizon. For BTC and ETH, the options component (weight 0.5, refreshed every 30 s) partly compensates.

**Functional form [derived; paper for the dynamics].** For an exponential Hawkes process the intensity obeys:

```text
d lambda = beta (mu - lambda) dt + n beta dN
```

This is Bacry-Mastromatteo-Muzy eq. (8) with the baseline mu restored; the paper prints it without mu. Taking expectations:

```text
E[lambda_{t+s} | F_t]   = Lambda + (lambda_t - Lambda) e^{-kappa s},   Lambda = mu/(1 - n),  kappa = beta(1 - n)
E[N(t, t+H) | F_t] / (Lambda H) = 1 + (lambda_t/Lambda - 1) * (1 - e^{-kappa H})/(kappa H)
```

Combined with BMM footnote 6 (volatility at scale T proportional to N_T^(1/2)), this gives the multiplier. Monte Carlo agrees within 1%.

Only the form is used. The fitted tau is an empirical relaxation time (18-240 min), not a trade-level kernel.

```text
a_j   = activity of closed 1 m bar j:   r_j^2 (source "rv", from closes already parsed)
                                        or trades (source "trades", kline field 8)
e_J   = (1 - d) sum_{j <= J} d^{J-j} a_j,     d = 2^(-1/hl),  hl = 5 min
abar  = mean a_j over the last COMPLETED candle interval (the bar HAR last saw)
R     = clip(e_J / max(abar, eps), 0.4, 8)
g(h)  = (1 - e^{-h/tau}) / (h/tau)            (g = 1 - h/(2 tau) when h/tau < 1e-6)
m(h)  = clip(1 + (R - 1) g(h), 0.6, 2.5)
var  <- var_HAR(h) * max(m(h), 1 + kappa_var * s_vpin)       (max, not product: no double count)
```

**With the variance clock on (§3.1.4) [derived].** Replace abar by abar * v(hod_now)/v(hod_lastbar), so that R measures activity relative to what the clock already predicts.

**Out-of-sample evidence** [measured; 60 days of Binance 1 m data; overlapping 5-minute-step windows]. The baseline is an RV-HAR with seasonality, **not** the repo's Garman-Klass log-HAR, and it has no options component:

| Asset / horizon | trades, fitted tau | rv, fitted tau | rv, tau fixed at 90 min |
|---|---:|---:|---:|
| BTC hourly | -0.044 | -0.061 | -0.003 |
| ETH hourly | -0.145 | -0.146 | +0.028 |
| PAXG hourly | -0.036 | -0.238 | -0.217 |
| PAXG 4 h | -0.028 | -0.075 | -0.154 |
| BTC 24 h | -0.013 | -0.013 | -0.011 |

Values are dQLIKE. Delta log-score ≈ -dQLIKE / 2 [derived from the Gaussian log score]. The single-model gain is an **upper bound** of about 0.003-0.07 nats per forecast. The pooled gain is diluted, because the multiplier reaches only HAR (weight 0.3, or 0.6 on SOL/PAXG), GJR (0.2/0.4) and half of the kernel target.

tau must be fitted per asset and per source: with a fixed tau, the rv source hurts ETH hourly.

**Do not map R to Student-t nu.** The first pass's 7e-4 kurtosis argument is refuted. It assumed Var N / E N = 1/(1 - n)^2 ≈ 25, but measured hourly trade counts have Var N / E N of about 9.0e4 (BTC), 6.9e4 (ETH), 1.9e4 (SOL) and 3.5e3 (PAXG) [measured].

The reason to skip still holds, for a different reason. The count-mixing excess kurtosis 3 Var N / E[N]^2 [derived via K_X(u) = K_N(K_J(u))] is about 0.5-1.4 conditional on the previous hour. The existing rule (`forecaster.py:391-394`) already uses the empirical bar kurtosis (about 15 for BTC, giving nu ≈ 4.4 at 1 h), which dominates.

### 3.3 Execution, sizing and calibration

#### 3.3.1 LS-LMSR identities used below [paper, derived]

From Othman's thesis, ch. 6 (OPRS = LS-LMSR) [paper], with `lmsr.py` checked against them:
- The thesis price and `marginal_prices` agree to 7e-15.
- Propositions 15 and 16: prices at k·1 sum to 1 + alpha n ln n, and that is the maximum.

```text
p_i      = 100 [ w_i + alpha H(w) ],    sum_i p_i = 100 (1 + n alpha H)
w_i      = p_i/100 - (sum p/100 - 1)/n                          exact inverse            [derived]
C(q0 1)  = 100 q0 (1 + alpha n ln n)        = 12,000 sats (n = 500) and 14,839.06 sats (n = 650) at q0 = 40
ln S     = kappa(w) = (1/alpha - sum ln w)/n,    C(q) = 100 b kappa(w)                    [derived]
b        = k (1 - alpha L') / (L' - L)       from a k-contract trade, L = (q_i - q_j)/b      [derived]
```

**Money bound [derived].** On a cost-function market, moving the market from m to q under the truth p earns b[KL(p||m) - KL(p||q)] in expectation. A log-score improvement Delta is therefore worth at most 100 b Delta sats per topic traded fully to belief:
- hourly topics (b ≈ 37): 22-150 sats for Delta = 0.006-0.04;
- daily topics (b ≈ 15): 4-15 sats.

This is exact for plain LMSR traded to belief. On LS-LMSR, b moves with q, and fees, fractional Kelly and two candidates per topic reduce the realised share. The guess of 10-30% realisation is [unverified].

#### 3.3.2 The joint problem and what the basket actually buys

The exact problem:

```text
max_delta  G(delta) = sum_j p~_j ln W_j(delta)
W_j        = W0 - K(c(delta)) + pi (h_j + delta_j),    pi = 98,  c = C(q + delta) - C(q)
K(c)       = max(c + m, (1 + f) c),    m = 1 sat,  f = 0.02
s.t.       (1+f) AS_i(delta) + cb_i <= 0.15 E;   K + sum cb <= 0.35 E;   K <= cash;   delta_i <= ladder_max
```

**Concavity [derived].**
- c is convex, because C is convex.
- K+ = max(c + m, (1 + f)c) is convex.
- W_j is affine minus convex, and ln is concave and non-decreasing, so G+ is concave.

The only non-concavity is the jump at delta = 0, so the optimum is max{G(0), max G+}. Strong duality holds (concave objective, convex constraints, Slater at delta = 0), so the budget can be imposed exactly by bisection on mu in max G+ - mu (1 + f) c.

The fee kink sits at c = m/f = 50 sats. Solve on (1 + f)c first; if c* < 50, compare against the c + m branch and against no trade.

**Gradient** [derived; matches `robust_kelly.py:278-284`, finite-difference error about 4e-6]:

```text
dG/d delta_i = pi p~_i / W_i - (1 + f) price_i * sum_j p~_j / W_j
```

**What the basket buys.** The fixture has b = 27.5, prices 4.98/21.02/36.18/28.07/10.21 and a model of 0.01/0.07/0.38/0.36/0.18 [measured]:

| Plan | Legs | All-in (sats) | E[profit] (sats) |
|---|---|---:|---:|
| Joint, eps = 2e-4, W0 = 35,000 | 19.85 / 24.66 / 32.38 | about 1,972 | 208 |
| Production single path, repeated evaluations | 7 / 8 / 20 (3 fills on 3 buckets) | 755 | 141 |

The single path never hits the 120 s per-bucket cooldown here.

The joint engine's extra 67 sats (+48%) costs 2.6x the capital. It comes from contracts with 0-3 points of marginal edge: the single path refuses those (`min_raw_edge_points = 3`), while the basket has no per-contract gate (`risk_manager.py:346`, `per_trade_thresholds=False`). Those contracts are the most exposed to model error. The advantage is therefore conditional on belief shrinkage (§3.3.3), and routing singles through the basket is only a "maybe".

**Stake shrinkage is inert at live depth** [measured]:
- At equity 100k sats, the single-path Kelly budget is 3,353 sats against a 254-sat trade.
- In the basket, W0 = 35,000 vs infinity changes the legs by about 5%.
- The KL radius eps = 2e-4 changes them by 4.2-4.8%.

The bot effectively trades to the risk-neutral point with full trust in p.

#### 3.3.3 Belief shrinkage toward the market

**Binary case [paper].** Beygelzimer, Langford and Pennock, eq. 3: lambda-fractional Kelly equals full Kelly with belief lambda p + (1 - lambda) p_m (binary contract, fixed price).

**Transfer to LS-LMSR [derived, linear impact s ≈ w(1 - w)/b].** If p-hat = p + e with Var e = sigma^2, the expected-growth-optimal target is m + lambda* (p-hat - m), with:

```text
lambda*      = (p - m)^2 / ((p - m)^2 + sigma^2)
plug-in      lambda_i = max(0, 1 - sigma_i^2 / (p-hat_i - w_i)^2)        since E(p-hat - w)^2 = d^2 + sigma^2
learned      lambda_key = argmax_{lambda in [0,1]} sum_t d^age ln( lambda p_t(y_t) + (1 - lambda) w_t(y_t) )   (concave)
p~           = lambda p + (1 - lambda) w,     w = book.probabilities()   (not prices: prices carry alpha H and fees)
```

This matches the leading-order shrinkage of Rising and Wyner, Thm V.2, lambda_RW = tr Sigma / (n ||mu - r_f||^2) + O(1/n^2) [paper]. The ratio above is the exact minimiser of their squared-error criterion [derived], and k = 1 - lambda_RW. Their Thm V.1 shows that a shrunk mean is fractional Kelly.

Using between-component variance as sigma_i^2 is a **heuristic proxy**: component disagreement is not estimation error against the truth. The learned per-key lambda is the defensible part.

With lambda = 0 there is never a trade, because 98 w - 102 (w + alpha H) < 0 [derived]. Use one uncertainty mechanism: when shrinkage is on, set the KL radius to 0, and keep `kelly_fraction` only as a risk cap.

#### 3.3.4 Calibration: the temperature bug and frozen weights

**Temperature [measured, derived].** The chain is:
1. `forecaster.py:716-720` applies tau to the pool.
2. `strategy.py:436` and `backtester.py:443` store that tempered pool.
3. `calibration.py:238-243` fits tau on it.
4. `view()` (`calibration.py:195-201`) applies the result as an absolute temperature.

Because tempering composes multiplicatively (applying t2 after t1 equals applying t1 t2), the loop's fixed point is tau_applied = sqrt(tau*).

The fix is to store and fit on the raw pool. In an 8-seed simulation (raw N(0, 1.3), truth N(0, 1), 400 topics):

| Stored pool | Applied tau, mean | Seed sd | Target |
|---|---:|---:|---:|
| Tempered (today) | 1.32 | 0.11 | sqrt(tau*) ≈ 1.31 |
| Raw (fix) | 1.61 | 0.16 | tau* ≈ 1.69-1.71 |

The raw-pool result sits below tau* because of the ridge and the n/(n + 30) shrink.

Sampling error [derived]: Var_p(ln p) = 0.5 per topic for a finely bucketed Gaussian. The Kish effective n at discount 0.98 with a 300-topic buffer is about 98.6, so SE(tau) ≈ 1/sqrt(0.5 n) ≈ 0.14. A single-seed "within 0.15" test therefore fails about 3 times in 8. Test the mean over at least 8 seeds instead.

**Weights.** Fixed-share exponential weights on multi-class Brier (`calibration.py:212-234`, eta <= 0.25, share 0.02) cannot move on 500 buckets [measured]:
- The per-topic Brier gap between a good and a biased component is 0.0017-0.0021.
- The stationary log-weight deviation is eta Delta / alpha ≈ 0.025-0.11.
- After 1,000 topics, the weights are 0.339 / 0.326 / 0.335.
- A log-score Bayes posterior puts 0.988 on the good component by topic 100.

Kelly growth against the market is E[ln p~(y) - ln w(y)]. By Bernardo (1979), every proper local score is equivalent to the log score (as cited in Gneiting and Raftery, §3) [paper]. So the pool weights, tau and lambda should all be learned on the log score.

Grid Bayes [derived design]:

```text
G       = { w in simplex(M) : w = k/10 }             M = 4 components (calibration.py:60-67) -> C(13,3) = 286 points
L_g    <- d L_g + ln( sum_m w_{g,m} pbar_{m,y} ),     pbar_m = (1 - eps) p_m + eps/n,   eps = 1e-3,  d = 0.99
weights = sum_g pi_g w_g,   pi_g ∝ exp(L_g - max L)          regret <= ln |G| ≈ 5.7 nats (undiscounted)
sleeping component (e.g. options_rnd on SOL): replace p_m by the pool of the awake components
```

**Lead time.** `strategy.py:429-441` keeps the last forecast made at least 600 s before expiry, and `record()` overwrites it (`calibration.py:205-207`). tau and the weights are learned at about a 10-minute lead but applied at leads from 4 minutes to 30 hours (`config.py:67-68`). The size of the resulting error has not been measured.

**Recalibration families.**
- **Beta calibration** [paper: Kull, Silva Filho and Flach 2017], applied to the pooled CDF:

  ```text
  R(u)  = 1 / (1 + exp(-(c + a ln u - b ln(1 - u)))),   a, b > 0
  dR/dc = R(1 - R),   dR/da = R(1 - R) ln u,   dR/db = -R(1 - R) ln(1 - u)        [derived]
  p'_i  = R(F(hi_i)) - R(F(lo_i))
  ```

- **Dirichlet calibration**, softmax(W ln q + b) [paper: Kull et al. 2019, eq. 7], needs K^2 + K = 250,500 parameters at K = 500. Skip.
- **Isotonic recalibration** [paper: Kuleshov et al. 2018] is piecewise constant and creates zero-mass buckets, which give infinite log loss and an invalid Kelly bet. Skip.

### 3.4 Venue, SDK, recording and replay

#### 3.4.1 Recording is the binding constraint

**The record loop dies.** `cli.py:285-289` calls `asyncio.wait_for(iterator.__anext__(), 5.0)`. A timeout cancels the async generator, so the next `__anext__` raises `StopAsyncIteration` and the loop breaks. Reproduced on Python 3.12.10: `['timeout', 'STOP']`. The Glimpse feed sends updates only on trades, so any 5-second lull ends the recording silently.

Further `record` defects:
- Only topics known at start are recorded (`:290`).
- `data.topic_id` is never used as a fallback.
- The starting books are discarded (`:271-274`).
- Winners come from a single unpaginated resolved page (`:240-247`).

**The SDK recorder.** `MarketRecorder` (`glimpse_markets/forecasting/recorder.py:33-53`) writes {local int ts, topic_id, option_id, price}, including binary quotes. It drops shares, alpha, pot_size, the server timestamp, batch_id and no_price, and opens the file once per row.

**Replay is limited by rounding, not by the inverse.** `book_from_prices` assumes w ∝ price (`lmsr.py:252-258`); the exact inverse is in §3.3.1.

On unrounded prices the error is large: total variation (TV) 0.28 with a 13.9-point error at the mode on a peaked book, and TV 0.37 on a wide book [measured]. But recordings hold integer-rounded `yes_price`. On those, both methods give the same error: TV about 0.01 on a peaked book, and about 0.25 on a wide book where 391 of 500 buckets round to 0 [measured]. The closed form does not rescue rounded recordings. The fix is to persist q: every Glimpse source carries full share vectors (WS `MarketUpdateData`, the v2 active page, `market_quotes`).

Other replay errors:
- `book_from_prices` defaults to `alpha_for(len)` (`lmsr.py:242`). For SOL that is 4.75e-4 instead of `GLIMPSE_ALPHA` = 6.44e-4, and `backtester.py:402-404` passes no alpha. Near the mode this misprices SOL by 6-8% in a replay-style test, and by up to 15% per ARCHITECTURE.md §11, depending on the density's shape.
- One b = 35 is used for every batch (`config.py:163`). Daily topics have b = 13-18, so daily capacity and profit are overstated by about 2-2.7x.
- `_winner` settles from the last spot sample at or before the end time, however stale (`backtester.py:303-327`). A `None` winner is booked as a loss (`:374`).
- `FastInputs(spot, None, None, None, ...)` (`backtester.py:427`) means the options component, the flow signals and funding never run in replay.

#### 3.4.2 Live-path state errors

All of these were confirmed in code. None of them changes `dry_run`, the dual live opt-in, the single-submission lock or the `Millisats`/`PriceUnits` separation; the fixes extend the existing lock-and-reconcile path.

1. **5xx on a mutating POST.** The SDK maps only `httpx.TransportError` to `GlimpseAmbiguousTradeStateError` (`client.py:112-115`, `async_client.py:110-111`). A 502 becomes `GlimpseServerError`, which `execution.py:163-164`, `:243-244` and `:340-341` treat as a plain rejection: no lock, no intent reconcile, no `_after_trade`. If the trade landed, the next drift reconcile adopts it with `cash_flow` 0 (`risk_manager.py:437-443`).
2. **Unparsable 2xx.** pydantic rejects 18034.5 for int/Millisats fields. `ValidationError` is a `ValueError`, and nothing in `execution.py`, `_guarded` (`strategy.py:349-358`) or `reconcile` (`risk_manager.py:402-403`) catches it. The SDK runner re-raises `task.result()`, so the bot crashes and a landed trade is left unbooked.
3. **Exit success inferred from any HTTP 200** (`execution.py:352-368`). `_PROCEEDS_KEYS` falls back to `total_cost_millisats` (`:48`). Whether the server reports gross or net proceeds is undocumented, so `ledger.py:301` may subtract the commission twice [unverified]. This path has never run live.
4. **Wallet fallback.** An unparsed wallet silently falls back to the ledger's paper cash (`strategy.py:393-396`), and entries are not blocked. The wallet is polled every 45 s and not adjusted after fills. The ledger's 100,000,000-msat equity rows are consistent with the fallback having been used, but a real balance of exactly 100k sats would look the same [unverified].
5. **No sanity check on server estimates** (`lmsr_optimizer.py:306-312`). Record 213 quoted 24 contracts at 1,484,792 msat and 20 at 237,462 msat: 311.8 sats per marginal contract, against a maximum marginal price of 100 (1 + alpha ln 500) = 100.4 [derived]. It was harmless, because that point was rejected on expected profit.
6. **Commission rounding.** The server floors commission to whole millisats: 150,643 -> 3,012; 1,484,792 -> 29,695; 57,488 -> 1,149; 182,528 -> 3,650. `lmsr.py:99,104` uses `round()`. The error is at most 1 msat.

**A refuted fix.** The first pass proposed aborting an order "if a WS update arrives between estimate and send". On the main path that check cannot fire. The SDK quote loop is sequential (`glimpse_markets/strategy.py:120-122`: `async for update in stream: await on_quote(update)`), so no message is consumed while an `on_quote`-driven evaluation is in flight. A real staleness check needs either a decoupled reader task or a `market_quotes` re-check, which costs one request.

#### 3.4.3 Rate-limit and latency budget for the upgrades

**Glimpse budget.** The bot throttles to 50 of the 60 requests per minute (`config.py:43`; SDK `exceptions.py:71`, `ratelimit.py:11`). The upgrades add:
- `record` REST snapshots: 6 per minute, during recording only.
- Paginated resolution lookups: a few, only after downtime.
- Estimate-guard re-checks: one per rejected estimate.

**Other hosts.** The settlement-source check and the USDT/USD rate use public non-Glimpse hosts (Kraken, Coinbase, Binance klines).

**CPU.** The new forecast work per evaluation is about 6-9 ms for an SSVI fit once per 30 s chain refresh, 0.06 ms for SSVI CDFs, about 0.1 ms for the variance clock and about 0.1 ms for the nowcast. The forecast path stays in single-digit milliseconds.

**Hosting.** `main.bpmapi.io` is a CNAME to `bpmapi.io`, A record 64.227.18.88: DigitalOcean, North Bergen NJ, AS14061, not anycast [measured via public DNS and ipinfo]. The operator's RTT is unknown. Measure it before moving anything (§6).

## 4. Bugs and mis-specifications

Severity:
- **bug**: wrong output or wrong state under reachable conditions.
- **weakness**: mis-specified or unmeasured.
- **nit**: minor.

All rows were confirmed by the second pass unless marked.

| # | Location | Issue | Severity |
|---|---|---|---|
| 1 | `src/glimpse_quant_bot/calibration.py:238-243` (with `forecaster.py:716-720`, `strategy.py:436`, `backtester.py:443`) | Temperature fitted on the tempered pool and applied as absolute; fixed point sqrt(tau*) (applied 1.32 vs needed 1.71) | bug |
| 2 | `src/glimpse_quant_bot/cli.py:285-289` | `wait_for(iterator.__anext__(), 5.0)` kills the stream generator; recording stops at the first 5 s lull | bug |
| 3 | `src/glimpse_quant_bot/external_feeds.py:539-559` (`:189-193`, `:478`) | USDT and USD quotes in one median; the 1% outlier filter cannot catch a 13 bp basis | bug |
| 4 | `src/glimpse_quant_bot/execution.py:163-164, 243-244, 340-341` | A 5xx on a trade-mutating POST is a clean rejection: no lock, no reconcile; a landed trade is later adopted at zero cost (`risk_manager.py:437-443`) | bug |
| 5 | `execution.py` (all mutating calls), `strategy.py:349-358`, `risk_manager.py:402-403` | `pydantic.ValidationError` from a 2xx body escapes every handler and crashes the runner; a landed trade is left unbooked | bug |
| 6 | `src/glimpse_quant_bot/execution.py:352-368` (`:48`, `ledger.py:301`) | Live exit booked on any 200; proceeds fall back to the estimate; possible double commission [unverified] | bug |
| 7 | `src/glimpse_quant_bot/strategy.py:393-396` | Unparsed live wallet silently falls back to the paper bankroll; entries are not blocked | bug |
| 8 | `src/glimpse_quant_bot/lmsr.py:242` with `backtester.py:402-404` | Replay uses `alpha_for(n)` instead of `GLIMPSE_ALPHA`: SOL misprices by 6-8% near the mode, up to 15% | bug |
| 9 | `src/glimpse_quant_bot/backtester.py:303-327, 374` | Settles on spot samples of any age; a `None` winner is booked as a loss | bug |
| 10 | `src/glimpse_quant_bot/options_density.py:110-128` (junction), `:325-329` (floor) | g < 0 on 14/16 live slices; 0.02-0.96% mass silently floored; zero-density bands and a spurious far-tail hump | bug |
| 11 | `src/glimpse_quant_bot/external_feeds.py:67, 520-529, 576-585`; `flow_toxicity.py:159-164` | Untagged `OrderBook` plus venue failover: OFI pairs snapshots across venues (fake -13 bp return); `_depth` is updated before any check, so it is contaminated too | bug |
| 12 | `src/glimpse_quant_bot/options_density.py:201` | 0.5-2 h Deribit slices used without the TWAP effective-time correction (venue facts [unverified]) | bug, conditional |
| 13 | `src/glimpse_quant_bot/calibration.py:212-234` (`config.py:109-110`) | Brier fixed-share weights cannot move on 500 buckets (0.339/0.326/0.335 after 1,000 topics) | weakness |
| 14 | `src/glimpse_quant_bot/strategy.py:429-441`; `calibration.py:205-207` | Calibration scored only at a lead of at least 600 s; applied at 4 min to 30 h | weakness |
| 15 | `src/glimpse_quant_bot/backtester.py:427` | `FastInputs(spot, None, None, None, ...)`: no options surface, flow or funding in replay | weakness |
| 16 | `src/glimpse_quant_bot/config.py:163` | One backtest b = 35 for hourly and daily topics (daily b = 13-18): daily capacity overstated 2-2.7x | weakness |
| 17 | `src/glimpse_quant_bot/cli.py:271-274, 290, 240-247` | Starting books discarded; only topics known at start recorded; one resolved page | weakness |
| 18 | `.venv/.../glimpse_markets/forecasting/recorder.py:33-53` (SDK) | Persists rounded prices only; drops shares, alpha, pot, server ts; one `open()` per row | weakness |
| 19 | `src/glimpse_quant_bot/strategy.py:720, 820` | Winner lookup reads one `batch_resolved_markets_page`; after downtime a topic may never settle | weakness |
| 20 | `src/glimpse_quant_bot/options_density.py:174-180` | The quadratic cannot fit V-shaped short smiles (RMSE 2.95 vs 1.29 SSVI vs 0.91 raw SVI on BTC 10.7 h) | weakness |
| 21 | `src/glimpse_quant_bot/options_density.py:211-256`; `forecaster.py:208-222` | No intraday or weekend seasonality in options extrapolation or HAR (0.07 nats in-sample) | weakness |
| 22 | `src/glimpse_quant_bot/forecaster.py:839-848` | HAR and GARCH see only closed hourly bars | weakness |
| 23 | `src/glimpse_quant_bot/forecaster.py:612-620`, `config.py:105` | VPIN variance bump of 1 + 0.15 s has no out-of-sample value | weakness |
| 24 | `src/glimpse_quant_bot/flow_toxicity.py:207-213` | Drift cap 0.25 sigma_h grows with sqrt(h) (60 bp at 24 h); noise up to about 4 bp via the phi multiplier; no gate | weakness |
| 25 | `src/glimpse_quant_bot/forecaster.py:886`; `external_feeds.py:131-137` | Snapshots stamped with the forecast clock; stale cached books re-fed as zero observations (only when all venues fail) | weakness |
| 26 | `src/glimpse_quant_bot/strategy.py:551` | Basket fee deducted twice (`room / 1000 / (1 + fee)` against `(1 + f) cost`): budget about 2% tight | weakness |
| 27 | `src/glimpse_quant_bot/robust_kelly.py:255-261, 323` | Basket ignores holdings: a held 60 lots cut the exact 201 leg by 14% at W0 = 35k (the first pass called this a bug; corrected) | weakness |
| 28 | `src/glimpse_quant_bot/robust_kelly.py:299-309`; `risk_manager.py:344-348`; `strategy.py:558` | Budget by ray scaling; bucket cap not a bound, so one leg rejects the whole basket; one-leg optima discarded | weakness |
| 29 | `src/glimpse_quant_bot/lmsr_optimizer.py:306-312` | Server estimates not checked against the LS-LMSR price bound or the replica | weakness |
| 30 | `src/glimpse_quant_bot/pricing_kernel.py:143-148, 185, 242` | Variance target uses the tail-sensitive full Var_Q (+24% on BTC 10.7 h; about 0.6 pt at 1 h) | weakness |
| 31 | `src/glimpse_quant_bot/pricing_kernel.py:5-8, 38-42`; `config.py:92` | Asymmetry direction supported at 2-27 days, magnitude unvalidated at 1-30 h; the docstring does not say so | nit (doc) |
| 32 | `tests/test_options_density.py:32-53, 145-152` | Tests generate data from the fitted family; no g >= 0 check; no live-like fixture | weakness |
| 33 | `src/glimpse_quant_bot/flow_toxicity.py:181, 183` | `_sxx` and `_lag_xx` accumulate the same quantity | nit |
| 34 | `src/glimpse_quant_bot/lmsr.py:99, 104` | `round()` where the server floors; at most 1 msat | nit |
| 35 | `src/glimpse_quant_bot/lmsr.py:252-258` | `w ∝ price` ignores alpha H; rounding dominates on real recordings | nit |
| 36 | `src/glimpse_quant_bot/calibration.py:76-96` | `fit_temperature` floors log p at 1e-6, but `apply_temperature` keeps exact zeros | nit |
| 37 | `src/glimpse_quant_bot/options_density.py:168-172` | Mean-IV flat fallback biased upward for a convex smile; rare (live chains have 13-23 strikes) | nit |
| 38 | `src/glimpse_quant_bot/robust_kelly.py:263-285` | Returns `None` at a sub-bankroll of 3.5e8 points (about 10 BTC of equity); use `log1p` | nit |
| 39 | `src/glimpse_quant_bot/robust_kelly.py:311` | Basket legs are 0.01-granular; the docs list contracts as integers. Fractional live legs [unverified] | nit |

Not a bug, although the first pass said so: `options_density.py:22-25` and ARCHITECTURE.md:160 do not claim that Lee's cap is sufficient for no-arbitrage. They should, however, state how large the floored mass is.

## 5. Ranked implementation blueprint

**Ranking.** Expected out-of-sample log-score or P&L improvement per line of code, with the mechanism and an order of magnitude. Every magnitude has wide uncertainty. "Upper bound" means it was measured on a scratch baseline that is not the repo's pooled forecast. Items with no direct edge are ranked by the loss they prevent. Where a dependency forces a different build order, the item says so under **Needs**.

**Default policy.**
- Confirmed bugs are fixed with the fix on.
- Anything that changes a forecast or a trade decision through a new model or threshold ships **off**, or at its current-behaviour value, and is enabled only after the §7 measurement.
- Two exceptions ship on: the VPIN variance bump (#5) and the OFI bounds (#11). They only remove or bound signals that were never validated, their expected effect is at most 1e-3 nats either way, and they are reversible.

No item touches `dry_run`, the dual live opt-in, the single-submission lock, the reconciler's single-submission property or the `Millisats`/`PriceUnits` separation.

### 1. Fit the temperature on the raw pool

- **Module.** `forecaster.py`, `calibration.py`, `strategy.py`, `backtester.py`.
- **Spec.**
  - Add `pooled_raw` (after the weights, before tau) to `EnsembleForecast` and `PendingForecast`.
  - `_remember` and the backtester store `pooled_raw`, and `resolve` fits tau on it. The applied forecast stays r^tau-tempered as today.
  - Keep `TAU_BOUNDS = (0.5, 2.0)` and the n/(n + n0) shrink.
  - Add a `version: 2` field to `calibration.json`, and drop v1 buffers on load, because they hold tempered vectors.
- **Knobs.** None (bug fix).
- **Tests.**
  - Composition: applying t1 then t2 equals applying t1 t2.
  - In-loop simulation (raw N(0, 1.3), truth N(0, 1), 400 topics): the mean over at least 8 seeds of the applied tau is within 0.15 of the offline tau*.
  - Regression guard: with tempered storage, the loop settles near sqrt(tau*).
  - A v1 state file loads with an empty buffer.
- **Magnitude.** With a 1.3x over-dispersed pool, the applied tau moves from about 1.3 to about 1.6. Order of magnitude 0.01-0.03 nats per topic when the pool is mis-dispersed, and about zero when it is not. Sign-positive. About 25 LOC.

### 2. Fix the record loop

- **Module.** `cli.py`.
- **Spec.**
  - A reader task feeds an `asyncio.Queue`, and the main loop does `wait_for(queue.get(), 5.0)`. Never `wait_for(__anext__)`.
  - Use `topic_id = update.topic_id or update.data.topic_id`.
  - Add topics first seen in later universe pages.
  - Write the starting books (`_book`) as the first rows.
  - Resolve winners through the paginated lookup (#9).
- **Knobs.** None.
- **Tests.**
  - A mock stream with a 6 s gap and a 5 s timeout still records later updates.
  - A topic that appears mid-recording is recorded.
  - Starting books are present.
- **Magnitude.** No direct edge. Without it, no recording longer than the first quiet spell exists, so nothing in §7 can run. About 30 LOC.

### 3. One quote currency for spot

- **Module.** `external_feeds.py`, `config.py`.
- **Spec.**
  - `_Venue.quote`: `"USDT"` for Binance, `"USD"` for Coinbase and Kraken.
  - `MarketDataHub.usdt_usd()`: median of Kraken `USDTZUSD` (fallback `USDTUSD`) and Coinbase `USDT-USD`, with TTL 60 s and stale data allowed up to 300 s.
  - `_spot` converts every quote into `settlement_quote` **before** the median and the outlier filter.
  - If u is missing or outside `usdt_rate_bounds`, use only venues already in the settlement quote. If none is healthy, use the unconverted median, log `feed.basis_unadjusted`, and add `basis_ambiguity_nats` to `forecast.ambiguity`.
  - Diagnostics: `basis_bps = 1e4 (binance_raw / usd_median - 1)`.
  - Also convert the options forward anchor (`options_density.py:233-239`) through the same spot.
- **Knobs.** `settlement_quote: Literal["USD", "USDT"] = "USD"`, `usdt_rate_ttl_seconds = 60`, `usdt_rate_bounds = (0.95, 1.05)`, `basis_ambiguity_nats = 0.01`.
- **Tests.**
  - On a fixture with a 13 bp USDT premium, dropping either USD venue moves the converted median by less than 3 bp (today about 6.5 bp). The tolerance allows the up-to-5 bp spread between the USD venues.
  - Conversion happens exactly once under the TTL cache.
  - The 1% filter still rejects a 2% bad print.
  - With u unavailable and only Binance up, the quote is flagged and the ambiguity rises.
  - With `settlement_quote = "USDT"`, the anchor is about 13 bp higher on the fixture.
- **Magnitude.** 0.02-0.135 nats per 1 h forecast while a USD venue is down (BTC 4.2 pts, PAXG 12.3 pts maximum bucket move). If Glimpse settles on USDT, 0.035 (BTC) to 0.135 (PAXG) nats on every 1 h forecast once #7 sets `settlement_quote`. The basis was measured once and varies (8.5-17.4 bp). About 60 LOC.

### 4. Ambiguous state on 5xx and unparsable 2xx

- **Module.** `execution.py`, `risk_manager.py`.
- **Spec.**
  - Around every trade-mutating call in `enter`, `enter_baskets` and `exit`, catch `GlimpseServerError` (status >= 500), `pydantic.ValidationError`, `ValueError` and `json.JSONDecodeError`.
  - Wrap each in `GlimpseAmbiguousTradeStateError`, carrying the request path, and route it to `self._ambiguous(intent, ...)`. `_ambiguous` reads `exc.path` (`execution.py:94-100`), so wrap the exception rather than widening the signature.
  - Always call `_after_trade()` on any failure after the request was sent.
  - In `RiskManager.reconcile`, also catch `pydantic.ValidationError`, so that reconcile stays locked instead of crashing the runner.
  - 4xx stays a plain rejection.
- **Knobs.** None.
- **Tests.**
  - A fake client raises `GlimpseServerError(502)` after adding holdings: the router locks, reconciles with the intent, and books an adjustment at the expected (nonzero) cost.
  - The same holds for `ValidationError` after a fill.
  - A 400 does not lock.
  - A `ValidationError` from `portfolio_active()` leaves the risk manager locked and the runner alive.
  - Single-submission counting tests still pass.
- **Magnitude.** Tail protection. It prevents zero-cost ghost positions, which break caps and P&L, and prevents runner crashes. Its value cannot be expressed in nats; its cost is one `portfolio_active` per incident. About 45 LOC.

### 5. VPIN variance bump off; max, not product

- **Module.** `config.py:105`, `forecaster.py:617-619`.
- **Spec.**
  - `toxicity_variance_kappa` default 0.0; keep the knob.
  - When the nowcast (#14) is on, the multiplier is max(m_int, 1 + kappa s).
  - Document `toxicity_tail_kappa` as unvalidated.
- **Knobs.** `toxicity_variance_kappa = 0.0` (was 0.15).
- **Tests.**
  - With defaults, VPIN excess s = 1 and s = 0 give the same variance.
  - With kappa 0.15, s = 1 and m_int = 1.3, the multiplier is 1.3, not 1.495.
- **Magnitude.** At most about ±0.005 nats (dQLIKE ±0.009 at most). It removes unmeasured noise and prevents stacking with #14. About 12 LOC.

### 6. Backtest fidelity, quick fixes

- **Module.** `backtester.py`, `lmsr.py`, `config.py`, `server/simulation.py`.
- **Spec.**
  - Pass `alpha=GLIMPSE_ALPHA` at `backtester.py:402-404`, and make `book_from_prices` default to `GLIMPSE_ALPHA`.
  - Use the exact inverse w_i = p_i/100 - (sum p/100 - 1)/n when every price is present.
  - b per batch kind.
  - `_winner` returns `None` if the last spot sample is older than end - 120 s and `resolved_option_id` is missing.
  - A `None` winner is not a loss: mark the position at its last liquidation value and count it as `unresolved` in `BacktestResult`.
  - Add a tail-bucket convention setting shared with `server/simulation.py:578-582`.
  - Set `result.fidelity = "low"` when every price is an integer.
- **Knobs.** `backtest_liquidity_b_hourly = 37.0`, `backtest_liquidity_b_daily = 15.0`, `backtest_settle_max_staleness_seconds = 120`, `bucket_tail_convention = "clamp"`.
- **Tests.**
  - A SOL replay book has C(q0) = 14,839.06 sats at 40 contracts per bucket.
  - The exact inverse round-trips a known book's probabilities to 1e-9.
  - A topic ending after the recording appears as unresolved, not as a loss.
  - The tail convention assigns out-of-range prices to edge buckets.
- **Magnitude.** No live edge. It removes a 6-15% SOL mispricing, a 2-2.7x overstatement of daily capacity, and a stale-spot settlement bias from every replay. About 50 LOC.

### 7. Settlement-source identification

- **Module.** New `settlement_source.py`, a CLI command `settlement-source`, and diagnostics.
- **Spec.**
  - Page resolved markets per batch (#9), collecting (end_time_utc, resolved_option_id, bucket bounds from names).
  - For each candidate source (Binance USDT; one USD venue, Coinbase or Kraken; optionally the Deribit index) and each convention, fetch public 1 m klines around T. Conventions: close of the 1 m bar ending at T, open at T, T ± 60 s.
  - Update the posterior of §3.2.2.
  - Report: hit rate, signed miss distance, near-edge cases within $1, and tail-bucket wins.
  - Only after the gate passes, and only if `settlement_auto_switch` is set, write `settlement_quote` (#3) or a named single-venue anchor.
  - Daily and hourly batches are pooled per asset.
- **Knobs.** `settlement_id_eps = 0.02`, `settlement_id_min_discriminating = 20`, `settlement_id_posterior = 0.99`, `settlement_id_min_hit_rate = 0.95`, `settlement_auto_switch = False`.
- **Tests.**
  - Synthetic winners drawn from Binance with a $77 basis are identified with posterior > 0.99 within 30 resolutions.
  - Resolutions where every candidate agrees leave the posterior unchanged.
  - Missing candles are skipped.
  - When no candidate reaches the hit-rate gate, the result is "unidentified", not a switch.
- **Magnitude.** If the oracle is USDT: 0.035 nats per BTC 1 h forecast and 0.135 per PAXG 1 h forecast (§3.2.1), probably the largest single location bias available. If it is USD: it confirms the status quo. About 38.5% of BTC hourly resolutions discriminate, so the gate is met within days if hourly topics run around the clock [unverified]. About 120 LOC.
- **Needs.** #9.

### 8. Live wallet and exit hardening

- **Module.** `strategy.py`, `execution.py`.
- **Spec.**

  *Wallet.*
  - In live mode, `entries_allowed` requires a parsed wallet.
  - On the first poll, log the payload's key paths, not its values.
  - Accept only keys ending in `_millisats`, unless `wallet_key` and `wallet_unit` are configured.
  - After each live fill, invalidate the wallet and re-poll (1 request).
  - Log the wallet-vs-ledger cash difference at start.

  *Exit.*
  - If `success is False`, or an error string is non-empty, or no proceeds key is found: do not book; go through `_ambiguous`.
  - Record the key names of the first live exit response in the ledger payload.
  - `exit_proceeds_are_net: bool | None = None`. When None, infer gross if reported proceeds plus commission match the local gross within 1 sat.
- **Knobs.** `wallet_key: str | None = None`, `wallet_unit: Literal["msat", "sat"] | None = None`, `exit_proceeds_are_net: bool | None = None`.
- **Tests.**
  - An unparsed wallet blocks live entries.
  - A fill invalidates the cached wallet.
  - `{"balance": 123}` is rejected without unit config.
  - `{"success": false}` books nothing and reconciles.
  - Proceeds X with commission Y book net X - Y exactly once.
- **Magnitude.** Tail protection: sizing on the real bankroll, and no deleted positions that the exchange still holds. About 80 LOC.

### 9. Paginated resolution lookup

- **Module.** `strategy.py:720, 820`, `cli.py:240-247`.
- **Spec.**
  - `resolved_winners(batch_id, wanted, stop_before_ts)` pages until every wanted topic is found or `end_time_utc < stop_before_ts`, rate-limited through the client limiter.
  - First test whether resolved-markets honours `page`/`page_size` (as its docs list) or raw `limit`/`offset` (as active-markets does, per ARCHITECTURE §11). This is [unverified] for this endpoint.
  - Cache found winners.
- **Knobs.** None.
- **Tests.**
  - A fake paged source with the target on page 3 is found.
  - The search stops at the time bound.
  - Both parameter styles are covered by fakes.
- **Magnitude.** Positions always settle after downtime, and the calibrator receives every resolution. No direct nats. About 40 LOC.

### 10. Log-score grid-Bayes weights (shadow first)

- **Module.** `calibration.py`.
- **Spec.**
  - The update of §3.3.4: M = 4, 286 grid points, a Dirichlet prior centred on `calibration_prior`, floor eps = 1e-3, discount 0.99, and the sleeping-expert substitution.
  - Run alongside Brier and store both weight vectors in the state.
  - `view()` returns the rule selected by the knob.
  - Keep the Brier EWMA as a diagnostic.
- **Knobs.** `calibration_weight_rule: Literal["brier", "log_grid"] = "brier"`, `calibration_weight_discount = 0.99`, `calibration_floor = 1e-3`, `calibration_grid_step = 0.1`.
- **Tests.**
  - With three Gaussian components on 500 buckets, the good component's weight exceeds 0.6 within 150 topics, averaged over seeds.
  - Weights sum to 1 and stay above the floor.
  - Identical components keep the prior.
  - An absent `options_rnd` (SOL) is handled.
  - JSON round-trip.
- **Magnitude.** 0 to about 0.05 nats per topic: the gap to the best mixture when components differ. The weights finally move; today they do not. About 60 LOC.

### 11. OFI hygiene

- **Module.** `external_feeds.py`, `flow_toxicity.py`, `forecaster.py:885-888`.
- **Spec.**
  - `OrderBook` gains `venue` and `fetched_at`. `BookLevels.ts = fetched_at`.
  - `OfiTracker.update(snapshot, venue)`:
    - on a venue change, reset `_prev`, `_x_prev` **and** `_depth`, then return;
    - skip the observation if `snapshot.ts == prev.ts`.
  - Track the EW residual variance. Drift is 0 when |beta|/se < `ofi_min_tstat`.
  - Drift limit = min(`ofi_drift_cap_sigmas` sigma_h, `ofi_drift_cap_bps` · 1e-4).
  - Remove `_lag_xx` (reuse `_sxx`).
  - Document the quantity as a snapshot proxy, not CKS OFI.
- **Knobs.** `ofi_min_tstat = 2.0`, `ofi_drift_cap_bps = 3.0`.
- **Tests.**
  - A Binance snapshot followed by a Coinbase snapshot leaves `n_obs` and `state()` unchanged.
  - An identical `fetched_at` leaves `n_obs` unchanged.
  - Drift is at most 3 bp at every horizon from 1 h to 30 h.
  - With beta_true = 0, the gate gives drift 0 in at least 95% of seeds.
  - Existing CKS sign tests pass.
- **Magnitude.** At most 2e-4 nats at BTC 1 h. It removes a contamination bug that pollutes beta for about 200 observations, and up to about 4 bp of noise drift. About 45 LOC.

### 12. ATM-anchored SSVI smile (behind a flag)

- **Module.** `options_density.py`, `pricing_kernel.py` (density input only), `config.py`.
- **Spec.**
  - **Step 0, on by default.** Compute the floored negative mass and min g of the current surface, and expose them as `options_floored_mass` and `options_min_g` diagnostics (about 15 LOC).
  - **Then** the §3.1.3 method:
    - a frozen `SsviSlice(expiry_ts, t_years, t_eff_years, forward, theta, rho, psi, n_quotes, rmse_vol, source)`;
    - `psi_max`, `fit_ssvi_slice` with ATM anchoring, the borrow fallback and `estimate_gamma`;
    - closed-form `ssvi_cdf` and `ssvi_density_k`;
    - short end lambda theta1 with psi capped;
    - Corbetta interpolation only under both calendar conditions.
  - `risk_neutral_distribution` keeps its return type: density p/K on the existing grid, CDF from the closed form at the nodes.
  - `bucket_probabilities_rnd` evaluates the CDF at the edges directly.
  - Never floor. Raise if min g < -1e-12.
  - **TWAP step, independent of the smile model, off by default.** Convert every slice to point variance with T_eff = T - 2 tau_w / 3 (§3.1.5): theta_pt and psi_pt for SSVI, sigma * sqrt(T/T_eff) for the quadratic. Use T1_eff as the variance-clock denominator (#13). About 25 LOC; the venue facts are [unverified].
- **Knobs.** `options_smile_model: Literal["quadratic", "ssvi"] = "quadratic"`, `options_min_quotes_fit = 5`, `options_max_fit_rmse_vol = 0.05`, `ssvi_gamma: float | None = None`, `ssvi_gamma_default = 0.5`, `ssvi_gamma_bounds = (0.3, 0.7)`, `options_twap_seconds = 0` (1800 enables the TWAP step).
- **Tests.**
  - g >= 0 on ±30 sqrt(theta) for 1,000 random fitted, borrowed, extrapolated and interpolated slices.
  - psi (1 + |rho|) < 4 and psi^2 (1 + |rho|) <= 4 theta.
  - CDF properties: monotone; matches the integral of p to 1e-8; equals 1 at +30 sd to 1e-9; is below 1e-8 at -30 sd only when theta < 0.005.
  - The martingale E[e^k] = 1 holds to 1e-7.
  - A synthetic SSVI chain at Deribit-like strikes is recovered to 1e-4, and the ATM anchor reproduces the market ATM IV within 0.2 vol pts.
  - A flat smile reproduces lognormal buckets to 2e-5.
  - The live BTC 10.7 h fixture is strictly positive and unimodal on |z| <= 8 (the current code fails this).
  - Replace the tautological quadratic-recovery test.
  - TWAP step: a T = 1 h slice has its variance rate scaled by 1.5, and T = 10.7 h by 1.032; with `options_twap_seconds = 0` the output is unchanged.
- **Magnitude.** TWAP step: removes a 9-34% volatility understatement in about 6% of hours (06:00-07:30 UTC), 1-4% otherwise.
- **Magnitude (smile).** Removes the measured arbitrage and the 0.34% far-tail hump, and cuts BTC IV RMSE from 2.95 to about 1.3. Bucket probabilities move by about 2 pts at 10.7 h and about 5.4 pts (shape only) at 1 h on BTC, which matters against a 3-point edge threshold. The out-of-sample log-score sign is **unproven**. A plausible 0.005-0.02 nats on the options component, less in the pool. About 260 LOC.
- **Needs.** Deribit chain recording (#16) to measure.

### 13. Variance clock (behind a flag)

- **Module.** New `seasonality.py`, `options_density.VolSurface`, `forecaster.SlowFit`.
- **Spec.**
  - `fit_intraday_clock(candles_1h, harmonics=3, ridge=1.0, shrink_hours=500) -> IntradayClock` as in §3.1.4, refit with `slow_fit` every 300 s.
  - `IntradayClock.variance(t0, t1)` integrates exactly.
  - Options short end and interpolation in variance time. With the quadratic smile, scale z-time by lambda.
  - HAR bars re-weighted by v(hod)/mean_day(v).
- **Knobs.** `enable_variance_clock = False`, `clock_harmonics = 3`, `clock_ridge = 1.0`, `clock_shrink_hours = 500`, `clock_weekend = True`.
- **Tests.**
  - A flat profile reproduces current outputs bit for bit.
  - V is additive and V(t, t) = 0.
  - lambda is in [0, 1] and monotone in t.
  - The HAR daily total is preserved.
  - A synthetic 3x afternoon bump is recovered within 15% from 2,000 bars.
- **Magnitude.** Upper bound 0.07 nats in-sample per hourly component. A realistic 0.02-0.05 out of sample on the options and HAR components, less in the pool, plus about 7% volatility correction on daily topics. About 140 LOC.

### 14. Intra-hour variance nowcast (shadow first)

- **Module.** `external_feeds.py` (optional `Candle.trades` from kline field 8), `flow_toxicity.py` (`IntensityState`, `intensity_from_candles`, `intensity_variance_multiplier`), `forecaster.py`.
- **Spec.**
  - The §3.2.4 formulas, computed from the 1 m bars `fast_inputs` already fetches.
  - The state needs at least 70 closed bars and a fully covered last interval; otherwise m = 1.
  - With the clock on, use the seasonally adjusted abar.
  - If `nowcast_scale_garch`, scale the GJR simulated returns by sqrt(m) before re-centring. The options RND is reached only through the kernel target.
  - Always record `intensity_ratio` and `intensity_multiplier` in diagnostics. Apply them only when enabled **and** a tau exists for the (asset, source).
  - Offline tau fit: minimise mean QLIKE over {15, 30, 60, 90, 120, 180, 240, 480} minutes on stored 1 m bars, per asset and source, refit weekly.
- **Knobs.** `enable_intra_hour_nowcast = False`, `nowcast_source: Literal["rv", "trades"] = "rv"`, `nowcast_half_life_minutes = 5`, `nowcast_tau_minutes: dict[str, float] = {}`, `nowcast_ratio_bounds = (0.4, 8.0)`, `nowcast_multiplier_bounds = (0.6, 2.5)`, `nowcast_scale_garch = True`.
- **Tests.**
  - R = 1 gives m = 1 at every horizon.
  - m is monotone in R, and |m - 1| is non-increasing in h.
  - m -> clip(R) as h -> 0 and m -> 1 as h -> infinity.
  - No NaN at h = 0 or extreme tau.
  - The EW recursion equals the direct sum to 1e-12.
  - Fewer than 70 bars gives m = 1.
  - With m = 1 the forecast is byte-identical to today's.
  - The max-not-product test of #5.
- **Magnitude.** Upper bound 0.003-0.07 nats per forecast for a single HAR model (§3.2.4). Pooled gain smaller, especially for BTC and ETH, where the options component already sees current IV. About 130 LOC.
- **Needs.** #16 (1 m kline recording) for in-engine validation.

### 15. Belief shrinkage toward the market (behind a flag)

- **Module.** `calibration.py`, `forecaster.py`, `strategy.py`, `lmsr_optimizer.py`, `robust_kelly.py`.
- **Spec.**
  - Store w = `book.probabilities()` in `PendingForecast`.
  - Learn lambda per key by Newton on the concave objective of §3.3.3, with prior `shrink_prior_lambda` and shrinkage n/(n + `shrink_n0`).
  - `build_signals` and `optimize_basket` use p~ = lambda p + (1 - lambda) w.
  - Optional per-bucket plug-in with sigma_i^2 = sum_m omega_m (p_mi - p_i)^2, labelled heuristic.
  - When enabled, set the KL ambiguity eps to 0.
- **Knobs.** `enable_market_shrink = False`, `shrink_n0 = 50`, `shrink_prior_lambda = 0.5`, `shrink_per_bucket = False`, `shrink_c_sigma = 1.0`.
- **Tests.**
  - lambda = 0 gives no trade on any book.
  - Trade size is non-decreasing in lambda.
  - A zero-skill model learns lambda -> 0, and the true model learns lambda -> 1.
  - For a binary contract at fixed odds, blending reproduces lambda-fractional Kelly (BLP eq. 3).
- **Magnitude.** Lower turnover and variance. The P&L sign depends on true skill. It is the only uncertainty control that binds at live depth, and a prerequisite for #17's routing. About 80 LOC.
- **Needs.** #1 and about 50 resolved topics per key.

### 16. Recorder v2 and replay parity

- **Module.** New `recorder.py` in `glimpse_quant_bot`, `cli.py`, `backtester.py`.
- **Spec.**

  `book.ndjson` rows:
  - A header `{format: "gqb-book", version: 2, alpha, started}`.
  - `ws` rows `{k, tr: recv_ns, ts: server ts, t, a: alpha, pot, q: [...], p: [...] | null}`, written as a full snapshot every 50 rows per topic, with `wsd` deltas `{d: [[idx, q], ...]}` in between.
  - `rest` rows every 60 s per batch from `batch_active_markets_page`: `{qm, end, sub, pot, vol, q}`.
  - `res` rows `{t, w}`.

  Writer and extra streams:
  - One buffered handle, flushed every 1 s.
  - Also record the Deribit chain every 30 s (raw `get_book_summary_by_currency` rows) and Binance 1 m klines (with trades and taker volume).

  Replay:
  - The book at t is the last q at or before t, via `LmsrBook.from_shares(q, alpha=GLIMPSE_ALPHA)`.
  - `FastInputs` gets the surface and the `FlowSignal`, built only from data stamped before t.
  - Add a basket-entry branch mirroring `strategy._try_basket`.
  - Keep `--legacy-prices` for the SDK format.
- **Knobs.** `record_rest_interval_s = 60`, `record_snapshot_every = 50`, `record_deribit = True`, `record_klines_1m = True`.
- **Tests.**
  - Replaying `wsd` deltas reproduces the snapshots exactly.
  - A topic first seen in a `rest` row is recorded.
  - The header round-trips.
  - At most one `open()` per second.
  - No look-ahead: every surface, bar or book used has a timestamp before t.
  - Flow disabled gives the current replay result.
  - A replay with `enable_basket_entries=True` produces basket fills on the synthetic dataset.
- **Magnitude.** No direct edge. It turns the backtest into an exact book replay that includes the options and flow components, which is the precondition for trusting #12-#15. Cost: about 6 Glimpse requests per minute while recording and about 10 MB/h uncompressed. About 330 LOC.

### 17. Basket correctness fixes (basket stays off)

- **Module.** `strategy.py:544-558`, `robust_kelly.py`, `risk_manager.py`.
- **Spec.**
  - Remove the extra `/(1 + fee)` at `strategy.py:551`.
  - Add holdings to wealth: W_j = W0 - K + pi delta_j + (W0/E) pi h_j. The (W0/E) factor puts the held payoff on the same fractional scale as the sub-bankroll [derived design choice: fractional Kelly read as committing the same fraction of all wealth and positions]. The baseline becomes G(0) with holdings.
  - Per-leg box bounds delta_i <= k_i_max, found by bisection on a standalone all-in cost <= 0.15 E - cb_i. Then verify with Aumann-Shapley shares and shrink only the offending leg.
  - Topic and cash budget by mu-bisection instead of ray scaling.
  - Fee-floor two-branch rule.
  - Re-optimise the surviving legs after rounding to 0.01.
  - Return one-leg solutions.
  - Use `log1p((.)/W0) * W0` for numerical range.
  - Keep `check_basket`'s whole-basket gain check, the server confirmation and the `basket_plan` Millisats rescaling (`lmsr_optimizer.py:409-415`).
- **Knobs.** `enable_basket_entries = False` (unchanged). Routing single entries through the engine (`route_singles_through_basket = False`) is "maybe", and only once #15 is on.
- **Tests.**
  - G(delta_joint) >= max_i G(k_i* e_i) - 1e-9 on 200 random books, under the same caps **and the same per-contract edge gate**.
  - Caps hold: every leg (1 + f) AS_i + cb_i <= 0.15 E + 1 msat; the total <= 0.35 E - held and <= cash.
  - With c* < 50 sats the commission is exactly 1,000 msat.
  - Rounded Aumann-Shapley legs sum to `book.buy_cost`.
  - delta_i is non-increasing in h_i.
  - The gradient matches finite differences to 1e-5.
  - The result is not `None` at W0 = 1e9 when edge exists.
- **Magnitude.** About 2% of budget recovered, and correct caps and holdings. Routing gains about 67 sats per fixture evaluation, but only from 0-3-point edges, so it is conditional. About 120 LOC.

### 18. Server-estimate sanity guard

- **Module.** `lmsr_optimizer.py:306-312`.
- **Spec.**
  - Reject a server `LadderPoint`, and mark the book stale, if its average price exceeds 100 (1 + alpha ln n) + 0.01, or if |server - local| > max(1,000 msat, 2% of local).
  - On a rejection, refresh with one `market_quotes` request and log both values.
  - The "WS update between estimate and send" clause is dropped as specified (§3.4.2).
- **Knobs.** `estimate_guard_abs_msat = 1000`, `estimate_guard_rel = 0.02`.
- **Tests.**
  - Record 213's numbers give a rejection and an anomaly row.
  - Agreement within tolerance passes.
- **Magnitude.** Small. It guards against an anomalous *cheap* quote, which would be harmful; record 213's anomaly was expensive and already rejected. About 30 LOC.

### 19. Calibration at the lead where trading happens

- **Module.** `strategy.py`, `backtester.py`, `calibration.py`.
- **Spec.**
  - Lead anchors (600, 3600, 14400, 43200) s. Keep the latest forecast with lead >= anchor, per (topic, anchor).
  - The key becomes `<ASSET>:<batch>:<anchor>`. At use time, read the largest anchor <= the current lead.
  - Daily batches pool across assets (`daily:<anchor>`), with a per-asset tau offset shrunk by n/(n + n0).
- **Knobs.** `calibration_lead_anchors = (600,)` (today's behaviour); enable with the four anchors.
- **Tests.**
  - A 5 h forecast updates only anchors <= 4 h.
  - A 2 h lead reads the 3,600 s anchor.
  - Pooled daily keys accumulate across assets.
- **Magnitude.** Not measured. Probably most relevant for daily markets traded hours out. It costs samples per key: up to 4x the pending state, and slower learning without pooling. About 45 LOC.

### 20. ATM-based kernel variance target (maybe, after #12)

- **Module.** `pricing_kernel.py`, `config.py`.
- **Spec.**
  - The r* target of §3.1.6, passing theta_t as `q_scale`.
  - Keep `kernel_asymmetry = 0.3` as a documented prior, and fix the docstring: horizon mismatch; Almeida's tail shares refer to the return premium; regime ordering; the CHJ citation unverified.
  - Optionally shrink the prior to 0.15 after §7 measurement.
- **Knobs.** `kernel_variance_target: Literal["full", "atm"] = "full"`.
- **Tests.**
  - The Gaussian closed form is unchanged.
  - A 0.3% far-tail lump in Q moves the central (|z| <= 2) bucket probabilities by less than 0.2 pt. The fitted ratio alone is tautological under a ratio target, so do not test it.
  - The martingale holds to 1e-9.
- **Magnitude.** About 0.6 pt at 1 h today, much less once SSVI removes the artifact tails. About 35 LOC.

### 21. Calibration diagnostics: PIT, Berkowitz, RPS and skill against the market (maybe)

- **Module.** `calibration.py`, `server/telemetry.py`.
- **Spec.** On each resolution, for the pool and each component, at one forecast per topic with lead <= 1 h for hourly topics:
  - Randomised PIT u = F(lo_y) + V p_y.
  - z = Phi^-1(clip(u, 1e-6, 1 - 1e-6)).
  - Rolling-500 exact Gaussian AR(1) MLE, reporting LR3 ~ chi2(3) and LR1 ~ chi2(1). This is the Berkowitz (2001) test as used in Bliss-Panigirtzoglou eqs. 2-3; the Berkowitz paper itself was not fetched.
  - RPS = sum_k (F_k - 1{y <= k})^2.
  - Skill = ln p~(y) - ln w(y), the realised Kelly-growth proxy.
  - Diagnostics only; no automatic re-weighting.
- **Knobs.** `calibration_diagnostics = True` (read-only).
- **Tests.**
  - Under a correct simulation, the p-values are about U(0, 1) (KS test over 1,000 replications).
  - Power above 0.8 against a 1.3x variance misscale at n = 500.
  - RPS equals the dense formula.
- **Magnitude.** No P&L. It is the go/no-go metric for every flag in this section. About 90 LOC.

### 22. Beta calibration of the pooled CDF (maybe)

- **Module.** `calibration.py`, `forecaster.py`.
- **Spec.**
  - The §3.3.4 map, fitted by L-BFGS-B on sum_t ln[R(F_t(hi_y)) - R(F_t(lo_y))] - kappa((a - 1)^2 + (b - 1)^2 + c^2).
  - Apply after tau, sequentially fitted.
  - Requires n >= 100 per key, so daily keys must be pooled (#19).
- **Knobs.** `calibration_beta = False`, `calibration_beta_kappa = 5.0`, `calibration_beta_min_n = 100`.
- **Tests.**
  - Calibrated data recovers (1, 1, 0) within 0.1.
  - An injected 0.3 sigma shift is recovered and improves the held-out score.
  - p' > 0 and sum p' = 1.
  - Identity parameters reproduce the input exactly.
- **Magnitude.** 0-0.05 nats when the pool has a location or tail bias that tau cannot fix; about 0 otherwise. About 80 LOC.

### 23. Carry from Deribit's index and spread weights (maybe)

- **Module.** `external_feeds.py:392-412`, `options_density.py`.
- **Spec.**
  - Keep `estimated_delivery_price` and `bid_price`/`ask_price` in `OptionQuote`.
  - Carry = ln(F_i / index) / T_i, applied to the bot's spot.
  - Fit weight wt_i /= max(ask_iv - bid_iv, 0.005)^2, with IVs inverted from coin prices times the index.
- **Knobs.** `options_carry_reference: Literal["spot", "deribit_index"] = "spot"`, `options_spread_weights = False`.
- **Tests.**
  - F equal to the index gives a forward equal to spot.
  - A $77 venue offset no longer enters the carry.
  - A strike with a 30-vol-point spread is effectively ignored.
- **Magnitude.** Small: a few dollars of location near T1, and less sensitivity to illiquid wings. About 40 LOC.

### 24. Pot and cost consistency monitor (maybe)

- **Module.** `strategy.py`.
- **Spec.** On each REST page compare 1000 C(q) with `total_amount_in_market`, and on WS compare it with `pot_size`. Log the ratio and flag drift above 0.1%. The pot semantics are an untested hypothesis: the docs example does not satisfy subsidy + buys - sells without unstated sells.
- **Knobs.** None (diagnostic).
- **Tests.**
  - A synthetic market with pot = C(q) logs no drift.
  - A changed alpha produces drift.
- **Magnitude.** Detects venue changes to alpha or seed for free. About 30 LOC.

### 25. Commission floor (maybe)

- **Module.** `lmsr.py:99`.
- **Spec.** `math.floor` instead of `round` in `buy_commission`. Sell rounding is unverified, so leave `sell_commission` alone until a live exit shows it.
- **Knobs.** None.
- **Tests.** 150,643 -> 3,012; 57,488 -> 1,149; 46,716 -> 1,000 (minimum).
- **Magnitude.** At most 1 msat. About 3 LOC.

## 6. Explicitly not recommended

| Item | Why not |
|---|---|
| Stoikov micro-price | Bounded by about half the anchor venue's spread: at most 0.26 pt (BTC) and about 1 pt (PAXG) at 1 h, 1e-4 to 1e-3 nats. Needs event-level top-of-book data the bot does not keep. |
| True CKS OFI from the depth diff stream | Same horizon problem. OFI information decays within minutes, and a 1 bp drift is worth at most 0.33 pt at 1 h. A local book from `@depth@100ms` is a large parsing load for under 2e-4 nats. |
| aggTrade Hawkes tracker | Fitted relaxation times are 18-240 min, and the rv-source ratio matches trade counts, so sub-minute event timing adds little: below 0.002 nats, unmeasured. Adds 10-30 messages per second per asset to the event loop. |
| Liquidation-cascade jump channel | `!forceOrder@arr` pushes only the largest liquidation per symbol per 1,000 ms (Binance docs), so it is censored exactly during cascades. It is a futures-only signal, and no source links it to 1-30 h spot tails. |
| Mapping trade intensity to Student-t nu | Dominated by the empirical bar-kurtosis rule (`forecaster.py:391-394`). The first pass's 7e-4 argument is refuted (§3.2.4). |
| Learned Q-to-P tilt (xi and asymmetry) | The asymmetry is not identifiable within about a year (SD 0.11 even in an idealised setting). The variance ratio is identifiable but collinear with `tau`. Daily markets give about 60 outcomes per month. |
| Zeroing `kernel_asymmetry` on literature grounds | The rationale misread Almeida's return-premium decomposition. The literature supports the sign at 2-27 days. |
| Raw SVI for BTC | SSVI is within 0.4 vol pt, with guaranteed butterfly freedom. Raw SVI remains a "maybe" for ETH only (1.23 vs 2.47), behind the g >= 0 accept rule, at about 250 ms per slice in the scratch code. |
| Dirichlet or isotonic recalibration | 250,500 parameters, or zero-mass buckets (infinite log loss, invalid Kelly). |
| Vectorised 500-bucket screen | The production screen takes 0.4 ms (2 candidates) against a REST round trip of about 100 ms; the full screen is never run. The vectorised form is exact (4.6e-4 sats) but buys nothing. |
| Basket routing before belief shrinkage | Its measured advantage comes from contracts with 0-3 pt edge, the ones most exposed to model error. |
| Aborting "if a WS update arrived between estimate and send" | Cannot fire on the sequential quote loop (§3.4.2). Use #18 or a decoupled reader. |
| Closed-form price inversion as a fix for legacy recordings | On integer-rounded prices it matches `w ∝ price` (TV 0.247 vs 0.244 wide, 0.0097 vs 0.0097 peaked). No legacy recordings were found in the repo. Use it only as a property test and for unrounded sources. |
| Hosting next to the API (DigitalOcean NYC/Toronto) | **Measure first.** The operator's RTT is unknown. The decision path is 1-3 estimates plus one enter. Quotes change only on trades, at b = 13-40 with sparse flow, so the stale-quote race is small. A US region may geo-block `api`/`fapi.binance.com` [unverified]; klines already use `data-api.binance.vision`, but funding needs `fapi`. |
| Trading `quote_mode == "active"` markets | Undefined in the docs ("e.g. live, active"). Log what those markets look like first. |
| Anything latency-driven below the millisecond | No queue, path-independent cost, 60 requests per minute (ARCHITECTURE.md §9). |

## 7. What must be measured before trusting each upgrade

**What the existing commands can and cannot do today.**
- `record --duration S --out DIR` writes rounded prices, hub-median spot, candles and metadata, but it stops at the first 5 s lull (#2). It records no share vectors, no Deribit chains and no 1 m klines.
- `backtest --data-dir DIR` replays with `FastInputs(spot, None, None, None, ...)`. The options component and every flow signal are absent, so **no forecast upgrade in this document can be measured with `backtest` until #2, #6 and #16 land**.
- `report` and `data/calibration.json` expose component Brier scores and tau, not log scores.

So the order is #2, then #6 and #16, then #21. After that, every flag below is measured in **shadow mode**: the live or replay engine computes both variants, stores both in `PendingForecast` diagnostics, and scores both at resolution.

**Sample size rule [derived].** To detect a mean paired log-score difference Delta with per-topic paired SD s at z standard errors:

```text
n = (z s / Delta)^2
```

Score exactly one forecast per topic per lead anchor, so that observations do not overlap. Estimate s from the paired differences themselves; it is much smaller than the SD of the log score. Example: s = 0.1 and Delta = 0.01 gives n = 400 at z = 2. A flag is enabled only when the paired mean difference is positive at z >= 2 **and** the Berkowitz LR3 p-value of the new variant is not worse.

| Upgrade | What to measure | Data and how | Pass criterion |
|---|---|---|---|
| #1 tau on raw pool | Applied tau vs an offline tau* fitted on the same resolved raw pools; held-out log score | Resolved topics from live paper runs, or replay after #16; offline fit on the stored `pooled_raw` | Paired log score not worse; applied tau within 2 SE of offline tau* |
| #3 currency-consistent spot | Basis distribution over time; how often the median changes venue | `basis_bps` diagnostics during `run`/`serve`; public tickers | Median moves < 3 bp when any one venue drops |
| #7 settlement source | Hit rate per (source, convention); signed miss; near-edge cases | `settlement-source` over resolved pages plus public 1 m klines | Posterior > 0.99, at least 20 discriminating resolutions, hit rate >= 0.95; else report "unidentified" |
| #10 log-grid weights | Paired log score of the pool under Brier vs log-grid weights | Both weight vectors kept in state; score per resolution | z >= 2 positive; weights stable across a 2-week split |
| #12 SSVI | (a) `options_floored_mass` and `options_min_g` on the quadratic; (b) paired log score of the options component and the pool, quadratic vs SSVI; (c) fit RMSE and acceptance rate per slice | Recorded Deribit chains (#16) plus resolved topics; replay both smile models on the same chains | (a) characterises the bug; (b) z >= 2 positive at 1 h and 24 h separately; (c) acceptance > 95% of slices |
| #13 variance clock | Walk-forward next-hour Gaussian log score, flat vs clock, on Binance 1 h bars; then the paired log score on topics | Offline on public klines first (cheap); then shadow on topics | Offline: positive out of sample over 4 successive 2-week folds; topics: z >= 2 |
| TWAP correction (part of #12; knob `options_twap_seconds`, default 0) | Options-component log score for hourly topics resolving 06:00-08:00 UTC, with and without the correction | Shadow; about 6% of hours, so it accumulates slowly | Not worse at z >= 1 after 200 such topics; otherwise leave off (venue facts unverified) |
| #14 intra-hour nowcast | Per-asset, per-source tau fit; QLIKE of HAR with and without m against the **repo's** Garman-Klass log-HAR; then the paired pool log score | Recorded 1 m klines (#16); offline fit; shadow `intensity_ratio` | Fitted tau stable across folds (within a factor of 2); pool log score z >= 2 positive |
| #5 VPIN off | Paired log score with kappa 0.15 vs 0 | Shadow on both multipliers | If 0.15 is ever better at z >= 2, restore it |
| #11 OFI bounds | Fraction of forecasts where the gate zeroes the drift; drift distribution | Diagnostics | Informational |
| #15 belief shrinkage | Learned lambda per key with its SE; realised skill ln p~(y) - ln w(y) at the traded lambda vs lambda = 1 | Requires stored w (#15) and #21 | lambda significantly below 1 means the model is over-confident relative to the market: enable. lambda ≈ 1 with tight SE: shrinkage is unnecessary |
| #17 basket routing | In replay (#16): E[profit], capital used and realised P&L, singles vs basket under the **same** edge gate and with #15 on | `backtest --data-dir` on share-vector recordings | Positive realised P&L difference over at least 2 weeks of topics; turnover per sat of edge not worse |
| #19 lead anchors | tau and weights per anchor; paired log score at each anchor's lead | Calibration state per anchor | tau differs across anchors by more than 2 SE; otherwise keep one anchor |
| #20 kernel target | Central-bucket probability change and paired log score, full vs ATM target | Shadow, after #12 | z >= 2 positive; otherwise keep "full" |
| #22 beta calibration | Held-out log score with and without beta on top of tau | Rolling split per pooled key | z >= 2 positive with n >= 100 per key |
| Live safety (#4, #8, #18) | Counts of ambiguous locks, wallet parse outcomes, exit response key sets, estimate-guard rejections | Ledger events; the first live exit's key names | Every lock reconciles; zero unbooked positions after reconcile |

## 8. References

All sources below were fetched during this research run unless marked otherwise. Paper equations and sections were checked in the text extracted from these files.

Options density and the pricing kernel
- J. Gatheral, A. Jacquier, "Arbitrage-free SVI volatility surfaces" (2014): eq. 2.1, Lemma 2.2, eq. 3.1, eq. 4.1, Thms 4.1-4.2, Lemma 4.2, Remarks 4.3-4.5, Lemma 5.1. [arXiv:1204.0646](https://arxiv.org/abs/1204.0646), [PDF](https://arxiv.org/pdf/1204.0646)
- J. Corbetta, P. Cohort, I. Laachir, C. Martini, "Robust calibration and arbitrage-free interpolation of SSVI slices": ATM anchoring; §5.1-5.3. [arXiv:1804.04924](https://ar5iv.arxiv.org/html/1804.04924)
- G. Mingone, "No arbitrage global parametrization for the eSSVI volatility surface": source of the Hendriks-Martini calendar conditions quoted here. [arXiv:2204.00312](https://ar5iv.labs.arxiv.org/html/2204.00312)
- A. Gulisashvili, "Asymptotic equivalence in Lee's moment formulas": Theorem 1.1 restates Lee (2004). [arXiv:1007.5353](https://arxiv.org/pdf/1007.5353)
- R. Bliss, N. Panigirtzoglou, "Option-implied risk aversion estimates", Chicago Fed WP 2001-15: method checked; table values [unverified]. [PDF](https://www.chicagofed.org/~/media/publications/working-papers/2001/wp2001-15r3-pdf.pdf)
- C. Almeida, M. Grith, R. Miftachov, Z. Wang, "Risk Premia in the Bitcoin Market". [arXiv:2410.15195v2](https://arxiv.org/html/2410.15195v2)
- J. Winkel, W. Härdle, "Pricing Kernels and Risk Premia implied in Bitcoin Options", *Risks* 11(5):85 (2023). [mdpi.com](https://www.mdpi.com/2227-9091/11/5/85)
- S. Figlewski, "Estimating the Implied Risk Neutral Density" (abstract record). [archive.nyu.edu](https://archive.nyu.edu/handle/2451/27846)

Microstructure
- R. Cont, A. Kukanov, S. Stoikov, "The Price Impact of Order Book Events": §2, §3, §3.2, eqs. 2-3. [arXiv:1011.6402](https://arxiv.org/pdf/1011.6402)
- R. Cont, M. Cucuringu, C. Zhang, "Cross-Impact of Order Flow Imbalance in Equity Markets" (fetched by the first pass; not re-checked). [arXiv:2112.13213](https://arxiv.org/pdf/2112.13213)
- E. Bacry, I. Mastromatteo, J.-F. Muzy, "Hawkes processes in finance": eq. 8, eq. 21, footnote 6. [arXiv:1502.04592](https://arxiv.org/pdf/1502.04592)
- S. Stoikov, "The Micro-Price", Gatheral60 slides (fetched by the first pass; not re-checked). [PDF](https://www.ma.imperial.ac.uk/~ajacquie/Gatheral60/Slides/Gatheral60%20-%20Stoikov.pdf)
- Binance, All Market Liquidation Order Streams. [developers.binance.com](https://developers.binance.com/docs/derivatives/usds-margined-futures/websocket-market-streams/All-Market-Liquidation-Order-Streams)
- Binance Spot WebSocket streams. [developers.binance.com](https://developers.binance.com/docs/binance-spot-api-docs/web-socket-streams)

Execution, Kelly and calibration
- A. Othman, *Automated Market Making: Theory and Practice*, CMU-CS-12-123, ch. 6, Props. 15-16. [PDF](https://www.csd.cmu.edu/sites/default/files/phd-thesis/CMU-CS-12-123.pdf)
- R. Hanson, "Logarithmic Market Scoring Rules for Modular Combinatorial Information Aggregation". [PDF](https://mason.gmu.edu/~rhanson/mktscore.pdf)
- J. L. Kelly, "A New Interpretation of Information Rate" (1956), track-take section. [PDF](https://www.princeton.edu/~wbialek/rome/refs/kelly_56.pdf)
- R. Rising, A. Wyner, "Partial Kelly Portfolios and Shrinkage Estimators", Thms V.1-V.2. [PDF](https://faculty.wharton.upenn.edu/wp-content/uploads/2013/05/Wyner_2012_Partial_3.pdf)
- A. Beygelzimer, J. Langford, D. Pennock, "Learning Performance of Prediction Markets with Kelly Bettors", eq. 3. [arXiv:1201.6655](https://arxiv.org/pdf/1201.6655)
- T. Gneiting, A. Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation", *JASA* (2007): Examples 1 and 3, eq. 20, Bernardo's locality result. [PDF](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)
- M. Kull, T. Silva Filho, P. Flach, "Beta calibration", AISTATS 2017. [PDF](https://proceedings.mlr.press/v54/kull17a/kull17a.pdf)
- M. Kull et al., "Beyond temperature scaling: Dirichlet calibration", eq. 7. [arXiv:1910.12656](https://arxiv.org/pdf/1910.12656)
- V. Kuleshov, N. Fenner, S. Ermon, "Accurate Uncertainties for Deep Learning Using Calibrated Regression". [arXiv:1807.00263](https://arxiv.org/pdf/1807.00263)
- M. Metel, "Kelly betting on horse races with uncertainty in probability estimates" (fetched by the first pass; not re-checked). [arXiv:1701.02814](https://arxiv.org/pdf/1701.02814)
- Chu, Wu, Swartz, "Modified Kelly Criteria": describes the Baker-McHale k·s(q) framework (fetched by the first pass; not re-checked). [PDF](https://www.sfu.ca/~tswartz/papers/kelly.pdf)

Venue
- Glimpse whitepaper: §1 eqs. 1-2, settlement §2, fees §2-4. [glimpse.markets/whitepaper](https://www.glimpse.markets/whitepaper)
- Glimpse, How it works. [glimpse.markets/about](https://www.glimpse.markets/about)
- Glimpse API reference: [estimate-trade](https://docs.glimpse.markets/api-reference/nmarket/untitled-page-1.md), [enter-multi-topic-multi-leg](https://docs.glimpse.markets/api-reference/nmarket/untitled-page-2.md), [exit-consolidated](https://docs.glimpse.markets/api-reference/nmarket/untitled-page-3.md), [active-markets-v2](https://docs.glimpse.markets/api-reference/nmarket/active-markets-v2.md), [resolved-markets-v2](https://docs.glimpse.markets/api-reference/nmarket/resolved-markets-v2.md), [market-quotes](https://docs.glimpse.markets/api-reference/nmarket/market-quotes.md)
- Public DNS and IP records for the API host: [dns.google](https://dns.google/resolve?name=main.bpmapi.io&type=A), [ipinfo](https://ipinfo.io/64.227.18.88)
- Deribit API, `public/get_delivery_prices`. [docs.deribit.com](https://docs.deribit.com/api-reference/market-data/public-get_delivery_prices.md)

Public market data used for the measurements
- [Deribit `get_book_summary_by_currency`](https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option), [Deribit `get_index_price`](https://www.deribit.com/api/v2/public/get_index_price?index_name=btc_usd), [Binance klines](https://data-api.binance.vision/api/v3/klines), [Coinbase ticker](https://api.exchange.coinbase.com/products/BTC-USD/ticker), [Kraken ticker](https://api.kraken.com/0/public/Ticker)

Not fetched in this run (labelled where used)
- Deribit support pages on the settlement TWAP and linear futures returned HTTP 403. The 30-minute 07:30-08:00 UTC TWAP is [unverified; search snippets and memory].
- R. Lee (2004), "The Moment Formula for Implied Volatility at Extreme Strikes": used only via Gulisashvili.
- Hendriks and Martini, "The extended SSVI volatility surface": conditions taken from Mingone and Corbetta.
- Zeliade (2009), quasi-explicit SVI calibration [unverified, from memory].
- Christoffersen, Heston and Jacobs (2013), the variance-dependent pricing kernel cited in the `pricing_kernel.py` docstring [unverified, from memory].
- J. Berkowitz (2001), "Testing density forecasts": used via Bliss-Panigirtzoglou eqs. 2-3.
- A. Patton (2011), robustness of QLIKE to noisy volatility proxies [unverified, from memory].
- S. Stoikov (2018), "The micro-price", *Quantitative Finance* 18(12): formulas as recalled [unverified, from memory].
- R. Baker, I. McHale (2013), "Optimal Betting Under Parameter Uncertainty": closed form [unverified]; only the abstract and secondary descriptions were seen.
- M. Herbster, M. Warmuth (1998), fixed-share tracking [unverified, from memory].
- J. M. Bernardo (1979): cited via Gneiting and Raftery.
