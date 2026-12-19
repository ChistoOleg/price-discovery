# Cross-exchange price discovery in Bitcoin

[![CI](https://github.com/ChistoOleg/price-discovery/actions/workflows/ci.yml/badge.svg)](https://github.com/ChistoOleg/price-discovery/actions/workflows/ci.yml)

Binance, Coinbase and Kraken run separate order books for the same bitcoin and
quote it around the clock, and arbitrage keeps their prices within a few basis
points of each other. When new information arrives, one venue's price usually
moves first and the others catch up. This project tries to measure which one,
using eleven days of top-of-book quotes I collected live, a cointegrated VECM,
and the two standard price-discovery measures: Hasbrouck (1995) information
shares and Gonzalo-Granger (1995) component shares.

I expected Binance, by far the largest venue, to lead. On no measure does it.

## Results in brief

- Component shares put **Coinbase first**: block mean 0.66 (90% CI 0.62 to
  0.70), with Binance and Kraken at about 0.17 each. Coinbase is also first in
  both two-venue systems it appears in. The ranking holds under three
  treatments of the USDT conversion, lag lengths of 10, 30 and 60 seconds, all
  four subsample segments, every trading session and both volatility regimes,
  and the break scan finds nothing at 5%.
- **Information shares cannot rank the venues at one-second resolution.** The
  Hasbrouck bounds cover about 0.68 of the unit interval for every venue in
  every specification. The pairwise information leadership share (Putniņš
  2013), built to separate leadership from noise, inherits that: not
  identified for any pair.
- H1 (Binance leads) is not supported. H2 is suggestive at most: the
  leader's component share is about 0.07 higher in high-volatility windows
  (p = 0.04 within periods), but that is one of six tests and it does not
  survive a multiple-testing correction. H3 is null.

The claim that survives is narrow: Coinbase is consistently the venue the
others error-correct toward, but one-second data cannot confirm that its
innovations reach the efficient price first.

![Price-discovery shares by venue](figures/final/02_share_bars.png)

## Hypotheses

- **H1.** The highest-volume venue (Binance) contributes the largest share of
  price discovery.
- **H2.** Discovery concentrates in the dominant venue when volatility is high.
- **H3.** Leadership rotates with the active trading session. Sessions are
  defined in UTC: Asia 00:00 to 08:00, Europe 08:00 to 14:00, US 14:00 to
  22:00, and 22:00 to 24:00 as an "off" bucket.

## Data

Collected 12 Sept 13:38 UTC to 23 Sept 15:57 UTC, 2026: 958,709 points on a
one-second grid.

| Feed | Trigger | Ticks | Seconds with an update |
|---|---|---|---|
| Binance BTC/USDT, bookTicker | best bid/offer change | 100.2M | 878,688 |
| Coinbase BTC-USD, ticker | trade | 5.15M | 853,390 |
| Kraken BTC/USD, ticker | best bid/offer change | 8.43M | 724,001 |
| Kraken USDT/USD (conversion) | best bid/offer change | 0.71M | 292,897 |

The collector was down for about 21 hours in two overnight stretches (17 Sept,
roughly 01:30 to 11:00 UTC; 20 Sept, roughly 01:15 to 12:45 UTC), most likely a
restart that sat at the login screen. The effective sample is about 245 hours.
Seconds where any venue's quote is more than five seconds old (81,002 of them,
mostly the outages) are masked in the figures, and rolling windows that
contain too many of them are dropped. The full-sample and block estimates
agree with the rolling ones, so the gaps do not drive the result.

![Cross-venue spreads](figures/final/01_spreads.png)

**Latency.** Receipt time minus exchange timestamp has a median of 21.7 ms for
Coinbase and -8.7 ms for Kraken. The negative value is my local clock running
a few milliseconds ahead of theirs; that offset cancels in the difference, so
the two feeds reach my machine about 30 ms apart, three orders of magnitude
below the one-second grid. Binance spot sends no exchange timestamp, so its
latency is unmeasured.

**The USDT conversion.** Binance quotes BTC in USDT, the other two in USD. The
USDT/USD rate moved 14.9 bp over the window (std 2.7 bp) and fails a unit-root
test (ADF p = 0.46), so it has to be converted, not ignored. Converting with
the raw quote injects its bid-ask bounce into the Binance leg, so the headline
uses a 15-minute trailing median of the rate: it keeps the slow drift, drops
the bounce, and uses no future information.

## Method in one paragraph

Venue log midquotes are I(1) but cointegrated with rank n-1: arbitrage ties
them to one common stochastic trend, the efficient price. A VECM splits each
venue's price changes into error-correction toward the others (alpha) and
fresh innovations (Omega). Gonzalo-Granger reads leadership from alpha alone:
the leader is the venue that does not adjust, found through the orthogonal
complement of alpha. Hasbrouck weights that direction by Omega and splits the
efficient-price innovation variance across venues; because correlated
innovations make that split depend on the Cholesky ordering, it is computed
under every ordering and reported as bounds. The information leadership share
combines the two so that relative noise cancels, and is computed pairwise, as
defined.

## Identifying assumptions

Each share is meaningful only if these assumptions hold. Each is listed with
the check it gets:

1. **One efficient price, shared one-for-one.** The three log prices must be
   I(1) with two cointegrating relations of the form p_i minus p_j. ADF p is
   about 0.90 in levels and 0.000 in differences, Johansen selects rank 2 at
   every lag length tested, and the estimated slopes are -0.9995 and -1.0003
   against an expected -1.
2. **Constant parameters within the estimation window.** Checked with a
   segment table and a sup-Wald break scan on the rolling shares (see
   Stability).
3. **Enough lags to capture the short-run dynamics.** AIC picks the cap of 10;
   30 and 60 lags leave the ranking unchanged.
4. **Carried-forward quotes reflect real prices.** True for quote-triggered
   feeds when the quote has not changed, false during outages. Stale seconds
   are tracked and high-staleness windows dropped.
5. **Receipt time is a fair clock for every venue.** About 30 ms of latency
   difference where it can be measured; unmeasured for Binance.
6. **Volatility regimes are predetermined.** Each window is labelled from the
   previous window's realised volatility against an expanding median, so no
   future information enters the label.

## Results

### Headline specification

Smoothed USDT conversion, k = 10 lags.

| Venue | Component share | Block mean [90% CI] | IS lower | IS midpoint | IS upper |
|---|---|---|---|---|---|
| Binance | 0.155 | 0.170 [0.104, 0.235] | 0.008 | 0.371 | 0.735 |
| Coinbase | 0.685 | 0.659 [0.620, 0.697] | 0.217 | 0.594 | 0.971 |
| Kraken | 0.160 | 0.172 [0.106, 0.238] | 0.010 | 0.296 | 0.582 |

Block confidence intervals come from eight contiguous, non-overlapping blocks.

### Robustness

| Specification | Component share: Coinbase / Binance / Kraken | Mean IS bound width |
|---|---|---|
| Raw USDT conversion | 0.68 / 0.17 / 0.15 | 0.69 |
| Smoothed conversion (headline) | 0.68 / 0.16 / 0.16 | 0.68 |
| No conversion (a bound, see below) | 0.64 / 0.25 / 0.11 | 0.70 |
| k = 30 lags | 0.68 / 0.14 / 0.18 | 0.69 |
| k = 60 lags | 0.66 / 0.13 / 0.22 | 0.69 |

Coinbase is first in every row. Second place is not settled: Binance and
Kraken swap depending on the lag length and the subsample. More lags leave the
IS bounds exactly as wide, which points at contemporaneous correlation inside
the one-second grid rather than missing dynamics.

Two-venue systems agree on the leader. Coinbase takes 0.76 of the component
share against Binance and 0.78 against Kraken; Binance takes 0.65 against
Kraken.

The no-conversion run is a bound, not an alternative specification. Dropping
the conversion cuts the Johansen rank-1 trace statistic from 8,526 to 1,076
and pulls Binance's full-sample share (0.25) away from its block mean (0.17),
which is what omitting a drifting rate should do.

### Stability

Coinbase leads in all four contiguous segments on both measures (component
share 0.64, 0.67, 0.72, 0.65). A sup-Wald scan for a single break at an unknown
date, run on the rolling component shares and IS midpoints of all three
venues, finds nothing at 5% (Andrews critical value 8.85). The one flag is at
10%: a step of +0.12 in Coinbase's component share around 15 Sept
(statistic 8.15). Across six series, one flag at that level is unremarkable,
and the step moves Coinbase's lead up, not the ranking.

An earlier run with the raw conversion flagged a break in Binance's share. It
disappeared once the conversion noise, and the rolling windows it had knocked
out, were fixed, so I treat it as an artefact.

![Rolling shares](figures/final/03_rolling_shares.png)

### Leadership or just less noise?

The component share has a known weakness: it favours whichever venue carries
less transitory noise, whether or not that venue leads (Yan and Zivot 2010;
Putniņš 2013). A synthetic test in `src/shares.py` shows how bad it can get:
with a noisy leader and a quiet follower, the component share gives the
follower 0.69. Two checks on the real data:

- **Pairwise information leadership shares** range from roughly 0.004 to 0.99
  for every pair. Not identified.
- **One-second return dynamics** point the other way from a pure noise story.
  Coinbase's series moves most often (zero-return share 0.61, against 0.82 and
  0.83; all three include the same outage seconds) and is the least sluggish
  (first-order autocorrelation 0.080, against 0.110 for Binance and 0.121 for
  Kraken). In the synthetic model the leader sits near zero and the followers
  at 0.09 to 0.12.

The second check is weak support. All three autocorrelations are
positive, meaning slow partial adjustment dominates at this grid, and
transitory noise itself cannot be measured.

### Volatility and sessions (H2, H3)

High minus low volatility, mean over rolling windows (HAC standard errors,
t-distribution p-values). "Within periods" adds fixed effects for the four
contiguous segments, because the regime labels are not balanced over time
(share of windows labelled high: 0.76, 0.72, 0.40, 0.81 by segment), so a plain
difference can pick up level shifts in the share.

| Measure | Venue | Difference | p | Within periods | p |
|---|---|---|---|---|---|
| Component share | Binance | -0.037 | 0.36 | -0.035 | 0.41 |
| Component share | Coinbase | +0.091 | 0.010 | +0.068 | 0.039 |
| Component share | Kraken | -0.055 | 0.08 | -0.033 | 0.30 |
| IS midpoint | Binance | +0.017 | 0.25 | +0.017 | 0.28 |
| IS midpoint | Coinbase | +0.018 | 0.22 | +0.012 | 0.39 |
| IS midpoint | Kraken | -0.025 | 0.15 | -0.013 | 0.43 |

The one result below 5% is the leader's component share, and it shrinks by a
quarter once periods are held fixed. It is one of six tests: the Bonferroni
threshold is 0.0083, and even counting only the three component-share tests
(0.0167) it does not pass. In simulation this test rejects about 8% of the
time at a nominal 5% with around 60 windows, and IS midpoints show nothing. I
treat it as a lead to check on a longer sample.

Sessions show no effect: joint Wald p-values are 0.11, 0.30 and 0.57 for the
component shares of Binance, Coinbase and Kraken, and 0.58, 0.78 and 0.93 for
the IS midpoints.

With about ten effective days the tests have limited power, and estimation
error in window-level shares pushes differences toward zero, so the nulls are
only weak evidence of no effect.

## What is claimed, and what is not

- "Coinbase ranks first" means statistical precedence in a reduced-form
  system: the other prices error-correct toward it more than it corrects
  toward them. Nothing here identifies why. Informed US order flow,
  matching-engine speed and the design of each venue's feed are all
  candidates, and this design cannot separate them.
- H2 and H3 are conditional associations. Volatility regimes are labelled from
  past windows only.
- There is no predictive or tradability claim. Knowing which venue moves first
  within a second is not a strategy, and nothing here models fees, execution
  or latency.

## Limitations

- **One-second resolution.** Everything happens inside the second, so IS and
  the leadership share cannot rank the venues. Going finer needs synchronised
  exchange timestamps (Binance spot provides none) or collection close to the
  exchanges; with a single receiving clock and 90th-percentile latency around
  170 ms, a sub-second grid would mostly measure network paths.
- **Coinbase's trade-triggered feed** cuts both ways. Updating only on trades
  makes a series late, which looks like following, but also filters out
  quotes that flicker and revert, which looks like less noise, and the
  component share rewards less noise. The return dynamics above show no sign
  of the second effect, but at this grid it cannot be ruled out.
- **Second place** (Binance or Kraken) depends on the lag length and the
  subsample.
- **Sample length.** About ten effective days, with 21 hours of outages. H2 and
  H3 have limited power, and the one suggestive H2 result needs a longer
  sample to confirm or dismiss.
- **Lag length.** AIC picks its cap of 10, as it tends to on samples this
  large; the 30- and 60-lag runs leave the ranking unchanged. At 60 lags the
  per-window component shares in the rolling analysis become unstable (181
  regressors per equation in a one-hour window), so rolling results are
  reported at 10 lags.
- **Binance latency** is unmeasured (no exchange timestamp on spot).

## Sanity checks built into the pipeline

- A model-free lead-lag table runs first. Here, cross-correlations peak at lag
  0 for every pair (contemporaneous correlation 0.64 to 0.76): at one second,
  even the naive baseline sees no lead-lag, which fits the wide IS bounds.
- Information shares are always reported as bounds over all venue orderings.
- Stability and regime tests run on both measures, headline measure first, so
  the claims rest on the series they are about.
- Full-sample shares get block-subsample CIs; regime and session comparisons
  get HAC tests with t-distribution p-values, and the tests refuse to run on
  fewer than 30 windows, where HAC standard errors are unreliable.
- Latency, staleness and noise tables ship with the shares, because a slow or
  frozen feed can impersonate a leader.
- Structural stability decides what the headline is. The full-sample share is
  the headline only if the break scan finds nothing at 5%. If it does, the
  pipeline checks whether the leading venue actually changes across segments
  before calling it a regime change.
- The whole pipeline first runs on a synthetic process with a known leader,
  and with a known leader switch, before touching real data.
- Every figure carries a footer with the sample window, number of
  observations, lag order, conversion treatment and run tag.

## Reproducing

```bash
pip install -r requirements.txt

# Tests (a few seconds):
pip install pytest && pytest -q

# Full pipeline on synthetic data, no collection needed:
python src/run_analysis.py --synthetic
python src/run_analysis.py --synthetic --break-demo --tag demo

# Collect (an always-on machine; see deploy/ and docs/windows-deployment.md):
python collectors/run_all.py

# Headline specification and the robustness runs reported above:
python src/run_analysis.py --usdt-smooth 900 --tag final
python src/run_analysis.py --tag main
python src/run_analysis.py --no-usdt-conversion --tag raw
python src/run_analysis.py --usdt-smooth 900 --lags 30 --tag k30
python src/run_analysis.py --usdt-smooth 900 --lags 60 --tag k60
```

`pytest` checks the hand-written estimator against statsmodels: its Johansen
eigenvalues and trace statistics match `coint_johansen` to about 1e-12, and
αβ′, Ω and the short-run coefficients match statsmodels' `VECM`. It also checks
that the estimator and both share measures pick out the leader of a synthetic
process built with a known leader. Every module also has an offline selftest
(`python src/<module>.py`, `python collectors/<module>.py --selftest`). CI runs
both on every push.

## Repository layout

```
collectors/          live async websocket collectors (one clock, one process)
  common.py          buffering, reconnect with health-gated backoff, watchdog
  binance_collector.py   bookTicker (BTC/USDT)
  coinbase_collector.py  Exchange ticker (BTC-USD, trade-triggered)
  kraken_collector.py    v2 ticker, BBO-triggered (BTC/USD + USDT/USD)
  run_all.py         all four streams on one event loop
deploy/              launchd service (macOS) + Task Scheduler wrapper (Windows)
src/
  synchronize.py     1s grid, LOCF, USDT conversion (raw or smoothed), staleness
  diagnostics.py     ADF, Johansen, lead-lag baseline, latency and noise tables
  vecm.py            Johansen ML estimator from chunked cross-products; memory
                     does not grow with sample size (statsmodels' VECM.fit
                     builds a T x T matrix and cannot handle ~1M rows)
  shares.py          component shares, IS bounds, pairwise leadership shares
  regimes.py         rolling windows; look-ahead-safe volatility/session labels
  inference.py       HAC tests (plain and within-period), block CIs, segment
                     table, trend and break tests
  figures.py         the five figures
  run_analysis.py    orchestrator
  synthetic.py       known-leader process (optionally with a leader switch)
tests/               estimator checks against statsmodels and a known-leader process
docs/                reading list, Windows deployment guide
figures/final/       figures for the headline specification
results/             CSV output of every run reported above, prefixed by tag
```

## Licence

MIT. See `LICENSE`.
