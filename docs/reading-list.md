# Reading List — Cross-Exchange Price Discovery in Crypto

Prioritized literature for the BTC cross-exchange price-discovery project (Hasbrouck
information shares + Gonzalo–Granger component shares on a cointegrated VECM).
Each entry is tagged with the **project phase** it supports.

> Bibliographic note: most citations below are verified, but a few (the recent crypto
> working papers and the Hasbrouck 2021 title) are flagged `verify` — confirm volume/venue
> before using them in a formal writeup.

**Phase legend:**
`P0` design locks · `P1` data acquisition · `P2` sync/preprocessing · `P3` stationarity & cointegration ·
`P4` VECM estimation · `P5` information/component shares · `P6` regime analysis · `P7` robustness · `P8` writeup

---

## Tier 1 — Cointegration & VECM (the bedrock)

- **Engle & Granger (1987)**, "Co-integration and Error Correction: Representation, Estimation, and Testing," *Econometrica* 55(2): 251–276. — `P3` `P4`
  Origin of cointegration and the error-correction representation. Source of the
  "non-stationary prices, stationary spread, one shared trend" logic.

- **Johansen (1991)**, "Estimation and Hypothesis Testing of Cointegration Vectors in Gaussian Vector Autoregressive Models," *Econometrica* 59(6): 1551–1580. — `P3` `P4`
  The trace / max-eigenvalue tests and ML estimation of the VECM. The price-discovery
  measures are built on the long-run multiplier decomposition from this paper.

- **Lütkepohl (2005)**, *New Introduction to Multiple Time Series Analysis*, Springer (textbook). — `P4` `P5`
  The VECM reference, and the formulation `statsmodels` implements — best for matching
  your code to the math. Read the cointegration and VECM chapters only.

---

## Tier 2 — Price discovery: the two measures + critiques

- **Hasbrouck (1995)**, "One Security, Many Markets: Determining the Contributions to Price Discovery," *Journal of Finance* 50(4): 1175–1199. — `P5`
  The Information Share: the share of efficient-price-innovation variance attributable to
  each venue. Read for the Cholesky factorization and the upper/lower bound construction.

- **Gonzalo & Granger (1995)**, "Estimation of Common Long-Memory Components in Cointegrated Systems," *JBES* 13(1): 27–35. — `P5`
  The Component Share / permanent–transitory decomposition, built purely from adjustment
  speeds (α⊥). The "who do the others chase" measure.

- **Baillie, Booth, Tse & Zabotina (2002)**, "Price discovery and common factor models," *Journal of Financial Markets* 5(3): 309–321. — `P5`
  Direct IS-vs-CS comparison: when the two agree and when they diverge. The justification
  for reporting both rather than picking one.

- **Yan & Zivot (2010)**, "A structural analysis of price discovery measures," *Journal of Financial Markets* 13(1): 1–19. — `P5` `P8`
  Clarifies what IS and CS actually measure structurally, and when each is informative.

- **Putniņš (2013)**, "What do price discovery metrics really measure?," *Journal of Empirical Finance* 23: 68–83. — `P5` `P8`
  The critical survey. Read it first for intuition, and again for an honest limitations
  section; it also motivates the Information Leadership Share as a third measure.

- **Hasbrouck (2021)**, high-frequency refinement of the information share *(verify exact title/venue — likely "Price Discovery in High Resolution," J. Financial Econometrics)*. — `P7`
  Modern update for high-resolution data with a specific polynomial lag structure. Relevant
  once you start the sub-second sampling sweep.

---

## Tier 3 — Crypto applications (closest analogs)

- **"Where is the Price of Bitcoin Determined? Price Discovery in a Fragmented Market"** *(working paper — verify authors/venue)*. — `P0` `P7`
  Most relevant to your design. Explicitly includes the USDT market (≈5× the USD market)
  and finds unregulated USDT venues lead. Shows IS bounds only become identifiable around
  ~10 ms. Directly informs the USDT trap (P0) and the bound-width diagnostic (P7).

- **"Nothing but noise? Price discovery across cryptocurrency exchanges"** *(verify authors/venue)*. — `P1` `P2` `P8`
  Closest analog to your exact setup: CS and IS across three liquid exchanges
  (Bitfinex, Kraken, Poloniex), intraday, quoted against USD. Use as a template for
  sample construction, structure, and reporting.

- **Brandvold, Molnár, Vagstad & Valstad (2015)**, "Price discovery on Bitcoin exchanges," *Journal of International Financial Markets, Institutions and Money* 36: 18–35. — `P8`
  The early, seminal cross-exchange application — cite first for framing and context.

- **Makarov & Schoar (2020)**, "Trading and arbitrage in cryptocurrency markets," *Journal of Financial Economics* 135(2): 293–319. — `P0` `P8`
  The definitive study of *why* prices differ across venues (arbitrage frictions, capital
  controls, the USDT basis) — the economic forces behind the spreads your VECM models.

- **"Price Discovery of a Speculative Asset: Evidence from a Bitcoin Exchange"** (*JRFM* 12(4): 164, 2019). — `P5`
  Worked example of the bounds fix: compute IS for all venue orderings and average across
  them — the exact pattern for your `shares.py` loop.

---

## Tier 4 — Inference & robustness (backs src/inference.py)

- **Newey & West (1987)**, "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix," *Econometrica* 55(3): 703–708. — `P6`
  The HAC standard errors behind the H2/H3 regime and session tests on
  window-level share estimates.

- **Politis & Romano (1994)**, "Large Sample Confidence Regions Based on Subsamples under Minimal Assumptions," *Annals of Statistics* 22(4): 2031–2050. — `P5` `P7`
  Why contiguous-block subsampling gives valid confidence intervals for the
  full-sample shares under serial dependence, where a row-wise i.i.d.
  bootstrap would not.

- **Andrews (1993)**, "Tests for Parameter Instability and Structural Change with Unknown Change Point," *Econometrica* 61(4): 821–856. — `P6` `P7`
  Why the break date being searched changes the critical value: the sup-Wald
  scan on the rolling shares uses Table I (one parameter, 15% trimming),
  not the standard-normal threshold. *(verify the critical values against
  Table I before citing them in the writeup)*

---

## Suggested reading order

1. **Intuition first:** Putniņš (2013) — surveys the field plainly before the algebra.
2. **The originals:** Hasbrouck (1995) and Gonzalo–Granger (1995), with Lütkepohl's VECM
   chapter open alongside for the matrix mechanics.
3. **The template:** "Nothing but noise?" and the fragmented-market paper — by now the
   methods read easily and you'll see your own design reflected back.
4. **Context:** Makarov–Schoar and Brandvold et al. — economic and historical framing for
   a strong intro and README.
