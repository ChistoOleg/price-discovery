# Project Checklist — Cross-Exchange Price Discovery (BTC)

Tick items as you complete them. Phases are roughly sequential, but P8 (docs) runs alongside.

**Hypotheses under test**
- H1: highest-volume venue (Binance) contributes the largest price-discovery share.
- H2: leadership concentrates in the dominant venue under high volatility.
- H3: the leading venue shifts with the active trading region (Asia vs US/EU).

---

## Phase 0 — Design locks
*(locked defaults — still revisable, but decided)*
- [x] Venues: Binance, Coinbase, Kraken
- [x] Signal: top-of-book **midquote** (not trade price)
- [x] Binance symbol: `btcusdt` (deep USDT book), convert to USD later
- [x] Stream: `bookTicker`
- [x] Target sampling grid: 1s (with a later frequency sweep)
- [x] Target sample window: 2–4 continuous weeks
- [x] USDT→USD handling: collect USDT/USD rate, convert Binance, document it

## Phase 1 — Data acquisition (staged async build)

**Step 1 — single venue: connect + print**  ← *you are here*
- [ ] Install `websockets`
- [ ] Fill `build_stream_url`; run with raw `print(msg)`; confirm the real message fields
- [ ] Fill `parse_book_ticker` (bid, ask) + midquote; print the formatted line
- [ ] Paste raw messages + filled functions back for review

**Step 2 — storage**
- [ ] Timestamp records using **exchange event time**, not local receipt time
- [ ] Batch records and write to parquet
- [ ] Verify a written parquet file loads back correctly

**Step 3 — generalize to all venues**
- [ ] Coinbase collector (verify endpoint + message schema from current docs)
- [ ] Kraken collector (verify endpoint + message schema from current docs)
- [ ] Add the USDT/USD rate feed
- [ ] Run all streams concurrently with `asyncio.gather`

**Step 4 — robustness**
- [ ] Reconnection (handle the 24h disconnect + dropped connections)
- [ ] Staleness flagging (quote unchanged > N seconds)
- [ ] Graceful shutdown (Ctrl-C flushes buffers)

**Step 5 — deployment**
- [ ] Deploy collector as a launchd service on the Mac mini
- [ ] Run continuous collection across the full 2–4 week window
- [ ] Spot-check data completeness / gaps daily

## Phase 2 — Preprocessing & synchronization
- [ ] Align all venues onto the 1s grid (last-obs-carried-forward within interval)
- [ ] Apply USDT→USD conversion to Binance prices
- [ ] Take logs of midquotes
- [ ] Flag/handle staleness in the aligned panel
- [ ] Save a clean synchronized dataset

## Phase 3 — Stationarity & cointegration diagnostics
- [ ] ADF / Phillips–Perron on each log-price (expect I(1))
- [ ] Johansen trace + max-eigenvalue test (expect rank n−1, one common trend)
- [ ] Confirm the framework applies; if it fails, revisit USDT handling / sync

## Phase 4 — VECM estimation
- [ ] Select lag length (AIC/BIC, or fixed Hasbrouck-style)
- [ ] Estimate VECM (statsmodels)
- [ ] Extract α, β, Γ, Ω

## Phase 5 — Information & component shares
- [ ] Gonzalo–Granger component shares from α⊥
- [ ] Implement Hasbrouck IS from ψ and Cholesky(Ω)
- [ ] Loop over all venue orderings → report upper/lower bounds + midpoint
- [ ] Compare IS vs CS; note agreement / divergence

## Phase 6 — Heterogeneity / regime analysis
- [ ] Rolling estimation → time series of information shares
- [ ] High- vs low-volatility split (define regime from *past* data — no look-ahead)  [H2]
- [ ] Asia vs US/EU session split  [H3]

## Phase 7 — Robustness
*(the first four are one command each — see README quickstart step 4)*
- [ ] Lag sweep: `--lags 30`, `--lags 60`, `--lags 120` (compare shares + bound widths)
- [ ] Unconverted Binance leg: `--no-usdt-conversion` (+ ADF on log USDT/USD)
- [ ] Window-length sensitivity: `--window 7200`
- [ ] Structural stability: read `*_stability_tests.csv` and `*_segment_table.csv`; apply the headline policy
- [ ] Latency asymmetry: `diagnostics.latency_table()` on day-one data, report next to shares
- [ ] Sampling-frequency sweep (100ms / 1s / 5s) + report bound widths
- [ ] Midquote vs micro-price vs trade price
- [ ] Pairwise (bivariate) vs full multivariate VECM

## Phase 8 — Writeup & repo
- [ ] Generate 6–8 figures (share bars w/ bounds, rolling shares, regime splits, diagnostics)
- [ ] Write README with honest framing: measures discovery, **not** tradable edge
- [ ] Finalize docs (assumptions, method notes)
- [x] Reading list (`docs/reading-list.md`)

---

## Watch list (recurring pitfalls — keep visible)
- **USDT basis** — the #1 thing separating a naive from a credible version (P0/P2).
- **Clock sync** — use exchange timestamps, not local receipt time (P1/P2).
- **Look-ahead in regime splits** — define regimes from past data only (P6).
- **Staleness as false agreement** — a frozen quote looks like a venue that "never moves" and distorts α (P2).
- **Averaging across regimes** — a full-sample share on a sample with a break describes neither regime; the stability section decides the headline (P6/P7).
