# Reading list

The papers behind this project, grouped by what they were used for, with a note on where
each one shows up in the code or the README.

## Cointegration and the VECM

- Engle, R. F. and Granger, C. W. J. (1987). Co-integration and error correction:
  representation, estimation, and testing. *Econometrica* 55(2): 251-276.
  The framework the project rests on: non-stationary venue prices tied together by
  stationary spreads and one shared trend.

- Johansen, S. (1991). Estimation and hypothesis testing of cointegration vectors in
  Gaussian vector autoregressive models. *Econometrica* 59(6): 1551-1580.
  The trace test and the maximum-likelihood estimator implemented in `src/vecm.py`.

- Lütkepohl, H. (2005). *New Introduction to Multiple Time Series Analysis*. Springer.
  Reference for the VECM algebra, in the formulation statsmodels also follows.

## Price-discovery measures

- Hasbrouck, J. (1995). One security, many markets: determining the contributions to
  price discovery. *Journal of Finance* 50(4): 1175-1199.
  The information share, and the dependence on the Cholesky ordering that makes it a
  range. `src/shares.py` computes it under every ordering and reports the bounds.

- Gonzalo, J. and Granger, C. (1995). Estimation of common long-memory components in
  cointegrated systems. *Journal of Business & Economic Statistics* 13(1): 27-35.
  The component share, built from the adjustment speeds alone (the orthogonal complement
  of alpha).

- Baillie, R. T., Booth, G. G., Tse, Y. and Zabotina, T. (2002). Price discovery and
  common factor models. *Journal of Financial Markets* 5(3): 309-321.
  Compares the two measures and shows when they agree, which is why the project reports
  both.

- Yan, B. and Zivot, E. (2010). A structural analysis of price discovery measures.
  *Journal of Financial Markets* 13(1): 1-19.
  What each measure captures structurally, including the component share's tendency to
  favour the less noisy venue (README, "Leadership or just less noise?").

- Putniņš, T. J. (2013). What do price discovery metrics really measure? *Journal of
  Empirical Finance* 23: 68-83.
  A critique of both measures and the source of the information leadership share, which
  `src/shares.py` computes pairwise.

- Hasbrouck, J. (2021). Price discovery in high resolution. *Journal of Financial
  Econometrics* 19(3): 395-430.
  Price discovery estimated on very high-frequency data. Relevant to the README's main
  limitation: at one-second resolution the information-share bounds are too wide to rank
  the venues.

## Cryptocurrency markets

- Brandvold, M., Molnár, P., Vagstad, K. and Valstad, O. C. A. (2015). Price discovery on
  Bitcoin exchanges. *Journal of International Financial Markets, Institutions and Money*
  36: 18-35.
  An early cross-exchange study of price discovery in bitcoin.

- Makarov, I. and Schoar, A. (2020). Trading and arbitrage in cryptocurrency markets.
  *Journal of Financial Economics* 135(2): 293-319.
  Large, recurring price gaps between exchanges, much larger across countries than within
  them, which the authors link to capital controls. Background for why cross-venue spreads
  exist at all.

- Dimpfl, T. and Peter, F. J. (2021). Nothing but noise? Price discovery across
  cryptocurrency exchanges. *Journal of Financial Markets* 54: 100584.
  Cryptocurrency exchanges carry much more microstructure noise than equity markets, and
  an exchange's noise level correlates with its standard price-discovery measures. The
  closest precedent for this project's noise check.

- Cosenza, R. and Stalder, S. (2024). Where is the price of bitcoin determined? Price
  discovery in a fragmented market. Working paper,
  [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4983566).
  Using spot and perpetual futures quoted in fiat and stablecoins, it finds Binance, the
  less regulated venue, to be the main source of price discovery. A useful contrast with
  this project's spot-only result, where Coinbase leads.

## Inference and robustness

- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity
  and autocorrelation consistent covariance matrix. *Econometrica* 55(3): 703-708.
  The HAC standard errors in the volatility and session tests (H2, H3).

- Politis, D. N. and Romano, J. P. (1994). Large sample confidence regions based on
  subsamples under minimal assumptions. *Annals of Statistics* 22(4): 2031-2050.
  Why confidence intervals from contiguous blocks stay valid under serial dependence,
  which is the basis for the block intervals on the full-sample shares.

- Andrews, D. W. K. (1993). Tests for parameter instability and structural change with
  unknown change point. *Econometrica* 61(4): 821-856.
  Critical values for a break test when the break date is searched for. The sup-Wald scan
  uses Table I (one parameter, 15% trimming); a simulation of the limiting distribution
  agrees with those values (see `src/inference.py`). Andrews (2003), *Econometrica* 71(1):
  395-397, corrects parts of the table.
