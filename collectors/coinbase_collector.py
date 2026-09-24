"""
Coinbase venue module (collectors/coinbase_collector.py).

Uses the Coinbase Exchange market-data feed — publicly available without
authentication. A subscribe message MUST be sent within 5 seconds of
connecting or the server disconnects.

THE VENUE QUIRK THAT MATTERS FOR THE THESIS:
the Exchange `ticker` channel is TRADE-TRIGGERED — it publishes when bids and
offers are matched, not on every best-bid/offer change (Binance bookTicker
and Kraken ticker@bbo are BBO-triggered). Consequences, to be documented in
the data section of the writeup:
  * Coinbase's top-of-book series only refreshes when a trade prints. For
    BTC-USD (many trades per second) a 1-second grid stays effectively
    fresh, but quote adjustments BETWEEN trades are invisible.
  * This makes staleness flags (Phase 2) and the staleness-vs-alpha pitfall
    especially relevant for the Coinbase leg.
The alternative (level2 book reconstruction) is a much heavier build for a
marginal gain at a 1s grid — a documented tradeoff, not an oversight.

We also subscribe to `heartbeat` (1 msg/sec per product): skipped by the
parser, but it keeps frames flowing on the wire, so a dead connection is
detectable and DEBUG logs show liveness.

Run:
    python coinbase_collector.py             # live collection, Ctrl-C to stop
    python coinbase_collector.py --selftest  # offline parser check
"""

from __future__ import annotations

import json
import sys
import time

import common
import pyarrow as pa

WS_URL = "wss://ws-feed.exchange.coinbase.com"
PRODUCT = "BTC-USD"

SUBSCRIBE = json.dumps(
    {
        "type": "subscribe",
        "product_ids": [PRODUCT],
        "channels": ["ticker", "heartbeat"],
    }
)

SCHEMA = pa.schema(
    [
        ("recv_ts_ns", pa.int64()),  # local receipt time, UTC epoch ns
        ("exch_ts_ns", pa.int64()),  # Coinbase's own event time (from "time")
        ("sequence", pa.int64()),    # per-product sequence number: gap detection
        ("bid", pa.float64()),
        ("bid_qty", pa.float64()),
        ("ask", pa.float64()),
        ("ask_qty", pa.float64()),
    ]
)


def parse(raw: str, recv_ts_ns: int) -> dict | None:
    """Keep ticker frames; skip heartbeats, subscription acks, everything else.

    Ticker frame (prices as strings, ISO exchange time):
        {"type": "ticker", "sequence": 37475248783, "product_id": "BTC-USD",
         "price": "...", "best_bid": "109650.10", "best_bid_size": "0.46",
         "best_ask": "109650.11", "best_ask_size": "1.56",
         "time": "2022-10-19T23:28:22.061769Z", ...}
    """
    msg = json.loads(raw)
    if msg.get("type") != "ticker":
        return None  # heartbeat / subscriptions ack / error frames
    if "best_bid" not in msg or "time" not in msg:
        return None  # defensive: the occasional initial frame without BBO
    return {
        "recv_ts_ns": recv_ts_ns,
        "exch_ts_ns": common.iso8601_to_ns(msg["time"]),
        "sequence": int(msg["sequence"]),
        "bid": float(msg["best_bid"]),
        "bid_qty": float(msg["best_bid_size"]),
        "ask": float(msg["best_ask"]),
        "ask_qty": float(msg["best_ask_size"]),
    }


SPEC = common.VenueSpec(
    name="coinbase",
    url=WS_URL,
    schema=SCHEMA,
    parse=parse,
    subscribe_messages=(SUBSCRIBE,),
)


def _selftest() -> None:
    ticker = json.dumps(
        {
            "type": "ticker",
            "sequence": 37475248783,
            "product_id": "BTC-USD",
            "price": "109650.11",
            "best_bid": "109650.10",
            "best_bid_size": "0.46688654",
            "best_ask": "109650.11",
            "best_ask_size": "1.56637040",
            "side": "buy",
            "time": "2022-10-19T23:28:22.061769Z",
            "trade_id": 370843401,
            "last_size": "11.4396987",
        }
    )
    rec = parse(ticker, time.time_ns())
    assert rec is not None
    assert rec["bid"] == 109650.10 and rec["ask"] == 109650.11
    assert rec["bid"] < rec["ask"], "crossed book in sample data"
    assert rec["sequence"] == 37475248783
    assert rec["exch_ts_ns"] == common.iso8601_to_ns("2022-10-19T23:28:22.061769Z")

    hb = json.dumps({"type": "heartbeat", "sequence": 90, "product_id": "BTC-USD"})
    ack = json.dumps({"type": "subscriptions", "channels": []})
    assert parse(hb, 0) is None
    assert parse(ack, 0) is None
    print("coinbase selftest OK —", rec)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        common.run(SPEC)
