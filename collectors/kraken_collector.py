"""
Kraken venue module (collectors/kraken_collector.py).

WebSocket v2, ticker (Level 1) channel with event_trigger="bbo": an update is
published on any change in the best-bid/offer price levels — the same trigger
semantics as Binance bookTicker (and unlike Coinbase's trade-triggered
ticker). A snapshot arrives on subscribe by default, so the series starts
immediately. Kraken emits heartbeat frames (~1/sec); no client keepalive
needed.

THE PARAMETRIZATION LESSON: this module serves TWO feeds —
  * kraken          BTC/USD   -> the third venue of the thesis
  * kraken_usdtusd  USDT/USD  -> the conversion series that translates
                                 Binance's BTCUSDT leg into USD (the Phase 0
                                 answer to the USDT trap)
One parser, one schema, one factory; only the symbol and the output directory
differ. When two things differ by a parameter, pass the parameter — don't
copy the file.

Run:
    python kraken_collector.py               # BTC/USD leg
    python kraken_collector.py usdtusd       # USDT/USD conversion feed
    python kraken_collector.py --selftest    # offline parser check
"""

from __future__ import annotations

import json
import sys
import time

import common
import pyarrow as pa

WS_URL = "wss://ws.kraken.com/v2"

SCHEMA = pa.schema(
    [
        ("recv_ts_ns", pa.int64()),  # local receipt time, UTC epoch ns
        ("exch_ts_ns", pa.int64()),  # Kraken ticker timestamp; null if absent
        ("bid", pa.float64()),
        ("bid_qty", pa.float64()),
        ("ask", pa.float64()),
        ("ask_qty", pa.float64()),
    ]
)


def parse(raw: str, recv_ts_ns: int) -> dict | None:
    """Keep ticker snapshot/update frames; skip heartbeat, status, method acks.

    Ticker frame (values are JSON numbers, not strings):
        {"channel": "ticker", "type": "update",
         "data": [{"symbol": "BTC/USD",
                   "bid": 109650.1, "bid_qty": 0.5,
                   "ask": 109650.2, "ask_qty": 1.2,
                   "last": ..., "volume": ..., ...,
                   "timestamp": "2023-09-25T09:04:31.742648Z"}]}
    Method acks look like {"method": "subscribe", "success": true, ...} and
    have no "channel" key; heartbeats are {"channel": "heartbeat"}.
    """
    msg = json.loads(raw)
    if msg.get("channel") != "ticker":
        return None
    data = msg.get("data")
    if not data:
        return None
    tick = data[0]
    if "bid" not in tick or "ask" not in tick:
        return None
    ts = tick.get("timestamp")  # tolerate absence: stored as null, not faked
    return {
        "recv_ts_ns": recv_ts_ns,
        "exch_ts_ns": common.iso8601_to_ns(ts) if ts else None,
        "bid": float(tick["bid"]),
        "bid_qty": float(tick["bid_qty"]),
        "ask": float(tick["ask"]),
        "ask_qty": float(tick["ask_qty"]),
    }


def build_spec(symbol: str, venue_name: str) -> common.VenueSpec:
    subscribe = json.dumps(
        {
            "method": "subscribe",
            "params": {
                "channel": "ticker",
                "symbol": [symbol],
                "event_trigger": "bbo",  # push on BBO change, not on trades
            },
        }
    )
    return common.VenueSpec(
        name=venue_name,
        url=WS_URL,
        schema=SCHEMA,
        parse=parse,
        subscribe_messages=(subscribe,),
    )


SPEC_BTC = build_spec("BTC/USD", "kraken")
SPEC_USDT = build_spec("USDT/USD", "kraken_usdtusd")


def _selftest() -> None:
    ticker = json.dumps(
        {
            "channel": "ticker",
            "type": "update",
            "data": [
                {
                    "symbol": "BTC/USD",
                    "bid": 109650.10,
                    "bid_qty": 0.5,
                    "ask": 109650.11,
                    "ask_qty": 1.2,
                    "last": 109650.11,
                    "volume": 997038.98,
                    "timestamp": "2023-09-25T09:04:31.742648Z",
                }
            ],
        }
    )
    rec = parse(ticker, time.time_ns())
    assert rec is not None
    assert rec["bid"] == 109650.10 and rec["ask"] == 109650.11
    assert rec["bid"] < rec["ask"], "crossed book in sample data"
    assert rec["exch_ts_ns"] == common.iso8601_to_ns("2023-09-25T09:04:31.742648Z")

    # Frame without a timestamp field -> null exch_ts_ns, record still kept
    no_ts = json.dumps(
        {"channel": "ticker", "type": "update",
         "data": [{"symbol": "BTC/USD", "bid": 1.0, "bid_qty": 1.0,
                   "ask": 2.0, "ask_qty": 1.0}]}
    )
    rec2 = parse(no_ts, 0)
    assert rec2 is not None and rec2["exch_ts_ns"] is None

    hb = json.dumps({"channel": "heartbeat"})
    ack = json.dumps({"method": "subscribe", "success": True, "result": {}})
    status = json.dumps({"channel": "status", "type": "update", "data": []})
    assert parse(hb, 0) is None
    assert parse(ack, 0) is None
    assert parse(status, 0) is None
    print("kraken selftest OK —", rec)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    elif "usdtusd" in sys.argv:
        common.run(SPEC_USDT)
    else:
        common.run(SPEC_BTC)
