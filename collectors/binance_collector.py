"""
Binance venue module (collectors/binance_collector.py).

Compare with the original 200-line standalone version: after factoring the
shared infrastructure into common.py, a venue is just (1) an endpoint,
(2) a schema, (3) a pure parser. Binance needs no subscribe message (the
stream is chosen by the URL path) and no application-level keepalive (the
`websockets` library auto-answers Binance's protocol pings).

Run:
    python binance_collector.py             # live collection, Ctrl-C to stop
    python binance_collector.py --selftest  # offline parser check
"""

from __future__ import annotations

import json
import sys
import time

import common
import pyarrow as pa

WS_URL = "wss://stream.binance.com:9443/ws/btcusdt@bookTicker"
# Fallback if blocked on your network (same message format):
#   wss://data-stream.binance.vision/ws/btcusdt@bookTicker

# Binance spot bookTicker carries an update id but NO exchange event
# timestamp (fields: u/s/b/B/a/A only — futures has "E", spot does not).
SCHEMA = pa.schema(
    [
        ("recv_ts_ns", pa.int64()),  # local receipt time, UTC epoch ns
        ("update_id", pa.int64()),   # book update id ("u"), for ordering
        ("bid", pa.float64()),
        ("bid_qty", pa.float64()),
        ("ask", pa.float64()),
        ("ask_qty", pa.float64()),
    ]
)


def parse(raw: str, recv_ts_ns: int) -> dict | None:
    """Raw payload (prices/qtys are strings):
        {"u": 400900217, "s": "BTCUSDT",
         "b": "109650.10000000", "B": "3.51000000",
         "a": "109650.11000000", "A": "0.92000000"}
    """
    msg = json.loads(raw)
    if "u" not in msg:  # defensive: skip anything that isn't a book update
        return None
    return {
        "recv_ts_ns": recv_ts_ns,
        "update_id": int(msg["u"]),
        "bid": float(msg["b"]),
        "bid_qty": float(msg["B"]),
        "ask": float(msg["a"]),
        "ask_qty": float(msg["A"]),
    }


SPEC = common.VenueSpec(
    name="binance",
    url=WS_URL,
    schema=SCHEMA,
    parse=parse,
)


def _selftest() -> None:
    sample = json.dumps(
        {
            "u": 400900217, "s": "BTCUSDT",
            "b": "109650.10000000", "B": "3.51000000",
            "a": "109650.11000000", "A": "0.92000000",
        }
    )
    rec = parse(sample, time.time_ns())
    assert rec is not None
    assert rec["bid"] == 109650.10 and rec["ask"] == 109650.11
    assert rec["bid"] < rec["ask"], "crossed book in sample data"
    assert parse(json.dumps({"result": None, "id": 1}), 0) is None  # ack -> skip
    print("binance selftest OK —", rec)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        common.run(SPEC)
