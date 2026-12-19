"""
Run every collector in one process (collectors/run_all.py).

Four websocket streams, the three venues plus the USDT/USD conversion feed,
run as four tasks on one event loop: one process, one clock. Each task is
idle almost all the time (awaiting the next frame); while one waits, the loop
serves the others.

This is also what launchd runs on the Mac mini for the collection window
(see deploy/com.pricediscovery.collectors.plist).

Run:
    python run_all.py          # Ctrl-C once to stop everything cleanly
"""

import common
from binance_collector import SPEC as BINANCE
from coinbase_collector import SPEC as COINBASE
from kraken_collector import SPEC_BTC as KRAKEN_BTC
from kraken_collector import SPEC_USDT as KRAKEN_USDT

if __name__ == "__main__":
    common.run(BINANCE, COINBASE, KRAKEN_BTC, KRAKEN_USDT)
