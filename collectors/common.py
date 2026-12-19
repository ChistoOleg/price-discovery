"""
Shared collector infrastructure (collectors/common.py).

Everything that does not depend on the venue lives here; each venue module
supplies only what actually differs, declared as data in a VenueSpec:

    * url                 - websocket endpoint
    * subscribe_messages  - JSON strings sent after connecting (Binance: none,
                            it subscribes via the URL path; Coinbase/Kraken: one)
    * keepalive_payload   - application-level heartbeat some venues require.
                            Not the websocket protocol ping (the `websockets`
                            library answers those automatically). No current
                            venue needs one; the hook is there for a fourth.
    * parse               - pure function: raw frame -> record dict, or None
                            to skip (acks, heartbeats, malformed frames)
    * schema              - per-venue arrow schema. Venues expose different
                            fields; each stores what it actually provides, and
                            synchronize.py unifies them, not the collectors.

Multi-venue design: run(*specs) starts one asyncio task per venue on a single
event loop. Each task is idle almost all the time (awaiting the next frame);
while one waits, the loop serves the others. One process, one clock, N venues.

Failure modes this file handles (each one hit an earlier version):
  1. Reconnect storm: if a venue accepts a connection and drops it at once
     (rate limit, IP ban, bad subscribe), resetting the backoff on "connect"
     produces a tight reconnect loop that hammers the exchange and gets the
     IP banned. The backoff now resets only after a connection has stayed
     alive for HEALTHY_AFTER_SECONDS.
  2. Quiet feeds never flush: a time-based flush that only fires inside
     add() never fires for a feed that stops sending (USDT/USD can go many
     minutes without a BBO change). A periodic flusher task now flushes
     every buffer on a timer, independent of message arrival.
  3. Shutdown race on Windows: the KeyboardInterrupt path used to flush
     before the stream tasks were cancelled, so records could land after the
     final flush. Cancellation now happens inside `finally`, ahead of flush,
     on both exit paths.
  4. Silent no-data: a rejected subscribe leaves the socket open and frames
     (acks, heartbeats) flowing while zero records are parsed, so nothing
     crashes and nothing is written. A watchdog logs a warning when a venue
     has received frames but produced no records for NO_RECORD_WARN_SECONDS.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import websockets

# ---------------------------------------------------------------------------
# Shared configuration
# ---------------------------------------------------------------------------
# Anchored to this file (collectors/common.py), so data lands in
# <repo>/data/raw/<venue>/ whatever directory the process is launched from.
DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"

FLUSH_MAX_RECORDS = 5_000
FLUSH_MAX_SECONDS = 60.0
PERIODIC_FLUSH_SECONDS = 60.0     # timer-driven flush, independent of traffic
RECONNECT_BASE_DELAY = 1.0
RECONNECT_MAX_DELAY = 60.0
HEALTHY_AFTER_SECONDS = 60.0      # a connection must live this long to reset backoff
NO_RECORD_WARN_SECONDS = 300.0    # frames but no records for this long -> warning


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------
def iso8601_to_ns(ts: str) -> int:
    """'2022-10-19T23:28:22.061769Z' -> UTC epoch nanoseconds.

    fromisoformat() in older Pythons rejects a literal 'Z' suffix, so it is
    normalized to '+00:00' first. Going through float seconds costs ~100ns of
    precision at the current epoch, which is irrelevant on a 1s analysis grid.
    """
    return int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1e9)


# ---------------------------------------------------------------------------
# Venue specification: a venue is data, not a subclass
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VenueSpec:
    name: str
    url: str
    schema: pa.Schema
    # parse(raw_frame, recv_ts_ns) -> record dict, or None to skip the frame.
    # Must be pure (no I/O) so it is trivially testable offline.
    parse: Callable[[str, int], dict | None]
    subscribe_messages: tuple[str, ...] = ()
    keepalive_payload: str | None = None
    keepalive_interval: float = 30.0


# ---------------------------------------------------------------------------
# Buffered parquet writer
# ---------------------------------------------------------------------------
@dataclass
class ParquetBuffer:
    """Accumulates records in memory; flushes to day-partitioned parquet.

    Flush triggers: row count or elapsed time (checked in add()), the
    periodic flusher task (checked on a timer), or explicit .flush() on
    shutdown. File layout: <out_dir>/<YYYY-MM-DD>/<HHMMSS_ffffff>_<nrows>.parquet.
    Many small files mean a crash can only ever lose the current batch.
    """

    out_dir: Path
    schema: pa.Schema
    max_records: int = FLUSH_MAX_RECORDS
    max_seconds: float = FLUSH_MAX_SECONDS
    _records: list[dict] = field(default_factory=list)
    # monotonic clock for elapsed time (immune to NTP/wall-clock jumps);
    # wall clock is only ever used for timestamps and file names.
    _last_flush: float = field(default_factory=time.monotonic)

    def add(self, record: dict) -> None:
        self._records.append(record)
        if (
            len(self._records) >= self.max_records
            or time.monotonic() - self._last_flush >= self.max_seconds
        ):
            self.flush()

    def flush(self) -> None:
        if not self._records:
            self._last_flush = time.monotonic()
            return
        now = datetime.now(UTC)
        day_dir = self.out_dir / now.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        # Microseconds in the name: two flushes in the same second (possible
        # during a message burst) must not silently overwrite each other.
        path = day_dir / f"{now.strftime('%H%M%S_%f')}_{len(self._records)}.parquet"
        table = pa.Table.from_pylist(self._records, schema=self.schema)
        pq.write_table(table, path)
        logging.getLogger(self.out_dir.name).info(
            "flushed %d records -> %s", len(self._records), path
        )
        self._records.clear()
        self._last_flush = time.monotonic()


# ---------------------------------------------------------------------------
# Network loop (venue-independent)
# ---------------------------------------------------------------------------
async def _keepalive(ws, payload: str, interval: float) -> None:
    """Application-level heartbeat, cancelled with its connection. A send
    failure just ends the task; the reader notices the dead socket itself."""
    try:
        while True:
            await asyncio.sleep(interval)
            await ws.send(payload)
    except Exception:
        return


async def stream_forever(spec: VenueSpec, buffer: ParquetBuffer) -> None:
    """Connect, subscribe, consume and reconnect, forever. Stopped by cancellation.

    Broad `except Exception` is deliberate: a weeks-long collector survives
    anything, logs it, backs off, retries. CancelledError is BaseException,
    so shutdown still passes straight through.
    """
    log = logging.getLogger(spec.name)
    delay = RECONNECT_BASE_DELAY
    while True:
        ka_task: asyncio.Task | None = None
        connected_at = time.monotonic()
        healthy = False
        try:
            log.info("connecting to %s", spec.url)
            async with websockets.connect(spec.url) as ws:
                connected_at = time.monotonic()
                for msg in spec.subscribe_messages:
                    await ws.send(msg)
                    log.info("sent subscribe: %s", msg)
                if spec.keepalive_payload is not None:
                    ka_task = asyncio.create_task(
                        _keepalive(ws, spec.keepalive_payload, spec.keepalive_interval)
                    )
                last_record = time.monotonic()
                warned_silent = False
                async for raw in ws:
                    now = time.monotonic()
                    if not healthy and now - connected_at >= HEALTHY_AFTER_SECONDS:
                        healthy = True
                        delay = RECONNECT_BASE_DELAY  # earned the reset
                    recv_ts_ns = time.time_ns()  # stamp before any parsing work
                    rec = spec.parse(raw, recv_ts_ns)
                    if rec is not None:
                        buffer.add(rec)
                        last_record = now
                        warned_silent = False
                    else:
                        log.debug("skipped frame: %.200s", raw)
                        # Watchdog: frames flow but nothing parses -> most
                        # likely a rejected subscribe or a schema change.
                        if (not warned_silent
                                and now - last_record > NO_RECORD_WARN_SECONDS):
                            log.warning(
                                "frames arriving but NO records for %.0fs — "
                                "subscribe rejected or schema changed? last frame: %.200s",
                                now - last_record, raw,
                            )
                            warned_silent = True
            # Clean close. Routine if the connection lived (Binance's 24h
            # rule); suspicious if it died young -> treat as a failure so the
            # backoff applies and we do not hammer the venue.
            if healthy:
                log.info("connection closed cleanly after %.0fs; reconnecting",
                         time.monotonic() - connected_at)
                continue
            log.warning("connection closed after only %.1fs — backing off %.1fs",
                        time.monotonic() - connected_at, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, RECONNECT_MAX_DELAY)
        except Exception as exc:
            log.warning("stream error: %r — retrying in %.1fs", exc, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, RECONNECT_MAX_DELAY)
        finally:
            if ka_task is not None:
                ka_task.cancel()
                try:
                    await ka_task
                except (asyncio.CancelledError, Exception):
                    pass


async def _periodic_flush(buffers: Sequence[ParquetBuffer], every: float) -> None:
    """Timer-driven flush so quiet feeds still hit disk. flush() on an empty
    buffer is a no-op, so this costs nothing for busy feeds."""
    while True:
        await asyncio.sleep(every)
        for b in buffers:
            b.flush()


async def _main(specs: Sequence[VenueSpec]) -> None:
    log = logging.getLogger("runner")
    buffers = {s.name: ParquetBuffer(DATA_ROOT / s.name, s.schema) for s in specs}

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)  # macOS/Linux (+ launchd)
        except NotImplementedError:
            pass  # Windows: Ctrl-C arrives as KeyboardInterrupt instead

    tasks = [
        asyncio.create_task(stream_forever(s, buffers[s.name]), name=s.name)
        for s in specs
    ]
    tasks.append(asyncio.create_task(
        _periodic_flush(list(buffers.values()), PERIODIC_FLUSH_SECONDS),
        name="periodic_flush",
    ))
    log.info("started %d collector task(s): %s", len(specs), [s.name for s in specs])
    try:
        await stop.wait()
        log.info("stop signal received — shutting down")
    finally:
        # Both exit paths (signal on macOS/Linux, KeyboardInterrupt on
        # Windows) come through here: cancel the producers first so nothing
        # can be added after the final flush, then write every buffer tail.
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for b in buffers.values():
            b.flush()
        log.info("final flush complete — bye")


def run(*specs: VenueSpec) -> None:
    """Synchronous entry point. One spec (venue module run directly) or many
    (run_all.py) go through the same code path."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        asyncio.run(_main(specs))
    except KeyboardInterrupt:
        pass  # Windows path; cleanup already ran in _main()'s finally


# ---------------------------------------------------------------------------
# Offline selftest of the shared pieces
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile

    assert iso8601_to_ns("1970-01-01T00:00:01Z") == 1_000_000_000

    schema = pa.schema([("recv_ts_ns", pa.int64()), ("bid", pa.float64())])
    with tempfile.TemporaryDirectory() as tmp:
        buf = ParquetBuffer(Path(tmp), schema, max_records=2)
        buf.add({"recv_ts_ns": time.time_ns(), "bid": 1.0})
        assert len(buf._records) == 1
        buf.add({"recv_ts_ns": time.time_ns(), "bid": 2.0})  # triggers flush
        files = list(Path(tmp).rglob("*.parquet"))
        assert len(files) == 1 and pq.read_table(files[0]).num_rows == 2

        # periodic flusher must write a lone record that never hit a threshold
        buf.add({"recv_ts_ns": time.time_ns(), "bid": 3.0})

        async def _tick():
            t = asyncio.create_task(_periodic_flush([buf], 0.05))
            await asyncio.sleep(0.2)
            t.cancel()
            try:
                await t
            except asyncio.CancelledError:
                pass

        asyncio.run(_tick())
        assert len(buf._records) == 0 and len(list(Path(tmp).rglob("*.parquet"))) == 2
    print("common.py selftest OK")
