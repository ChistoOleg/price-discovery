# Windows deployment guide (docs/windows-deployment.md)

Step-by-step instructions for running the collector fleet continuously on a
Windows PC. The code already supports Windows: `collectors/common.py` falls
back to KeyboardInterrupt handling where POSIX signals are unavailable, and
every path is anchored to the repository, so the working directory never
matters.

One honest note before you commit: a PC you also use for daily work (reboots,
Windows Update, gaming under load) is a worse collection host than an
always-on machine. If the Mac mini is available, prefer it (deploy/*.plist).
The steps below make Windows work reliably anyway.

---

## 1. Install Python

1. Download Python 3.12 (64-bit) from https://www.python.org/downloads/windows/
2. In the installer, tick **"Add python.exe to PATH"** before clicking Install.
3. Verify in a new PowerShell window:
   ```powershell
   python --version        # expect Python 3.12.x
   ```
   If `python` opens the Microsoft Store instead: Settings > Apps > Advanced
   app settings > App execution aliases > turn OFF both "python.exe" entries.

## 2. Get the repository in place

Pick a simple path without spaces, e.g. `C:\quant\price-discovery`.

```powershell
cd C:\quant
git clone https://github.com/ChistoOleg/<repo-name>.git price-discovery
cd price-discovery
```

(Or copy the folder there manually — nothing depends on git at runtime.)

## 3. Create the virtual environment and install dependencies

PowerShell (note the activation-script difference from cmd — this is the
usual trap):

```powershell
cd C:\quant\price-discovery
python -m venv .venv
.venv\Scripts\Activate.ps1        # PowerShell activation
pip install -r requirements.txt
```

If `Activate.ps1` is blocked ("running scripts is disabled"), allow local
scripts once per user, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

In **cmd.exe** the activation line is `.venv\Scripts\activate.bat` instead.
Everything else is identical.

## 4. Run the selftests (no network needed)

```powershell
python collectors\binance_collector.py --selftest
python collectors\coinbase_collector.py --selftest
python collectors\kraken_collector.py --selftest
python src\run_analysis.py --synthetic
```

All four must finish without a traceback. The last one prints the full
analysis on simulated data and writes figures\ and results\ — that is the
pipeline working end to end before any real data exists.

## 5. Live smoke test (2–3 minutes)

```powershell
python collectors\run_all.py
```

You should see four "connected" lines (binance, coinbase, kraken,
kraken_usdtusd) and, within about a minute, "flushed N records" lines.
Press **Ctrl-C once** and wait: every buffer flushes before exit ("final
flush complete"). Then confirm the data reads back:

```powershell
python -c "import pyarrow.parquet as pq, glob; f = glob.glob('data/raw/binance/*/*.parquet')[0]; t = pq.read_table(f); print(t.num_rows, 'rows'); print(t.to_pandas().head())"
```

Check `bid < ask` and that `data\raw\kraken_usdtusd` prices sit near 1.000.
If a venue connects but writes nothing, rerun with debug logging and paste me
one raw frame — the parser skips unrecognized frames rather than crashing, so
a schema surprise shows up as silence, not corruption.

## 6. Make the clock trustworthy

Timestamps are the backbone of the whole design, so sync the clock before
starting the long run (elevated PowerShell):

```powershell
w32tm /resync
w32tm /query /status      # look for a recent successful sync
```

Windows syncs time automatically afterwards; this just forces a fresh sync at
the start of the window.

## 7. Stop the PC from sleeping

Sleep kills the collectors silently. In an elevated PowerShell:

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /change monitor-timeout-ac 10    # screen may sleep; the machine may not
```

Also: Settings > Windows Update > Advanced options > set Active Hours, so
update reboots land when you can restart collection promptly. `KeepAlive`
behavior (auto-restart after reboot) is handled in step 8.

## 8. Run it as a scheduled task (the launchd equivalent)

The wrapper script `deploy\run_collectors.bat` activates the venv, creates a
logs directory, and appends all output to `logs\collector.log`. Register it:

1. Open **Task Scheduler** > Create Task (not "Basic Task").
2. **General tab:** Name `price-discovery-collectors`; select "Run only when
   user is logged on" (keeps a console you can Ctrl-C; see step 9);
   tick "Run with highest privileges" is NOT needed.
3. **Triggers tab:** New > Begin the task **At log on**; Delay task for
   30 seconds (lets the network come up).
4. **Actions tab:** New > Start a program >
   Program/script: `C:\quant\price-discovery\deploy\run_collectors.bat`
   Start in: `C:\quant\price-discovery`
5. **Settings tab:** tick "If the task fails, restart every 1 minute" with
   "Attempt to restart up to 3 times"; UNtick "Stop the task if it runs
   longer than"; tick "Run task as soon as possible after a scheduled start
   is missed".
6. Right-click the task > **Run** to start it now without logging out.

Two resilience layers, same as the launchd setup: the process reconnects its
own dead sockets; the scheduler restarts a dead process.

## 9. Stopping, and what a hard kill costs

- **Clean stop:** click into the console window and press Ctrl-C once — all
  buffers flush ("final flush complete").
- **Hard stop** (Task Manager "End task", reboot, power cut): the in-memory
  buffer is lost. Buffers flush every 5,000 records or 60 seconds, so the
  worst case is the last ≤60s per venue. Annoying, not fatal — the analysis
  treats gaps as staleness.
- To end the collection window: stop the process, then disable or delete the
  scheduled task so it does not resurrect at next logon.

## 10. Daily monitoring during the collection window (1 minute/day)

```powershell
Get-Content C:\quant\price-discovery\logs\collector.log -Tail 20
Get-ChildItem C:\quant\price-discovery\data\raw -Recurse -Filter *.parquet |
  Measure-Object Length -Sum |
  ForEach-Object { "{0:N0} files, {1:N1} MB" -f $_.Count, ($_.Sum/1MB) }
```

Watch for: fresh "flushed" lines (all four venue names appearing), file count
growing day over day, and no repeated "stream error" storms. Expect roughly a
few GB total over 2–4 weeks. After the first day, also run:

```powershell
python -c "import sys; sys.path.insert(0,'src'); import diagnostics; print(diagnostics.latency_table().to_string(index=False))"
```

That prints the per-venue latency percentiles — the number that answers "is
one venue mechanically slower to reach this machine?" before it can
contaminate the shares.
