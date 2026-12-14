"""Block until a 04_model log file contains a given text or has at least N lines (max wait in seconds).

Usage: python runs/adult/04_model/wait_log.py <log_name> <min_lines> <max_seconds> [text]
Only reads a log file in this stage folder; it touches no data.
"""
import sys, pathlib, time

LOG = pathlib.Path(__file__).resolve().parent / sys.argv[1]
min_lines, max_s = int(sys.argv[2]), float(sys.argv[3])
text = sys.argv[4] if len(sys.argv) > 4 else None
t0 = time.time()
while time.time() - t0 < max_s:
    body = LOG.read_text() if LOG.exists() else ""
    if (text and text in body) or len(body.splitlines()) >= min_lines or "Traceback" in body:
        break
    time.sleep(5)
print(LOG.read_text() if LOG.exists() else "(no log yet)")
print(f"[waited {time.time() - t0:.0f}s]")
