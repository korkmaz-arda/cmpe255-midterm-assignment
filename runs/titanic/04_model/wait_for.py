"""Block until a stage artifact exists (or a time limit passes). Usage: python wait_for.py <path> <max_seconds>."""
import pathlib
import sys
import time

target = pathlib.Path(sys.argv[1])
limit = float(sys.argv[2]) if len(sys.argv) > 2 else 540
start = time.time()
while not target.exists() and time.time() - start < limit:
    time.sleep(5)
print(f"{target} exists={target.exists()} waited={time.time() - start:.0f}s")
