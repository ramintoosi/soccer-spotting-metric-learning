"""Run jobs from a jobs file with N parallel slots. Restartable: skips jobs whose
runs/<name>/results.json exists. Each job line: <name> <run.py args...>
Lines starting with # are ignored. The file is re-read between jobs, so jobs can
be appended while the queue runs.

usage: python queue_runner.py jobs.txt --slots 3
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

from common import RUNS

HERE = os.path.dirname(os.path.abspath(__file__))


def read_jobs(path):
    jobs = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#"):
            parts = shlex.split(line)
            jobs.append((parts[0], parts[1:]))
    return jobs


def log(msg):
    os.makedirs(RUNS, exist_ok=True)
    with open(os.path.join(RUNS, "_queue.log"), "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--slots", type=int, default=3)
    a = ap.parse_args()
    running = {}
    failed = set()
    while True:
        for name, p in list(running.items()):
            rc = p.poll()
            if rc is not None:
                del running[name]
                ok = os.path.exists(os.path.join(RUNS, name, "results.json"))
                log(f"{'DONE' if ok and rc == 0 else 'FAILED'} {name} rc={rc}")
                if not (ok and rc == 0):
                    failed.add(name)
        pending = [(n, args) for n, args in read_jobs(a.jobs)
                   if n not in running and n not in failed
                   and not os.path.exists(os.path.join(RUNS, n, "results.json"))]
        while pending and len(running) < a.slots:
            n, args = pending.pop(0)
            os.makedirs(os.path.join(RUNS, n), exist_ok=True)
            out = open(os.path.join(RUNS, n, "stdout.txt"), "w")
            cmd = [sys.executable, os.path.join(HERE, "run.py"), "--name", n] + args
            running[n] = subprocess.Popen(cmd, cwd=HERE, stdout=out, stderr=subprocess.STDOUT)
            log(f"START {n}: {' '.join(args)}")
        if not running and not pending:
            log(f"QUEUE EMPTY (failed: {sorted(failed)})")
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
