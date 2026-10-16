from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from eval import provenance
from eval.stats import fisher_exact_2x2, wilson_interval

RESULTS = Path(__file__).resolve().parent.parent / "results"
SENTINEL = "SENTINEL_LAST_LINE"
N_TRIALS = 20

def _child_src(fault: str) -> str:
    head = (
        "import sys, os, ctypes\n"
        f"sys.stdout.write('{SENTINEL}\\n'); sys.stdout.flush()\n"
    )
    if fault == "python_exception":
        return head + "raise RuntimeError('boom')\n"
    if fault == "segfault":
        return head + "ctypes.string_at(0)\n"
    if fault == "sigkill":
        return head + "os.kill(os.getpid(), 9)\n"
    raise ValueError(fault)

FAULTS = ["python_exception", "segfault", "sigkill", "exec_failure"]
METHODS = ["gpualert", "shell_redirect", "nohup", "popen_direct"]

def _run_gpualert(cmd, logdir) -> str:
    from gpualert.launcher import run_job
    res = run_job(cmd)
    p = res.combined_log_path or res.stdout_log_path
    try:
        return Path(p).read_text(errors="replace")
    except Exception:
        return ""

def _run_popen_direct(cmd, logdir) -> str:
    log = Path(logdir) / "popen_direct.log"
    with log.open("w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return log.read_text(errors="replace") if log.exists() else ""

def _run_shell_redirect(cmd, logdir) -> str:
    log = Path(logdir) / "shell_redirect.log"
    subprocess.run(["/bin/sh", "-c", '"$0" "$@" > "$LOG" 2>&1', *cmd],
                   env={**os.environ, "LOG": str(log)})
    return log.read_text(errors="replace") if log.exists() else ""

def _run_nohup(cmd, logdir) -> str:
    log = Path(logdir) / "nohup.log"
    full = ["nohup"] + cmd
    with log.open("w") as f:
        subprocess.run(full, stdout=f, stderr=subprocess.STDOUT)
    return log.read_text(errors="replace") if log.exists() else ""

RUNNERS = {"gpualert": _run_gpualert, "shell_redirect": _run_shell_redirect,
           "nohup": _run_nohup, "popen_direct": _run_popen_direct}

def _make_cmd(fault: str, tmp: str):
    if fault == "exec_failure":

        return [str(Path(tmp) / "does_not_exist_binary"), "--go"]
    src = Path(tmp) / f"child_{fault}.py"
    src.write_text(_child_src(fault))
    return [sys.executable, "-u", str(src)]

def run() -> dict:
    provenance.start("exp2")
    RESULTS.mkdir(exist_ok=True)
    rows = []
    cells = {}
    nonempty = {}
    for fault in FAULTS:
        for method in METHODS:
            survived = 0
            existed = 0
            for _ in range(N_TRIALS):
                with tempfile.TemporaryDirectory() as tmp:
                    cmd = _make_cmd(fault, tmp)
                    try:
                        text = RUNNERS[method](cmd, tmp)
                    except FileNotFoundError:

                        text = ""
                    if text:
                        existed += 1
                    if SENTINEL in text:
                        survived += 1
            lo, hi = wilson_interval(survived, N_TRIALS)
            cells[(method, fault)] = survived
            nonempty[(method, fault)] = existed
            rows.append({
                "fault": fault, "method": method,
                "trials": N_TRIALS,
                "file_nonempty": existed,
                "sentinel_survived": survived,
                "survival_frac": round(survived / N_TRIALS, 3),
                "wilson_lo": round(lo, 3), "wilson_hi": round(hi, 3),
            })
    with (RESULTS / "exp2_log_survival.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    g = nonempty[("gpualert", "exec_failure")]
    lines = ["Fisher exact, exec_failure: gpualert vs each baseline",
             "DV = log file exists and is non-empty after the failure",
             f"  gpualert non-empty log       : {g}/{N_TRIALS}"]
    p = {}
    for b in ("shell_redirect", "nohup", "popen_direct"):
        r = nonempty[(b, "exec_failure")]
        p[b] = fisher_exact_2x2(g, N_TRIALS - g, r, N_TRIALS - r)
        lines.append(f"  {b:15s} non-empty log : {r}/{N_TRIALS}   two-sided p = {p[b]:.3e}")
    (RESULTS / "exp2_fisher.txt").write_text("\n".join(lines) + "\n")
    return {"rows": rows, "fisher_p": p}

if __name__ == "__main__":
    out = run()
    for r in out["rows"]:
        print(f"{r['fault']:>16} {r['method']:>9}  survived "
              f"{r['sentinel_survived']}/{r['trials']} "
              f"({r['survival_frac']:.2f}) CI[{r['wilson_lo']:.2f},{r['wilson_hi']:.2f}]")
