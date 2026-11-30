"""Light reproduction of L-RHO (Li et al., ICLR 2025) with the authors' own code.

Scaled down so it runs on one PC: 200-operation instances (10 jobs x 5 machines x 20 ops)
instead of 600-2000, 40 training instances instead of 450, 5 s subproblem limit instead
of 60 s, 60 epochs instead of 200. The claim checked is relative: L-RHO solves faster than
Default RHO at similar or better makespan. Absolute numbers are not comparable to the
paper (different hardware and scale).

Requires external/l-rho (git clone https://github.com/mit-wu-lab/l-rho) and the separate
environment external/lrho-venv (torch CPU + torch_geometric).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "external" / "l-rho" / "makespan"
PY = str(ROOT / "external" / "lrho-venv" / "Scripts" / "python.exe")
WORK = ROOT / "results" / "lrho"


def run(args, log):
    with open(log, "a", encoding="utf8") as fh:
        fh.write("\n$ " + " ".join(map(str, args)) + "\n")
        fh.flush()
        r = subprocess.run([PY, "-u", *map(str, args)], cwd=CODE, stdout=fh, stderr=subprocess.STDOUT)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--machines", type=int, default=5)
    ap.add_argument("--ops", type=int, default=20)
    ap.add_argument("--n-train", type=int, default=40)
    ap.add_argument("--n-val", type=int, default=5)
    ap.add_argument("--n-test", type=int, default=6)
    ap.add_argument("--window", type=int, default=40)
    ap.add_argument("--step", type=int, default=15)
    ap.add_argument("--time-limit", type=int, default=5)
    ap.add_argument("--stop", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--stage", default="all", choices=["all", "gen", "collect", "train", "test"])
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    tag = f"j{a.jobs}-m{a.machines}-t{a.ops}"
    inst_dir = WORK / "instance" / f"{tag}_mix"
    conf = f"{tag}_mix-w{a.window}-s{a.step}-t{a.time_limit}-st{a.stop}"
    train_dir, stats_dir = WORK / "train_data" / conf, WORK / "stats" / conf
    log_dir, test_dir, model_dir = WORK / "train_log" / conf, WORK / "test_stats" / conf, WORK / "model" / conf
    n_total = a.n_train + a.n_val + a.n_test
    log = WORK / "lrho_log.txt"
    common = ["--window", a.window, "--step", a.step, "--time_limit", a.time_limit,
              "--stop_search_time", a.stop]
    if a.stage in ("all", "gen"):
        run(["gen_instance.py", "--instance_type", "standard", "--n_j", a.jobs, "--n_m", a.machines,
             "--op_per_job", a.ops, "--data_dir", WORK, "--n_data", n_total], log)
    if a.stage in ("all", "collect"):
        def collect(i):
            return run(["flexible_jss_main.py", "--train_data_dir", train_dir, "--jss_data_dir", inst_dir,
                        "--stats_dir", stats_dir, "--data_idx", i, *common,
                        "--oracle_time_limit", a.time_limit, "--oracle_stop_search_time", a.stop,
                        "--n_cpus", 3, "--num_oracle_trials", 3], WORK / f"collect_{i}.txt")
        with ThreadPoolExecutor(a.procs) as ex:
            list(ex.map(collect, range(a.n_train + a.n_val)))
    if a.stage in ("all", "train"):
        run(["flexible_jss_learn.py", "--train_data_dir", train_dir, "--jss_data_dir", inst_dir,
             "--log_dir", log_dir, "--test_stats_dir", test_dir, "--model_dir", model_dir,
             "--data_index_start", 0, "--data_index_end", a.n_train,
             "--val_index_start", a.n_train, "--val_index_end", a.n_train + a.n_val,
             "--num_epochs", a.epochs, "--eval_every", 20, "--model_name", "model_pw0.5", *common,
             "--pos_weight", 0.5], log)
    if a.stage in ("all", "test"):
        def test(i):
            return run(["flexible_jss_learn.py", "--train_data_dir", train_dir, "--jss_data_dir", inst_dir,
                        "--log_dir", log_dir, "--test_stats_dir", test_dir, "--model_dir", model_dir,
                        "--data_index_start", 0, "--data_index_end", a.n_train,
                        "--val_index_start", i, "--val_index_end", i + 1, "--num_epochs", a.epochs,
                        "--model_name", "model_pw0.5", *common, "--pos_weight", 0.5, "--test",
                        "--load_model_epoch", a.epochs, "--model_th", 0.5],
                       WORK / f"test_{i}.txt")
        first = a.n_train + a.n_val
        with ThreadPoolExecutor(min(a.procs, a.n_test)) as ex:
            list(ex.map(test, range(first, first + a.n_test)))
    print("done; logs in", WORK)


if __name__ == "__main__":
    sys.exit(main())
