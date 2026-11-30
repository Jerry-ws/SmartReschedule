"""Head-room check on load-controlled large instances (dyn-*): is there anything to win?

Compares 2 s policies with full re-optimisation given 30 s per event (reference only).
Tuning scenario seeds 200-203 only; test seeds stay untouched.
"""
import common

INST = ["dyn-100-10-10-90-1", "dyn-100-10-10-90-2"]
POLS = ["rightshift", "full", "matchup", "ars_rule", "ars_w", "full_w", "full_30s"]
if __name__ == "__main__":
    common.run_grid(common.RESULTS / "headroom_large.csv", INST, POLS, list(range(200, 204)), 2.0,
                    workers=4, procs=2)
