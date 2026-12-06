"""Matched four-condition navigation study for the term paper.

For each seed and treatment the standard runner controls learning. Isolated
policy copies are probed immediately before and after the last original-map
offline session. Model-generated spikes are counted only during offline time.
Run from the root of the supplied code appendix.
"""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import replay_runner as runner
from maze import GridMaze
from snn_model import make_agent

OUT = Path("report_evidence/navigation")
CFG = runner.ReplayRunConfig("loop-7x7-v1", ["rest", "random", "ordered", "adaptive"],
                            [11, 17, 23], 150, 1000, 1000, 250, 100, 40, 8)

def run_one(pair):
    seed, condition = pair
    agent = make_agent(49, seed)
    deliver = runner.run_offline_session
    retention, sessions, calls, spikes = [], [], [], []

    def probe(when):
        maze = GridMaze(CFG.map_id, seed, CFG.max_steps)
        for row in runner.evaluate_frozen(agent, maze, condition, seed, "original",
                                          CFG.pretrain_steps, CFG.pretrain_steps):
            retention.append({"when": when, **asdict(row)})

    def observe_offline(model, plan, guard, **metadata):
        measure = metadata["environment_step"] == CFG.pretrain_steps
        if measure:
            probe("before")
        model.record_spikes = True
        result = deliver(model, plan, guard, **metadata)
        counts = {"E": 0, "I": 0, "A": 0}
        for _, population, _ in model.spike_events:
            counts[population] += 1
        spikes.append({"condition": condition, "seed": seed, "step": metadata["environment_step"], **counts})
        model.spike_events.clear()
        model.record_spikes = False
        if measure:
            probe("after")
        return result

    with patch.object(runner, "run_offline_session", observe_offline):
        evaluation = [asdict(row) for row in runner.train_condition(
            agent, CFG, condition, seed, log_rows=calls, session_rows=sessions)]
    print(f"Completed {seed}, {condition}", flush=True)
    return evaluation, retention, sessions, calls, spikes

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(asdict(CFG), indent=2) + "\n")
    pairs = [(s, c) for s in CFG.seeds for c in CFG.conditions]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run_one, pairs))
    for name, batches in zip(("evaluation","retention","sessions","replay_log","spikes"),zip(*results)):
        rows = [row for batch in batches for row in batch]
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (OUT / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

if __name__ == "__main__":
    main()
