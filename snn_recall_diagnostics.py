"""Spike-derived recall diagnostics; expected continuations stay in this evaluator.

python -m snn_recall_diagnostics --output runs/snn_recall
Use --model-file to reproduce the pre-adapter model from a git-exported file.
The optional persistent-current experiment is a counterfactual, not a model fix.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

import snn_model
from memory_evaluation import (
    AssayConfig, ReplayAgentMemory, Route, cue_channels, sample_disjoint_routes,
    score_recall, valid_continuations, write_csv,
)


class PersistentCurrent(snn_model.RewardSTDP):
    """Rejected one-factor experiment: extend each recurrent jump exponentially.

    This deliberately adds charge; it tests whether weak, brief excitation is
    the bottleneck. It is never used by either public model factory.
    """

    def __init__(self, synapses, tau_ms):
        super().__init__(len(synapses.pre_trace), len(synapses.post_trace),
                         synapses.sources, synapses.targets, synapses.weights,
                         synapses.config, synapses.maximum)
        self.decay = np.exp(-1.0 / tau_ms)
        self.filtered = np.zeros(len(self.post_trace))

    def reset(self):
        super().reset()
        self.filtered.fill(0)

    def current(self, spikes):
        self.filtered *= self.decay
        self.filtered += super().current(spikes)
        return self.filtered.copy()


def trace_probe(agent, channels, *, cue_ms, recall_bins, bin_ms, recurrence):
    """Observe a fresh frozen network using only cue channels and timing.

    The sparse per-bin event list preserves every excitatory spike, including
    ties and off-route activity. No expected location enters this function.
    Check the independently observed counts against the public recall method.
    """
    probe = agent.evaluation_copy()
    start = probe.simulated_ms
    decoded, bins = [], []
    for index in range(recall_bins + 1):
        drive = probe._cue(channels) if index == 0 else np.zeros(probe.n_exc)
        counts = np.zeros(probe.n_exc, dtype=int)
        voltage_max = np.zeros(probe.n_exc)
        events = []
        for _ in range(cue_ms if index == 0 else bin_ms):
            spikes, _ = probe._tick(drive, learn=False, recurrence=recurrence)
            counts += spikes
            # _tick resets spiking neurons; record their threshold crossing too.
            voltage_max = np.maximum(voltage_max, np.where(spikes, 1.0, probe.v_exc))
            events.extend(f"{probe.simulated_ms - start}:{i}" for i in np.flatnonzero(spikes))
        places = counts.reshape(agent.num_observations, 4).sum(axis=1)
        best = np.flatnonzero(places == places.max())
        prediction = int(best[0]) if places.max() > 0 and len(best) == 1 else None
        if index:
            decoded.append(prediction)
        bins.append({
            "bin": index, "phase": "cue" if index == 0 else "recall",
            "end_ms": probe.simulated_ms - start, "decoded": prediction,
            "exc_spikes": int(counts.sum()),
            "place_counts": " ".join(f"{i}:{places[i]}" for i in np.flatnonzero(places)),
            "exc_events_ms_neuron": " ".join(events),
            "voltage_max": voltage_max,
        })
    public = agent.recall(channels, cue_ms=cue_ms, recall_bins=recall_bins,
                          bin_ms=bin_ms, recurrence=recurrence)
    if decoded != public:
        raise AssertionError(f"spike-derived decoding {decoded} differs from public recall {public}")
    return decoded, bins


def edge_rows(agent, routes, **meta):
    """Connectivity/weight evidence, including absent forward or reverse edges."""
    s = agent.recurrent
    rows = []
    for route in routes:
        for hop, (source, target) in enumerate(zip(route.observations, route.observations[1:]), 1):
            for direction, a, b in (("forward", source, target), ("reverse", target, source)):
                mask = (s.sources // 4 == a) & (s.targets // 4 == b)
                weights = s.weights[mask]
                incoming = np.bincount(s.targets[mask] % 4, weights=weights, minlength=4)
                rows.append({
                    **meta, "route_id": route.route_id, "hop": hop, "direction": direction,
                    "source": a, "target": b, "edges": int(mask.sum()),
                    "target_neurons": len(set(s.targets[mask].tolist())),
                    "weight_sum": float(weights.sum()), "max_incoming_jump": float(incoming.max()),
                    "edges_source_target_weight": " ".join(
                        f"{x}:{y}:{w:.9g}" for x, y, w in zip(s.sources[mask], s.targets[mask], weights)),
                })
    return rows


def evaluate(agent, routes, cfg, *, experiment, seed, condition, recurrence):
    rows = []
    tally = {k: 0 for k in ("correct", "silent", "wrong", "zero_spike_bins", "tied_bins", "bins")}
    for route in routes:
        channels = [ch for o in route.observations[:cfg.cue_positions] for ch in cue_channels(o)]
        decoded, bins = trace_probe(agent, channels, cue_ms=cfg.cue_ms,
                                    recall_bins=cfg.recall_bins, bin_ms=cfg.bin_ms,
                                    recurrence=recurrence)
        # Ground truth is used only after the model has returned predictions.
        valid = valid_continuations(routes, route, cfg.cue_positions, cfg.recall_bins)
        score = score_recall(decoded, valid)
        for key, value in (("correct", score.correct), ("silent", score.missed),
                           ("wrong", score.wrong), ("bins", score.bins)):
            tally[key] += value
        for row in bins:
            index = row["bin"]
            expected = score.scored_against[index - 1] if index else None
            # During the cue, inspect the first successor's voltage as well.
            target = expected if index else score.scored_against[0]
            maximum = row.pop("voltage_max")
            status = ("cue" if not index else "silent" if row["decoded"] is None
                      else "correct" if row["decoded"] == expected else "wrong")
            if index and row["decoded"] is None:
                tally["zero_spike_bins" if row["exc_spikes"] == 0 else "tied_bins"] += 1
            rows.append({"experiment": experiment, "seed": seed, "condition": condition,
                         "recurrence": recurrence, "route_id": route.route_id, **row,
                         "expected": expected, "status": status,
                         "inspected_target": target,
                         "target_voltage_max": float(maximum[4 * target:4 * target + 4].max())})
    return rows, {"experiment": experiment, "seed": seed, "condition": condition, **tally}


def run(factory):
    cfg = AssayConfig()
    short_cfg = AssayConfig(seeds=(11,), recall_bins=3, route_length=4, base_route_count=1)
    short = [Route("short-8-9-10-11", ((1, 1), (1, 2), (1, 3), (1, 4)))]
    cases = [("short", 11, short, short_cfg)]
    cases += [("original", seed, sample_disjoint_routes(cfg.base_route_count, cfg.route_length,
                                                       seed, width=cfg.width), cfg)
              for seed in cfg.seeds]
    bins, edges, summaries, routes_used = [], [], [], []
    for experiment, seed, routes, settings in cases:
        agent = factory(settings.num_observations, seed)
        routes_used.append({"experiment": experiment, "seed": seed,
                            "routes": {r.route_id: r.observations for r in routes}})
        for condition, recurrence in (("untrained", True), ("trained", True),
                                       ("trained_recurrence_off", False)):
            if condition == "trained":
                ReplayAgentMemory(agent).learn(routes, exposure_per_route=settings.exposure_per_route)
            if recurrence:
                edges += edge_rows(agent, routes, experiment=experiment, seed=seed, condition=condition)
            traced, counts = evaluate(agent, routes, settings, experiment=experiment,
                                      seed=seed, condition=condition, recurrence=recurrence)
            bins += traced
            summaries.append(counts)
            print(counts, flush=True)
    return bins, edges, {"assay_config": asdict(cfg), "short_config": asdict(short_cfg),
                         "routes": routes_used, "counts": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-file", type=Path)
    parser.add_argument("--persistent-current-ms", type=float)
    args = parser.parse_args()
    if args.persistent_current_ms is not None and (
            not np.isfinite(args.persistent_current_ms) or args.persistent_current_ms <= 0):
        parser.error("--persistent-current-ms must be finite and positive")
    # Refuse to mix a new run with an existing bundle.
    args.output.mkdir(parents=True, exist_ok=False)
    model = snn_model
    if args.model_file:
        spec = importlib.util.spec_from_file_location("snn_before", args.model_file)
        model = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = model
        spec.loader.exec_module(model)

    def factory(n, seed):
        agent = model.make_agent(n, seed)
        if args.persistent_current_ms is not None:
            agent.recurrent = PersistentCurrent(agent.recurrent, args.persistent_current_ms)
        return agent

    bins, edges, summary = run(factory)
    sources = {"model": Path(model.__file__), "diagnostics": Path(__file__),
               "evaluator": Path(__file__).with_name("memory_evaluation.py")}
    summary.update({
        "kind": "real_snn_spike_derived_recall",
        "persistent_current_ms": args.persistent_current_ms,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for name, path in sources.items()},
        "silent_definition": "None prediction; zero-spike and tied bins also counted separately",
        "model_config": asdict(factory(49, 11).config),
    })
    write_csv(args.output / "bins.csv", bins)
    write_csv(args.output / "edges.csv", edges)
    # The manifest is written last: its presence identifies a completed bundle.
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
