# Spiking model and plasticity — Ketan Singh

Task 2 of the CS 525 parallel implementation plan is implemented in `snn_model.py`. The standalone evidence includes the supplied spike-pair checks, a real LIF spike raster, and an online corridor pilot with seeds 11, 17, and 23. All three seeds achieved 10/10 final frozen successes after 3,000 real training actions each. This is a small navigation pilot; it does not establish replay benefits or autonomous route recall.

The memory integration now uses Charvi's `ReplayAgentMemory` through `snn_model:make_memory_model`. The original clean-cue failure is reproduced: **0 correct, 55 silent, 5 wrong bins out of 60**, both before and after integration. The short-route diagnostic locates the first failure at subthreshold transmission into the first successor. A controlled attempt to extend recurrent current produced more wrong outputs without improving recall, so the final model retains its original dynamics. See the measured recall investigation below; autonomous route completion remains unsolved.

![Spike and plasticity diagnostic, including seed-level pilot results](snn_evidence/spike_plasticity_diagnostic.png)

## Architecture and simulation

The model receives only an observation ID or externally supplied cue channels. Each observation has four excitatory LIF neurons and the fixed code `4 * observation + local_channel`, with local channel 0–3. Thus the corridor has 84 excitatory neurons and the 7 × 7 loop has 196, including unused wall IDs. There are four global inhibitory LIF neurons and four action pools of four LIF neurons each. Neuron count and codebook remain fixed across original and blocked maps. No map geometry, shortest path, goal location, or expected recall continuation enters the policy.

Recurrent excitatory edges are independently sampled with probability 0.08; self-connections are absent. Initially each recurrent edge has weight 0.12. Every excitatory neuron projects to all action neurons, with initial weight 0.25 times a seeded factor in [0.9, 1.1]. Initialization, exploration, and tie-breaking use a local NumPy generator. Place-drive gain also has fixed seeded heterogeneity in [0.9, 1.1].

One simulation tick is 1 ms. For each population, the normalized membrane update is

```text
v(t+1) = max(0, exp(-1/10) * v(t) + (1-exp(-1/10)) * drive(t)
               + excitatory_jumps(t) - inhibitory_jumps(t))
```

A voltage at least 1 produces a spike and resets to 0. A cell is clamped to 0 for the following two ticks. Synaptic spikes have a one-tick transmission delay; there is no continuous synaptic conductance state. Excitatory spikes drive the inhibitory pool with jump 0.12 per spike, and each inhibitory spike sends a 0.18 negative jump to every excitatory neuron. Inhibition and place-input projections are fixed; recurrent and excitatory-to-action connections are plastic. This is an abstract current-based LIF simulation, not a biophysical reproduction of CA3.

## Action decoding and online updates

`act(observation, training=...)` stimulates the current place population with drive 2.0 for 25 ms and counts each action pool's spikes. The winning pool gives up = 0, down = 1, left = 2, or right = 3; equal counts, including all-zero counts, are broken with the local seeded RNG. Motor voltage and refractory counters reset at each decision. Excitatory and inhibitory state persist within a training episode.

Training uses epsilon exploration, decreasing linearly from 0.8 to 0.1 over 2,000 real training updates and then remaining at 0.1. Evaluation uses no epsilon exploration, though ties remain stochastic. `observe(transition)` must match the preceding training observation and chosen action.

Each observation update adds a 25 ms association interval: 12 ms of current-place input with motor pools silenced, then 13 ms of next-place input with drive 4.0 applied only to the pool for the actual action. This represents an efference copy, including when exploration selected the action. It neither substitutes a preferred action nor uses a planned route. The model learns from the observed next location even on collisions. The recorded reward is applied after the association interval. Decision intervals decay existing traces but do not accumulate new eligibility; association intervals accumulate it.

## Reward-gated STDP and eligibility

The two plastic projections use the same `RewardSTDP` class tested by the single-synapse fixtures. Pre- and post-spike traces decay exponentially with a 20 ms time constant. On a postsynaptic spike an edge gains the previous presynaptic trace; on a presynaptic spike it loses 1.05 times the previous postsynaptic trace. Same-tick spikes do not pair with one another. Eligibility decays with time constant 600 ms and is clipped to [-10, 10].

At each observed reward pulse:

```text
w <- clip(w + 0.015 * reward * eligibility, 0, weight_max)
```

`weight_max` is 0.6 for recurrent edges and 1.0 for action readout edges. No reward means no weight change. Negative observed rewards reverse the signed eligible update; no reward shaping, temporal-difference bootstrap, or value function is used. Traces carry eligibility from preceding actions in the same episode, and both goal arrival and timeout clear them after the final reward. Weights persist across episodes.

The use of separate spike traces, eligibility, and a reward signal follows the three-factor design illustrated by the [Brian2 reward-modulated STDP example](https://brian2.readthedocs.io/en/2.11.0/examples/frompapers.Izhikevich_2007.html). Our discrete reward pulse and normalized LIF network are explicit simplifications of that example's dynamical system.

## Offline and evaluation boundaries

| Method | Behavior |
| --- | --- |
| `begin_episode()` | Clears voltages, refractory counters, spikes, pending action, pair traces, and eligibility; preserves weights, RNG progression, and cumulative counters. |
| `replay(sequence, step_ms=25)` | Resets transient state at snippet entry; presents each recorded current/next observation and actual action for exactly `step_ms`; applies the recorded reward. At least 2 ms per transition is required. Both end flags reset transient state. No maze access or internal buffer exists. |
| `rest(duration_ms)` | Advances zero-input dynamics and trace decay for exactly the duration; does not create eligibility or change weights. |
| `evaluation_copy()` | Makes an independent frozen model with copied weights and RNG and cleared transient state. Training or replay updates on the copy are rejected. |
| `recall(channels, cue_ms, recall_bins, bin_ms, recurrence)` | Runs a fresh frozen copy, presents only the supplied cue, then removes all external input. Returns one decoded location or `None` per subsequent bin. |

For recall, each bin sums spikes over each four-neuron place population. A uniquely maximal, nonzero count decodes a location; silence or a tie returns `None`. Disabling recurrence removes excitatory-to-excitatory transmission during both the cue and the post-cue bins. Cue-induced residual membrane activity can still affect the first bin. The function receives no expected sequence and restores the complete original model implicitly by operating on a separate copy.

The runner already calls `evaluation_copy()` and resets it before rollouts. Direct `act(training=False)` freezes weights but advances that instance's voltage, traces, RNG, and simulation clock; callers must use the snapshot for evaluation during training. The pilot follows this rule. The test suite confirms that changing checkpoint frequency leaves the training model byte-for-byte identical.

## Standalone evidence

The exact constants, source SHA-256 hashes, and runtime are saved in [summary.json](snn_evidence/summary.json). `snn_pilot_config.json` selects the fixed seeds and action budgets; an empty `model` object resolves to the explicitly saved `SNNConfig` defaults.

The supplied pair cases and the extra delayed-reward check produced:

| Case | Pre / post / reward time (ms) | Reward | Measured weight change |
| --- | --- | --- | --- |
| Causal | 10 / 20 / 120 | +1 | +0.00770126 |
| Reversed | 20 / 10 / 120 | +1 | -0.00808632 |
| Zero reward | 10 / 20 / 120 | 0 | 0 |
| Delayed causal | 10 / 20 / 720 | +1 | +0.00283313 |

The delayed-to-early ratio is 0.36787944, matching `exp(-600/600)`. [plasticity_trace.csv](snn_evidence/plasticity_trace.csv) includes every tick. The spike raster in [spikes.csv](snn_evidence/spikes.csv) comes from the real spiking model receiving the fixture's four-transition short route, followed by 50 ms of silent rest. These externally guided spikes are not an autonomous recall result. The terminal transition resets the model at 100 ms, so the rest segment is silent.

The online pilot uses `GridMaze` directly on `corridor-v1`, with the fixed start (1, 1), a 75-action episode limit, and exactly 3,000 real training actions per seed. It uses no replay or offline rest. Ten frozen evaluation rollouts are run at 0, 500, 1,000, 1,500, 2,000, 2,500, and 3,000 actions: 210 evaluations total. Failures remain in every denominator.

| Seed | Initial success | Final success | Final mean actions, all rollouts |
| --- | --- | --- | --- |
| 11 | 8/10 | 10/10 | 14.2 |
| 17 | 2/10 | 10/10 | 16.9 |
| 23 | 1/10 | 10/10 | 12.3 |

Learning was not monotonic: seed 11 scored 9/10 at 2,500 actions, seed 17 scored 8/10 at 1,500, and seed 23 scored 5/10 at 1,500. All these failures are retained in [pilot_evaluation.csv](snn_evidence/pilot_evaluation.csv). [pilot_training_episodes.csv](snn_evidence/pilot_training_episodes.csv) retains unsuccessful episodes and explicitly marks an unfinished episode at the action-budget cutoff. Success at the final checkpoint does not imply optimal routes: the corridor's shortest route takes four actions, considerably fewer than the reported means. These are repeated rollouts of three learned policies, not 30 independent training seeds.

## Stability, validation, and limits

Nonnegative bounded excitatory weights, finite eligibility bounds, refractory periods, and inhibitory feedback limit activity. A 200 ms diffuse-cue check with 40 channels and seed 11 produced 874 excitatory spikes with feedback versus 3,702 without it. This is a controlled circuit diagnostic, not a proof of stability at arbitrary network size or saturation. Global feedback can arrive during refractory time under fully synchronous drive; suppression is not guaranteed for every input. With only four place channels, inhibition can remain subthreshold. Initialization and weight limits are starting parameters rather than fitted biological constants.

The acceptance tests cover the analytic pair response, late reward, zero reward, hard bounds, both plastic projections changing under replay, action teaching, frozen state and RNG isolation, cue removal and recurrence-off transmission, snippet/terminal resets, exact offline time, invalid-input rejection before mutation, and all four modes through the real runner. After merging Charvi's evaluator and adding two integration regressions, all **84 repository tests pass**, including 18 SNN tests. The fixture-regeneration check also passes. The new tests load the public memory factory, verify guided learning matches direct replay exactly, and exercise real spike-derived recall through Charvi's scorer while checking complete training-state isolation.

The real-model replay smoke run uses the existing `replay_smoke_config.json`: one seed, 250 original-map actions and 250 blocked-map actions per condition. It completes 72 frozen evaluations, including the immediate blocked-map checkpoint. Each condition gets ten offline sessions and 10,000 ms; each active replay condition gets 400 replayed transitions, while rest gets zero updates. All offline maze-call counts are zero. The [smoke artifacts](snn_evidence/replay_smoke/) retain the configuration, evaluation rows, offline session counts, and sampled replay log. These are interface and accounting checks, not enough data to compare replay performance.

The integrated memory assays now run, but clean-cue recall is at floor. Noise, load, similarity, and interference results therefore cannot establish useful memory capacity or robustness. More seeds, harder mazes, rate diagnostics during prolonged replay, and parameter sensitivity checks are needed for general scientific conclusions.

## Measured recall investigation

The branch started at `699dfad805cba03b03bf57a0f69270a4b2a34e0f` and incorporates main through `1b173d2`. The evaluator, route sampling, timing, reward schedule, and scoring are unchanged. `make_memory_model(num_observations, seed)` returns exactly `ReplayAgentMemory(make_agent(num_observations, seed))`; it does not introduce another memory mechanism.

`snn_recall_diagnostics.py` observes a separate frozen model. It supplies only the starting cue and timing, records every excitatory spike with its relative millisecond and neuron ID, sums those spikes into place populations, and checks each prediction against the public `recall()` result. Only then does the evaluator use the expected continuation to score it. No expected successor, route length beyond the requested bin count, map, or target-specific stimulation enters recall. Traces include the cue interval but score only subsequent bins.

### One short route: where propagation stops

The first diagnostic uses one unambiguous route, `(1,1) → (1,2) → (1,3) → (1,4)`, or observation IDs `8 → 9 → 10 → 11`, in the fixed 49-position network, seed 11. Training uses 20 exposures to its three transitions, each lasting 25 ms, with rewards `-0.005, -0.005, +1`. Recall starts from cleared transient state, drives only channels `32–35` for 25 ms, then removes all input for three 25 ms bins. The same route and initialized network are compared before learning, after learning, and after learning with recurrence disabled.

| Condition | Cue E spikes / decoded place | Bin 1 E spikes / prediction (expected 9) | Bin 2 (expected 10) | Bin 3 (expected 11) |
| --- | --- | --- | --- | --- |
| Untrained, recurrence on | 10 / 8 | 0 / None | 0 / None | 0 / None |
| Trained, recurrence on | 10 / 8 | 0 / None | 0 / None | 0 / None |
| Trained, recurrence off | 10 / 8 | 0 / None | 0 / None | 0 / None |

There is only **one** direct edge from the four neurons for place 8 to those for place 9: neuron `32 → 36`. Its weight grows from **0.12 to 0.354146318**. The next hops have three and two forward edges respectively, all reaching the 0.6 cap. Learning therefore does change the forward connections. However, neuron 36 peaks at **0.556671458**, below the spike threshold of 1; it never fires. Its untrained peak is 0.188624226, and its recurrence-off peak is zero. Recurrence transmits current, but fails at the very first successor, before a sequence can start.

The cue spikes occur at 7, 8, 16, 18, and 25 ms (two neurons at each time). The last cue spike reaches the successor at 26 ms, but remains subthreshold. After that, there are no excitatory spikes in any scored bin. A readout or scoring change cannot recover a route from these empty spike bins.

Across the original routes, **10 of 60 forward place-to-place hops have no direct recurrent edge at all**. The four-neuron code and 0.08 neuron-level connection probability can leave sparse or absent paths, and the current one-tick jumps do not reliably recruit the next assembly. The missing direct edges alone do not prove that indirect propagation is impossible; the recorded spikes show what actually occurs. These are limitations of this model/parameterization, not evidence of a reversed STDP rule or an accidentally disabled recurrence switch.

### Original three-seed comparison

This uses Charvi's unchanged `AssayConfig`: seeds 11/17/23; four disjoint six-cell routes per seed from `sample_disjoint_routes(4, 6, seed)`; 20 exposures per route; 25 ms per replay transition; clean first-place cue for 25 ms; five 25 ms post-cue bins per route. Correct, silent (`None`), and wrong are mutually exclusive and cover all 60 bins. All 55 `None` bins here contain **zero spikes**, with no ties. Route IDs, expected continuations, every prediction, and spike events are saved in the evidence.

| Seed | Before: correct / silent / wrong | After: correct / silent / wrong |
| --- | ---: | ---: |
| 11 | 0 / 19 / 1 | 0 / 19 / 1 |
| 17 | 0 / 19 / 1 | 0 / 19 / 1 |
| 23 | 0 / 17 / 3 | 0 / 17 / 3 |
| **Total** | **0 / 55 / 5** | **0 / 55 / 5** |

Both untrained recurrence-on and trained recurrence-off controls yield **0 correct / 60 silent / 0 wrong**. Each of the five trained wrong predictions repeats the cued location in the first bin; none is a learned successor. All failed seeds remain in the denominator. Before/after bin and edge CSVs are identical; only the model source hash changes because of the adapter.

### One tested intervention, rejected

To test the weak/brief-current hypothesis, the evaluator offers `--persistent-current-ms 5`: each recurrent jump leaves a current that decays exponentially over 5 ms, rather than disappearing after its delivery tick. It preserves the graph, seeds, initial weights, learning rule, timing, and decoder, but adds charge; it is a mechanistic experiment, not a fitted biological constant or a confirmed implementation correction.

The trained short-route network then emits 41 cue-period E spikes, including two at place 9 and one at place 10, so stronger current can recruit successors. But it also recruits many unrelated places. The first post-cue bin contains 11 spikes spread equally over 11 places, hence a tie and `None`; the next two bins are silent. It still scores 0/3.

On the original three seeds the intervention scores respectively **0/18/2, 0/18/2, and 0/14/6** (correct / None / wrong): **0 correct, 50 None, 10 wrong out of 60**. Of the 50 None bins, 39 are truly silent and 11 are ties. Doubling wrong predictions with no correct recall does not justify changing the production dynamics. The retained model change is the missing adapter; the rejected intervention lives only in the diagnostic evaluator. No numerical implementation bug in recall or recurrent transmission was confirmed, so no speculative dynamics fix or success assertion was added.

The remaining limitation is reliable, selective propagation through learned place assemblies with the required post-cue timing. This investigation does not identify a validated parameter or architecture change that solves it. A future change must address connectivity, recruitment and timing together and revalidate navigation and activity, without exposing the expected route to the model.

### Evidence and verification

The compact bundles under [recall](snn_evidence/recall/) contain before/after and rejected-intervention `bins.csv`, `edges.csv`, and `summary.json`. The summary records all routes, full settings, runtime, source hashes, seed counts, and silent-versus-tie counts. Spike event tokens are `relative_ms:neuron`; `place_counts` tokens are `observation:count`; an empty decoded CSV cell means `None`. Bin 0 is the cue and is excluded from accuracy. `target_voltage_max` is evaluator-only: it inspects the first successor during the cue and that bin's expected location after cue removal; a spike crossing is recorded as at least 1 because the simulator immediately resets voltage.

The full public memory command is saved under [memory](snn_evidence/memory/). All six assay families have zero correct recall: 969 trial rows, comprising 4,845 bins with **0 correct / 4,670 None / 175 wrong**. These pooled counts include repeated routes, controls and cue draws, and are not independent replications. Flat zero curves do not show resistance to noise or interference.

The unchanged four-condition replay smoke test produces 72 evaluations and 40 offline sessions: each condition gets 10,000 ms; active conditions get 400 replay transitions each; rest gets zero; offline maze calls remain zero. All original and blocked phases complete. A fresh corridor pilot was also run despite retaining the dynamics: it reproduces all 210 checkpoint rollouts and the final **10/10 per seed**, including the earlier failures and training cutoff rows. These navigation checks remain separate from the failed recall result.

[verification.json](snn_evidence/verification.json) records the validation commands, runtime, output hashes, and accounting checks. The merged full suite passes 84 tests, and `parallel_fixtures --check` passes. The retained change adds no new configurable model dynamics.

## Reproduce

From the repository root in a Python environment with NumPy and Matplotlib:

```bash
python -m pip install -r requirements-snn.txt
python -m parallel_fixtures --check
python -m unittest discover -v
python -m snn_diagnostics --config snn_pilot_config.json --output runs/snn_pilot
python -m memory_evaluation assays --model snn_model:make_memory_model --output runs/snn_memory
python -m replay_runner --config replay_smoke_config.json --agent snn_model:make_agent --output runs/snn_replay_smoke
git show 699dfad805cba03b03bf57a0f69270a4b2a34e0f:snn_model.py > /tmp/snn_model_before.py
python -m snn_recall_diagnostics --model-file /tmp/snn_model_before.py --output runs/snn_recall_before
python -m snn_recall_diagnostics --output runs/snn_recall_after
python -m snn_recall_diagnostics --persistent-current-ms 5 --output runs/snn_recall_persistent
```

Use fresh output folders for each investigation: `snn_recall_diagnostics` refuses an existing destination. The diagnostic `summary.json` is written last and identifies a completed bundle. Full `python -m unittest discover -v` additionally needs PyTorch for the existing DQN regression. The verification used Python 3.14.4, NumPy 2.3.5, Matplotlib 3.10.8, and platform-compatible PyTorch 2.15.0 on macOS arm64. The baseline's Linux/Python 3.12 dependency pin remains unchanged; on the verification platform install `torch==2.15.0` alongside `requirements-snn.txt`.
