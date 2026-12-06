# Hippocampal replay for adaptive navigation and route recall

Rutgers CS 525 · Fall 2026 · Chaitanya Manik, Ketan Singh, Dwiti Milind Choksi, and Charvi Mayank Shastri

Can replaying a route during rest help a spiking network navigate after a familiar passage closes? Can the same network reconstruct a route from its starting cue? We tested a CA3-inspired recurrent leaky integrate-and-fire network with reward-modulated spike-timing-dependent plasticity on both tasks.

[Final paper (PDF)](CS525_Hippocampal_Replay_Report.pdf) · [Editable report](CS525_Hippocampal_Replay_Report.docx) · [Code and evidence for submission](CS525_Code_and_Evidence.zip)

## Findings

We trained the spiking agent for 1,000 original-map actions and another 1,000 actions after blocking a passage. Each treatment used the same three seeds and three evaluation starts. At the final original-map checkpoint every treatment reached the goal from all nine starts. No treatment met the sustained recovery criterion of three consecutive perfect blocked-map checkpoints within budget.

| Offline treatment | Final blocked successes | Seeds meeting sustained recovery |
| --- | ---: | ---: |
| Silent rest | 3/9 | 0/3 |
| Random transition replay | 8/9 | 0/3 |
| Ordered sequence replay | 0/9 | 0/3 |
| Adaptive sequence replay | 6/9 | 0/3 |

Random replay had the most successes at the last checkpoint. With three independent seeds and one maze, the ordering is descriptive. Immediate original-map retention was 9/9 before and after the measured offline session in each condition, leaving no room to detect improvement on that measure. [Navigation scores](report_evidence/navigation/scored/navigation_table.md) · [Paired retention observations](report_evidence/navigation/retention.csv)

In the clean-cue recall diagnostic, the network decoded **0/60** expected post-cue locations. On the short diagnostic route, training raised the first successor's peak voltage to 0.557, below its firing threshold of 1. Extending the current to five milliseconds doubled wrong predictions from five to ten with zero correct predictions in either setting. Across the full memory assays, accuracy was 0/4,845 bins. This floor prevents estimating how much cue corruption or interference the model can tolerate. [Model diagnostics](snn_report.md) · [Memory assays](snn_evidence/memory/memory_table.md)

The conventional agents used a longer training budget, 6,000 actions per phase and ten seeds. On the final blocked-map evaluation, tabular Q-learning reached the goal on 100% of rollouts, DQN on 70%, and random actions on 16.7%. These experiments establish task difficulty under their own budget. [Baseline settings and results](baseline_report.md)

## Run the project

From the repository root on Linux x86-64 with Python 3.12, install the CPU dependencies and run the checks. For model-only work without the DQN or paper figures, use `requirements-snn.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -q
python -m parallel_fixtures --check
```

For a short run with the actual spiking network and all four conditions:

```bash
python -m replay_runner --config replay_smoke_config.json --agent snn_model:make_agent --output runs/smoke
python -m memory_evaluation navigation runs/smoke/evaluation.csv --kind replay --output runs/smoke/scored
```

To regenerate the paper's three-seed experiment and score the results:

```bash
python report_navigation.py
python -m memory_evaluation navigation report_evidence/navigation/evaluation.csv --kind replay --max-steps 150 --output report_evidence/navigation/scored
python report_figures.py
```

The navigation script writes the configuration, frozen rollouts, paired retention probes, offline sessions, transition logs, and spike counts under `report_evidence/navigation/`. The figure script rebuilds the three paper figures from the maze, archived baseline rollouts, and diagnostic events.

To run the independent experiments, use fresh output directories for the recall diagnostics:

```bash
python -m experiment --config blocked_route_config.json --output runs/baseline
python -m snn_diagnostics --config snn_pilot_config.json --output runs/corridor
python -m memory_evaluation assays --model snn_model:make_memory_model --output runs/memory
python -m snn_recall_diagnostics --output runs/standard_current
python -m snn_recall_diagnostics --persistent-current-ms 5 --output runs/long_current
```

## Team contributions

| Contributor | Component |
| --- | --- |
| Chaitanya Manik (cm1964) | Maze environment, conventional navigation baselines, and blocked-route evaluation |
| Ketan Singh (ks2223) | Recurrent LIF agent, reward-modulated plasticity, memory adapter, and spike diagnostics |
| Dwiti Milind Choksi (dc1846) | Offline replay schedules, matched budgets, isolated evaluation, and runner audit |
| Charvi Mayank Shastri (cs2095) | Navigation scoring, cue and interference assays, and evaluation figures |

[Replay design and audit](replay_report.md) · [Evaluation methods](memory_evaluation_report.md) · [Model implementation](snn_model.py) · [Frozen baseline rollouts](baseline_evaluation.csv)
