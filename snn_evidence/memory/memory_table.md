# Combined memory table

**Source: model snn_model:make_memory_model.**
Accuracy = correct bins / all bins after cue offset; absent bins are misses. Seed accuracy pools routes and noise draws; the table shows mean ± SD across seeds.

Fixed settings: 6-cell routes, cue = first 1 position(s) (4 channels each), 5 recall bins of 25 ms, 20 exposures per route, network size 49 positions, seeds [11, 17, 23].

| Assay | Phase | Level | Mean accuracy | SD | Miss rate | Error rate | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| cue_missing | - | missing=0,spurious=0 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| cue_missing | - | missing=0.25,spurious=0 | 0.000 | 0.000 | 0.953 | 0.047 |  |
| cue_missing | - | missing=0.5,spurious=0 | 0.000 | 0.000 | 0.973 | 0.027 |  |
| cue_missing | - | missing=0.75,spurious=0 | 0.000 | 0.000 | 1.000 | 0.000 |  |
| cue_missing | - | missing=1,spurious=0 | 0.000 | 0.000 | 1.000 | 0.000 |  |
| cue_spurious | - | missing=0,spurious=0 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| cue_spurious | - | missing=0,spurious=2 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| cue_spurious | - | missing=0,spurious=4 | 0.000 | 0.000 | 0.953 | 0.047 |  |
| cue_spurious | - | missing=0,spurious=6 | 0.000 | 0.000 | 1.000 | 0.000 |  |
| cue_spurious | - | missing=0,spurious=8 | 0.000 | 0.000 | 1.000 | 0.000 |  |
| interference | before | exposure=0 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| interference | before | exposure=10 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| interference | before | exposure=20 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| interference | before | exposure=40 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| interference | after | exposure=0 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| interference | after | exposure=10 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| interference | after | exposure=20 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| interference | after | exposure=40 | 0.000 | 0.000 | 0.917 | 0.083 |  |
| memory_load | - | routes=1 | 0.000 | 0.000 | 0.987 | 0.013 | total exposure 20 |
| memory_load | - | routes=2 | 0.000 | 0.000 | 0.940 | 0.060 | total exposure 40 |
| memory_load | - | routes=4 | 0.000 | 0.000 | 0.963 | 0.037 | total exposure 80 |
| memory_load | - | routes=6 | 0.000 | 0.000 | 0.984 | 0.016 | total exposure 120 |
| recurrence | - | recurrence=off | 0.000 | 0.000 | 1.000 | 0.000 |  |
| recurrence | - | recurrence=on | 0.000 | 0.000 | 0.917 | 0.083 |  |
| route_similarity | - | shared_cells=0 | 0.000 | 0.000 | 0.907 | 0.093 | shared cells 0.00, transitions 0.00 |
| route_similarity | - | shared_cells=1 | 0.000 | 0.000 | 0.960 | 0.040 | shared cells 0.17, transitions 0.00 |
| route_similarity | - | shared_cells=2 | 0.000 | 0.000 | 0.953 | 0.047 | shared cells 0.33, transitions 0.20 |
| route_similarity | - | shared_cells=3 | 0.000 | 0.000 | 0.987 | 0.013 | shared cells 0.50, transitions 0.40 |
| route_similarity | - | shared_cells=4 | 0.000 | 0.000 | 0.987 | 0.013 | shared cells 0.67, transitions 0.60 |

## Where accuracy starts to fall

First level more than 0.10 below the sweep's first level.

- **cue_missing**: no decline observed (no decline beyond 0.10 over missing=0,spurious=0 .. missing=1,spurious=0)
- **cue_spurious**: no decline observed (no decline beyond 0.10 over missing=0,spurious=0 .. missing=0,spurious=8)
- **memory_load**: no decline observed (no decline beyond 0.10 over routes=1 .. routes=6)
- **route_similarity**: no decline observed (no decline beyond 0.10 over shared_cells=0 .. shared_cells=4)

## Interference (after − before)

- exposure 0: 0.000 → 0.000 (score +0.000)
- exposure 10: 0.000 → 0.000 (score +0.000)
- exposure 20: 0.000 → 0.000 (score +0.000)
- exposure 40: 0.000 → 0.000 (score +0.000)
