Rollouts: 360; checkpoints: 120; audit: passed.

Source: evaluation.csv (replay runs). Success pools every rollout across seeds; failures stay in the denominator.

| Condition | ID | Seeds | Original final | Blocked initial | Blocked final | Recovered seeds | Median recovery step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Silent rest | `rest` | 3 | 100.0% | 0.0% | 33.3% | 0/3 | N/A |
| Random replay | `random` | 3 | 100.0% | 0.0% | 88.9% | 0/3 | N/A |
| Ordered replay | `ordered` | 3 | 100.0% | 0.0% | 0.0% | 0/3 | N/A |
| Adaptive replay | `adaptive` | 3 | 100.0% | 0.0% | 66.7% | 0/3 | N/A |
