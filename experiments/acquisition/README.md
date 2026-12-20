# Choosing relative constraints on Paris 4

**Stop this allocation rule.** The [design](design.md) required positive value from full supervision. Adding all 35 logged lines to the two reduced fits hurt both windows on average. No half-budget result can establish saved labor here. These fits had already trained for 1,200 steps without these lines. All arms, including zero, received 160 more steps. The two optimizer seeds repeat 5,207 physical quad centers on one machine-grown patch.

| Policy | Lines | Recorded points | Fixed targets, 10340 | Fixed targets, 10604 | Fixed total | Villa re-anchored total |
|---|---:|---:|---:|---:|---:|---:|
| Zero | 0 | 0 | 1,359 | 369 | 1,728 | 3,042 |
| Full | 35 | 1,229 | 839 | 322 | 1,161 | 2,525 |
| Differential design | 16 | 591 | 1,599 | 298 | 1,897 | 3,606 |
| Same kernel, no disagreement weights | 16 | 480 | 1,406 | 392 | 1,798 | 3,463 |
| Unwrapped disagreement | 16 | 500 | 1,046 | 264 | 1,310 | 2,659 |
| Circular disagreement | 16 | 569 | 1,416 | 264 | 1,680 | 2,817 |
| Spatial | 16 | 421 | 1,236 | 293 | 1,529 | 2,458 |
| Timestamp prefix | 16 | 674 | 1,197 | 377 | 1,574 | 2,784 |
| Random, three totals | 16 | 495–543 | 1,398 / 1,534 / 968 | 416 / 380 / 429 | 1,814 / 1,914 / 1,397 | 2,751 / 3,426 / 2,594 |

The fixed score uses the checkpoint's original integer chart as a reference for change. The native score recomputes the chart for each intervention. Both depend on inferred targets. Differences between them can be large. No annotated strip point, direction or length enters selection beyond its coarse starting cell, with ties broken by a deterministic permutation. We excluded every center within 128 voxels of any candidate segment. This leaves 3,371 and 1,836 centers. Cross-seed discrimination of shared baseline failures by unwrapped disagreement was weak (AUC 0.561 and 0.482, wrapped 0.514 and 0.447).

[All runs](outcomes.json) include paired changes, length and state hashes. The queried strips vary from 7,485 to 12,238 voxels at the same count. These were logged at sites already discovered by humans. Timestamps reconstruct an order within each pool. They do not establish labor. Results are specific to an auxiliary loss on warm starts, a short schedule and two familiar windows.

Use the [spiral setup](../spiral/) with base checkpoints at seeds 1–4. From that private working directory, keep the same environment and run the following with EXP pointing to the spiral code.

```sh
export PYTHONPATH="$EXP:$PYTHONPATH"
for z in 10340 10604; do
  for s in 3 4; do
    python "$EXP/../acquisition/replay.py" "$z" "$s" replay
  done
done
python "$EXP/../acquisition/outcome.py" replay replay.json
cmp replay.json "$EXP/../acquisition/outcomes.json"
```
