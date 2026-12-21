# Which actual ends should be reviewed?

The [frozen ranking](consensus_protocol.md) tested one idea. If Flow finds little trace support **and** corrected Ribbon and Flow separate by more than six voxels anywhere along the route, lower that proposal’s priority. The [rule](../scrolljoin/consensus.py) preserves the learned order within each group. It uses only traces and model outputs. On the new Paris 4 sections it displaced 12 proposals, **11 of which passed with Flow and none with original Ribbon**. Ten replacements passed with Flow. Agreement can suppress a successful correction.

## Additional sections

[Sampling protocol](extension_protocol.md) · [Counts](../results/transfer_audit.json) · [Scoring code](../scrolljoin/transfer_audit.py)

Each depth contributes K slots, the number passing the original Ribbon gate among eligible natural ends. “Same” uses Flow at exactly those ends. “Reverse”, “learned” and “consensus” reorder all eligible Flow paths before taking K. The primary contrast is consensus minus learned. The last column counts depths with gains, ties and losses.

| Scan | Eligible / ends | K | Original | Same | Reverse | Learned | Consensus | Difference | Depths + / = / − |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paris4 | 2,818 / 302,006 | 348 | 205 | 297 | 297 | 297 | 296 | -1 | 0 / 30 / 1 |
| PHerc0139 | 2,408 / 33,516 | 659 | 474 | 468 | 466 | 472 | 475 | +3 | 4 / 9 / 2 |
| PHerc0814 | 26 / 38,756 | 2 | 2 | 1 | 1 | 1 | 1 | 0 | 0 / 8 / 0 |

On Paris 4, switching from original Ribbon to Flow at the old slots gained 96 matches and lost four. Reverse ranking replaced 85 starts, dropping and adding 67 Flow matches each. Original Ribbon would have scored 186 on the reverse-selected starts. Progress-corrected Ribbon scored 303 on the old slots. Across all 2,818 eligible ends, original Ribbon, corrected Ribbon and Flow scored 474, 801 and 1,011 respectively. Seven depths offered no reviews.

On PHerc0139, Flow gained 181 matches and lost 66 on all 2,408 eligible ends (699 → 814). Within the 659 old slots it gained 11 and lost 17. Reverse ranking then removed 38 hits and added 36. Consensus replaced 35 learned selections, dropping 21 hits and adding 24. Omitting any one depth changes its three-hit advantage to between −2 and +7. Prioritizing support alone gave 479, compared with 288 on Paris 4.

On PHerc0814 only one depth supplied slots. Flow lost three of four original hits on all ends. Reverse kept both old slots. Its one failure passed the arc check and missed the endpoint by 6.25 voxels. The evidence across scans gives no consistent reason to change the queue.

### Why progress correction transferred unevenly

This [follow-up](../scrolljoin/transfer_diagnostics.py) uses the new depths and original slots. Restricting to starts where **all three** paths met the forward arc check isolates the landing and return checks. Signed endpoint error projects onto the final 16-voxel target chord. Negative values indicate lag. Columns list original Ribbon, corrected Ribbon and Flow in order.

| Scan | Common arc passes | Strict hits | Median signed error in voxels |
| --- | ---: | ---: | ---: |
| Paris 4 | 283 | 202 → 282 → 280 | −3.81 → +0.24 → +0.33 |
| PHerc0139 | 460 | 460 → 458 → 457 | −1.11 → +1.69 → +1.79 |

On PHerc0139 every original path in this subset already landed. At depth 5676 eight losses clustered on one line. Their worst Flow deviations occurred within 3.61 voxels of reference arc of each other. Maximum distances were 5.68–5.88 for original Ribbon, 6.54–6.68 for corrected Ribbon and 6.56–6.72 for Flow. Removing that depth changes the geometry effect from −6 to +2. At a seven-voxel threshold original and Flow score 500 and 509 on all old slots, compared with 427 and 400 at five voxels.

Across the old slots the median fraction of target probes farther than six voxels from any center observation was 11% on Paris 4 and 26% on PHerc0139. We split four quantities at their pooled medians, giving 16 groups. These were mean turn between consecutive 32-voxel reference chords, mean incoming error over nine points, fraction of target probes within two voxels of center measurements, and weakest Flow support. Giving each group the smaller of its two counts in both samples (315 total weight each) left original → Flow at 59.3% → 85.1% on Paris 4 and 69.4% → 68.4% on PHerc0139. This coarse adjustment leaves the gap unexplained. It cannot separate measurement noise from reference quality.

## Why did PHerc0139 improve overall and lose at equal count?

This is the earlier [single-version sample](flow.md), used during development. The original filter had already found 54 matches in 62 slots. On the other 235 ends the path change alone gained 45 and lost two. One depth contributed 27 of the 44 net gains across all starts yet had only four slots. Another depth took 31 slots.

| Same set of ends | N | Original | Corrected Ribbon | Flow | Flow gains / losses vs original |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 297 | 86 | 103 | 130 | 47 / 3 |
| Original gate | 62 | 54 | 54 | 55 | 2 / 1 |
| Reverse selection | 62 | 47 | 49 | 53 | 6 / 0 |

The path change first added one match. Switching nine starts then discarded seven successful Flow paths and added five. Equivalently, changing the list first cost seven original matches and changing geometry then recovered six. The four unsuccessful additions all ended within six voxels but strayed outside tolerance along the way. Six additions combined weak support and disagreement, including all four failures. The learned and new orders scored 53 and 54. Putting Flow gate passes first and sorting by reverse error within each group scored 56. Even choosing with knowledge of the outcomes would yield at most 59 across these fixed depth budgets.

The 297 directed chords were distinct but occupied 269 tip locations. Of 29 equal-position pairs, 28 faced opposite ways. The 62 old target intervals cover 29,536 distinct voxels of reference arc out of 63,488 nominal voxels after merging overlaps on each connected line and depth. Do not treat proposals as independent. In the separate requested-position study all 117 short starts have distinct directed chords. Including both mesh representations gives 234 distinct chords in 235 short requests and changes nearest-line eligibility at natural ends. Keep these samples separate.

## Sensitivity and limits

- At a five-voxel distance limit the earlier PHerc0139 comparison changes to 36 original and 47 reverse-selected Flow hits. At seven voxels it is 56 and 54. Starts and choices remain fixed.
- To match the native 9.362 µm pitch, we sampled 257 positions through 9.587 mm on the same predicted paths. We scaled distance and progress tolerances proportionally to 56.172 and 299.584 µm. The new Paris 4 sample at 9.6 µm then gave 296 each for same, reverse, learned and consensus. This tests scoring scale only.
- The earlier PHerc0139 ends with learned priority ≥0.8 gave 60 hits in 69 attempts. The same band gave 462 in 642 on new PHerc0139 and 159 in 174 on new Paris 4. Priority orders proposals. It is uncalibrated and cannot establish physical identity. Reference coverage is sparse. The fixed-count comparison omits the operational queue’s additional checks.

## Reproduce

Follow [setup and data terms](../README.md) and [earlier cache instructions](flow.md#reproduce). Keep caches private. Use an empty destination for each acquisition.

```bash
export OPENBLAS_NUM_THREADS=1
python -m scrolljoin.sections Paris4 new-paris
python -m scrolljoin.transfer_audit new-paris --patches paris-pilot/0000_* --pitch-um 9.6 -o local-paris.json
for scan in PHerc0139 PHerc0814
do
  python -m scrolljoin.sections "$scan" "new-$scan"
  python -m scrolljoin.transfer_audit "new-$scan" --native-lines --pitch-um 9.362 -o "local-$scan.json"
done
python -m scrolljoin.start_identity local-139
python -m scrolljoin.transfer_diagnostics new-paris new-PHerc0139 --patches paris-pilot/0000_*
python -m unittest discover -s tests -p test_transfer_audit.py
```

Use `--summary` on the audit command to reproduce each public record. Omit it for per-depth changes, interval overlap, score bands, error checks and tolerance sensitivity. For development, substitute the pilot, repeat, 24-depth and first 31-depth Paris caches or the original native caches, using `--single` at acquisition for PHerc0139. To try the rule privately, call `scrolljoin.consensus.propose(field, tail, tip)` with batches of observed YX chords. Its `order()` returns row indices. Existing review and export checks still apply.
