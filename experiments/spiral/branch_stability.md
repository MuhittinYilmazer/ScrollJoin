### One branch changes 1,523 patch targets

On Paris 4 at 10604, base seed 2, changing RK4 from one to four steps at inference moved Villa's strict count from 922 to 1,550 of 5,537. Weights stayed fixed. One of 176 inter-row comparisons crossed a rounding boundary. At rows 58–59, column 473 (zero-based), the difference changed from −0.50165 to −0.49464 turn. That shifted 1,523 winding targets and coincided with 628 of 696 changed flags. In a separate scorer stress test, adding just 0.002 turn to that one projected radius changed 626 flags. Either adjacent column gave zero changes.

We also unwrapped angle on every four-neighbor edge, retained the central-column median rule and checked all cycles. This assumes connected coverage and less than half a turn per mapped edge. On 16 additional link and Windcon fits, [target changes](branch_stability.json) fell from 17,127 to zero across 88,344 repeated quad evaluations. Flag changes fell from 6,067 to 1,993 in total **but rose in 10 of 16 fits**. Both arms reuse the same patch and two windows. This alternative score measures numerical sensitivity. Physical accuracy remains untested.

Use the [spiral setup](README.md) in the private workspace. The first run needs only the base checkpoint above and the patch. The second needs all 40 fits.

```sh
python "$EXP/branch_stability.py" -o local-branch.json
python "$EXP/branch_stability.py" --all -o local-branches.json
```
