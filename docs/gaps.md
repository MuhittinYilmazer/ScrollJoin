# Reviewing gaps in ScrollJoin 0.2

**Which two broken papyrus traces should a reviewer check next?** On an XY slice, one trace can end beside several turns of a tightly rolled sheet. ScrollJoin proposes a short connection, looks for a continuous trace above and below it, and gives the reviewer the two observed endpoints. It never edits the input.

[Try the offline demo](https://github.com/MuhittinYilmazer/ScrollJoin/raw/refs/heads/main/demo.html) · [Experiments and limitations](paris.md) · [Learned ranking](transfer.md) · [Original protocol](methods.md) · [Sensitivity checks](sensitivity.md)

Save the demo as HTML and open it locally. The five examples are synthetic. The white dots are observed endpoints. The orange path is a hypothesis. Toggle the neighboring lines, make a decision and save it.

## What we found in 0.2

**A learned ranker did not improve the queue.** We trained a small logistic model on 5,739 labeled proposals from four other scrolls. We then cut individual traces at random positions in PHercParis4. With a 30% chance of losing one of the two fragments, each method selected 13,954 proposals.

| Method | Exact hidden interval | Wrong mate | Unknown |
| --- | ---: | ---: | ---: |
| Geometry cost | 9,197 | 18 | 4,739 |
| At least one neighbor first, then cost | 11,902 | 11 | 2,041 |
| Learned ranking with neighbors | 13,573 | 5 | 376 |
| Both neighbors required | 13,618 | 3 | 333 |

The default requires both neighbors. It recovered 42.6% of 31,964 surviving pairs. The model and the rule tied on known failures in 28 of 32 sections. These artificial cuts leave neighboring sections intact. [Training, controls and limitations](transfer.md) · [Counts](../results/transfer.json)

**A separate strip test.** We hid strips of varying width in machine-extracted traces on **32 sections of PHercParis4**. This makes it possible to check whether a proposed link recovers the original interval. We also ran the test after randomly removing fragments.

The table shows **failed reconnections at the same review budget**. Each method draws from the same pool of proposals touching at least one labeled cut. This restriction needs information available only in the experiment.

| Artificial cuts | Slots per method | Shortest gap | Geometry | At least one neighbor first, then geometry | Both neighbors required |
| --- | ---: | ---: | ---: | ---: | ---: |
| No further loss | 17,797 | 352 | 164 | 56 | **22** |
| 30% fragment removal rule | 11,379 | 469 | 179 | 79 | **37** |

Coverage matters. With no extra loss, the two-neighbor filter recovered **17,775 of 56,961** hidden pairs (31.2%). With the restriction removed, many slots go to natural gaps with unknown answers. Under fragment removal the unrestricted two-neighbor list had 37 known failures against 27 for geometry, with 790 versus 7,490 unknowns. The [full accounting](paris.md) includes both comparisons.

**Where the simple rule won.** On a different test built from six manually verified surfaces, geometry selected one distant decoy in 993 slots. Our two-neighbor filter selected nine. A separate diagnostic found a shortcut in our test design. Knowing the fixed cut length alone solved 2,835 of 2,860 paired choices. The code and negative results are included so that others can detect the same problem.

**Natural breaks remain unresolved.** Of 399 two-neighbor suggestions, 389 had neither endpoint within six voxels of the six available reference surfaces. Nine of the remaining ten followed a short path on one surface. The sample is too sparse to estimate accuracy. Reviewer time savings and downstream unwrapping quality are unmeasured. No winding numbers or text are inferred.
