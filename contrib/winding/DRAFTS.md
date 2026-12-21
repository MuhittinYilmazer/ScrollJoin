# Drafts for Villa

Local drafts only. Start with the question if CPU use is uncertain. The [Villa contribution rules](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/CONTRIBUTING.md) require a real human use case, personal verification and code review, plus human-written motivation for an AI-assisted PR. Replace the brackets yourself and leave the boxes open until verified. Share only aggregate evidence. Neither draft has been posted.

## Issue

**Title** Can the CPU winding loss skip flow for pairs already outside the fit?

**In one sentence:** CPU fitting integrates pairs that the existing shell or depth mask will discard.

**I was trying to:** [Describe your own Paris 4 fitting task.]

**Using:** Villa `728f25be`, PHercParis4, Z 10320–10359, reduced CPU fit. Run `python "$C/trajectory.py" "$PATCHED" 10340 -o train-10340.csv` after [setup](https://github.com/MuhittinYilmazer/ScrollJoin/tree/main/contrib/winding#reproduce).

**What happened:** Only 3.71% of the winding draws contributed, but the original flow processed every point.

**What I expected or needed:** Would a CPU-only shortcut for these rejected pairs be useful to other fitters?

**Evidence / reproduction:** [Paired timings and reproduction](https://github.com/MuhittinYilmazer/ScrollJoin/tree/main/contrib/winding). Across 118 timed updates the original step took 378 ms at the median. A local patch took 245 ms. All 120 updates matched, including gradients and AdamW state.

- [ ] I personally encountered or reproduced this using the version and data stated above.

## Details

AI-assisted benchmark. The measured benefit depends on shell coverage and batch size. No GPU performance claim.

---

## Pull request

**Title** Skip masked inverse flow in the CPU winding loss

**In one sentence:** This reduces CPU step time when most sampled winding pairs miss the fit window or shell.

**One real example:** [Describe the real fit you ran and why.] PHercParis4, Z 10320–10359, 2,000 draws per component, two flow stages, three RK4 steps.

**Before:** The flow processed both points of every pair. A reduced optimizer step took 378 ms at the median.

**After this PR:** Only eligible pairs enter the CPU Cartesian flow. The same step took 245 ms at the median, faster in 115 of 118 measured pairs.

**Proof:** [Paired timings and reproduction](https://github.com/MuhittinYilmazer/ScrollJoin/tree/main/contrib/winding). All 120 updates matched on losses, gradients, weights, optimizer and schedule. The second window had a 1.51× median paired speedup.

**Why / where this is useful:** [Add your own explanation of where the time mattered.]

- [ ] I personally verified that the example and proof above were produced by this PR on the stated data.

## Details

AI-assisted patch against `728f25be`. The sampler, gap batch and reductions stay unchanged. Diagnostics and non-CPU devices use the original transform. The two-thread stress case with 99% valid pairs was slightly slower. The service and GPU were outside this test. Run `python -m pytest -q tests/test_winding_supervision.py` from the patched spiral-fitting directory and follow the [benchmark steps](https://github.com/MuhittinYilmazer/ScrollJoin/tree/main/contrib/winding#reproduce).
