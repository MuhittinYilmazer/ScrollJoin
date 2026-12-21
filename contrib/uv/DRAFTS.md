# Drafts for Villa

Unsent. Start with the issue. [Villa’s contribution rules](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/CONTRIBUTING.md) require personal verification, human review and a human-written motivation for AI-assisted changes. The terminal screenshot records a reproduction performed by an agent. Leave the attestations unchecked until you have reproduced it. Use only the export guard if maintainers want the policy.

## Issue

**Title** A PHerc0332 patch passes splicing with shared edges assigned a turn apart

**In one sentence:** The splice rasterizer can write adjacent parts of one connected patch to distant turns when the phase stays local.

**I was trying to:** [Describe your own work with the FR20 fit and how you encountered this case.]

**Using:** Villa `728f25be9`, CPU sampler, PHerc0332 scan 20251211183505, published FR20 seed 1 at 25k, patch `band-seed349917-20261019-223501-435.tifxyz`. Run `python export_case.py "$FR20" --check` after the [setup](https://github.com/MuhittinYilmazer/ScrollJoin/tree/main/contrib/uv#reproduce).

**What happened:** With the input as stored, 17 shared edges have target angles separated by at least half a turn. The patch passes the profile. Its geometry replaces 320 grid points on turn 58 and 21 on turn 59 in an isolated export.

**What I expected or needed:** Is it intentional to splice a patch across such an internal discontinuity? Would you prefer to fall back to the fit or warn the operator?

**Evidence / reproduction:** [Terminal capture](https://github.com/MuhittinYilmazer/ScrollJoin/blob/main/contrib/uv/evidence.png) and [saved output comparison](https://github.com/MuhittinYilmazer/ScrollJoin/blob/main/contrib/uv/export.json). The failing assertion is in the external reproducer.

- [ ] I personally encountered or reproduced this using the version and data stated above.

## Details

The overlap link between rows rounds a shifted-radius difference, while the horizontal path counts azimuth crossings. [Villa #1621](https://github.com/ScrollPrize/villa/issues/1621) discusses a uniform shift. This case splits one patch internally. We lack ground truth about the correct physical turn.

## Pull request

**Title** Keep fitted geometry when adjacent splice targets disagree by half a turn or more

**In one sentence:** Prevent a discontinuous patch from overwriting the fitted surface in preview and export.

**One real example:** [Describe your verified use case.] PHerc0332 FR20 seed 1, Z [6690,7170), step 20, one held patch in its stored orientation.

**Before:** The patch passed the profile and replaced 341 grid positions despite 17 inconsistent edges.

**After this PR:** Those positions retain their model coordinates. No plain mesh coordinates or validity flags changed. The satisfaction scores are untouched.

**Proof:** [Same-input check](https://github.com/MuhittinYilmazer/ScrollJoin/blob/main/contrib/uv/evidence.png) and [commands, data and trade-offs](https://github.com/MuhittinYilmazer/ScrollJoin/tree/main/contrib/uv). Run `python -m pytest tests/test_preview_splice.py` in spiral-fitting.

**Why / where this is useful:** [Add your own explanation of why the conservative fallback helps your workflow.]

- [ ] I personally verified that the example and proof above were produced by this PR on the stated data.

## Details

AI-assisted patch against `728f25be9`. It checks right and down neighbors in the packed atlas, including true theta-zero crossings. It skips the entire patch if the target unwrap violates local continuity. It blocked 1/69 and 2/71 eligible patches in two fits of the same 96 IDs. This can discard useful geometry and does not correct global turn offsets. It adds host work during preview. No full-atlas latency or physical accuracy improvement has been measured.
