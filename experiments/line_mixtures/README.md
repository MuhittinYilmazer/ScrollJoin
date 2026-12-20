# Training an ink detector from line positions

In [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084) Frag1, ink occupies 42% of grid sites near seven estimated line centers and 7% of sites farther away. A linear classifier learns to distinguish these mixtures from local CT texture. Only its CT features are used at prediction time. This applies the idea of [classification without labels](https://arxiv.org/abs/1708.02949). If background texture varies systematically across rows, the classifier can learn those variations too.

**The independent transfer check missed its threshold.** On Frag3 from a different papyrus, within-square AUC was 0.641, compared with 0.574 for one simulated positive click per source line and 0.712 for full source supervision. The 95th percentile over 99 randomized band layouts was 0.650. Average precision was 0.231 at 0.142 prevalence. The Frag1 pilot passed its separate within-row check. The two primary metrics differ.

The peaks come from the training ink masks. Real users did not annotate these centers. Click count only approximates effort, and the click baseline is a simple linear fit. The randomized controls can preserve some alignment. Their percentiles are descriptive. Neither the pilot nor the transfer measures time saved, readability, or performance on unopened scrolls.

## Reproduce on CPU

Use Python 3.12 in a fresh virtual environment. Review the [Vesuvius Challenge data terms](https://dl.ash2txt.org/LICENSE.txt) before downloading. The commands below fetch about 692 MB total and verify the bytes. Allow 1 GB of disk and about 3 GB of available memory. Run from this directory.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python fetch.py --fragment 1
python features.py --fragment 1
python evaluate.py --mode pilot > pilot_run.json
python fetch.py --fragment 3
python features.py --fragment 3
python evaluate.py --mode transfer > transfer_run.json
```

Compare with `pilot.json` and `transfer.json`. The protocols record the decision rules and the deferred secondary target. The local `data/` directory contains restricted inputs and derived material. Keep it private.

Source data courtesy of EduceLab, University of Kentucky. Parsons, Parker, Chapman, Hayashida & Seales (2023), [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084).
