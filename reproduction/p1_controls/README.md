# MoSem-VAD downstream controls

This directory reproduces attention pooling, fixed score offsets, gate settings and transfer results from the archived inputs. All calculations are local. No media, raw feature caches, GPU, remote services or access to the parent repository are required for replay. The study is retrospective. The analysis plan was recorded before fitting these two follow-up controls, after earlier benchmark exposure.

## Reproduce in a fresh directory

Tested on Windows with Python 3.13.2, NumPy 2.2.6 and SciPy 1.18.1. Use a matching environment for the closest numerical agreement. A g++ compiler on PATH accelerates the 5,000 draws. If unavailable, the script uses the slower NumPy path. The --numpy-only switch also forces this path. In PowerShell from `reproduction/p1_controls/` run

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B verify.py --files-only
python -B fit.py
python -B evaluate.py
python -B tables.py
python -B verify.py
```

Use evaluate.py --point only for preliminary point checks. It omits interval calculations. Run the full evaluation before tables.py. Outputs go to recomputed. The verifier checks the release manifest, numerical results (absolute tolerance 0.00001 for CSV quantities and 0.000001 for fit parameters, predictions and offsets) and SHA-256 digests of the ten rounded outputs. Iteration counts and numerical residuals are recorded separately. The reference hashes use the reported environment. Examine any small rounding discrepancy if using different optimizers.

## Inputs and scope

The three reference prediction archives in [expected/](expected/) contain attention scores, adjusted scores and per-video offsets for each of the three backbones. The verifier checks all 27 arrays against fresh fits.

- inputs/xd.npz, ucf.npz and sh.npz store grouped, aligned video and clip counts, OOF training labels and logits, corresponding test logits, selected fit metadata, frozen scores and test label counts. Within each test bag, scores are in temporal order. R denotes Matched bags, D denotes Full and A denotes the motion readout. xFull and xSingle use source-only fitting for the other corpus. The XD seen flag marks a source prefix shared with training. The bootstrap draws sources with replacement and keeps all videos from each occurrence. SH is descriptive. Intervals are simultaneous within each family and scope, conditional on the stored fits.
- inputs/msad.npz contains container flags, counts and fixed scores. msad.csv gives the container indicator, Single-MLLM and Full, for the complete and restricted tests. See also the [paired MSAD checks](../paired_systems/).
- inputs/layer_scan.json holds aggregate metrics from an earlier single-stream pilot with a different gate. The script tabulates the three-seed means without retraining it. The gate-by-layer interaction of the two-stream system remains unidentified.
- inputs/sources.json lists relative paths and SHA-256 digests of the source records. prepare.py is the optional export utility for maintainers with those original records. The released inputs have already been prepared. Running `python prepare.py REPOSITORY ARCHIVES` replaces them. REPOSITORY contains `results/` and `splits/`. ARCHIVES must supply `alignment/`, `branches/` and `layer_scan/` as listed in the source manifest.
- fit.py reconstructs Full, fits attention pooling, estimates a training-only log-odds anchor and thresholds, and checks order preservation. evaluate.py scans tied score groups with frame weights. scan.cpp is independently checked against the NumPy implementation on the unresampled data and four draws per accelerated scan. expected/ contains reference fit summaries, full CSV precision to nine decimals, and checksums for rounded rows. coverage.csv gives post hoc XD counts for the recordings affected by the offset. This descriptive check was added after inspecting the results. Additional CSV columns include absolute rates and the unchanged-threshold sensitivity check.
- Metric values use percent and contrasts use percentage points. R05, R1 and R2 are matched test ROC recalls. M80 is mixed-background FPR at 80 percent pooled recall. rec, mix, pure and all use the model's frozen training threshold. old_ columns reapply Full's threshold to the shifted scores. These are frame rates. The adjusted score is represented in log-odds to avoid rounding ties.

The reproduction covers score analysis and downstream fits. It cannot re-extract the features, retrain upstream models, or provide an independent test of the method. The original system projections and earlier 50,000-draw analyses are separate.
