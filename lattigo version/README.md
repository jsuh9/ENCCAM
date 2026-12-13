# Encrypted collision avoidance

Open main.ipynb as the primary entry point. It compares public AL, private AL,
encrypted CAM and no maneuver across six CDMs and four public-covariance scenarios.
The current notebook plots Figures 2 and 3 and displays estimator/timing tables.

## Run

Python 3.11+ and Go 1.24+ are required. Lattigo is pinned in go.mod/go.sum.

~~~powershell
python -m pip install -r requirements-lock.txt
$env:GOCACHE = Join-Path (Get-Location).Path '.cache/go-build'
go build -buildvcs=false -o .cache/enccam.exe .
python execute_notebook.py
~~~

On Linux/macOS, use .cache/enccam as the executable name. The protocol wrapper
also builds the backend automatically when needed. Tests and test-only helpers
were removed at the user's request.

## Current results

Only the following outputs and supporting data remain in results/:

| File/directory | Purpose |
|:--|:--|
| study.json | Saved maneuver designs, parameters and diagnostics for the current plots and estimator table |
| timing_study.json | Online timing means/SDs for the notebook table |
| timing_trials/<current fingerprint>/ | The 27 current checkpoints, preserving 270 real timing measurements; needed to execute the notebook without repeating encryption |
| plot2_case_metrics.pdf / .png | All 24 cases: delta-v fuel proxy and nonlinear collision probability |
| plot3_ablations.pdf / .png | 2-by-3 encrypted ablation: fuel/risk versus degree, sample count and eta |
| tikz/ | LaTeX/TikZ versions and manuscript integration files for Figures 2 and 3 |

Old experiment archives, obsolete timing directories, Figure 1 outputs,
calibration/selection results, diagnostic reports and redundant CSV/progress
exports were deleted. Notebook execution no longer creates those CSV/progress
files. The timing table remains in the notebook. Active checkpoint metadata is
retained with the measured data.

The cached design values and all 270 current timings were preserved; a recorded
source migration accounts for removing test-only code and unused exports.
Source changes still invalidate caches normally. Delete neither the current
measurements nor the current checkpoint directory to force a rerun: use a
separate working copy without results/ for fresh benchmarking.

## Code layout

- cam/config.py: fixed experiment defaults and ablation grids.
- cam/al.py and cam/orbit.py: AL optimization, CDM parsing, propagation, disk risk.
- cam/protocol.py: public proposals, Chebyshev approximations and local Go harness.
- cam/scenarios.py, cam/study.py and cam/metrics.py: cases, orchestration and metrics.
- cam/timing.py, cam/tables.py and cam/plots.py: timing, notebook tables and figures.
- cam/validation.py: nonlinear propagation used to calculate plotted collision risk.
  These functions are part of the simulation, not a test suite.
- cam/artifacts.py and cam/paths.py: serialization, source fingerprints and paths.
- Root Go files: encrypted circuit, packing, collective setup and CLI.
- cdm/: the six original input messages, unchanged.
- workflows/: optional historical calibration and gap studies, separate from
  the current notebook. Their former saved results have been deleted.
- reproduce_encounter.py and cam/encounter.py: optional Figure 1 workflow.
  Running it deliberately recreates encounter outputs; main.ipynb does not.
- export_tikz.py: regenerate Figures 2/3 LaTeX from the current saved data.

~~~powershell
python export_tikz.py
~~~

Generated TikZ files may overwrite manual edits to the standard export files.
Existing figure2_include.tex and figure3_include.tex are retained.
See results/tikz/README.txt for compilation and embedding instructions.

## Fixed experiment and scientific scope

The 24-case comparison uses K=1000, eta=6, temperature 3.5e-6 (m/s)^2 and
seed 2027 + CDM ID. Ablations use only P1/CDM 04, baseline degree 63, K=1000,
eta=6 and temperature 1e-4 (m/s)^2. One parameter changes at a time:

- Weight degree: 3, 15, 31, 63, 127, 255.
- Samples: 25, 50, 75, 100, 200, ..., 1000.
- Eta: 1, 2, ..., 10.

The 29 displayed settings share 27 unique configurations with ten measured
repetitions each. Existing timings include machine-load variation and were
collected across multiple sessions; they are not newly measured by cached execution.

The manuscript reference is _2027SFM__EncCAM.pdf, Eqs. (7)--(9) and Protocol 1 /
Eqs. (15)--(19). The notebook describes the public-subspace sampling extension,
normalization and polynomial domains. Choices were calibrated on these cases;
P1/CDM 04 was selected to illustrate constraint violations, not as a held-out test.

Public proposals are independent of private covariance. The Go server receives
ciphertext covariance entries and public data; only final owner outputs are
decrypted. Private synthetic truth is used locally for diagnostics. Exact
disk-integrated risk and the constant-density approximation are distinct.
Total delta-v is a fuel proxy. Covariance and encounter plane remain fixed.

Select one of the two `CKKS_PROFILE` lines in the first code cell of `main.ipynb`
by commenting out the other, then rerun from that cell:

```python
# CKKS_PROFILE = "128bit"       # 128-bit classical-security target
CKKS_PROFILE = "verification"   # Low security; numerical verification only
```

The selection applies to both design and timing runs. The verification profile
uses N=2048 and 1024 slots, with no claimed security level. Both profiles keep
the same estimator, scale and modulus chain. Design checkpoints are retained
separately in `results/profiles/<profile>/study.json`; source/settings fingerprints
isolate timing checkpoints. The usual `results/study.json`, timing table and
figures show the most recently executed profile.

The `128bit` CKKS profile targets 128-bit classical lattice security: N=65536,
32768 slots, scale 2^50, LogQ=[60]+[50]*30, LogP=[60,60,60].
Its approximately 1740-bit total modulus is below the 1761-bit budget in
[Lattigo v6.2.0's 128-bit examples](https://pkg.go.dev/github.com/tuneinsight/lattigo/v6@v6.2.0/examples)
for this ring dimension, uniform ternary secrets and error sigma=3.2.
This does not constitute a security audit of the complete application.
One evaluation worker and an 8 GiB Go soft memory target limit memory use
(the GOMEMLIMIT environment variable can override the target). Scientific settings are unchanged;
old demonstration measurements are not reused for this profile.
CDM headers identify Privateer Space, but the
original download/retrieval provenance has not been documented.

The earlier 128-bit-target rerun executed all six notebook code cells, 51 encrypted
design evaluations, and 270 timing repetitions. All encrypted outputs met the
unchanged 1e-8 m/s precision tolerance (maximum error: 1.05e-9 m/s).
All 24 comparison cases remained below the nonlinear disk-risk threshold;
the ablation pass/fail classifications were unchanged. Relative to the former
demonstration run, maximum changes were 2.82e-5 mm/s in total delta-v and
4.21e-10 in collision probability. The ablation baseline online time was
41.18 +/- 11.48 s (mean +/- sample SD, ten repetitions), versus the historical
0.964 +/- 0.230 s; machine load differs between runs. Total backend process
time including setup and discarded warmups was approximately 4.79 hours.
The original run and the comparison report are local backups under
.cache/before_128_secure and .cache/secure_validation.json. The notebook and
result artifacts immediately before adding profile selection are preserved
under .cache/before_profile_switch; results/ contains the latest selected run.
