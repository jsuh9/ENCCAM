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

The unchanged CKKS profile (N=2048, 1024 slots, scale 2^45,
LogQ=[60]+[45]*30, LogP=[60,60,60]) is an insecure numerical demonstration,
not a 128-bit security profile. CDM headers identify Privateer Space, but the
original download/retrieval provenance has not been documented.
