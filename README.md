# ENCCAM

Encrypted collision avoidance maneuver (CAM) optimization. A variational
estimator for the CAM problem is transcribed into a CKKS protocol in which the
operator's encounter-plane covariance stays encrypted on the server.

Manuscript: `manuscript/main.tex`.

## Environments

Two conda environments are used. Everything except the encrypted solve runs in
`acc2027`; `cam_ckks.py` runs in `cdc26`, which needs OpenFHE.

    conda create -n acc2027 python=3.11
    pip install -r requirements.txt          # numpy, scipy, astropy, matplotlib

    conda create -n cdc26 python=3.12

OpenFHE is not installable from PyPI. Build the C++ library and then the Python
bindings from source against the `cdc26` interpreter:

    https://github.com/openfheorg/openfhe-development   # C++ core (v1.5.0 here)
    https://github.com/openfheorg/openfhe-python        # Python bindings

The bindings land as `openfhe.<abi>.so` in the environment's site-packages.
Check with `python -c "import openfhe"`.

Figures are written with a non-interactive backend; set `MPLBACKEND=Agg` when
running without a display.

## Layout

    ca_core.py      CDM parsing, two-body propagation, exact Pc, encounter geometry
    ca_gradient.py  exact-Pc augmented-Lagrangian reference solver
    cam_core.py     Mahalanobis / variational toolkit (estimate_var_mahal)
    cdm/            six conjunction data messages, TCA 2026-05-14

`cam_private_cov_validation.py` is both a driver and a module: it defines
`make_private_cov` together with `COV_SCALE` and `COV_THETA`, which
`cam_encrypted.py` imports. Changing those parameters changes the encrypted
experiment, not just the comparison run.

## Pipeline

The encrypted experiment runs in three steps, alternating environments:

    python cam_encrypted.py export   # acc2027 -> cache/enc_demo.npz (public artifacts)
    python cam_ckks.py               # cdc26   -> cache/enc_result.npz (encrypted solve)
    python cam_encrypted.py check    # acc2027 -> feasibility under the exact Pc

`cam_ckks.py` accepts `[degree] [security] [n_runs]`, or `sweep` for the
polynomial-degree sweep.

Supporting experiments:

    python cam_enc_figures.py                # figures for the encrypted results
    python cam_private_cov_validation.py     # public vs private covariance comparison
    python diagnostics/priv_regime_sweep.py  # sensitivity to the covariance discrepancy

## Manuscript

    cd manuscript && latexmk -pdf main.tex
