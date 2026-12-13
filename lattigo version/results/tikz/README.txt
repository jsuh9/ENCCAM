TikZ / PGFPlots exports of Figures 2 and 3

figure2.tex and figure3.tex are self-contained standalone documents.
figure2_include.tex and figure3_include.tex are separate manuscript inserts.
All plot coordinates are embedded; no CSV or Python installation is needed to compile.
Requires LaTeX with standalone, TikZ and PGFPlots 1.18 or newer.

Compile from this directory:
  pdflatex -interaction=nonstopmode -halt-on-error figure2.tex
  pdflatex -interaction=nonstopmode -halt-on-error figure3.tex

To insert a figure into a manuscript, load preamble.tex in the manuscript preamble,
then use \input{figure2_include.tex} or \input{figure3_include.tex}. Each uses a
figure* float; change it to figure for a single-column manuscript.

To embed one figure manually in an existing manuscript:
  1. Copy preamble.tex and the desired .tikz file alongside your manuscript.
  2. Add \input{preamble.tex} before \begin{document}.
  3. Add \resizebox{\linewidth}{!}{\input{figure2.tikz}} inside your figure.
     Use figure3.tikz for Figure 3. For a two-column paper, use figure*.
The reusable .tikz files contain no documentclass or document environment.

figure2: all 24 cases; public AL, private AL, encrypted CAM and no maneuver.
Left: total delta-v (fuel proxy). Right: nonlinear disk-integrated probability
on a logarithmic axis, with the 1e-4 threshold.
figure3: P1/CDM 04; 2 x 3 fuel/risk ablation; degree 3/15/31/63/127/255,
K=25/50/75/100/200/.../1000 and eta=1,...,10. Other parameters fixed.
X positions are equally spaced sampled settings, as in the notebook.
Timing remains in the notebook's separate table.

Regenerate from the project root: python export_tikz.py
The exporter reads results/study.json without rerunning simulations.
provenance.json identifies the exact data source.
