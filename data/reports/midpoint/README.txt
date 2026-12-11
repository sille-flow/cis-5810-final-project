Group 53 midpoint report, November 22, 2026

Compile this portable LaTeX folder with:
  latexmk -pdf -interaction=nonstopmode -halt-on-error Group_53_Midpoint_Report.tex

Repository reproduction:
  .venv/bin/python scripts/evaluation/run_clip_counts.py --include-hybrid
  .venv/bin/python scripts/report/prepare_figures.py
  .venv/bin/python scripts/report/build_midpoint_report.py

Primary narrative source: docs/report/midpoint.tex. Tables are generated
from data/results/post_midpoint/results.json. The hybrid was developed after
reviewing these six clips and still needs testing on new videos.
If clips or results change, update the report text before rebuilding.
