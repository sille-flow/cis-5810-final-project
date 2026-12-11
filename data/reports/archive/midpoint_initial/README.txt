Group 53 midpoint report, November 22, 2026

Compile this portable LaTeX folder with:
  latexmk -pdf -interaction=nonstopmode -halt-on-error Group_53_Midpoint_Report.tex

Repository reproduction:
  .venv/bin/python scripts/evaluation/run_clip_counts.py
  .venv/bin/python scripts/evaluation/analyze_midpoint.py
  .venv/bin/python scripts/report/build_midpoint_report.py

Primary narrative source: docs/report/midpoint.tex. Tables are generated
from data/results/midpoint/results.json. Results are a six-clip dev pilot.
The report builder intentionally rejects changed cohorts/outcomes until
the narrative is updated, so old prose cannot silently describe new data.
