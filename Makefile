PYTHON ?= .venv/bin/python

.PHONY: check evaluate figures report final-figures final-report demo demo-form form-features form-train

check:
	$(PYTHON) -m unittest discover -s tests -v

evaluate:
	$(PYTHON) scripts/evaluation/run_clip_counts.py --include-hybrid

figures: evaluate
	$(PYTHON) scripts/report/prepare_figures.py

report: figures
	$(PYTHON) scripts/report/build_midpoint_report.py

final-figures:
	$(PYTHON) scripts/report/final_figures.py

final-report: final-figures
	cd docs/report && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build final.tex
	cp docs/report/build/final.pdf docs/report/Group_53_Final_Report.pdf

demo:
	$(PYTHON) scripts/demo/demo_squat.py --reference data/results/post_midpoint/reference.json

demo-form:
	$(PYTHON) scripts/demo/demo_squat.py --method temporal_model

form-features:
	$(PYTHON) scripts/form/extract_rep_features.py --root data/form --expected 0

form-train:
	$(PYTHON) scripts/form/train_form.py
