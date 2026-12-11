"""Iteration D, step 2: train and evaluate per-rep form classifiers.

Reads data/results/form/rep_features.csv (from extract_rep_features.py) and
compares, under grouped hold-outs (no rep from a held-out group is ever seen
in training):

  D1  rule      fixed thresholds from src.form.model.RULE_THRESHOLDS (no training)
  D2  binary    good vs bad: logistic regression and random forest
  D3  fault     fault type over the labels you recorded (any subset of
                good / shallow / knee_cave / forward_lean): same two models

Protocols (each one is reported separately; none is a random rep split,
because reps from the same set are near-duplicates):

  view    leave-one-view-out   (train on side+front, test on oblique, ...)
  person  leave-one-person-out (only if a manifest gave >= 2 people; skipped otherwise)
  video   leave-one-video-out  (same people and views in train; optimistic)

Outputs in data/results/form/:
  metrics.json, summary.md, predictions.csv, feature_importance.csv,
  confusion_<protocol>_<task>_<model>.png (if matplotlib is installed)
and the deployable models trained on all reps:
  models/form_forest.joblib (fault type, used by the demo; best on held-out views),
  models/form_logreg.npz (fault type, numpy-only fallback) and models/form_logreg_binary.npz
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.form.features import FORM_FEATURES  # noqa: E402
from src.form.model import LABELS, RULE_THRESHOLDS, rule_predict  # noqa: E402

BINARY = ("good", "bad")


def load(path, drop_features=()):
    rows = list(csv.DictReader(Path(path).open()))
    if not rows:
        sys.exit(f"No reps in {path}")
    feats = [f for f in FORM_FEATURES if f not in drop_features]
    X = np.array([[float(r[f]) if r.get(f, "") not in ("", None) else np.nan for f in feats] for r in rows])
    Xfull = np.array([[float(r[f]) if r.get(f, "") not in ("", None) else np.nan for f in FORM_FEATURES] for r in rows])
    meta = {k: np.array([r[k] for r in rows]) for k in ("video_id", "person", "view", "label")}
    return rows, feats, X, Xfull, meta


def make_models(seed=0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "logreg": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                        LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
        "forest": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                        RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                               class_weight="balanced", random_state=seed)),
    }


def metrics(y, p, classes):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    present = [c for c in classes if (y == c).any()]
    cm = confusion_matrix(y, p, labels=list(classes))
    recall = {c: (float((p[y == c] == c).mean()) if (y == c).any() else None) for c in classes}
    return dict(n=int(len(y)), accuracy=float((y == p).mean()),
                balanced_accuracy=float(balanced_accuracy_score(y, p)),
                macro_f1=float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
                recall=recall, confusion=cm.tolist(), classes=list(classes))


def grouped_predictions(X, y, groups, factory):
    """Leave-one-group-out predictions. Folds whose training set lacks a class still run."""
    pred = np.empty(len(y), dtype=object)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            pred[te] = y[tr][0]
            continue
        m = factory().fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred.astype(str)


def export_logreg(model, feats, classes, path, meta):
    imp, sc, lr = model.named_steps["simpleimputer"], model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    if tuple(feats) != FORM_FEATURES:
        print(f"note: not exporting {path.name}; it was trained without some features")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, features=np.array(FORM_FEATURES), classes=np.array([str(c) for c in lr.classes_]),
             fill=imp.statistics_, mean=sc.mean_, scale=sc.scale_, coef=lr.coef_, intercept=lr.intercept_,
             meta=np.array(json.dumps(meta)))


def plot_confusion(cm, classes, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    cm = np.asarray(cm, float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 + 1.1 * len(classes), 1.0 + 1.0 * len(classes)))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=9)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=ROOT / "data/results/form/rep_features.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data/results/form")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--min-coverage", type=float, default=0.5,
                    help="drop reps whose window had less usable pose than this")
    ap.add_argument("--drop-feature", action="append", default=[],
                    help="ablation: leave a feature out (repeatable)")
    args = ap.parse_args()

    rows, feats, X, Xfull, meta = load(args.features, args.drop_feature)
    cov = Xfull[:, FORM_FEATURES.index("coverage")]
    keep = np.nan_to_num(cov) >= args.min_coverage
    unknown = ~np.isin(meta["label"], LABELS)
    if unknown.any():
        print(f"dropping {unknown.sum()} reps with labels outside {LABELS}")
        keep &= ~unknown
    print(f"{keep.sum()} of {len(keep)} reps kept (coverage >= {args.min_coverage})")
    X, Xfull = X[keep], Xfull[keep]
    meta = {k: v[keep] for k, v in meta.items()}
    rows = [r for r, k in zip(rows, keep) if k]

    y_fault = meta["label"]
    # Only the labels that were actually recorded (e.g. good/shallow/forward_lean).
    present = tuple(c for c in LABELS if (y_fault == c).any())
    print("labels:", ", ".join(present))
    y_bin = np.where(y_fault == "good", "good", "bad")
    tasks = {"binary": (y_bin, BINARY), "fault": (y_fault, present)}
    rule_fault = np.array([rule_predict(x, labels=present) for x in Xfull])
    rule = {"fault": rule_fault, "binary": np.where(rule_fault == "good", "good", "bad")}

    protocols = {"view": meta["view"], "person": meta["person"], "video": meta["video_id"]}
    protocols = {k: g for k, g in protocols.items() if len(np.unique(g)) >= 2}
    factories = make_models()

    results, pred_cols = {}, {}
    args.out.mkdir(parents=True, exist_ok=True)
    for task, (y, classes) in tasks.items():
        # The rule is not trained, so every protocol gives the same predictions.
        results[f"all/{task}/rule"] = metrics(y, rule[task], classes)
        pred_cols[f"{task}_rule"] = rule[task]
        for proto, groups in protocols.items():
            results[f"{proto}/{task}/rule"] = results[f"all/{task}/rule"]
            for name, fac in factories.items():
                p = grouped_predictions(X, y, groups, fac)
                key = f"{proto}/{task}/{name}"
                results[key] = metrics(y, p, classes)
                results[key]["per_group"] = {
                    str(g): float((y[groups == g] == p[groups == g]).mean()) for g in np.unique(groups)}
                pred_cols[f"{proto}_{task}_{name}"] = p
                if proto != "video":
                    plot_confusion(results[key]["confusion"], classes, f"{task} / {name} / leave-one-{proto}-out",
                                   args.out / f"confusion_{proto}_{task}_{name}.png")
        plot_confusion(results[f"all/{task}/rule"]["confusion"], classes, f"{task} / rule",
                       args.out / f"confusion_rule_{task}.png")

    # Final models on all reps: deployable logistic regressions + importances.
    info = dict(n_reps=int(len(y_fault)), people=sorted(set(meta["person"])), views=sorted(set(meta["view"])),
                min_coverage=args.min_coverage)
    imp_rows = []
    for task, (y, _) in tasks.items():
        lr = factories["logreg"]().fit(X, y)
        export_logreg(lr, feats, None, args.models_dir / ("form_logreg.npz" if task == "fault" else "form_logreg_binary.npz"),
                      dict(info, task=task))
        rf = factories["forest"]().fit(X, y)
        if task == "fault" and tuple(feats) == FORM_FEATURES:
            import joblib
            args.models_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(dict(pipeline=rf, features=list(FORM_FEATURES), meta=dict(info, task=task)),
                        args.models_dir / "form_forest.joblib")
        imps = rf.named_steps["randomforestclassifier"].feature_importances_
        for f, v in zip(feats, imps):
            imp_rows.append(dict(task=task, feature=f, forest_importance=round(float(v), 4)))
    with (args.out / "feature_importance.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "feature", "forest_importance"])
        w.writeheader(); w.writerows(sorted(imp_rows, key=lambda r: (r["task"], -r["forest_importance"])))

    with (args.out / "predictions.csv").open("w", newline="") as f:
        base = ["video_id", "person", "view", "label", "rep", "bottom_s"]
        w = csv.DictWriter(f, fieldnames=base + list(pred_cols))
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({**{k: r[k] for k in base}, **{k: v[i] for k, v in pred_cols.items()}})

    (args.out / "metrics.json").write_text(json.dumps(dict(
        info=info, features=feats, rule_thresholds=RULE_THRESHOLDS, protocols=list(protocols),
        results=results), indent=2) + "\n")

    # Markdown summary for the report
    counts = {c: int((y_fault == c).sum()) for c in present}
    people = "" if info["people"] == ["all"] else f"people: {', '.join(info['people'])}; "
    lines = ["# Per-rep form classifier (iteration D)", "",
             f"{len(y_fault)} reps; {people}views: {', '.join(info['views'])}.",
             "Reps per label: " + ", ".join(f"{k} {v}" for k, v in counts.items()) + ".", "",
             "Rule = fixed thresholds, no training (same numbers under every protocol). "
             "Video hold-out keeps the same person and views in training, so it is optimistic.", ""]
    for task, (_, classes) in tasks.items():
        lines += [f"## {task}", "",
                  "| Protocol | Model | Balanced acc. | Macro F1 | " + " | ".join(f"Recall {c}" for c in classes) + " |",
                  "| --- | --- | ---: | ---: | " + " | ".join("---:" for _ in classes) + " |"]
        for proto in ["all"] + list(protocols):
            for name in (["rule"] if proto == "all" else list(factories)):
                r = results[f"{proto}/{task}/{name}"]
                rec = " | ".join("" if r["recall"][c] is None else f"{r['recall'][c]:.2f}" for c in classes)
                lines.append(f"| {'none (rule)' if proto == 'all' else 'leave-one-' + proto + '-out'} | {name} | "
                             f"{r['balanced_accuracy']:.2f} | {r['macro_f1']:.2f} | {rec} |")
        lines.append("")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
