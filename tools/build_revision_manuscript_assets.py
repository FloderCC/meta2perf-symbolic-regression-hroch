"""Build traceable LaTeX tables, numerical values and figures from frozen CSVs.

No experiment is run or altered. Use --output-dir for the manuscript working
copy. Source hashes and every formatted numerical value are exported alongside
the assets so that manuscript numbers can be checked against their CSV rows.
"""
from __future__ import annotations

import argparse
import ast
from decimal import Decimal
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from src.utils.artifact_integrity import atomic_json, file_sha256

GROUPED = "src/outputs/grouped_cv/job2_revision/derived_evaluations/outer_training_mean_fallback_v1/"
JOB1 = "src/outputs/mcc_all/job1_revision/results/"
RANK = "src/outputs/ranking/revision/results/"
CODES = "src/outputs/codes/descriptor_robustness_revision/results/"
LEAK = "src/outputs/leakage/train_only_revision/results/"
PARETO = "src/outputs/pareto/operon_array_layout_v1/results/"
LEGACY = "src/outputs/model_evaluation/final/positive/"
METHODS = [("HROCH", "original", "HROCH original"), ("HROCH", "capped", "HROCH capped"),
           ("DEAP", "original", "DEAP"), ("RandomForestRegressor", "original", "RF"),
           ("GradientBoostingRegressor", "original", "GB"),
           ("DecisionTreeRegressor", "original", "DT"),
           ("MLPRegressor", "original", "MLP"), ("LinearRegression", "original", "LinReg"),
           ("training_mean", "original", "Training mean")]
DISPLAY = dict(DEAP="DEAP", HROCH_original="HROCH original", HROCH_capped="HROCH capped",
    RandomForestRegressor="RF", GradientBoostingRegressor="GB", classifier_mean="Classifier mean",
    training_mean="Training mean", random_expected="Random ordering", oracle="Oracle")

FEATURE_LABELS = {"Processing Units Number": "proc_units", "Model Type": "model_type",
    "Training Complexity": "train_complexity", "Prediction Complexity": "inf_complexity",
    "Regularization": "regularization", "Robust to Outliers": "rob_outliers",
    "Representational Capacity": "repr_capacity"}


def gp_nodes(expression):
    """Count original GP calls and terminals, without algebraic simplification."""
    def count(node):
        if isinstance(node, ast.Call):
            return 1 + sum(count(arg) for arg in node.args)
        if isinstance(node, (ast.Name, ast.Constant)):
            return 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
            return 1
        raise ValueError(f"Unexpected GP expression node: {type(node).__name__}")
    return count(ast.parse(expression, mode="eval").body)


def tex_escape(value):
    return str(value).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


class Assets:
    def __init__(self, output):
        self.root = output/"generated"
        self.tables = self.root/"tables"
        self.figures = self.root/"figures"
        self.tables.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.sources, self.values = {}, []

    def read(self, source, **kwargs):
        path = ROOT/source
        self.sources[source] = file_sha256(path)
        return pd.read_csv(path, **kwargs)

    def value(self, key, value, source, field, selector="", digits=3, integer=False, percent=False):
        if any(row["key"] == key for row in self.values):
            return r"\RevisionValue{"+key+"}"
        number = Decimal(str(value))
        if not number.is_finite():
            formatted = "--"
        elif integer:
            formatted = f"{int(number):,}".replace(",", r"\,")
        else:
            if percent:
                number *= 100
            if abs(number) >= Decimal("1e6"):
                exponent = number.adjusted()
                formatted = f"{number.scaleb(-exponent):.2f}"+r"\times 10^{"+str(exponent)+"}"
            else:
                formatted = f"{number:.{digits}f}"
        self.values.append(dict(key=key, value=str(value), formatted_latex=formatted,
            source=source, source_field=field, selection=selector, percent=percent))
        return r"\RevisionValue{"+key+"}"

    def cell(self, key, row, field, source, selector="", digits=3):
        return self.value(key, row[field], source, field, selector, digits=digits)

    def write_table(self, filename, caption, label, headers, rows, align, wide=True, size="small"):
        environment = "table*" if wide else "table"
        text = [rf"\begin{{{environment}}}[!t]", r"\centering", r"\caption{"+caption+"}",
                r"\label{"+label+"}", "\\"+size, r"\setlength{\tabcolsep}{4pt}",
                r"\begin{tabular}{@{}"+align+r"@{}}", r"\toprule", headers+r" \\", r"\midrule"]
        text += [" & ".join(row)+r" \\" for row in rows]
        text += [r"\bottomrule", r"\end{tabular}", rf"\end{{{environment}}}", ""]
        (self.tables/(filename+".tex")).write_text("\n".join(text), encoding="utf-8")

    def finish(self):
        lines = [r"\providecommand{\RevisionValue}[1]{\csname revvalue@#1\endcsname}"]
        for item in self.values:
            lines.append(r"\expandafter\def\csname revvalue@"+item["key"]+r"\endcsname{"+item["formatted_latex"]+"}")
        (self.root/"revision_values.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")
        pd.DataFrame(self.values).to_csv(self.root/"revision_values.csv", index=False)
        self.sources["tools/build_revision_manuscript_assets.py"] = file_sha256(Path(__file__))
        for name, digest in self.sources.items():
            if file_sha256(ROOT/name) != digest:
                raise ValueError("A source changed during asset generation: "+name)
        atomic_json(self.root/"assets_manifest.json", dict(source_sha256=self.sources,
            outputs={p.relative_to(self.root).as_posix(): file_sha256(p)
                     for p in self.root.rglob("*") if p.is_file() and
                     (p.name in {"revision_values.tex", "revision_values.csv"} or
                      p.parent.name in {"tables", "figures"})},
            model_training=False, note="Derived reporting assets from frozen inputs; original scientific outputs are unchanged."))


def generate(output):
    a = Assets(output)
    grouped_source = GROUPED+"metrics_primary_fallback.csv"
    grouped = a.read(grouped_source, dtype={"R2": str})
    grouped = grouped.loc[grouped.scope.eq("pooled")]
    rows = []
    for method, descriptor, label in METHODS:
        cells = [label]
        for population in ("positive", "all"):
            row = grouped.loc[grouped.method.eq(method) & grouped.descriptor.eq(descriptor) &
                              grouped.population.eq(population) & grouped.prediction.eq("y_pred")].iloc[0]
            for field in ("R2", "MAE", "sMAPE"):
                cells.append(a.cell(f"grouped.{population}.{method}.{descriptor}.{field}", row, field, grouped_source,
                                    f"pooled; {population}; {method}; {descriptor}; y_pred"))
        rows.append(cells)
    a.write_table("grouped_primary", r"Primary nested grouped results, with nonfinite-output fallback and training-range clipping. Positive and all-MCC populations are evaluated separately; sMAPE is a fraction. The grouped baselines use inner grouped hyperparameter selection.",
        "tab:grouped_primary", r"Predictor & Pos. $R^2$ & Pos. MAE & Pos. sMAPE & All $R^2$ & All MAE & All sMAPE", rows, "lrrrrrr")

    # Render the realized held-out predictions, never the historical row-wise fit.
    source = GROUPED+"oof_predictions.csv"
    oof = a.read(source, usecols=["population", "method", "descriptor", "y_true", "y_pred"])
    panels = [("HROCH", "capped", "HROCH capped"), ("DEAP", "original", "DEAP"),
              ("RandomForestRegressor", "original", "RF"), ("GradientBoostingRegressor", "original", "GB")]
    bins = np.linspace(-1, 1, 61)
    histograms = {}
    for population in ("positive", "all"):
        for method, descriptor, _ in panels:
            part = oof.loc[oof.population.eq(population) & oof.method.eq(method) & oof.descriptor.eq(descriptor)]
            h, _, _ = np.histogram2d(part.y_true, part.y_pred, bins=(bins, bins))
            if len(part) != (23323 if population == "positive" else 25836) or h.sum() != len(part):
                raise ValueError("Grouped prediction figure must retain every held-out row")
            histograms[population, method, descriptor] = h
    norm = LogNorm(vmin=1, vmax=max(h.max() for h in histograms.values()))
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.65), sharex=True, sharey=True, layout="constrained")
    for i, population in enumerate(("positive", "all")):
        for j, (method, descriptor, label) in enumerate(panels):
            ax = axes[i, j]
            h = histograms[population, method, descriptor]
            image = ax.pcolormesh(bins, bins, np.ma.masked_equal(h.T, 0), cmap="viridis", norm=norm, rasterized=True)
            ax.plot([-1, 1], [-1, 1], linestyle="--", linewidth=.7, color="#9e3b2b")
            r = grouped.loc[grouped.method.eq(method) & grouped.descriptor.eq(descriptor) & grouped.population.eq(population) & grouped.prediction.eq("y_pred")].iloc[0]
            ax.set_title(f"{label}\n$R^2$ = {float(r.R2):.3f}", fontsize=8)
            ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1], aspect="equal")
            ax.tick_params(labelsize=7, length=2)
        axes[i, 0].set_ylabel(("Positive MCC" if i == 0 else "All MCC")+"\nPredicted MCC", fontsize=8)
    fig.supxlabel("Observed MCC", fontsize=9)
    fig.colorbar(image, ax=axes, shrink=.83, label="Rows per bin").ax.tick_params(labelsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(a.figures/("grouped_predictions."+ext), dpi=220)
    plt.close(fig)
    del oof

    # Descriptive correlations are recomputed from the unchanged archive for both
    # populations. They are not a feature-selection operation inside any fold.
    source = "src/outputs/metadataset/archived/meta_dataset.csv"
    archive = a.read(source)
    features = [c for c in archive.columns if c not in {"Seed", "Dataset", "Sample Size", "Model", "MCC"}]
    assert len(features) == 19
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 4.65), sharey=True, layout="constrained")
    y = np.arange(len(features))
    for ax, population in zip(axes, ("positive", "all")):
        part = archive.loc[archive.MCC.gt(0)] if population == "positive" else archive
        for statistic, color, marker in (("pearson", "#314f75", "o"), ("spearman", "#c16b38", "s")):
            values = part[features+["MCC"]].corr(method=statistic).MCC.loc[features]
            assert values.abs().max() < .55
            for name, value in values.items():
                a.value(f"correlation.{population}.{statistic}.{name}", value, source, "MCC",
                        f"{statistic}; {population}; {name}")
            ax.scatter(values, y+(-.12 if statistic == "pearson" else .12), s=17, color=color,
                       marker=marker, label=statistic.capitalize(), zorder=3)
        ax.axvline(0, color="#777777", linewidth=.6)
        ax.set(title=f"{'Positive' if population == 'positive' else 'All'} MCC (n={len(part):,})", xlabel="Correlation with MCC", xlim=(-.55, .55))
        ax.grid(axis="x", alpha=.2); ax.tick_params(labelsize=8); ax.title.set_fontsize(9)
    axes[0].set_yticks(y, [FEATURE_LABELS.get(name, name) for name in features], fontsize=8)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(a.figures/("correlations_both_populations."+ext), dpi=220)
    plt.close(fig)

    # Quantify complexity of the actual selected expressions, not old trees.
    source = GROUPED+"selected_models.json"
    source_path = ROOT/source
    a.sources[source] = file_sha256(source_path)
    selected = json.loads(source_path.read_text(encoding="utf-8"))["models"]
    for method in ("HROCH", "DEAP"):
        models = [m for m in selected if m["method"] == method]
        counts = [m["selected_model"]["coefficient_fit"]["coefficient_count"] for m in models]
        for label, value in (("min", min(counts)), ("max", max(counts))):
            a.value(f"selected.{method}.constants.{label}", value, source, "coefficient_count", method, integer=True)
        if method == "DEAP":
            nodes = [gp_nodes(m["selected_model"]["equation"]) for m in models]
            if len(nodes) != 10 or len(set(nodes)) != 1:
                raise ValueError("Selected DEAP tree sizes differ from the reported common size")
            a.value("selected.DEAP.nodes", nodes[0], source, "equation", "all ten selected trees; GP calls and terminals", integer=True)
    example = next(m["selected_model"]["equation"] for m in selected if m["task_id"] == "hroch_all_f0_original")
    if example != "atan(sqrt(sqrt((x0*((x14+x5)/x1)))))":
        raise ValueError("The fixed first-fold HROCH illustration has changed")

    # Retain only the historical score explicitly requested by the supervisor,
    # with a traceable source and the selection-inclusive qualification in text.
    source = LEGACY+"rowwise/metrics.csv"
    old = a.read(source)
    old = old.loc[old.model.eq("DEAP") & old.optimizer.eq("supplied_equation") & old.partition.eq("test") & old.prediction_mode.eq("raw")]
    assert len(old) == 1 and int(old.iloc[0].n) == 4665
    a.cell("historical.rowwise.DEAP.R2", old.iloc[0], "r2", source, "supplied equation; positive; test; raw; selection-inclusive")

    failure_source = GROUPED+"failure_rates.csv"
    failures = a.read(failure_source)
    rows = []
    for fold in ["0", "1", "2", "3", "4", "pooled"]:
        cells = ["Total" if fold == "pooled" else str(int(fold)+1)]
        for population in ("positive", "all"):
            r = failures.loc[failures.method.eq("DEAP") & failures.population.eq(population) & failures.outer_fold.astype(str).eq(fold)].iloc[0]
            prefix = f"failure.{population}.{fold}"
            count = a.value(prefix+".count", r.fallback_rows, failure_source, "fallback_rows", f"DEAP; {population}; fold={fold}", integer=True)
            n = a.value(prefix+".rows", r.prediction_rows, failure_source, "prediction_rows", f"DEAP; {population}; fold={fold}", integer=True)
            cells += [count+"/"+n, a.cell(prefix+".percent", r, "fallback_percent", failure_source, f"DEAP; {population}; fold={fold}", digits=3)]
        rows.append(cells)
    a.write_table("fallback_counts", r"DEAP replacements by outer fold. Percentages use all requested test predictions. Other evaluated methods required no replacements. Fold numbers are displayed as 1--5; stored IDs are 0--4.",
        "tab:fallback_counts", r"Fold & Positive replacements/rows & \% & All replacements/rows & \%", rows, "lrrrr")

    source = GROUPED+"failure_concentration.csv"
    concentration = a.read(source)
    for population in ("positive", "all"):
        row = concentration.loc[concentration.population.eq(population) & concentration.method.eq("DEAP")].iloc[0]
        a.value(f"concentration.{population}.datasets", row.datasets_with_fallback, source, "datasets_with_fallback", population, integer=True)
        a.cell(f"concentration.{population}.top3", row, "top3_datasets_share_percent", source, population, digits=1)
    source = GROUPED+"failure_rates_by_dataset.csv"
    by_dataset = a.read(source)
    row = by_dataset.loc[by_dataset.population.eq("all") & by_dataset.method.eq("DEAP") & by_dataset.dataset.eq("ASNM-CDX-2009")].iloc[0]
    a.cell("concentration.all.asnm.rate", row, "fallback_percent", source, "DEAP; all; ASNM-CDX-2009", digits=1)
    row = grouped.loc[grouped.population.eq("all") & grouped.method.eq("DEAP") & grouped.prediction.eq("y_pred_raw")].iloc[0]
    a.cell("grouped.all.DEAP.raw.maximum", row, "max_abs_prediction", grouped_source, "pooled raw complete coverage")
    a.cell("grouped.all.DEAP.raw.R2", row, "R2", grouped_source, "pooled raw complete coverage")

    raw_rows = []
    for population in ("positive", "all"):
        for method, descriptor, label in METHODS[:3]+[METHODS[7]]:
            cells = ["Positive" if population == "positive" else "All", label]
            for mode in ("y_pred_raw", "y_pred"):
                r = grouped.loc[grouped.method.eq(method) & grouped.descriptor.eq(descriptor) & grouped.population.eq(population) & grouped.prediction.eq(mode)].iloc[0]
                for field in ("R2", "MAE"):
                    cells.append("$"+a.cell(f"sensitivity.{population}.{method}.{descriptor}.{mode}.{field}", r, field, grouped_source, mode)+"$")
            raw_rows.append(cells)
    a.write_table("grouped_raw_clipped", r"Raw versus training-range-clipped grouped predictions, both under complete-coverage fallback. Finite extremes remain in the raw metrics. Full raw/clipped metrics for every method are released.",
        "tab:grouped_raw_clipped", r"Population & Predictor & Raw $R^2$ & Raw MAE & Clipped $R^2$ & Clipped MAE", raw_rows, "llrrrr", size="footnotesize")
    secondary_source = GROUPED+"metrics_secondary_finite_only_optimistic.csv"
    secondary = a.read(secondary_source, dtype={"R2": str})
    rows = []
    for population in ("positive", "all"):
        r = secondary.loc[secondary.scope.eq("pooled") & secondary.method.eq("DEAP") & secondary.population.eq(population) & secondary.prediction.eq("y_pred")].iloc[0]
        cells = ["Positive" if population == "positive" else "All"]
        for field in ("rows", "excluded_rows", "R2", "MAE", "sMAPE"):
            cells.append(a.value(f"secondary.{population}.{field}", r[field], secondary_source, field,
                f"DEAP; pooled; {population}; y_pred", integer=field in ("rows", "excluded_rows")))
        rows.append(cells)
    a.write_table("finite_only", r"Secondary, optimistic DEAP results conditional on originally finite predictions, with training-range clipping. These rows exclude arithmetic failures and are not the primary full-coverage comparison.",
        "tab:finite_only", r"Population & Finite rows & Excluded & $R^2$ & MAE & sMAPE", rows, "lrrrrr")

    source = RANK+"regression_metrics.csv"
    historical = a.read(source, dtype={"R2": str, "within_dataset_R2": str})
    historical = historical.loc[historical.protocol.eq("historical_LODO") & historical.population.eq("positive")]
    rows = []
    for method, label in [("HROCH_DE", "HROCH / DE"), ("HROCH_EGWO", "HROCH / EGWO"),
                          ("DEAP_DE", "DEAP / DE"), ("DEAP_EGWO", "DEAP / EGWO"),
                          ("LinearRegression", "LinReg"), ("DecisionTreeRegressor", "DT"),
                          ("RandomForestRegressor", "RF"), ("GradientBoostingRegressor", "GB"),
                          ("MLPRegressor", "MLP"), ("training_mean", "Training mean")]:
        cells = [label]
        for field in ("R2", "MAE"):
            for prediction in ("raw", "clipped"):
                row = historical.loc[historical.method.eq(method) & historical.prediction.eq(prediction)].iloc[0]
                cells.append(a.cell(f"historical.lodo.{method}.{prediction}.{field}", row, field, source, "historical positive LODO; rescored in Job 5"))
        rows.append(cells)
    a.write_table("historical_lodo", r"Historical positive-population fixed-structure LODO, rescored from stored predictions in the current ranking analysis. This is a conditional coefficient-transfer diagnostic, not new-dataset structure discovery. Raw and training-range-clipped predictions are distinguished.",
        "tab:lodo_sensitivity", r"Predictor & Raw $R^2$ & Clipped $R^2$ & Raw MAE & Clipped MAE", rows, "lrrrr", wide=False, size="scriptsize")

    j1_source = JOB1+"metrics.csv"
    j1 = a.read(j1_source)
    j1 = j1.loc[j1.scope.eq("pooled") & j1.prediction.eq("y_pred") & ~j1.optimistic_finite_only]
    fixed = [("HROCH_fixed_DE", "HROCH fixed / DE"), ("HROCH_fixed_EGWO", "HROCH fixed / EGWO"),
             ("DEAP_fixed_DE", "DEAP fixed / DE"), ("DEAP_fixed_EGWO", "DEAP fixed / EGWO"),
             ("HROCH_search", "HROCH new search"), ("RandomForestRegressor", "RF"),
             ("GradientBoostingRegressor", "GB"), ("DecisionTreeRegressor", "DT"),
             ("MLPRegressor", "MLP"), ("LinearRegression", "LinReg"), ("training_mean", "Training mean")]
    rows = []
    for method, label in fixed:
        cells = [label]
        for evaluation in ("rowwise", "lodo"):
            r = j1.loc[j1.method.eq(method) & j1.evaluation.eq(evaluation)].iloc[0]
            for field in ("R2", "MAE", "sMAPE"):
                cells.append(a.cell(f"allmcc.{evaluation}.{method}.{field}", r, field, j1_source, "pooled; clipped; primary"))
        rows.append(cells)
    a.write_table("all_mcc", r"All-MCC evaluation: row-wise held-out predictions and conditional fixed-structure LODO, both with training-range clipping. LODO symbolic structures are corpus-exposed and these scores do not estimate nested discovery generalization. DE and EGWO remain separate.",
        "tab:all_mcc", r"Predictor & Row $R^2$ & Row MAE & Row sMAPE & LODO $R^2$ & LODO MAE & LODO sMAPE", rows, "lrrrrrr", size="footnotesize")
    source = JOB1+"nonpositive_diagnostics.csv"
    diag = a.read(source)
    rows = []
    for method, label in fixed:
        cells = [label]
        for evaluation in ("rowwise", "lodo"):
            r = diag.loc[diag.method.eq(method) & diag.evaluation.eq(evaluation) & diag.outer_fold.eq("pooled") & diag.prediction.eq("y_pred")].iloc[0]
            cells += [a.cell(f"nonpositive.{evaluation}.{method}.mae", r, "nonpositive_MAE", source),
                a.value(f"nonpositive.{evaluation}.{method}.lowshare", r.nonpositive_share_predicted_le_0_1,
                        source, "nonpositive_share_predicted_le_0_1", percent=True, digits=2)]
        rows.append(cells)
    a.write_table("nonpositive", r"Performance on true MCC $\leq0$ rows: MAE and percentage predicted at or below 0.1. Row-wise test contains 498 such rows; conditional LODO contains 2,513. These are failed classifier outcomes, not nonfinite arithmetic outputs.",
        "tab:nonpositive", r"Predictor & Row MAE & Row low prediction (\%) & LODO MAE & LODO low prediction (\%)", rows, "lrrrr", size="footnotesize")
    source = JOB1+"failed_runs_by_classifier.csv"
    counts = a.read(source)
    rows = []
    for _, r in counts.iterrows():
        rows.append([tex_escape(r.classifier), *[a.value(f"run_counts.{r.classifier}.{field}", r[field], source, field,
            integer=field != "nonpositive_percent", digits=2) for field in ("runs", "nonpositive_runs", "nonpositive_percent")]])
    a.write_table("nonpositive_counts", r"Observed nonpositive-MCC counts by classifier in the complete corpus. Counts use available archived runs; missing outcomes are not fabricated.",
        "tab:nonpositive_counts", r"Classifier & Observed runs & MCC $\leq0$ & \%", rows, "lrrr", wide=False, size="scriptsize")

    source = RANK+"summary.csv"
    ranking = a.read(source)
    historical_ranking = ranking.loc[ranking.protocol.eq("historical_LODO") & ranking.population.eq("positive") &
                                     ranking.prediction.eq("clipped") & ranking.candidate_subset.eq("all_eligible") &
                                     ranking.metric.eq("top1_regret")]
    for method in ("classifier_mean", "DEAP_DE", "HROCH_DE", "RandomForestRegressor"):
        row = historical_ranking.loc[historical_ranking.method.eq(method)].iloc[0]
        assert row.finite_tasks == 1615
        a.cell(f"ranking.historical.{method}.regret", row, "mean", source,
               "historical positive LODO; clipped, all eligible candidates; rescored in Job 5", digits=4)
    ranking = ranking.loc[ranking.protocol.eq("grouped_5fold") & ranking.prediction.eq("clipped") & ranking.candidate_subset.eq("all_eligible")]
    rows = []
    for population in ("positive", "all"):
        for method in DISPLAY:
            part = ranking.loc[ranking.population.eq(population) & ranking.method.eq(method)]
            cells = ["Positive" if population == "positive" else "All", DISPLAY[method]]
            for metric in ("Spearman", "Kendall", "top1_regret", "top3_hit"):
                r = part.loc[part.metric.eq(metric)].iloc[0]
                base = f"ranking.{population}.{method}.{metric}"
                value = a.cell(base+".mean", r, "mean", source)
                if metric == "top1_regret":
                    value += " ["+a.cell(base+".low", r, "mean_low", source)+", "+a.cell(base+".high", r, "mean_high", source)+"]"
                cells.append(value)
            r = part.loc[part.metric.eq("Spearman")].iloc[0]
            cells.append(a.value(f"ranking.{population}.{method}.finite", r.finite_tasks, source, "finite_tasks", integer=True))
            rows.append(cells)
    a.write_table("ranking", r"Grouped classifier ranking, all eligible candidates, with clipped scores. Means cover 1,615 tasks per population. Brackets are 95\% dataset-bootstrap intervals for mean regret. Correlations omit undefined tasks; $N_\rho$ gives their finite count. Random ordering is an analytic expectation; oracle uses the outcomes and is not deployable.",
        "tab:ranking", r"Population & Predictor & Spearman & Kendall & Regret [95\% interval] & Top-3 hit & $N_\rho$", rows, "llrrrrr", size="scriptsize")
    source = RANK+"regression_metrics.csv"
    regression = a.read(source)
    rows = []
    for method in ("DEAP", "HROCH_original", "HROCH_capped", "RandomForestRegressor", "GradientBoostingRegressor", "classifier_mean"):
        cells = [DISPLAY[method]]
        for population in ("positive", "all"):
            r = regression.loc[regression.protocol.eq("grouped_5fold") & regression.population.eq(population) & regression.method.eq(method) & regression.prediction.eq("clipped")].iloc[0]
            cells.append(a.cell(f"within.{population}.{method}", r, "within_dataset_R2", source))
        rows.append(cells)
    a.write_table("within_dataset", r"Within-dataset $R^2$ of the grouped predictions. Targets and predictions are centered separately within each held-out dataset for descriptive scoring only; this does not change deployed predictions.",
        "tab:within_dataset", r"Predictor & Positive & All MCC", rows, "lrr", wide=False)
    source = RANK+"per_classifier_mae.csv"
    by_classifier = a.read(source)
    rows = []
    for classifier in sorted(by_classifier.classifier.unique()):
        cells = [tex_escape(classifier)]
        for population in ("positive", "all"):
            for method in ("DEAP", "HROCH_capped", "RandomForestRegressor"):
                r = by_classifier.loc[by_classifier.protocol.eq("grouped_5fold") & by_classifier.population.eq(population) & by_classifier.method.eq(method) & by_classifier.classifier.eq(classifier) & by_classifier.prediction.eq("clipped")].iloc[0]
                cells.append(a.cell(f"classifier.{population}.{classifier}.{method}", r, "MAE", source))
        rows.append(cells)
    a.write_table("per_classifier", r"Grouped, clipped MAE by base classifier, under full-coverage fallback. Positive filtering changes available outcomes; all-MCC rows retain nonpositive outcomes.",
        "tab:per_classifier", r"Classifier & Pos. DEAP & Pos. HROCH cap. & Pos. RF & All DEAP & All HROCH cap. & All RF", rows, "lrrrrrr", size="footnotesize")
    source = RANK+"noise_ceiling.csv"
    noise = a.read(source)
    for _, r in noise.iterrows():
        for field in ("mean", "low", "high"):
            a.cell(f"noise.{r.metric}.{field}", r, field, source)
    source = RANK+"deap_permutation_importance.csv"
    importance = a.read(source)
    importance = importance.loc[importance.prediction.eq("clipped")].groupby(["population", "feature"]).MAE_increase.mean()
    for (population, feature), value in importance.items():
        a.value(f"importance.{population}.{feature}", value, source, "MAE_increase", "mean over five folds and ten permutations", digits=4)
    importance_wide = importance.unstack("population").loc[:, ["positive", "all"]]
    importance_wide = importance_wide.loc[importance_wide.abs().max(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(6.3, 4.1), layout="constrained")
    y = np.arange(len(importance_wide))
    for offset, population, label, color in ((-.18, "positive", "Positive MCC", "#314f75"), (.18, "all", "All MCC", "#c16b38")):
        ax.barh(y+offset, importance_wide[population], height=.34, color=color, label=label)
    ax.set_yticks(y, [FEATURE_LABELS.get(name, name) for name in importance_wide.index], fontsize=8)
    ax.invert_yaxis(); ax.axvline(0, color="#555555", linewidth=.7)
    ax.set_xlabel("Change in clipped MAE after permutation", fontsize=9)
    ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True)
    ax.legend(fontsize=8); ax.tick_params(axis="x", labelsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(a.figures/("grouped_deap_sensitivity."+ext), dpi=220)
    plt.close(fig)

    source = CODES+"permutations.csv"
    permutations = a.read(source)
    permutations = permutations.loc[permutations.prediction.eq("y_pred") & ~permutations.optimistic_finite_only]
    rows = []
    for population in ("positive", "all"):
        for method, label in [("HROCH_fixed_DE", "HROCH / DE"), ("HROCH_fixed_EGWO", "HROCH / EGWO"), ("RandomForestRegressor", "RF"), ("GradientBoostingRegressor", "GB")]:
            original = permutations.loc[permutations.population.eq(population) & permutations.method.eq(method) & permutations.family.eq("original")].iloc[0]
            cells = ["Positive" if population == "positive" else "All", label, a.cell(f"codes.{population}.{method}.original", original, "R2", source)]
            for column in ("Model Type", "Regularization", "Prediction Complexity"):
                part = permutations.loc[permutations.population.eq(population) & permutations.method.eq(method) & permutations.column.eq(column)]
                cells.append("["+a.value(f"codes.{population}.{method}.{column}.min", part.R2.min(), source, "R2", "minimum over mappings")+", "+a.value(f"codes.{population}.{method}.{column}.max", part.R2.max(), source, "R2", "maximum over mappings")+"]")
            rows.append(cells)
    a.write_table("code_sensitivity", r"Row-wise sensitivity of clipped $R^2$ to 30 code-mapping draws per descriptor, refitting each method. Ranges are descriptive, not confidence intervals. Model type has 28 unique mappings, regularization 26 and binary inference complexity two. This is not a grouped discovery comparison.",
        "tab:code_sensitivity", r"Population & Predictor & Original & Model-type range & Regularization range & Inference-code range", rows, "llrrrr", size="footnotesize")
    for filename, variant, fields in [("onehot.csv", "onehot_all_codes", ["R2","MAE"]), ("term_split.csv", "term_split", ["R2","MAE"]), ("proc_units.csv", "proc_units_capped", ["R2","MAE"])]:
        source = CODES+filename
        d = a.read(source)
        for _, r in d.loc[d.prediction.eq("y_pred") & ~d.optimistic_finite_only].iterrows():
            for field in fields:
                a.cell(f"ablation.{filename}.{r.population}.{r.method}.{r.variant}.{field}", r, field, source)

    source = LEAK+"preprocessing_summary.csv"
    leakage = a.read(source)
    rows = []
    for _, r in leakage.loc[leakage.scope.eq("dataset") & leakage.reference.eq("mcc_full_replay")].iterrows():
        cells = [tex_escape(r.label)]
        for field in ("mean_absolute_change", "mean_change", "Pearson", "Spearman"):
            cells.append(a.cell(f"leakage.dataset.{r.label}.{field}", r, field, source, digits=4))
        rows.append(cells)
    a.write_table("leakage_datasets", r"Predeclared ten-dataset paired audit: train-only versus matched full-subsample preprocessing, 400 classifier/size/seed runs per dataset. This isolates preprocessing under fixed configurations; comparison directly with archived MCC additionally includes replay drift.",
        "tab:leakage_datasets", r"Dataset & Mean $|\Delta\mathrm{MCC}|$ & Mean $\Delta\mathrm{MCC}$ & Pearson & Spearman", rows, r"p{0.47\textwidth}rrrr", size="footnotesize")
    for _, r in leakage.loc[leakage.scope.eq("pooled")].iterrows():
        for field in ("mean_absolute_change", "mean_change", "Pearson", "Spearman", "share_sign_changed"):
            a.cell(f"leakage.pooled.{r.reference}.{field}", r, field, source, digits=4)
    source = LEAK+"frozen_predictor_metrics.csv"
    frozen = a.read(source)
    frozen = frozen.loc[frozen.primary_heldout_meta_rows & frozen.prediction.eq("y_pred") & ~frozen.optimistic_finite_only]
    rows = []
    for method, label in [("HROCH","HROCH"),("DEAP","DEAP"),("RandomForestRegressor","RF")]:
        cells = [label]
        for descriptor, target in [("archived_full","y_true_archived"),("train_only","y_true_archived"),("archived_full","y_true"),("train_only","y_true"),("train_only_real_nodes","y_true")]:
            r = frozen.loc[frozen.method.eq(method) & frozen.descriptor_source.eq(descriptor) & frozen.target.eq(target)].iloc[0]
            cells.append(a.cell(f"frozen.{method}.{descriptor}.{target}.R2", r, "R2", source))
        rows.append(cells)
    a.write_table("frozen_predictors", r"Clipped $R^2$ for frozen predictors on the same 807 historical positive meta-test rows of the audit datasets. AF: archived-full features; TF: train-only features; TN: train-only features plus measured tree sizes. Old/new refer to archived/replayed train-only MCC targets. These are conditional in-corpus diagnostics, not grouped discovery scores.",
        "tab:frozen_predictors", r"Predictor & AF/old target & TF/old target & AF/new target & TF/new target & TN/new target", rows, "lrrrrr", size="footnotesize")
    source = LEAK+"metafeatures.csv"
    mf = a.read(source)
    rows = []
    for feature, part in mf.groupby("feature"):
        changed = int((~np.isclose(part.train_only, part.recomputed_full, rtol=1e-10, atol=1e-12)).sum())
        rows.append([r"\texttt{"+tex_escape(feature)+"}", a.value("metafeatures.changed."+feature, changed, source,
            "train_only versus recomputed_full", "rtol=1e-10; atol=1e-12; 250 units", integer=True)])
    a.write_table("metafeature_changes", r"Train-only meta-feature changes among 250 dataset/size/seed preparations. Comparison uses the matched full-subsample replay, with relative tolerance $10^{-10}$ and absolute tolerance $10^{-12}$. Fewer training instances naturally change several descriptors.",
        "tab:metafeature_changes", r"Meta-feature & Changed preparations/250", rows, "lr", wide=False, size="footnotesize")
    source = LEAK+"proc_units_measured.csv"
    node_counts = a.read(source)
    rows = []
    for classifier, part in node_counts.loc[node_counts.arm.eq("train_only")].groupby("classifier"):
        cells = [tex_escape(classifier)]
        for field in ("capped_nodes", "measured_nodes"):
            cells.append(a.value(f"nodes.{classifier}.{field}", part[field].median(), source, field, "median; train_only", digits=1))
        rows.append(cells)
    a.write_table("tree_nodes", r"Median capped size proxies and actual fitted node totals across the ten audit datasets, train-only arm. The proxy is not a measured count or a guaranteed node bound under every depth convention. HGB uses separately labelled native node arrays.",
        "tab:tree_nodes", r"Classifier & Capped proxy & Actual nodes", rows, "lrr", wide=False, size="footnotesize")

    source = PARETO+"error_complexity.csv"
    curve = a.read(source)
    curve = curve.loc[curve.prediction.eq("y_pred")]
    rows = []
    for cap in sorted(curve.complexity_budget.unique()):
        cells = [str(cap)]
        for population in ("positive", "all"):
            part = curve.loc[curve.population.eq(population) & curve.complexity_budget.eq(cap)]
            for field in ("R2", "MAE", "mean_selected_nodes"):
                cells.append(a.value(f"pareto.{population}.{cap}.{field}", part[field].mean(), source, field, "mean over all three search seeds", digits=2 if field == "mean_selected_nodes" else 3))
        rows.append(cells)
    a.write_table("pareto", r"Validation-selected node-budget policies: pooled outer-test metrics averaged over all three retained search seeds. Node counts average the selected native weighted-tree lengths, including affine scaling. These are descriptive seed means, not confidence intervals or test-selected best runs.",
        "tab:pareto", r"Budget & Pos. $R^2$ & Pos. MAE & Pos. nodes & All $R^2$ & All MAE & All nodes", rows, "rrrrrrr")
    fig, axes = plt.subplots(1,2,figsize=(7.1,2.7),sharey=True)
    for ax, population in zip(axes,("positive","all")):
        for seed, part in curve.loc[curve.population.eq(population)].groupby("search_seed"):
            part=part.sort_values("complexity_budget")
            ax.plot(part.complexity_budget,part.MAE,marker="o",markersize=3,label=f"Seed {seed}",linewidth=1)
        ax.set_xscale("log",base=2);ax.set_xticks([8,16,32,64,128],[8,16,32,64,128])
        ax.set(title="Positive MCC" if population == "positive" else "All MCC",xlabel="Allowed native node budget")
        ax.grid(alpha=.22);ax.legend(fontsize=7)
    axes[0].set_ylabel("Pooled outer-test MAE, clipped")
    fig.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(a.figures/("pareto_error_complexity."+ext),dpi=220,bbox_inches="tight")
    plt.close(fig)

    source = LEGACY+"diagnostics/directional/hroch_test_derivatives.csv"
    derivatives = a.read(source)
    for column in ("d_gravity","d_nr_outliers"):
        for sign, mask in [("negative",derivatives[column].lt(0)),("positive",derivatives[column].gt(0)),("zero",derivatives[column].eq(0))]:
            a.value(f"derivative.{column}.{sign}",int(mask.sum()),source,column,"historical 4665 test rows",integer=True)
    a.value("derivative.hroch_gt_one",int(derivatives.prediction_raw.gt(1).sum()),source,"prediction_raw","greater than one",integer=True)
    if not derivatives.d_gravity.gt(0).equals(derivatives.prediction_raw.gt(1)):
        raise ValueError("Gravity-sign/output count relationship changed")
    fig,ax=plt.subplots(figsize=(7.1,5.3))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    def box(x,y,w,h,text,color="#e8eef5",fontsize=8):
        patch=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.008",linewidth=.7,
                            facecolor=color,edgecolor="#40556a")
        ax.add_patch(patch);ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fontsize)
    def arrow(start,end):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=9,color="#40556a",linewidth=.8))
    box(.12,.90,.76,.075,"Archived corpus: 65 datasets, 16 classifiers, 19 inputs\nPositive-MCC and all-MCC populations",fontsize=9)
    box(.12,.785,.76,.07,"Frozen target-free outer assignment: five folds of 13 datasets",fontsize=9)
    arrow((.5,.90),(.5,.855))
    box(.045,.65,.59,.085,"Outer training: 52 datasets\nNo held-out outcomes used for fitting",fontsize=9)
    box(.705,.65,.25,.085,"Outer test\n13 datasets",color="#f8e9df",fontsize=9)
    arrow((.35,.785),(.35,.735));arrow((.82,.785),(.82,.735))
    box(.04,.40,.25,.18,"Inner training: 41 datasets\nHROCH: original / capped\nDEAP: three fixed configs\nStructure searches",fontsize=8)
    box(.35,.40,.27,.18,"Inner validation: 11 datasets\nChoose final expression\nusing raw validation MSE",fontsize=8)
    arrow((.20,.65),(.17,.58));arrow((.49,.65),(.49,.58));arrow((.29,.49),(.35,.49))
    box(.69,.40,.27,.18,"Reference regressors\nFour-fold grouped CV\non outer-training datasets",fontsize=8)
    arrow((.62,.65),(.81,.58))
    box(.13,.25,.74,.075,"Refit chosen symbolic coefficients and reference regressors\non all 52 outer-training datasets",fontsize=9)
    arrow((.48,.40),(.48,.325));arrow((.81,.40),(.72,.325))
    box(.13,.105,.74,.085,"Evaluate the held-out datasets once selections are fixed\nTraining-mean nonfinite fallback; training-range clipping\nPool outer-test predictions and assess regression / ranking",color="#e3f0e9",fontsize=8.5)
    arrow((.5,.25),(.5,.19));arrow((.955,.65),(.955,.148));arrow((.955,.148),(.87,.148))
    ax.text(.5,.035,"Fold construction uses descriptors only; the raw-data preparation audit is separate.",
            ha="center",va="center",fontsize=7.5,color="#40556a")
    fig.tight_layout(pad=.2)
    for extension in ("pdf","png"):
        fig.savefig(a.figures/("nested_protocol."+extension),dpi=220,bbox_inches="tight")
    plt.close(fig)
    a.finish()
    print("MANUSCRIPT_ASSETS_COMPLETE:",a.root,"values=",len(a.values))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    generate(parser.parse_args().output_dir.resolve())
