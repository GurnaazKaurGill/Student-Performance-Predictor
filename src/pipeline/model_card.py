"""
Model card
----------
A model card is a short, standard document stating what a model is for,
what data it learned from, how it performs (including for different
groups), and where it should NOT be used (Mitchell et al., 2019, "Model
Cards for Model Reporting").

Every number here is read from the project's real artifacts and reports,
so the card cannot drift out of date: retrain or re-run an analysis and
the card updates itself. Only the judgement text (intended use, ethics,
recommendations) is written by hand.

Used in two places:
  - GET /model-card feeds the dashboard's Model Card page
  - python -m src.pipeline.model_card writes MODEL_CARD.md for GitHub
"""

import itertools
import json
import os
from datetime import datetime

import joblib
import pandas as pd
import sklearn

from src.models.intervals import load_intervals
from src.pipeline.explain_pipeline import explainer_description

DEVELOPER = "Gurnaaz Kaur Gill"


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _read_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def _final_model_metrics(metrics):
    """RMSE and MAE of whichever model was selected as final."""
    name = metrics["final_model"]
    if "tuned" in name.lower():
        return metrics["tuned_random_forest"]
    return metrics["after_leakage_fix"][name]


def _prediction_span():
    """
    Lowest and highest score the model can output, found by predicting
    every possible combination of the trained input categories. The
    categories come from the fitted encoder, not from a hardcoded list.
    """
    pre = joblib.load("artifacts/preprocessor.pkl")
    model = joblib.load("artifacts/model.pkl")
    columns = {name: cols for name, _, cols in pre.transformers_ if name != "remainder"}
    encoder = pre.named_transformers_["cat"].named_steps["encoder"]

    # The numeric inputs are the two engineered 0/1 flags.
    grid = itertools.product(*encoder.categories_, *[[0, 1]] * len(columns["num"]))
    frame = pd.DataFrame(list(grid), columns=columns["cat"] + columns["num"])
    predictions = model.predict(pre.transform(frame))
    return round(float(predictions.min()), 1), round(float(predictions.max()), 1), len(frame)


def _group_summary(audit):
    """For each audited feature: where error and range coverage are best and worst."""
    rows = []
    for group, part in audit.groupby("group", sort=False):
        best, worst = part.loc[part["rmse"].idxmin()], part.loc[part["rmse"].idxmax()]
        entry = {
            "group": group,
            "rmse_lowest": {"category": best["category"], "value": float(best["rmse"])},
            "rmse_highest": {"category": worst["category"], "value": float(worst["rmse"])},
            "smallest_group": int(part["count"].min()),
        }
        if "interval_coverage" in part and part["interval_coverage"].notna().all():
            low = part.loc[part["interval_coverage"].idxmin()]
            entry["coverage_lowest"] = {
                "category": low["category"], "value": float(low["interval_coverage"])
            }
        rows.append(entry)
    return rows


def build_model_card() -> dict:
    metrics = _read_json("artifacts/metrics.json")
    if metrics is None:
        raise FileNotFoundError("Train the model first: python -m src.pipeline.training_pipeline")

    intervals = load_intervals()
    comparison = _read_csv("reports/model_comparison.csv")
    audit = _read_csv("reports/fairness_audit.csv")
    ablation = _read_csv("reports/feature_ablation.csv")

    final = metrics["final_model"]
    scores = _final_model_metrics(metrics)
    trained = datetime.fromtimestamp(os.path.getmtime("artifacts/model.pkl")).strftime("%d %b %Y")
    low, high, n_combos = _prediction_span()

    r2 = baseline_rmse = None
    if comparison is not None:
        match = comparison[comparison["model"].str.lower() == final.lower()]
        if len(match):
            r2 = float(match.iloc[0]["test_r2"])
        base = comparison[comparison["model"].str.lower().str.contains("baseline")]
        if len(base):
            baseline_rmse = float(base.iloc[0]["test_rmse"])

    # ---------------- performance ----------------
    overall = [
        {"label": "Test RMSE", "value": f"{scores['rmse']:.2f}"},
        {"label": "Test MAE", "value": f"{scores['mae']:.2f}"},
    ]
    if r2 is not None:
        overall.append({"label": "Test R²", "value": f"{r2:.2f}"})
    if baseline_rmse is not None:
        overall.append({"label": "Baseline RMSE (guess the average)", "value": f"{baseline_rmse:.2f}"})
    if intervals:
        overall.append({
            "label": f"{intervals['level']:.0%} prediction range: actual coverage",
            "value": f"{intervals['test_coverage']:.1%}",
        })
        overall.append({"label": "Average range width", "value": f"{intervals['test_avg_width']:.1f} points"})

    groups = _group_summary(audit) if audit is not None else []

    # ---------------- limitations (numbers come from the reports) ----------------
    limitations = []
    if r2 is not None and baseline_rmse is not None:
        limitations.append(
            f"Weak predictive power. The model explains about {r2:.0%} of the variation in math "
            f"scores (R² {r2:.2f}). Its test RMSE of {scores['rmse']:.2f} compares with "
            f"{baseline_rmse:.2f} for simply guessing the average."
        )
    limitations.append(
        f"Narrow output range. Across all {n_combos} possible input combinations the model predicts "
        f"between {low} and {high}, so it cannot identify exceptionally strong or weak students."
    )
    if audit is not None:
        worst = audit.loc[audit["rmse"].idxmax()]
        has_cov = "interval_coverage" in audit and audit["interval_coverage"].notna().all()
        lowc = audit.loc[audit["interval_coverage"].idxmin()] if has_cov else None
        if has_cov and (lowc["group"], lowc["category"]) == (worst["group"], worst["category"]):
            text = (f"Uneven reliability across groups. Both error and range reliability are worst for "
                    f"{worst['group']}: {worst['category']} (RMSE {worst['rmse']:.2f}; the prediction "
                    f"range covers {worst['interval_coverage']:.0%} of true scores).")
        else:
            text = (f"Uneven reliability across groups. Error is highest for {worst['group']}: "
                    f"{worst['category']} (RMSE {worst['rmse']:.2f})")
            if has_cov:
                text += (f", and the prediction range is least reliable for {lowc['group']}: "
                         f"{lowc['category']} (it covers {lowc['interval_coverage']:.0%} of true scores)")
            text += "."
        limitations.append(text)
        small = int((audit["count"] < 25).sum())
        limitations.append(
            f"Small groups. {small} of the {len(audit)} audited categories contain fewer than 25 "
            f"test students, so their figures are noisy and should not be over-interpreted."
        )
    limitations += [
        "Trained on generated data, so the patterns may reflect how the data was produced rather "
        "than real students. Results should not be assumed to hold for any real school.",
        "The model captures statistical association, not cause. Explanations describe how the "
        "model behaves, not why a student performs as they do.",
        "The prediction range has the same width for every student, although error differs by group.",
        "Not deployed: there is no authentication, monitoring or drift detection.",
    ]

    # ---------------- ethics ----------------
    ethics = [
        "Gender and race/ethnicity are model inputs. The fairness audit shows the model's "
        "reasoning, error and prediction-range coverage all differ across their categories.",
    ]
    if ablation is not None:
        race = ablation[ablation["feature"].str.contains("Race")]
        if len(race):
            ethics.append(
                f"Removing race/ethnicity raises cross-validated error by only "
                f"{float(race.iloc[0]['increase_pct']):.1f}%, so the accuracy cost of dropping it is small."
            )
    ethics += [
        "Lunch type is the most influential feature and may act as a proxy for household income, "
        "so relying on it risks penalising students for family circumstances.",
        "Student records are sensitive personal data, often about minors. Real use would need "
        "consent, minimal retention and compliance with applicable law, such as India's Digital "
        "Personal Data Protection Act, 2023.",
    ]

    # ---------------- data ----------------
    data_notes = [
        "The dataset's cited source is a 'generated data' page, so it should be treated as "
        "synthetic: patterns in it may reflect how it was generated rather than real students.",
        "Race/ethnicity is recorded as anonymised groups A to E with no published meaning.",
        f"reading_score and writing_score are excluded because they come from the same exam sitting "
        f"as the target and would not be known in advance (data leakage). An earlier version that "
        f"used them reported an RMSE of {metrics['before_leakage']['linear_regression']['rmse']}, "
        f"against {scores['rmse']:.2f} once they were removed.",
    ]

    return {
        "title": "Student Performance Predictor: Model Card",
        "details": [
            {"label": "Developer", "value": f"{DEVELOPER}, internship project"},
            {"label": "Model", "value": f"{final} (scikit-learn {sklearn.__version__})"},
            {"label": "Task", "value": "Regression: predict a student's math score (0 to 100)"},
            {"label": "Inputs", "value": "Gender, race/ethnicity, parental level of education, lunch type, test preparation course"},
            {"label": "Trained", "value": trained},
            {"label": "Explanations", "value": explainer_description(joblib.load("artifacts/model.pkl"))},
        ],
        "intended_use": {
            "primary": [
                "Study and demonstrate how background and preparation factors relate to math scores in a small public dataset.",
                "Show how a prediction can come with an explanation, an uncertainty range and a fairness audit.",
            ],
            "users": [
                "The author, instructors and reviewers of this project.",
                "Students learning about interpretable and responsible machine learning.",
            ],
            "out_of_scope": [
                "Making or informing decisions about real students, such as grading, placement, allocating support or labelling a student as at risk.",
                "Use on any other population, school or country without retraining and revalidation.",
                "Drawing conclusions about the ability of any demographic group.",
            ],
        },
        "data": {
            "name": "Students Performance in Exams",
            "size": f"{metrics['train_set_size'] + metrics['test_set_size']:,} students "
                    f"({metrics['train_set_size']} for training, {metrics['test_set_size']} held out for testing)",
            "notes": data_notes,
        },
        "performance": {"overall": overall, "groups": groups},
        "limitations": limitations,
        "ethics": ethics,
        "recommendations": [
            "Do not use this model to make decisions about individual students.",
            "Retrain and revalidate on real data from the target institution before any real use.",
            "Remove race/ethnicity unless there is a clear, documented justification for keeping it.",
            "Always show the prediction range with the prediction, and report accuracy for each group.",
            "Monitor input drift and per-group error after any deployment.",
        ],
    }


def render_markdown(card: dict) -> str:
    out = [f"# {card['title']}", ""]

    out += ["## Model details", ""]
    out += [f"- **{d['label']}:** {d['value']}" for d in card["details"]]

    use = card["intended_use"]
    out += ["", "## Intended use", "", "**Primary uses**", ""]
    out += [f"- {x}" for x in use["primary"]]
    out += ["", "**Intended users**", ""] + [f"- {x}" for x in use["users"]]
    out += ["", "**Out of scope**", ""] + [f"- {x}" for x in use["out_of_scope"]]

    data = card["data"]
    out += ["", "## Data", "", f"- **Dataset:** {data['name']}", f"- **Size:** {data['size']}"]
    out += [f"- {x}" for x in data["notes"]]

    perf = card["performance"]
    out += ["", "## Performance", ""]
    out += [f"- **{m['label']}:** {m['value']}" for m in perf["overall"]]
    if perf["groups"]:
        out += ["", "### Accuracy and reliability by group", "",
                "| Feature | Lowest RMSE | Highest RMSE | Lowest range coverage | Smallest group |",
                "|---|---|---|---|---|"]
        for g in perf["groups"]:
            cov = g.get("coverage_lowest")
            cov_text = f"{cov['category']} ({cov['value']:.0%})" if cov else "n/a"
            out.append(
                f"| {g['group']} | {g['rmse_lowest']['category']} ({g['rmse_lowest']['value']:.2f}) "
                f"| {g['rmse_highest']['category']} ({g['rmse_highest']['value']:.2f}) "
                f"| {cov_text} | {g['smallest_group']} students |"
            )

    out += ["", "## Limitations", ""] + [f"- {x}" for x in card["limitations"]]
    out += ["", "## Ethical considerations", ""] + [f"- {x}" for x in card["ethics"]]
    out += ["", "## Recommendations", ""] + [f"- {x}" for x in card["recommendations"]]
    out += ["", "---", "",
            "Generated by `python -m src.pipeline.model_card` from the project's real artifacts and reports.", ""]
    return "\n".join(out)


def main():
    markdown = render_markdown(build_model_card())
    with open("MODEL_CARD.md", "w", encoding="utf-8") as f:
        f.write(markdown)
    print(markdown)
    print("\nSaved to MODEL_CARD.md")


if __name__ == "__main__":
    main()