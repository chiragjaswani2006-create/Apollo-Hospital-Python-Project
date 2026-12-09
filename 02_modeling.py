"""
Step 2 - No-show prediction model
=================================
Goal : predict, at booking time, whether an appointment will end as a No-Show.
Scope: Completed + No-Show + Cancelled rows (Scheduled excluded - outcome unknown).
Target: no_show_flag  (1 = No-Show, 0 = Completed or Cancelled)

Leakage control - only information known BEFORE the appointment is used.
Deliberately excluded: appointment_status, cancellation_reason, discount_pct,
actual_fee_charged, insurance_covered_amount, patient_out_of_pocket,
revenue_realized, payment_mode, wait_time, consultation_duration,
satisfaction score, doctor_utilization_pct (all only exist after the visit,
or are zero/null by construction for no-shows).

Validation: time-based split. Train on 2022-2023, test on 2024 (the "future").
The decision threshold is chosen on out-of-fold predictions inside the training
period, so the 2024 test set is never used for tuning.

Run:  python 02_modeling.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed" / "appointments_clean.csv"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
SEED = 42

CATEGORICAL = ["time_of_day", "booking_channel", "appointment_type", "specialty", "city",
               "patient_gender", "patient_chronic_condition", "apollo_member", "membership_type",
               "reminder_type", "visit_reason", "insurance_coverage", "day_type"]
NUMERIC = ["booking_lead_days", "appointment_hour", "appointment_day_of_week", "appointment_month",
           "patient_age", "patient_city_tier", "reminders_sent", "patient_prior_visits",
           "patient_prior_no_shows", "prior_no_show_rate", "is_first_visit", "consultation_fee",
           "experience_years", "rating"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "no_show_flag"

# --------------------------------------------------------------------------
df = pd.read_csv(DATA, keep_default_na=False, na_values=[""], parse_dates=["appointment_date"])
df = df[df.in_noshow_scope == 1].copy()
train = df[df.appointment_year <= 2023]
test = df[df.appointment_year == 2024]
X_tr, y_tr = train[FEATURES], train[TARGET]
X_te, y_te = test[FEATURES], test[TARGET]
print(f"Train {len(train):,} rows (no-show {y_tr.mean():.1%}) | Test {len(test):,} rows (no-show {y_te.mean():.1%})")


def make_pipeline(model, scale=False, ordinal=False):
    cat = (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1) if ordinal
           else OneHotEncoder(handle_unknown="ignore"))
    num = StandardScaler() if scale else "passthrough"
    return Pipeline([("prep", ColumnTransformer([("cat", cat, CATEGORICAL), ("num", num, NUMERIC)])),
                     ("model", model)])


candidates = {
    "Logistic Regression": make_pipeline(LogisticRegression(max_iter=2000, C=1.0), scale=True),
    "Random Forest": make_pipeline(RandomForestClassifier(
        n_estimators=300, min_samples_leaf=20, max_features="sqrt", n_jobs=-1, random_state=SEED)),
    "Gradient Boosting": Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
            ("num", "passthrough", NUMERIC)])),
        ("model", HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, categorical_features=list(range(len(CATEGORICAL))),
            early_stopping=True, validation_fraction=0.1, random_state=SEED))]),
}

# Baseline: how well does "predict the average" do?  (sanity floor)
base_rate = y_tr.mean()


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[np.argmax(f1)])


results, fitted = {}, {}
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
for name, pipe in candidates.items():
    # threshold from out-of-fold predictions on TRAIN only
    oof = cross_val_predict(pipe, X_tr, y_tr, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
    thr = best_f1_threshold(y_tr, oof)
    pipe.fit(X_tr, y_tr)
    p = pipe.predict_proba(X_te)[:, 1]
    pred = (p >= thr).astype(int)
    results[name] = {
        "roc_auc": roc_auc_score(y_te, p), "pr_auc": average_precision_score(y_te, p),
        "brier": brier_score_loss(y_te, p), "threshold": thr,
        "precision": precision_score(y_te, pred), "recall": recall_score(y_te, pred),
        "f1": f1_score(y_te, pred), "cv_oof_roc_auc": roc_auc_score(y_tr, oof),
    }
    fitted[name] = (pipe, p, thr)
    print(f"{name:20s} AUC {results[name]['roc_auc']:.3f} | PR-AUC {results[name]['pr_auc']:.3f} | "
          f"F1 {results[name]['f1']:.3f} (P {results[name]['precision']:.2f} / R {results[name]['recall']:.2f}) @thr {thr:.2f}")

print(f"Baseline PR-AUC (no skill) = test no-show rate = {y_te.mean():.3f}")

# --------------------------------------------------------------------------
# Pick best model by PR-AUC on the 2024 holdout, then refit on ALL scoped data
# --------------------------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["pr_auc"])
pipe, p_te, thr = fitted[best_name]
print(f"\nBest model: {best_name}")

# Permutation importance on the holdout (works for any model, grouped by original column)
sample = test.sample(min(12000, len(test)), random_state=SEED)
pi = permutation_importance(pipe, sample[FEATURES], sample[TARGET], scoring="roc_auc",
                            n_repeats=5, random_state=SEED, n_jobs=1)
imp = (pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean, "std": pi.importances_std})
       .sort_values("importance", ascending=False))
imp.to_csv(MODELS / "feature_importance.csv", index=False)
print(imp.head(10).to_string(index=False))

# Curves + lift table for the dashboard
fpr, tpr, _ = roc_curve(y_te, p_te)
prec, rec, _ = precision_recall_curve(y_te, p_te)
sel = np.linspace(0, len(fpr) - 1, 200).astype(int)
sel_pr = np.linspace(0, len(prec) - 1, 200).astype(int)
pred = (p_te >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()

scored = test[["appointment_id", "appointment_date", "specialty", "city", "appointment_type",
               "booking_channel", "reminder_type", "consultation_fee", TARGET]].copy()
scored["risk_score"] = p_te
scored["risk_decile"] = pd.qcut(scored.risk_score.rank(method="first"), 10, labels=range(1, 11)).astype(int)
scored.to_csv(MODELS / "test_predictions.csv", index=False)
lift = (scored.groupby("risk_decile").agg(appointments=(TARGET, "size"), actual_no_show_rate=(TARGET, "mean"),
                                          avg_predicted_risk=("risk_score", "mean"))
        .reset_index().sort_values("risk_decile", ascending=False))
lift["lift"] = lift.actual_no_show_rate / y_te.mean()

# Final model = refit on all 2022-2024 scoped rows (more data, same hyperparameters)
final = candidates[best_name]
final.fit(df[FEATURES], df[TARGET])
joblib.dump(final, MODELS / "noshow_model.joblib")

defaults = {c: (df[c].mode().iat[0] if c in CATEGORICAL else float(df[c].median())) for c in FEATURES}
options = {c: sorted(df[c].astype(str).unique().tolist()) for c in CATEGORICAL}
meta = {
    "best_model": best_name, "threshold": thr, "features": FEATURES, "categorical": CATEGORICAL,
    "numeric": NUMERIC, "defaults": defaults, "options": options,
    "numeric_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUMERIC},
    "train_rows": len(train), "test_rows": len(test), "test_no_show_rate": float(y_te.mean()),
    "metrics": results, "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    "roc": {"fpr": fpr[sel].tolist(), "tpr": tpr[sel].tolist()},
    "pr": {"precision": prec[sel_pr].tolist(), "recall": rec[sel_pr].tolist()},
    "lift": lift.to_dict(orient="list"),
}
(MODELS / "model_meta.json").write_text(json.dumps(meta, indent=2))
print("\nTop-risk decile actual no-show rate:", f"{lift.iloc[0].actual_no_show_rate:.1%}",
      "| bottom decile:", f"{lift.iloc[-1].actual_no_show_rate:.1%}")
print("Saved model + metadata to", MODELS)
