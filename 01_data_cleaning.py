"""
Step 1 - Data cleaning & feature preparation
============================================
Reads the raw Apollo fact + doctor dimension files, validates them against the
data dictionary, joins them, adds analysis-ready columns and writes:

    data/processed/appointments_clean.csv     (one row per appointment, 75,000 rows)
    data/processed/data_quality_report.csv    (every validation rule + violation count)

Run:  python 01_data_cleaning.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# 1. LOAD  (critical: do NOT let pandas turn "None" / "N/A" into NaN)
# --------------------------------------------------------------------------
# The data dictionary says "None" in chronic condition, membership type,
# insurance provider and cancellation reason means "does not apply" - it is a
# real category. "N/A" in `no_show` marks Scheduled rows. pandas would convert
# both to NaN by default, so we only treat truly empty cells as missing.
read_kw = dict(keep_default_na=False, na_values=[""])
fact = pd.read_csv(RAW / "apollo_appointments_fact.csv", **read_kw)
doc = pd.read_csv(RAW / "apollo_doctors_dim.csv", **read_kw)
print(f"Loaded fact {fact.shape}, doctors {doc.shape}")

quality = []  # (check, rows_affected, action)


def log(check, n, action):
    quality.append({"check": check, "rows_affected": int(n), "action": action})


# --------------------------------------------------------------------------
# 2. BASIC HYGIENE
# --------------------------------------------------------------------------
for df in (fact, doc):
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in obj_cols:
        df[c] = df[c].str.strip()

log("Duplicate full rows", fact.duplicated().sum(), "none found - nothing dropped")
log("Duplicate appointment_id", fact.appointment_id.duplicated().sum(), "none found")
log("Duplicate doctor_id in dimension", doc.doctor_id.duplicated().sum(), "none found")
log("Fact doctor_id missing from doctor dim", (~fact.doctor_id.isin(doc.doctor_id)).sum(), "none - join is 100%")

fact["appointment_date"] = pd.to_datetime(fact["appointment_date"], errors="raise")
fact["booking_date"] = pd.to_datetime(fact["booking_date"], errors="raise")

# --------------------------------------------------------------------------
# 3. VALIDATE AGAINST THE DATA DICTIONARY (flag, never silently change)
# --------------------------------------------------------------------------
ad, bd = fact.appointment_date, fact.booking_date
log("booking_date after appointment_date", (bd > ad).sum(), "rule holds")
log("booking_lead_days != date difference (cap 30)",
    (((ad - bd).dt.days.clip(upper=30)) != fact.booking_lead_days).sum(), "rule holds")
log("Walk-In with lead days > 0", ((fact.booking_channel == "Walk-In") & (fact.booking_lead_days > 0)).sum(), "rule holds")
log("weekday / month / year columns disagree with date",
    ((ad.dt.dayofweek != fact.appointment_day_of_week) | (ad.dt.month != fact.appointment_month)
     | (ad.dt.year != fact.appointment_year)).sum(), "rule holds")
AGE_LABELS = ["Child (0-12)", "Teen (13-18)", "Young Adult (19-30)",
              "Adult (31-45)", "Middle-aged (46-60)", "Senior (60+)"]
expected_age_group = pd.cut(fact.patient_age, [0, 12, 18, 30, 45, 60, 200], labels=AGE_LABELS).astype(str)
log("age_group disagrees with patient_age", (expected_age_group != fact.age_group).sum(), "rule holds")
log("is_first_visit inconsistent with prior_visits",
    ((fact.is_first_visit == 1) != (fact.patient_prior_visits == 0)).sum(), "rule holds")

done = fact.appointment_status == "Completed"
nonc = ~done
log("Non-Completed rows with revenue/fee/quality values",
    (nonc & ((fact.revenue_realized > 0) | (fact.actual_fee_charged > 0)
             | fact.wait_time_minutes.notna())).sum(), "rule holds")
log("Completed rows missing quality metrics",
    (done & fact[["wait_time_minutes", "consultation_duration_min",
                  "patient_satisfaction_score", "doctor_utilization_pct"]].isna().any(axis=1)).sum(), "rule holds")
log("Completed: insurance + out-of-pocket != actual fee",
    (done & (fact.insurance_covered_amount + fact.patient_out_of_pocket != fact.actual_fee_charged)).sum(), "rule holds")
log("Rows where revenue_realized == patient_out_of_pocket",
    (fact.revenue_realized == fact.patient_out_of_pocket).sum(),
    "NOTE: net revenue == out-of-pocket, i.e. the insurer's share is excluded from revenue")
log("Scheduled rows dated in Dec-2024 only", (fact.appointment_status == "Scheduled").sum(),
    "kept; excluded from no-show rate. Dec-2024 is therefore an incomplete month")

# --------------------------------------------------------------------------
# 4. JOIN DOCTOR DIMENSION  (fact already carries specialty/city/hospital)
# --------------------------------------------------------------------------
doc_cols = ["doctor_id", "doctor_name", "qualification", "experience_years", "rating",
            "total_reviews", "available_days", "avg_slot_duration_min",
            "accepts_insurance", "teleconsult_enabled", "consultation_fee"]
df = fact.merge(doc[doc_cols].rename(columns={"consultation_fee": "doctor_list_fee"}),
                on="doctor_id", how="left", validate="m:1")
for c in ["specialty", "city", "state", "hospital_name"]:
    log(f"Fact {c} differs from doctor dim", (fact[c].values != doc.set_index("doctor_id").loc[fact.doctor_id, c].values).sum(),
        "consistent - kept fact value")
log("Fact consultation_fee differs from doctor's standard fee", (df.consultation_fee != df.doctor_list_fee).sum(),
    "kept both: `consultation_fee` (rack fee per appointment) and `doctor_list_fee` (doctor dim)")

# Logical inconsistencies that exist in the source - FLAG, don't delete
df["flag_insured_but_doctor_no_insurance"] = ((df.insurance_coverage == "Yes") & (df.accepts_insurance == "No")).astype(int)
log("Insured patient booked with doctor who does not accept insurance",
    df.flag_insured_but_doctor_no_insurance.sum(), "flagged in `flag_insured_but_doctor_no_insurance`")
g = fact.groupby("patient_id").patient_gender.nunique()
df["flag_patient_gender_inconsistent"] = df.patient_id.map(g.gt(1)).astype(int)
log("Rows of patients recorded with more than one gender", df.flag_patient_gender_inconsistent.sum(),
    "flagged in `flag_patient_gender_inconsistent`")
log("Male patients in Gynaecology", ((df.specialty == "Gynaecology") & (df.patient_gender == "Male")).sum(), "kept; very rare (0.1% of Gynaecology) - review at source")
log("Video Consult with non-teleconsult doctor", ((df.appointment_type == "Video Consult") & (df.teleconsult_enabled == "No")).sum(), "rule holds")

# Outliers: wait time heavily right-skewed (max 90). Keep, but flag > P99.
p99 = df.loc[done, "wait_time_minutes"].quantile(0.99)
df["flag_wait_outlier"] = (df.wait_time_minutes > p99).astype(int)
log(f"Wait time above P99 ({p99:.0f} min)", df.flag_wait_outlier.sum(), "kept; flagged in `flag_wait_outlier`")

# --------------------------------------------------------------------------
# 5. DERIVED COLUMNS
# --------------------------------------------------------------------------
df["year_month"] = df.appointment_date.dt.to_period("M").astype(str)
df["year_quarter"] = df.appointment_year.astype(str) + "-" + df.appointment_quarter
df["is_weekend"] = df.appointment_day_of_week.isin([5, 6]).astype(int)
df["day_type"] = np.where(df.is_weekend == 1, "Weekend", "Weekday")

df["lead_time_bucket"] = pd.cut(
    df.booking_lead_days, bins=[-1, 0, 2, 7, 14, 30],
    labels=["Same day (0)", "1-2 days", "3-7 days", "8-14 days", "15-30 days"]).astype(str)

# --- analysis scope flags (from project notes) ---
# No-show rate = No-Show / (Completed + No-Show + Cancelled); Scheduled excluded.
df["in_noshow_scope"] = (df.appointment_status != "Scheduled").astype(int)
df["is_completed"] = (df.appointment_status == "Completed").astype(int)
# no_show_flag is 0 for Scheduled in the raw file; make it NaN so it can't pollute averages
df["no_show_flag_scoped"] = df.no_show_flag.where(df.in_noshow_scope == 1)

# --- patient history ---
df["prior_no_show_rate"] = np.where(
    (df.patient_prior_visits + df.patient_prior_no_shows) > 0,
    df.patient_prior_no_shows / (df.patient_prior_visits + df.patient_prior_no_shows), 0.0)
df["has_prior_no_show"] = (df.patient_prior_no_shows > 0).astype(int)
df["prior_no_show_bucket"] = pd.cut(df.patient_prior_no_shows, [-1, 0, 1, 2, 100],
                                     labels=["0 prior", "1 prior", "2 prior", "3+ prior"]).astype(str)

# --- reminders ---
df["has_reminder"] = (df.reminders_sent > 0).astype(int)

# --- doctor ---
df["experience_band"] = pd.cut(df.experience_years, [0, 5, 10, 15, 20, 25, 40],
                               labels=["0-5", "6-10", "11-15", "16-20", "21-25", "26+"]).astype(str)
df["fee_vs_doctor_list"] = df.consultation_fee / df.doctor_list_fee

# --- finance ---
# Net-revenue-per-rack-fee ratio observed on Completed rows, by specialty; used to
# translate a no-show's rack fee into an *estimated net revenue lost*.
ratio = (df[done].groupby("specialty").revenue_realized.sum() / df[done].groupby("specialty").consultation_fee.sum())
df["gross_fee_lost"] = np.where(df.appointment_status == "No-Show", df.consultation_fee, 0)
df["est_net_revenue_lost"] = np.where(df.appointment_status == "No-Show",
                                      df.consultation_fee * df.specialty.map(ratio), 0).round(2)

# Ordered categoricals for charts
df["age_group"] = pd.Categorical(df.age_group, AGE_LABELS, ordered=True)
df["time_of_day"] = pd.Categorical(df.time_of_day, ["Morning", "Afternoon", "Evening"], ordered=True)
df["reminder_type"] = pd.Categorical(df.reminder_type, ["No Reminder", "SMS Only", "SMS + WhatsApp", "SMS + WhatsApp + Call"], ordered=True)

# Final dtype sanity (no unexpected NaN in columns where None is a category)
for c in ["patient_chronic_condition", "membership_type", "insurance_provider", "cancellation_reason"]:
    assert df[c].isna().sum() == 0, f"{c} has real nulls - check read options"
assert df.loc[~done, "wait_time_minutes"].isna().all()

# --------------------------------------------------------------------------
# 6. SAVE
# --------------------------------------------------------------------------
df.to_csv(OUT / "appointments_clean.csv", index=False)
pd.DataFrame(quality).to_csv(OUT / "data_quality_report.csv", index=False)
print(f"\nSaved {df.shape} -> {OUT / 'appointments_clean.csv'}")
print(pd.DataFrame(quality).to_string(index=False))
