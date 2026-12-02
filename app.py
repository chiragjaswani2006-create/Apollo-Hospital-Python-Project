"""
Apollo Appointments - Analytics & No-Show Prediction Dashboard
Run:  streamlit run app.py
(first run 01_data_cleaning.py and 02_modeling.py)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Apollo Appointments Analytics", page_icon="🏥", layout="wide")

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed" / "appointments_clean.csv"
MODELS = ROOT / "models"

COLORS = {"Completed": "#2a9d8f", "No-Show": "#e63946", "Cancelled": "#f4a261", "Scheduled": "#8d99ae"}
BLUE, RED = "#1d6fa5", "#e63946"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
LEAD_ORDER = ["Same day (0)", "1-2 days", "3-7 days", "8-14 days", "15-30 days"]
PRIOR_NS_ORDER = ["0 prior", "1 prior", "2 prior", "3+ prior"]
AGE_ORDER = ["Child (0-12)", "Teen (13-18)", "Young Adult (19-30)", "Adult (31-45)", "Middle-aged (46-60)", "Senior (60+)"]
TOD_ORDER = ["Morning", "Afternoon", "Evening"]
REM_ORDER = ["No Reminder", "SMS Only", "SMS + WhatsApp", "SMS + WhatsApp + Call"]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def show(fig, **kw):
    """st.plotly_chart that works across Streamlit versions."""
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), title_font_size=15)
    try:
        st.plotly_chart(fig, width="stretch", **kw)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, **kw)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def inr(x):
    if pd.isna(x):
        return "-"
    if abs(x) >= 1e7:
        return f"₹{x / 1e7:,.2f} Cr"
    if abs(x) >= 1e5:
        return f"₹{x / 1e5:,.2f} L"
    return f"₹{x:,.0f}"


def pct(x, d=1):
    return "-" if pd.isna(x) else f"{x * 100:.{d}f}%"


@st.cache_data(show_spinner="Loading data...")
def load_data():
    df = pd.read_csv(DATA, keep_default_na=False, na_values=[""], low_memory=False,
                     parse_dates=["appointment_date", "booking_date"])
    df["age_group"] = pd.Categorical(df.age_group, AGE_ORDER, ordered=True)
    return df


@st.cache_resource
def load_model():
    meta = json.loads((MODELS / "model_meta.json").read_text())
    return joblib.load(MODELS / "noshow_model.joblib"), meta


def scope(d):
    """Rows used for no-show rate: Completed + No-Show + Cancelled (Scheduled excluded)."""
    return d[d.in_noshow_scope == 1]


def rate_table(d, col):
    s = scope(d)
    return (s.groupby(col, observed=True)
            .agg(appointments=("no_show_flag", "size"), no_shows=("no_show_flag", "sum"),
                 no_show_rate=("no_show_flag", "mean")).reset_index())


def rate_chart(d, col, title, order=None, horizontal=False, height=380):
    t = rate_table(d, col)
    if t.empty:
        st.info("No data for current filters.")
        return t
    t[col] = t[col].astype(str)
    if order is None:
        t = t.sort_values("no_show_rate", ascending=horizontal)
    avg = scope(d).no_show_flag.mean()
    if horizontal:
        fig = px.bar(t, x="no_show_rate", y=col, orientation="h", text="no_show_rate",
                     hover_data=["appointments", "no_shows"], title=title, height=height)
        fig.update_traces(texttemplate="%{x:.1%}", marker_color=BLUE)
        fig.update_xaxes(tickformat=".0%", title="No-show rate")
        fig.add_vline(x=avg, line_dash="dash", line_color="grey", annotation_text=f"avg {avg:.1%}")
        if order:
            fig.update_yaxes(categoryorder="array", categoryarray=order[::-1])
    else:
        fig = px.bar(t, x=col, y="no_show_rate", text="no_show_rate",
                     hover_data=["appointments", "no_shows"], title=title, height=height)
        fig.update_traces(texttemplate="%{y:.1%}", marker_color=BLUE)
        fig.update_yaxes(tickformat=".0%", title="No-show rate")
        fig.add_hline(y=avg, line_dash="dash", line_color="grey", annotation_text=f"avg {avg:.1%}")
        if order:
            fig.update_xaxes(categoryorder="array", categoryarray=order)
    show(fig)
    return t


def best_worst(t, col, min_n=100):
    t = t[t.appointments >= min_n].sort_values("no_show_rate")
    if len(t) >= 2:
        lo, hi = t.iloc[0], t.iloc[-1]
        st.caption(f"Highest: **{hi[col]}** ({pct(hi.no_show_rate)}) · Lowest: **{lo[col]}** ({pct(lo.no_show_rate)})")


# ----------------------------------------------------------------------------
# load + sidebar filters
# ----------------------------------------------------------------------------
if not DATA.exists():
    st.error("Cleaned data not found. Run `python 01_data_cleaning.py` first.")
    st.stop()

raw = load_data()

st.sidebar.title("🏥 Filters")
years = st.sidebar.multiselect("Year", sorted(raw.appointment_year.unique()), default=sorted(raw.appointment_year.unique()))
specs = st.sidebar.multiselect("Specialty", sorted(raw.specialty.unique()))
cities = st.sidebar.multiselect("City", sorted(raw.city.unique()))
types = st.sidebar.multiselect("Appointment type", sorted(raw.appointment_type.unique()))
chans = st.sidebar.multiselect("Booking channel", sorted(raw.booking_channel.unique()))
st.sidebar.caption("Leave a filter empty to include everything.")

df = raw[raw.appointment_year.isin(years)] if years else raw
if specs:
    df = df[df.specialty.isin(specs)]
if cities:
    df = df[df.city.isin(cities)]
if types:
    df = df[df.appointment_type.isin(types)]
if chans:
    df = df[df.booking_channel.isin(chans)]

st.sidebar.metric("Appointments in view", f"{len(df):,}")
st.sidebar.info(
    "**Metric rules**\n\n"
    "• No-show rate = No-Show ÷ (Completed + No-Show + Cancelled); *Scheduled excluded*.\n\n"
    "• Revenue & quality metrics use *Completed* rows only.\n\n"
    "• 'None' in chronic condition / membership / insurance is a real category, not missing.")

st.title("Apollo Appointments - Analytics Dashboard")
if df.empty:
    st.warning("No appointments match the current filters.")
    st.stop()
comp = df[df.is_completed == 1]  # Completed only

tabs = st.tabs(["📈 Overview", "🚫 No-Show Analysis", "🔔 Reminders & Engagement", "👥 Segmentation",
                "💰 Financial", "🩺 Doctors & Quality", "🤖 Prediction Model"])

# ============================================================================
# 1. OVERVIEW
# ============================================================================
with tabs[0]:
    ns_rate = scope(df).no_show_flag.mean()
    c = st.columns(5)
    c[0].metric("Appointments", f"{len(df):,}")
    c[1].metric("No-show rate", pct(ns_rate))
    c[2].metric("Completion rate", pct((scope(df).appointment_status == "Completed").mean()))
    c[3].metric("Net revenue (Completed)", inr(comp.revenue_realized.sum()))
    c[4].metric("Avg satisfaction", f"{comp.patient_satisfaction_score.mean():.2f} / 5" if len(comp) else "-")

    st.subheader("Volume trend")
    l, r = st.columns([3, 2])
    monthly = df.groupby("year_month").size().reset_index(name="appointments")
    fig = px.line(monthly, x="year_month", y="appointments", markers=True, title="Appointments per month")
    fig.update_xaxes(title="", tickangle=-45)
    with l:
        show(fig)
    quarterly = df.groupby("year_quarter").size().reset_index(name="appointments")
    fig = px.bar(quarterly, x="year_quarter", y="appointments", text="appointments", title="Appointments per quarter")
    fig.update_traces(marker_color=BLUE)
    fig.update_xaxes(title="")
    with r:
        show(fig)

    seas = df.groupby(["appointment_month", "appointment_year"]).size().reset_index(name="appointments")
    seas["appointment_year"] = seas.appointment_year.astype(str)
    fig = px.line(seas, x="appointment_month", y="appointments", color="appointment_year", markers=True,
                  title="Seasonality: month-of-year by year")
    fig.update_xaxes(dtick=1, title="Month")
    show(fig)

    st.subheader("Outcomes & channel mix")
    l, r = st.columns(2)
    out = df.appointment_status.value_counts().reset_index()
    out.columns = ["status", "appointments"]
    fig = px.pie(out, names="status", values="appointments", hole=0.5, color="status",
                 color_discrete_map=COLORS, title="Appointment outcomes")
    with l:
        show(fig)
        st.caption("Scheduled rows are future-dated (Dec-2024) and have no outcome yet.")
    ch = df.booking_channel.value_counts().reset_index()
    ch.columns = ["channel", "appointments"]
    ch["share"] = ch.appointments / ch.appointments.sum()
    fig = px.bar(ch, x="channel", y="appointments", text=ch.share.map("{:.1%}".format), title="Volume by booking channel")
    fig.update_traces(marker_color=BLUE)
    with r:
        show(fig)
    mix = df.groupby(["appointment_year", "booking_channel"]).size().reset_index(name="n")
    mix["share"] = mix.n / mix.groupby("appointment_year").n.transform("sum")
    mix["appointment_year"] = mix.appointment_year.astype(str)
    fig = px.bar(mix, x="appointment_year", y="share", color="booking_channel", text=mix.share.map("{:.0%}".format),
                 title="Channel mix by year (share of appointments)")
    fig.update_yaxes(tickformat=".0%")
    show(fig)

    with st.expander("Data quality report (from cleaning step)"):
        q = ROOT / "data" / "processed" / "data_quality_report.csv"
        if q.exists():
            table(pd.read_csv(q))

# ============================================================================
# 2. NO-SHOW ANALYSIS
# ============================================================================
with tabs[1]:
    st.subheader("Where does no-show risk concentrate?")
    l, r = st.columns(2)
    with l:
        t = rate_chart(df, "specialty", "No-show rate by specialty", horizontal=True, height=460)
        best_worst(t, "specialty")
    with r:
        t = rate_chart(df, "city", "No-show rate by city", horizontal=True, height=460)
        best_worst(t, "city")

    st.subheader("Timing: lead time, slot, weekday")
    l, r = st.columns(2)
    with l:
        rate_chart(df, "lead_time_bucket", "No-show rate by booking lead time", order=LEAD_ORDER)
    with r:
        rate_chart(df, "time_of_day", "No-show rate by time of day", order=TOD_ORDER)
    l, r = st.columns(2)
    with l:
        rate_chart(df, "appointment_day", "No-show rate by weekday", order=WEEKDAYS)
    with r:
        rate_chart(df, "day_type", "Weekday vs weekend", order=["Weekday", "Weekend"])

    s = scope(df)
    hm = s.pivot_table(index="time_of_day", columns="lead_time_bucket", values="no_show_flag",
                       aggfunc="mean", observed=True).reindex(index=TOD_ORDER, columns=LEAD_ORDER)
    fig = px.imshow(hm, text_auto=".1%", color_continuous_scale="Reds", aspect="auto",
                    title="No-show rate: time of day × booking lead time")
    show(fig)

    st.subheader("Appointment type & booking channel")
    l, r = st.columns(2)
    with l:
        rate_chart(df, "appointment_type", "No-show rate by appointment type")
    with r:
        rate_chart(df, "booking_channel", "No-show rate by booking channel")

# ============================================================================
# 3. REMINDERS & ENGAGEMENT
# ============================================================================
with tabs[2]:
    st.subheader("Do reminders work?")
    t = rate_table(df, "reminder_type")
    base = t.loc[t.reminder_type == "No Reminder", "no_show_rate"]
    if len(base):
        base = base.iat[0]
        t["abs_reduction_pts"] = (base - t.no_show_rate) * 100
        t["relative_reduction"] = (base - t.no_show_rate) / base
    t["reminder_type"] = t.reminder_type.astype(str)
    l, r = st.columns([3, 2])
    fig = px.bar(t, x="reminder_type", y="no_show_rate", text="no_show_rate", title="No-show rate by reminder type",
                 hover_data=["appointments"])
    fig.update_traces(texttemplate="%{y:.1%}", marker_color=BLUE)
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(categoryorder="array", categoryarray=REM_ORDER)
    with l:
        show(fig)
    with r:
        if "relative_reduction" in t:
            best = t.sort_values("no_show_rate").iloc[0]
            st.metric("Best reminder bundle", best.reminder_type,
                      f"-{best.abs_reduction_pts:.1f} pts vs no reminder" if best.reminder_type != "No Reminder" else None)
            disp = t[["reminder_type", "appointments", "no_show_rate", "abs_reduction_pts", "relative_reduction"]].copy()
            disp["no_show_rate"] = disp.no_show_rate.map(pct)
            disp["relative_reduction"] = disp.relative_reduction.map(pct)
            disp["abs_reduction_pts"] = disp.abs_reduction_pts.round(1)
            table(disp)

    st.subheader("Does history predict behaviour?")
    l, r = st.columns(2)
    with l:
        rate_chart(df, "prior_no_show_bucket", "No-show rate by number of prior no-shows", order=PRIOR_NS_ORDER)
        st.caption("Small groups at 3+ prior no-shows are noisy - hover to see counts.")
    with r:
        rate_chart(df, "patient_prior_visits", "No-show rate by number of prior completed visits",
                   order=sorted(df.patient_prior_visits.unique().tolist()))

    st.subheader("Members & repeat patients")
    l, r, r2 = st.columns(3)
    with l:
        rate_chart(df, "apollo_member", "Apollo member vs non-member", order=["No", "Yes"], height=340)
    with r:
        rate_chart(df, "membership_type", "By membership tier", order=["None", "Apollo Silver", "Apollo Gold"], height=340)
    with r2:
        tmp = df.assign(patient_visit=np.where(df.is_first_visit == 1, "First-time", "Repeat"))
        rate_chart(tmp, "patient_visit", "First-time vs repeat patients", order=["First-time", "Repeat"], height=340)
    fs = scope(df)
    ft = fs[fs.is_first_visit == 1].no_show_flag.mean()
    rp = fs[fs.is_first_visit == 0].no_show_flag.mean()
    if pd.notna(ft) and pd.notna(rp):
        st.warning(f"First-time patients no-show at **{pct(ft)}** vs **{pct(rp)}** for repeat patients - by far the strongest "
                   "single driver in this dataset (also the top feature in the prediction model).")

# ============================================================================
# 4. SEGMENTATION
# ============================================================================
with tabs[3]:
    st.subheader("Who no-shows?")
    c1, c2, c3 = st.columns(3)
    with c1:
        rate_chart(df, "age_group", "By age group", order=AGE_ORDER, height=400)
    with c2:
        rate_chart(df, "patient_gender", "By gender", height=400)
    with c3:
        rate_chart(df, "patient_chronic_condition", "By chronic condition ('None' = no condition)", height=400)

    st.subheader("Visit reasons")
    vr = rate_table(df, "visit_reason").sort_values("appointments")
    fig = px.bar(vr, x="appointments", y="visit_reason", orientation="h", color="no_show_rate",
                 color_continuous_scale="Reds", title="Visit reasons: volume (bar) and no-show rate (colour)",
                 hover_data={"no_show_rate": ":.1%"}, height=500)
    fig.update_coloraxes(colorbar_tickformat=".0%")
    show(fig)
    best_worst(vr, "visit_reason")

    st.subheader("Age distribution within specialties")
    pick = [x for x in ["Paediatrics", "Gynaecology", "Psychiatry"] if x in set(df.specialty)]
    if pick:
        sub = df[df.specialty.isin(pick)]
        fig = px.histogram(sub, x="patient_age", color="specialty", facet_col="specialty", nbins=34,
                           title="Patient age distribution", height=340)
        fig.update_layout(showlegend=False)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        show(fig)
        table(sub.groupby("specialty").patient_age.describe().round(1).reset_index())
    else:
        st.info("Paediatrics / Gynaecology / Psychiatry are not in the current filter selection.")

# ============================================================================
# 5. FINANCIAL
# ============================================================================
with tabs[4]:
    st.caption("Revenue columns are zero for non-Completed rows, so everything below is scoped to **Completed** appointments, "
               "except the revenue-lost estimate which uses No-Show rows.")
    lost_net, lost_gross = df.est_net_revenue_lost.sum(), df.gross_fee_lost.sum()
    realized = comp.revenue_realized.sum()
    c = st.columns(4)
    c[0].metric("Net revenue realized", inr(realized))
    c[1].metric("Est. net revenue lost to no-shows", inr(lost_net))
    c[2].metric("Gross rack fees of no-shows", inr(lost_gross))
    c[3].metric("Lost as % of potential", pct(lost_net / (realized + lost_net)) if realized + lost_net else "-")
    st.caption("Est. net revenue lost = no-show rack fee × the observed net-revenue-per-rack-fee ratio of Completed visits "
               "in the same specialty (accounts for discounts and the insurer's share).")

    l, r = st.columns(2)
    lost = (df[df.appointment_status == "No-Show"].groupby("specialty").est_net_revenue_lost.sum()
            .sort_values().reset_index())
    fig = px.bar(lost, x="est_net_revenue_lost", y="specialty", orientation="h", title="Est. revenue lost to no-shows by specialty",
                 height=440)
    fig.update_traces(marker_color=RED)
    fig.update_xaxes(title="₹")
    with l:
        show(fig)
    lc = (df[df.appointment_status == "No-Show"].groupby("year_quarter").est_net_revenue_lost.sum().reset_index())
    fig = px.bar(lc, x="year_quarter", y="est_net_revenue_lost", title="Est. revenue lost to no-shows by quarter", height=440)
    fig.update_traces(marker_color=RED)
    fig.update_xaxes(title="")
    with r:
        show(fig)

    st.subheader("Average revenue per completed appointment")
    if len(comp):
        l, r = st.columns(2)
        a = comp.groupby("specialty").revenue_realized.mean().sort_values().reset_index()
        fig = px.bar(a, x="revenue_realized", y="specialty", orientation="h", title="By specialty", height=440)
        fig.update_traces(marker_color=BLUE)
        fig.update_xaxes(title="Avg ₹ per completed visit")
        with l:
            show(fig)
        a = comp.groupby("appointment_type").revenue_realized.mean().reset_index()
        fig = px.bar(a, x="appointment_type", y="revenue_realized", text=a.revenue_realized.map("₹{:,.0f}".format),
                     title="By appointment type", height=440)
        fig.update_traces(marker_color=BLUE)
        with r:
            show(fig)
        hm = comp.pivot_table(index="specialty", columns="appointment_type", values="revenue_realized", aggfunc="mean")
        show(px.imshow(hm.round(0), text_auto=",.0f", color_continuous_scale="Blues", aspect="auto",
                       title="Avg revenue: specialty × appointment type", height=480))

        st.subheader("Cities & payment mix")
        l, r = st.columns(2)
        cy = comp.groupby("city").revenue_realized.sum().sort_values().reset_index()
        fig = px.bar(cy, x="revenue_realized", y="city", orientation="h", title="Net revenue by city", height=500)
        fig.update_traces(marker_color=BLUE)
        fig.update_xaxes(title="₹")
        with l:
            show(fig)
        pm = comp.payment_mode.value_counts().reset_index()
        pm.columns = ["payment_mode", "appointments"]
        fig = px.pie(pm, names="payment_mode", values="appointments", hole=0.45, title="Payment mode mix (completed visits)")
        with r:
            show(fig)

        st.subheader("Insurance and out-of-pocket")
        ins = comp.groupby("insurance_coverage").agg(
            avg_fee_charged=("actual_fee_charged", "mean"), avg_insurer_paid=("insurance_covered_amount", "mean"),
            avg_out_of_pocket=("patient_out_of_pocket", "mean"), visits=("appointment_id", "size")).reset_index()
        l, r = st.columns(2)
        m = ins.melt(id_vars=["insurance_coverage", "visits"],
                     value_vars=["avg_fee_charged", "avg_insurer_paid", "avg_out_of_pocket"])
        fig = px.bar(m, x="insurance_coverage", y="value", color="variable", barmode="group",
                     title="Average fee split: insured vs uninsured", labels={"value": "₹", "insurance_coverage": "Insurance coverage"})
        with l:
            show(fig)
        insd = comp[comp.insurance_coverage == "Yes"]
        if len(insd):
            pv = insd.groupby("insurance_provider").agg(
                visits=("appointment_id", "size"), avg_fee=("actual_fee_charged", "mean"),
                avg_insurer_paid=("insurance_covered_amount", "mean"), avg_out_of_pocket=("patient_out_of_pocket", "mean"))
            pv["insurer_share_of_fee"] = pv.avg_insurer_paid / pv.avg_fee
            with r:
                st.markdown("**By insurance provider (insured, completed)**")
                disp = pv.round(0).reset_index()
                disp["insurer_share_of_fee"] = pv.insurer_share_of_fee.map(pct).values
                table(disp)
        st.info("Note: in this dataset `revenue_realized` equals `patient_out_of_pocket` on every row, so Apollo's net revenue "
                "excludes the insurer's share of the fee.")
    else:
        st.info("No Completed appointments in the current filters.")

# ============================================================================
# 6. DOCTORS & QUALITY
# ============================================================================
with tabs[5]:
    st.caption("Wait time, duration, satisfaction and utilisation exist only for **Completed** appointments.")
    if comp.empty:
        st.info("No Completed appointments in the current filters.")
    else:
        c = st.columns(4)
        c[0].metric("Avg wait", f"{comp.wait_time_minutes.mean():.1f} min")
        c[1].metric("Avg consultation", f"{comp.consultation_duration_min.mean():.1f} min")
        c[2].metric("Avg satisfaction", f"{comp.patient_satisfaction_score.mean():.2f}")
        c[3].metric("Avg doctor utilisation", f"{comp.doctor_utilization_pct.mean():.1f}%")

        l, r = st.columns(2)
        u = comp.groupby("specialty").doctor_utilization_pct.mean().sort_values().reset_index()
        fig = px.bar(u, x="doctor_utilization_pct", y="specialty", orientation="h", text="doctor_utilization_pct",
                     title="Avg doctor utilisation by specialty", height=460)
        fig.update_traces(texttemplate="%{x:.1f}%", marker_color=BLUE)
        fig.update_xaxes(title="Utilisation %", range=[0, 100])
        with l:
            show(fig)
            st.caption(f"Highest: **{u.iloc[-1].specialty}** ({u.iloc[-1].doctor_utilization_pct:.1f}%) · "
                       f"Lowest: **{u.iloc[0].specialty}** ({u.iloc[0].doctor_utilization_pct:.1f}%)")
        w = comp.groupby("specialty").wait_time_minutes.mean().sort_values().reset_index()
        fig = px.bar(w, x="wait_time_minutes", y="specialty", orientation="h", text="wait_time_minutes",
                     title="Avg wait time by specialty (min)", height=460)
        fig.update_traces(texttemplate="%{x:.1f}", marker_color=BLUE)
        with r:
            show(fig)

        l, r = st.columns(2)
        wt = comp.groupby("time_of_day", observed=True).wait_time_minutes.mean().reindex(TOD_ORDER).reset_index()
        fig = px.bar(wt, x="time_of_day", y="wait_time_minutes", text="wait_time_minutes", title="Avg wait by time of day")
        fig.update_traces(texttemplate="%{y:.1f}", marker_color=BLUE)
        with l:
            show(fig)
        hm = comp.pivot_table(index="specialty", columns="time_of_day", values="wait_time_minutes", aggfunc="mean",
                              observed=True).reindex(columns=TOD_ORDER)
        with r:
            show(px.imshow(hm.round(1), text_auto=".1f", color_continuous_scale="Oranges", aspect="auto",
                           title="Avg wait (min): specialty × time of day"))

        st.subheader("Consultation duration vs satisfaction")
        bins = pd.cut(comp.consultation_duration_min, [0, 10, 15, 20, 25, 30, 60],
                      labels=["≤10", "11-15", "16-20", "21-25", "26-30", "30+"])
        ds = comp.groupby(bins, observed=True).agg(avg_satisfaction=("patient_satisfaction_score", "mean"),
                                                   visits=("appointment_id", "size")).reset_index()
        ds.columns = ["duration_min", "avg_satisfaction", "visits"]
        l, r = st.columns([3, 2])
        fig = px.line(ds, x="duration_min", y="avg_satisfaction", markers=True, title="Avg satisfaction by consultation length (min)",
                      hover_data=["visits"])
        fig.update_yaxes(range=[1, 5])
        with l:
            show(fig)
        with r:
            c1 = comp.consultation_duration_min.corr(comp.patient_satisfaction_score, method="spearman")
            c2 = comp.wait_time_minutes.corr(comp.patient_satisfaction_score, method="spearman")
            st.metric("Duration ↔ satisfaction (Spearman)", f"{c1:+.2f}")
            st.metric("Wait time ↔ satisfaction (Spearman)", f"{c2:+.2f}")
            st.caption("Correlation, not causation. |ρ| < 0.1 means a negligible relationship.")

        st.subheader("Doctor experience vs fee (joined with doctor dimension)")
        docs = df.drop_duplicates("doctor_id")[["doctor_id", "specialty", "experience_years", "doctor_list_fee", "rating"]]
        if len(docs) > 3:
            raw_corr = docs.experience_years.corr(docs.doctor_list_fee)
            resid = docs.doctor_list_fee - docs.groupby("specialty").doctor_list_fee.transform("mean")
            within_corr = docs.experience_years.corr(resid)
            l, r = st.columns([3, 2])
            fig = px.scatter(docs, x="experience_years", y="doctor_list_fee", color="specialty", hover_data=["doctor_id", "rating"],
                             title=f"Doctors: experience vs standard fee (n={len(docs)})", opacity=0.75, height=460)
            k, b = np.polyfit(docs.experience_years, docs.doctor_list_fee, 1)
            xs = np.array([docs.experience_years.min(), docs.experience_years.max()])
            fig.add_trace(go.Scatter(x=xs, y=k * xs + b, mode="lines", name="Overall trend", line=dict(color="black", dash="dash")))
            with l:
                show(fig)
            with r:
                st.metric("Correlation (all doctors)", f"{raw_corr:+.2f}")
                st.metric("Correlation within specialty", f"{within_corr:+.2f}")
                st.caption("The 'within specialty' value removes the effect of specialty (e.g. cardiologists charge more than GPs) "
                           "to isolate what experience adds.")
            eb = df.assign(experience_band=pd.Categorical(df.experience_band, ["0-5", "6-10", "11-15", "16-20", "21-25", "26+"], ordered=True))
            eb = eb.groupby("experience_band", observed=True).agg(avg_fee_charged=("consultation_fee", "mean"),
                                                                 doctors=("doctor_id", "nunique")).reset_index()
            fig = px.bar(eb, x="experience_band", y="avg_fee_charged", text=eb.avg_fee_charged.map("₹{:,.0f}".format),
                         hover_data=["doctors"], title="Avg consultation fee by doctor experience band (years)")
            fig.update_traces(marker_color=BLUE)
            show(fig)

# ============================================================================
# 7. PREDICTION MODEL
# ============================================================================
with tabs[6]:
    if not (MODELS / "noshow_model.joblib").exists():
        st.error("Model not found. Run `python 02_modeling.py` first.")
    else:
        model, meta = load_model()
        mt = meta["metrics"][meta["best_model"]]
        st.markdown(
            f"**Model:** {meta['best_model']} · trained on 2022-2023 ({meta['train_rows']:,} appointments), "
            f"tested on 2024 ({meta['test_rows']:,}). Only information known **at booking time** is used (no leakage).")
        c = st.columns(5)
        c[0].metric("ROC-AUC", f"{mt['roc_auc']:.3f}")
        c[1].metric("PR-AUC", f"{mt['pr_auc']:.3f}", f"base rate {meta['test_no_show_rate']:.3f}", delta_color="off")
        c[2].metric("Precision", f"{mt['precision']:.2f}")
        c[3].metric("Recall", f"{mt['recall']:.2f}")
        c[4].metric("F1", f"{mt['f1']:.2f}")

        st.subheader("Model comparison (2024 holdout)")
        cmp = pd.DataFrame(meta["metrics"]).T.reset_index().rename(columns={"index": "model"})
        table(cmp[["model", "roc_auc", "pr_auc", "precision", "recall", "f1", "threshold"]].round(3))

        l, r = st.columns(2)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=meta["roc"]["fpr"], y=meta["roc"]["tpr"], name="Model", line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(dash="dash", color="grey")))
        fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate", height=380)
        with l:
            show(fig)
        lift = pd.DataFrame(meta["lift"])
        lift["decile"] = lift.risk_decile.map(lambda d: f"D{d}" + (" (highest risk)" if d == 10 else ""))
        fig = px.bar(lift, x="decile", y="actual_no_show_rate", text="actual_no_show_rate",
                     title="Actual no-show rate by predicted-risk decile", height=380)
        fig.update_traces(texttemplate="%{y:.0%}", marker_color=RED)
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(autorange="reversed", title="")
        with r:
            show(fig)

        l, r = st.columns(2)
        imp = pd.read_csv(MODELS / "feature_importance.csv").head(12).sort_values("importance")
        fig = px.bar(imp, x="importance", y="feature", orientation="h", height=420,
                     title="Permutation importance (drop in ROC-AUC when shuffled)")
        fig.update_traces(marker_color=BLUE)
        with l:
            show(fig)
        cm = meta["confusion"]
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig = px.imshow(z, text_auto=",", x=["Pred: attend", "Pred: no-show"], y=["Actual: attend", "Actual: no-show"],
                        color_continuous_scale="Blues", title=f"Confusion matrix @ threshold {meta['threshold']:.2f}", height=420)
        with r:
            show(fig)

        st.subheader("🎯 Score a new booking")
        o, dflt = meta["options"], meta["defaults"]

        def idx(col, val=None):
            val = dflt[col] if val is None else val
            return o[col].index(val) if val in o[col] else 0

        with st.form("scorer"):
            a, b, c3 = st.columns(3)
            spec = a.selectbox("Specialty", o["specialty"], index=idx("specialty"))
            city = a.selectbox("City", o["city"], index=idx("city"))
            vreason = a.selectbox("Visit reason", o["visit_reason"], index=idx("visit_reason"))
            atype = b.selectbox("Appointment type", o["appointment_type"], index=idx("appointment_type"))
            chan = b.selectbox("Booking channel", o["booking_channel"], index=idx("booking_channel"))
            rem = b.selectbox("Reminder type", [x for x in REM_ORDER if x in o["reminder_type"]], index=2)
            tod = c3.selectbox("Time of day", TOD_ORDER, index=0)
            weekend = c3.checkbox("Weekend appointment")
            lead = c3.slider("Booking lead time (days)", 0, 30, 3)
            a, b, c3 = st.columns(3)
            first = a.checkbox("First-ever visit for this patient")
            prior_v = a.number_input("Prior completed visits", 0, 20, 1)
            prior_ns = b.number_input("Prior no-shows", 0, 10, 0)
            age = b.slider("Patient age", 1, 85, 38)
            member = c3.selectbox("Apollo member", ["No", "Yes"])
            fee = c3.number_input("Consultation fee (₹)", 300, 6000, int(dflt["consultation_fee"]), step=100)
            go_btn = st.form_submit_button("Predict no-show risk")

        if go_btn:
            if first:
                prior_v = 0
            row = dict(dflt)
            hour = {"Morning": 10, "Afternoon": 14, "Evening": 17}[tod]
            row.update({
                "specialty": spec, "city": city, "visit_reason": vreason, "appointment_type": atype, "booking_channel": chan,
                "reminder_type": rem, "reminders_sent": REM_ORDER.index(rem), "time_of_day": tod, "appointment_hour": hour,
                "day_type": "Weekend" if weekend else "Weekday", "appointment_day_of_week": 5 if weekend else 2,
                "booking_lead_days": lead, "is_first_visit": int(first), "patient_prior_visits": prior_v,
                "patient_prior_no_shows": prior_ns,
                "prior_no_show_rate": prior_ns / (prior_v + prior_ns) if (prior_v + prior_ns) else 0.0,
                "patient_age": age, "apollo_member": member,
                "membership_type": "None" if member == "No" else ("Apollo Silver" if dflt["membership_type"] == "None" else dflt["membership_type"]),
                "consultation_fee": fee,
            })
            if chan == "Walk-In":
                row["booking_lead_days"] = 0
            p = float(model.predict_proba(pd.DataFrame([row])[meta["features"]])[0, 1])
            thr = meta["threshold"]
            l, r = st.columns([1, 2])
            fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                         title={"text": "No-show probability"},
                                         gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if p >= thr else "#2a9d8f"},
                                                "threshold": {"line": {"color": "black", "width": 3}, "value": thr * 100}}))
            fig.update_layout(height=260)
            with l:
                show(fig)
            with r:
                if p >= thr:
                    st.error(f"**High risk** ({p:.0%} vs decision threshold {thr:.0%}). Suggested actions: "
                             "send the full SMS + WhatsApp + Call reminder bundle, confirm the slot a day before, "
                             "and consider an overbooking buffer or a waitlist backfill.")
                else:
                    st.success(f"**Lower risk** ({p:.0%} vs decision threshold {thr:.0%}). Standard reminders are fine.")
                st.caption(f"Baseline no-show rate in 2024 holdout: {meta['test_no_show_rate']:.1%}. "
                           "Unspecified inputs (membership tier, chronic condition, gender, insurance) use typical values.")
