"""Seven views over the existing RetailIQ analyses."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from .data import ART, ROOT, DEMO, audit, compute, lines, read

TEAL, NAVY = "#087971", "#36567e"


def fmt(x, digits: int = 2, unit: str = "") -> str:
    return "Unavailable" if x is None else f"{x:,.{digits}f}{unit}"


def pval(x: float) -> str:
    return "below numerical precision" if x == 0 else f"{x:.4g}"


def cards(items: dict) -> None:
    with st.container(horizontal=True, gap="small"):
        for label, value in items.items():
            with st.container(width="stretch"):
                st.metric(label, value, border=True)


def table(rows) -> None:
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame.columns = [str(c).replace("_pct", " (%)").replace("_", " ").title()
                         .replace("Auc", "ROC-AUC").replace("Mape", "MAPE") for c in frame]
        st.dataframe(frame, hide_index=True, width="stretch")


def warn(result: dict) -> None:
    for w in result.get("warnings", []):
        st.warning(w)


def overview(v: int, params: dict, r: dict) -> None:
    k = r["overall"][0]
    cards({"Revenue": fmt(k["revenue"],0), "Total profit": fmt(k["total_profit"],0),
           "Profit margin": fmt(k["margin_pct"],2,"%"), "Unique orders": fmt(k["orders"],0),
           "Avg. order value": fmt(k["average_order_value"]), "Return rate": fmt(k["return_pct"],2,"%")})
    a, b = st.columns([1.8, 1])
    with a.container(border=True):
        st.markdown("**Monthly revenue and profit**")
        df = pd.DataFrame(r["monthly"]).rename(columns={"total_profit":"Profit","revenue":"Revenue"})
        if not df.empty:
            df["period"] = pd.to_datetime(df.period)
            chart = alt.Chart(df.melt("period", var_name="Measure", value_name="Amount")).mark_line(
                strokeWidth=2.5, point=len(df)<4).encode(
                x=alt.X("period:T", title=None, axis=alt.Axis(format="%b %y", tickCount=6)),
                y=alt.Y("Amount:Q", title=None, axis=alt.Axis(format="~s")),
                color=alt.Color("Measure:N", scale=alt.Scale(domain=["Revenue","Profit"],range=[TEAL,NAVY]),
                                legend=alt.Legend(orient="top",title=None)),
                tooltip=[alt.Tooltip("period:T",format="%b %Y"), "Measure", alt.Tooltip("Amount",format=",.2f")])
            st.altair_chart(chart.properties(height=245), width="stretch")
    with b.container(border=True):
        st.markdown("**Revenue by region**")
        bars = alt.Chart(pd.DataFrame(r["region"])).encode(
            y=alt.Y("region:N", sort="-x", title=None),
            x=alt.X("revenue:Q", title=None, axis=alt.Axis(format="~s",tickCount=4)),
            tooltip=["region", alt.Tooltip("revenue",format=",.2f")])
        st.altair_chart(bars.mark_bar(color=TEAL, cornerRadiusEnd=4, size=24).properties(height=205), width="stretch")
        top = max(r["region"], key=lambda x:x["revenue"])
        st.caption(f"{top['region']} leads the selection with {top['revenue']:,.0f} in sales.")
    st.markdown(f"**{k['loss_pct']:.2f}% of lines were unprofitable** · {k['loss_lines']:,} of {k['lines']:,} lines. "
                f"{k['returned_orders']:,} distinct orders were returned.")
    left, right = st.columns([1.4,1])
    with left:
        dim = st.segmented_control("Performance", ["Category","Region"], default="Category") or "Category"
        table(pd.DataFrame(r[dim.lower()])[[dim.lower(),"revenue","total_profit","margin_pct","orders"]].round(2))
    with right:
        st.markdown("**Annual sales and growth**")
        table([{"year":x["yr"],"revenue":fmt(x["revenue"]),"YoY (%)":fmt(x["growth_pct"])} for x in r["annual"]])
    st.caption("Amounts use workbook units. Return rate counts distinct orders. Growth requires a comparable prior year.")


def quality(v: int, params: dict, r: dict) -> None:
    df = lines(v, params)
    late = int(((df.ship_date-df.order_date).dt.days > 7).sum())
    st.subheader("Selected order lines")
    cards({"Lines":f"{len(df):,}", "Orders":f"{df.order_id.nunique():,}",
           "Over seven days": f"{late:,}", "Warning share":f"{late/len(df):.2%}"})
    st.subheader("Full workbook · independent of filters")
    data = read(ROOT/"report.json").get("validation") or audit(v)
    (st.warning if data["above_seven"] else st.info)(f"{data['above_seven']:,} of {data['rows']:,} order lines have shipping durations exceeding seven days. "
               "The cause is unverified. Records were preserved and these durations were excluded from predictive features.")
    cards({"Rows × columns":f"{data['rows']:,} × {data['columns']}", "Missing cells":sum(data["missing"].values()),
           "Duplicate rows":data["duplicates"], "Duplicate IDs":data["duplicate_ids"],
           "Customers":data["customers"], "Orders":f"{data['orders']:,}"})
    cal = data["calendar"]
    st.write(f"Calendar covers {cal['start'][:10]} to {cal['end'][:10]} with {cal['unique_dates']:,} unique dates. "
             f"Unmatched order dates: {data['order_date']['unmatched_lines']}. Unmatched ship dates: {data['ship_date']['unmatched_lines']}.")
    for col, dim in zip(st.columns(2), ["region","category"]):
        with col:
            table([{dim:k,"lines":n} for k,n in data[dim].items()])
    table([{k:data[k] for k in ["invalid_sales","invalid_discount","invalid_quantity","invalid_returns","mixed_returns","negative_days"]}])
    with st.expander("Full validation report"):
        # Rejected cells can include personal information. Show only their counts.
        st.json(dict(data,rejected={k:len(x) for k,x in data.get("rejected",{}).items()},
                     calendar=dict(cal,rejected={k:len(x) for k,x in cal.get("rejected",{}).items()})))


def statistics(v: int, params: dict, r: dict) -> None:
    from analysis.statistical_analysis import figures
    corr, reg = [compute(v,params,t) for t in ("corr","regional")]
    warn(corr)
    st.subheader("Discount and line profit")
    for col, name in zip(st.columns(2), ["Pearson","Spearman"]):
        if name in corr:
            item = corr[name]
            col.metric(name, fmt(item["coefficient"],4), border=True)
            col.caption(f"n = {corr['n']:,} · p = {pval(item['p'])} · {item['interpretation']}")
    st.caption(corr["limitations"])
    plots = figures(lines(v,params))
    for col, name in zip(st.columns(2), ["scatter","histogram"]):
        if name in plots:
            col.pyplot(plots[name])
    st.subheader("Regional order profit")
    warn(reg)
    if "method" not in reg:
        return
    st.write(f"**{reg['method']}** · statistic {reg['statistic']:.3f} · p = {pval(reg['p'])} · "
             f"{reg['effect']['name']} {reg['effect']['value']:.4f}")
    st.write(reg["interpretation"])
    st.caption("Significance alone does not establish a large business effect. Compare the effect size and group summaries.")
    table([dict(region=k, **{c: pval(x) if c=="shapiro_p" else round(x,4) for c,x in g.items()})
           for k,g in reg["groups"].items()])
    st.pyplot(plots["region"])
    with st.expander("Assumptions, hypotheses and pairwise tests", expanded=True):
        st.write(corr["assumptions"], reg["assumptions"], reg["limitations"])
        st.write("H₀ · "+reg["null"], "H₁ · "+reg["alternative"])
        st.write(f"Median-centered Levene statistic {reg['levene']['statistic']:.3f}, p = {pval(reg['levene']['p'])}. "
                 f"α = {reg['alpha']}. "+reg["rationale"])
        table([dict(x, groups=" / ".join(x["groups"]), p=pval(x["p"]), holm_p=pval(x["holm_p"])) for x in reg["pairwise"]])


def forecasting(v: int, params: dict, r: dict) -> None:
    from analysis.forecasting import figures
    f = compute(v,params,"forecast")
    st.caption("Historical projection for 2018 · The workbook contains only four annual cycles, 2014–2017.")
    warn(f)
    if "future" not in f:
        return
    h, future = f["holdout"], f["future"]
    st.write(f"Training {' to '.join(f['training_range'])}  ·  Holdout {' to '.join(f['holdout_range'])}")
    cards({"Selected method":f["methods"][f["selected"]], "RMSE improvement vs baseline":fmt(h["improvement_pct"],2,"%")})
    table([{"Model":f["methods"][k],"MAE":round(x["mae"],2),"RMSE":round(x["rmse"],2),
            "MAPE (%)":fmt(x["mape_pct"])} for k,x in h["metrics"].items()])
    plots = figures(f)
    st.pyplot(plots["sales"])
    st.subheader("2018 projections · approximate 95% prediction intervals")
    table(pd.DataFrame({k:future[k] for k in ["periods","point","lower","upper"]}).round(2))
    with st.expander("Training diagnostics and interval methodology"):
        d = f["diagnostics"]
        st.write(f"Residual mean {d['mean']:.2f}, SD {d['sd']:,.2f}. Ljung-Box lag {d['lag']}, "
                 f"Q {fmt(d.get('q'))}, p {fmt(d.get('p'),4)}. "+d["interpretation"])
        st.write(future["method"], f["assumptions"], f["limitations"])
        if not DEMO:
            st.write("In the original private full fit, level and trend smoothing are near zero and seasonal smoothing is zero. "
                 "Shocks barely change later states, so simulated widths are nearly constant. Filtered fits can differ.")
        for k in ["residuals","errors","acf"]:
            st.pyplot(plots[k])

def classification() -> None:
    risk = read(ART / "risk.json")
    st.caption("Fixed 2017 evaluation · All regions and categories · Sidebar filters do not apply.")
    if not risk or "holdout" not in risk:
        st.warning("Missing classification results. Run python app.py --phase3 locally.")
        return
    st.write("Class 1 is a line with negative profit. Trained on 2014–2016, validated in expanding annual folds, tested on 2017.")
    counts = risk["counts"]
    total = sum(x["lines"] for x in counts.values())
    losses = sum(x["losses"] for x in counts.values())
    st.write(f"{losses:,} loss lines ({losses/total:.2%}) · {total-losses:,} nonnegative lines")
    table([dict(model=k,cv_f1=round(risk["cv"][k],4),
                **{("average precision" if m=="ap" else m):round(x,4) for m,x in row.items() if m!="confusion"})
           for k,row in risk["holdout"].items()])
    winner = risk["winner"]
    best = max(risk["holdout"],key=lambda k:risk["holdout"][k]["f1"])
    names = {"default":"Default forest","optimized":"Optimized forest","logistic":"Logistic regression","dummy":"Majority baseline"}
    st.info(f"{names[winner]} won on validation F1. {names[best]} led on 2017 F1. "
            "Selection stays fixed to avoid choosing on the holdout.")
    with st.expander("Features and optimization"):
        st.write("Included · "+", ".join(risk["features"]))
        st.write("Excluded · Profit-derived fields, sales, returns, shipment outcomes, IDs and personal data. "
                 "Ship mode must already be selected. Order IDs only check split boundaries.")
        st.write(f"Optuna · {risk['study']['completed']} trials · best validation F1 {risk['study']['f1']:.4f}")
        st.json(risk["study"]["best"])
    for pair in [("confusion","importance"),("roc","pr"),("history","stability")]:
        for col, key in zip(st.columns(2),pair):
            path = ART / (key+".png")
            if path.is_file():
                col.image(str(path), width="stretch")
            else:
                col.warning("Missing chart. Run python app.py --phase3.")
    st.caption("Feature importance measures impurity reduction and cannot establish causal effects.")
    table(risk["seeds"])
    st.caption(risk["interpretation"])


def ml(v: int, params: dict, r: dict) -> None:
    a, b = st.tabs(["Anomaly Detection", "Profit-Risk Classification"])
    with a:
        pct = st.radio("Contamination (%)", [1,2,5], index=[1,2,5].index(st.session_state.get("rate",2)), horizontal=True)
        st.session_state.rate = pct
        result = compute(v,params,"review",str(pct))
        warn(result)
        if "count" in result:
            from analysis.anomaly_detection import figures
            cards({"Analyzed":f"{result['n']:,}", "Flagged":result["count"], "Review share":fmt(result["pct"],2,"%")})
            st.caption("Contamination influences the share flagged. These are unusual transactions for review. Their cause is unknown.")
            for col, fig in zip(st.columns(2),figures(lines(v,params),result).values()):
                col.pyplot(fig)
            table([{k:x[k] for k in ["region","category","sales","profit","quantity","discount","score"]}
                   for x in result["flagged"]])
    with b:
        classification()


def health(v: int, params: dict, r: dict) -> None:
    a,b = st.columns(2)
    dim = a.radio("Compare", ["Region","Category"], horizontal=True).lower()
    mode = b.radio("Weights", ["Default","Equal","Profit-focused"], horizontal=True).split("-")[0].lower()
    result = compute(v,params,"health",dim)
    warn(result)
    if not result["groups"]:
        return
    st.write(f"{result['year']} compared with {result['previous']} · "
             + " · ".join(f"{k.title()} {w:.0%}" for k,w in result["weights"][mode].items()))
    groups = result["groups"]
    scores = pd.DataFrame([dict(group=k,rank=x["ranks"][mode],index=x["indices"][mode]) for k,x in groups.items()]).sort_values("rank")
    bars = alt.Chart(scores).encode(y=alt.Y("group:N", sort="-x",title=None),
        x=alt.X("index:Q",scale=alt.Scale(domain=[0,110]),title="Relative score out of 100"))
    st.altair_chart((bars.mark_bar(color=TEAL,size=28) + bars.mark_text(align="left",dx=5,color=NAVY)
        .encode(text=alt.Text("index:Q",format=".2f"))).properties(height=200),width="stretch")
    table(scores.round(2))
    st.caption("Min–max scaling compares eligible peers within the selection. Lower discounts and returns score higher. "
               "Ties across all peers receive 50. Zero indicates lowest relative performance and does not establish business failure.")
    for field,label in [("raw","Raw measures (%)"),("scores","Normalized component scores"),("indices","Weight sensitivity")]:
        st.markdown("**"+label+"**")
        table([dict(group=k, **{c:round(y*(100 if field=="raw" else 1),2) for c,y in x[field].items()},
                    **({c+" rank":y for c,y in x["ranks"].items()} if field=="indices" else {})) for k,x in groups.items()])
    st.caption("Weights are illustrative. Changing the comparison group can change every score.")


def insights(v: int, params: dict, r: dict) -> None:
    from analysis import ai_insights as ai
    from analysis.llm_providers import model_name
    focus = st.selectbox("Insight focus", ai.FOCI)
    idx = ai.FOCI.index(focus)
    provider = st.selectbox("Insight source", ["Rule-based"] if DEMO else ["Rule-based","Gemini","OpenAI"])
    model = model_name(provider) if provider != "Rule-based" else ""
    if provider != "Rule-based":
        st.caption("Configured model · "+(model or "Not configured")+" · Account compatibility checked only on generation.")
    try:
        extra = {}
        if idx in (1,5):
            extra["regional"] = compute(v,params,"regional")
        if idx in (2,5):
            extra["forecast"] = compute(v,params,"forecast")
        if idx in (3,5):
            extra["risk"] = read(ART/"risk.json")
            extra["review"] = compute(v,params,"review",str(st.session_state.get("rate",2)))
            st.caption("Classification uses the fixed 2017 holdout. Only transaction review follows the filters.")
        if idx in (4,5):
            extra["health"] = {dim:compute(v,params,"health",dim) for dim in ["region","category"]}
        facts = ai.context(params,r,compute(v,params,"corr") if idx in (1,5) else {},focus,**extra)
    except ValueError:
        st.warning("Unsupported scope. External generation disabled.")
        return
    st.caption("Rule-based insights run locally without a provider request." if provider=="Rule-based" else
               "Only selected aggregate metrics and scope are shared on explicit generation. "
               "The provider prioritizes facts and actions. RetailIQ formats the figures locally.")
    with st.expander("Preview sanitized analytical context"):
        st.json(facts)
    if st.button("Generate AI Insights", type="primary"):
        with st.spinner("Preparing briefing…"):
            st.session_state.brief = (v, facts, ai.generate(facts,provider), model)
    if "brief" in st.session_state:
        old_v, old, result, previous_model = st.session_state.brief
        st.markdown("**"+old.get("focus","Business overview")+"**")
        if old_v != v or old != facts:
            st.warning("Earlier scope · These insights do not describe the current selection. Generate again to update.")
        st.caption("Source · "+result["source"] + (" · "+previous_model if result["source"] in ["OpenAI","Gemini"] else ""))
        st.caption(" · ".join(", ".join(map(str,values)) or "All "+key for key,values in old["scope"].items()))
        st.subheader(result["summary"])
        for key in ["observations","actions","limitations"]:
            st.markdown("**"+key.title()+"**")
            for sentence in result[key]:
                st.markdown("- "+sentence)
        st.caption("Metrics · "+", ".join(result["references"]))
