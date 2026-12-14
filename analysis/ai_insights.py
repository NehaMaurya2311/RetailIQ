"""Bounded aggregate context and validated insight selection."""
import json
import math
import logging

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import llm_providers as providers

logger = logging.getLogger(__name__)

SCOPES = {"regions": ["Central", "East", "South", "West"],
          "categories": ["Furniture", "Office Supplies", "Technology"],
          "years": [2014, 2015, 2016, 2017]}
LABELS = {"revenue": "Revenue", "total_profit": "Total profit", "margin_pct": "Profit margin",
          "orders": "Distinct orders", "average_order_value": "Average order value",
          "return_pct": "Returned orders as a share of orders", "loss_pct": "Unprofitable line share",
          "growth_pct": "Latest year sales growth", "spearman": "Discount–profit rank correlation"}
ACTIONS = {
    "loss_pct": "Review the product and discount mix on loss-making lines before changing prices.",
    "return_pct": "Compare return patterns by category and check which orders drive the difference.",
    "margin_pct": "Compare margins across categories alongside their revenue contribution.",
    "growth_pct": "Compare the same months across years before adjusting inventory.",
    "spearman": "Check discount bands within each category before testing pricing changes.",
    "average_order_value": "Compare basket sizes across regions to investigate order value."}
LIMITS = ["Figures reflect the selected order lines. Category filters can include partial orders.",
          "Association cannot establish causation. Multiple lines can share an order."]


FOCI = ["Business overview", "Statistical findings", "Sales forecasting",
        "Machine learning findings", "Business health", "Executive summary"]
BUSINESS = tuple(LABELS)[:-1]
LABELS.update(pearson="Pearson correlation", test_stat="Regional test statistic",
              test_p="Regional test p-value", effect="Regional effect size",
              improvement_pct="Historical RMSE reduction vs seasonal naive",
              projection="Historical 2018 projected sales", review_count="Unusual lines for review",
              analyzed="Lines screened", contamination_pct="Review setting",
              fixed_gain="Validation F1 gain from tuning", fixed_f1="Selected model F1",
              fixed_auc="Selected model ROC-AUC", fixed_ap="Selected model average precision",
              fixed_precision="Selected model precision", fixed_recall="Selected model recall")
for method in ["naive","hw"]:
    for field in ["mae","rmse","mape_pct"]:
        LABELS[method+"_"+field] = ("Seasonal naive" if method=="naive" else "Holt-Winters")+" "+field.split("_")[0].upper()
for metric in ["f1","auc"]:
    for field in ["mean","sd"]:
        LABELS[f"fixed_{metric}_{field}"] = f"Five-seed {metric.upper()} {field}"
for group in SCOPES["regions"]+SCOPES["categories"]:
    for field in ["score","rank","equal","profit"]:
        LABELS[group.lower().replace(" ","_")+"_"+field] = group+" BHI "+{
            "score":"score", "rank":"rank", "equal":"equal-weight rank","profit":"profit-focused rank"}[field]
ACTIONS.update(pearson=ACTIONS["spearman"],effect="Compare effect size and regional distributions before acting.",
               improvement_pct="Compare holdout errors before relying on seasonal patterns.",
               projection="Stress-test inventory decisions against the historical prediction intervals.",
               review_count="Investigate unusual lines individually before drawing conclusions.",
               fixed_f1="Review missed losses and false alerts on the fixed historical evaluation.")
for key in LABELS:
    if key.endswith("_score"):
        ACTIONS[key]="Check whether equal and profit-focused weights change the leading group."


class Plan(BaseModel):
    """Provider selects facts and paired actions. All displayed values are local."""
    model_config = ConfigDict(extra="forbid", strict=True)
    summary: str
    observations: list[str] = Field(min_length=1, max_length=4)
    actions: list[str] = Field(min_length=1, max_length=2)
    limitations: list[str] = Field(min_length=1, max_length=2)
    references: list[str] = Field(min_length=1, max_length=7)


def context(filters: dict, report: dict, correlations: dict, focus: str = FOCI[0], *,
            regional=None, forecast=None, review=None, risk=None, health=None) -> dict:
    """Project only verified scope values and named scalar aggregates."""
    scope = {}
    for key, allowed in SCOPES.items():
        values = filters.get(key) or []
        if any(v not in allowed for v in values):
            raise ValueError("Unsupported scope")
        scope[key] = [v for v in allowed if v in values]
    idx = FOCI.index(focus)
    metrics, notes = {}, [LIMITS[0]]
    if idx in (0,5):
        overall = report["overall"][0]
        metrics.update({k:overall.get(k) for k in BUSINESS})
        metrics["growth_pct"] = (report["annual"] or [{}])[-1].get("growth_pct")
    if idx in (1,5):
        reg = regional or {}
        for name in ["Pearson","Spearman"]:
            metrics[name.lower()] = correlations.get(name,{}).get("coefficient")
        metrics.update(test_stat=reg.get("statistic"),test_p=reg.get("p"),effect=reg.get("effect",{}).get("value"))
        notes.append(LIMITS[1])
        if reg.get("method") in ("Kruskal-Wallis","ANOVA","Welch ANOVA"):
            notes.append(reg["method"]+(" compares distributions. Effect is rank epsilon squared."
                         if reg["method"]=="Kruskal-Wallis" else " compares means. Effect is descriptive eta squared."))
    if idx in (2,5):
        f = forecast or {}
        holdout = f.get("holdout",{})
        point = f.get("future",{}).get("point",[])
        metrics.update(improvement_pct=holdout.get("improvement_pct"),
                       projection=sum(point) if len(point)==12 and all(type(x) in (float,int) for x in point) else None)
        if idx==2:
            for method in ["naive","hw"]:
                for field in ["mae","rmse","mape_pct"]:
                    metrics[method+"_"+field] = holdout.get("metrics",{}).get(method,{}).get(field)
        notes.append("2017 holdout, historical 2018 projection only. Four annual cycles limit interval reliability."
                     if point else "Forecast unavailable. Check for 48 consecutive months.")
    if idx in (3,5):
        a, model = review or {}, risk or {}
        rate = a.get("params",{}).get("contamination")
        metrics.update(review_count=a.get("count"), analyzed=a.get("n"),
                       contamination_pct=rate*100 if type(rate) in (float,int) else None)
        scores = model.get("holdout",{}).get(model.get("winner"),{})
        for name in (["f1","auc","precision","recall","ap"] if idx==3 else ["f1"]):
            metrics["fixed_"+name] = scores.get(name)
        if idx==3:
            cv = model.get("cv",{})
            metrics["fixed_gain"] = cv["optimized"]-cv["default"] if "optimized" in cv and "default" in cv else None
            for key in ["f1","auc"]:
                for field in ["mean","sd"]:
                    metrics[f"fixed_{key}_{field}"] = model.get("stability",{}).get(key,{}).get(field)
        notes.append("Review counts depend on contamination. Fixed model metrics ignore filters and use pre-2017 validation or 2017 evaluation.")
    if idx in (4,5):
        for dim in ["region","category"]:
            h = (health or {}).get(dim,{})
            groups = h.get("groups",{})
            for group in SCOPES[dim+"s" if dim=="region" else "categories"]:
                row = groups.get(group,{})
                if idx==5 and row.get("ranks",{}).get("default")!=1:
                    continue
                prefix = group.lower().replace(" ","_")+"_"
                metrics[prefix+"score"] = row.get("indices",{}).get("default")
                if idx==4:
                    for name in ["default","equal","profit"]:
                        metrics[prefix+("rank" if name=="default" else name)] = row.get("ranks",{}).get(name)
            if h.get("year") in SCOPES["years"]:
                notes.append(f"{dim.title()} index year {int(h['year'])}.")
        notes.append("BHI is relative to eligible peers. Zero does not establish failure. Weights are illustrative.")
    metrics = {k: v if type(v) in (int, float) and math.isfinite(v) else None
               for k, v in metrics.items()}
    result = dict(focus=focus,scope=scope, metrics=metrics, limitations=notes)
    if len(json.dumps(result)) > 2400:
        raise ValueError("Context too large")
    return result


def render(plan: Plan, facts: dict, source: str) -> dict:
    """Reject free-form claims or unknown references and expand safe identifiers."""
    m = facts["metrics"]
    used = {plan.summary, *plan.observations, *plan.actions}
    if (set(plan.references) != used or not used <= {k for k in LABELS if m.get(k) is not None}
            or not set(plan.actions) <= ACTIONS.keys()
            or not set(plan.limitations) <= {"scope", "association"}):
        raise ValueError("Unsupported claim")

    def sentence(key: str) -> str:
        if key=="test_p":
            return "Regional p-value is "+(f"{m[key]:.3g}" if m[key] else "below numerical precision")+"."
        fmt = ",.0f" if key in ("orders","review_count","analyzed") or "rank" in LABELS[key] else ",.2f"
        if key.startswith("fixed_") or key in ("pearson","spearman","effect"):
            fmt = ".5f"
        value = format(m[key], fmt) + ("%" if key.endswith("_pct") else "")
        if key == "spearman":
            return f"Discount and profit have a rank correlation of {value}."
        prefix = "Fixed full-history evaluation · " if key.startswith("fixed_") else ""
        return f"{prefix}{LABELS[key]}: {value}."

    return dict(source=source, summary=sentence(plan.summary),
                observations=[sentence(k) for k in plan.observations],
                actions=list(dict.fromkeys(ACTIONS[k] for k in plan.actions)), limitations=facts["limitations"], references=plan.references)


def _schema(available: list[str], catalog: dict) -> dict:
    """Constrain Gemini to the same identifiers checked locally."""
    schema = Plan.model_json_schema()
    fields = schema["properties"]
    fields["summary"]["enum"] = available
    for field, choices in (("observations", available), ("references", available),
                           ("actions", list(catalog)), ("limitations", ["scope", "association"])):
        fields[field]["items"]["enum"] = choices
    return schema


def generate(facts: dict, provider: str = "Rule-based") -> dict:
    """Generate only on an explicit caller action. Never echo exceptions."""
    source = "Rule-based"
    m = facts["metrics"]
    available = [k for k,v in m.items() if v is not None]
    catalog = {k:v for k,v in ACTIONS.items() if k in available}
    if catalog and provider in ("Gemini", "OpenAI"):
        stage = "configuration"
        try:
            model = providers.model_name(provider)
            prompt = """Choose a concise business briefing using only the computed facts below.
Never invent statistics, outcomes or causes. Correlation is not causal. Respect limitations.
Unusual transactions need review, BHI is relative, historical forecasts are not current.
Return JSON ONLY with these fields. Use metric identifiers only, no prose or numbers.
summary: one non-null metric ID. observations: one to four other available IDs.
actions: one or two available IDs from the action catalog. limitations: ["scope","association"].
references: exact union of summary, observations and actions IDs. Prioritize actionable risks.
Empty filter arrays mean all. Null is unavailable. Catalog and facts follow.
""" + json.dumps({"actions": catalog, "facts": facts})
            schema = _schema(available, catalog) if provider == "Gemini" else None
            raw = providers.request(provider, prompt, model, schema=schema)
            stage = "schema_validation"
            plan = Plan.model_validate_json(raw)
            stage = "metric_references"
            return render(plan, facts, provider)
        except Exception as exc:
            if isinstance(exc, providers.GeminiFailure):
                stage = exc.args[0]
            elif stage == "schema_validation" and isinstance(exc, ValidationError):
                if any(e["type"] == "json_invalid" for e in exc.errors(include_input=False)):
                    stage = "json_parsing"
            logger.warning("insights provider=%s failure_stage=%s fallback=rules", provider, stage)
            source = "Rule-based fallback after provider failure"
    if not catalog or len(available)<2:
        return dict(source=source, summary="Insufficient comparable metrics for this scope.",
                    observations=[], actions=["Broaden the filters."], limitations=facts["limitations"], references=[])
    priority = [["revenue","margin_pct","loss_pct","return_pct","growth_pct"],
                ["spearman","pearson","test_stat","test_p","effect"],
                ["projection","improvement_pct","naive_rmse","hw_rmse","hw_mape_pct"],
                ["review_count","fixed_f1","fixed_auc","fixed_gain","fixed_f1_sd"],
                sorted([k for k in available if k.endswith("_score")],key=lambda k:-m[k]),
                ["revenue","margin_pct","improvement_pct","fixed_f1","review_count"]][FOCI.index(facts["focus"])]
    summary,*obs = list(dict.fromkeys([k for k in priority if k in available]+available))[:5]
    actions = list(catalog)[:2]
    return render(Plan(summary=summary, observations=obs, actions=actions, limitations=["scope"],
                       references=list(dict.fromkeys([summary, *obs, *actions]))), facts, source)
