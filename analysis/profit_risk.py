"""Pre-order loss classification with expanding annual validation."""
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from sklearn import metrics
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["discount", "quantity"]
CAT = ["category", "sub_category", "region", "segment", "ship_mode", "order_month"]
SEEDS = [42, 123, 202, 456, 789]


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Allow only fields known after shipping mode and discount selection."""
    return df.assign(order_month=df.order_date.dt.month)[NUM + CAT]


def target(df: pd.DataFrame) -> pd.Series:
    """A loss is strictly negative profit."""
    if not np.isfinite(df.profit).all():
        raise ValueError("Missing or invalid target")
    return (df.profit < 0).astype(int)


def split(df: pd.DataFrame, year: int = 2017) -> tuple:
    """Keep entire orders on one side of each time boundary."""
    dates = df.order_date.dt.year
    train, test = df[dates < year], df[dates == year]
    if df.order_id.isna().any() or dates.isna().any() or set(train.order_id) & set(test.order_id):
        raise ValueError("Missing order/date or overlapping orders")
    if train.empty or test.empty:
        raise ValueError("Missing training or evaluation year")
    return train, test


def pipeline(name: str, params: dict, seed: int = 42):
    """Refit encoding and scaling inside each training fold."""
    prep = ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    if name == "dummy":
        model = DummyClassifier(strategy="most_frequent")
    elif name == "logistic":
        model = LogisticRegression(max_iter=1000, random_state=seed)
    else:
        model = RandomForestClassifier(random_state=seed, n_jobs=2, **params)
    return make_pipeline(prep, model)


def validation(train: pd.DataFrame, name: str, params: dict) -> list:
    """Score the two pre-2017 expanding windows."""
    if not train.order_date.dt.year.lt(2017).all():
        raise ValueError("Holdout supplied to validation")
    scores = []
    for year in [2015, 2016]:
        a, b = split(train, year)
        model = pipeline(name, params).fit(features(a), target(a))
        scores.append(float(metrics.f1_score(target(b), model.predict(features(b)), zero_division=0)))
    return scores


def optimize(train: pd.DataFrame, trials: int = 15) -> dict:
    """Run one seeded TPE study, with no access to holdout labels."""
    if not train.order_date.dt.year.lt(2017).all():
        raise ValueError("Holdout supplied to optimization")

    def objective(t: optuna.Trial) -> float:
        params = dict(n_estimators=t.suggest_int("n_estimators", 60, 160, step=20),
                      max_depth=t.suggest_int("max_depth", 4, 18),
                      min_samples_split=t.suggest_int("min_samples_split", 2, 16),
                      min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 8),
                      max_features=t.suggest_categorical("max_features", ["sqrt", .5, 1.0]),
                      class_weight=t.suggest_categorical("class_weight", [None, "balanced"]))
        scores = validation(train, "optimized", params)
        t.set_user_attr("folds", scores)
        return float(np.mean(scores))

    start = perf_counter()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=trials)
    return dict(seconds=perf_counter()-start, completed=len(study.trials), best=study.best_params,
                f1=study.best_value, folds=study.best_trial.user_attrs["folds"],
                history=[t.value for t in study.trials])


def evaluate(y: pd.Series, pred: np.ndarray, prob: np.ndarray) -> dict:
    """Report class 1 performance and [0,1] confusion counts."""
    return dict(accuracy=float(metrics.accuracy_score(y, pred)),
                precision=float(metrics.precision_score(y, pred, zero_division=0)),
                recall=float(metrics.recall_score(y, pred, zero_division=0)),
                f1=float(metrics.f1_score(y, pred, zero_division=0)),
                auc=float(metrics.roc_auc_score(y, prob)),
                ap=float(metrics.average_precision_score(y, prob)),
                confusion=metrics.confusion_matrix(y, pred, labels=[0, 1]).tolist())


def stability(rows: list) -> dict:
    """Describe the five fixed seed runs using population SD."""
    result = {}
    for key in ["f1", "auc"]:
        x = np.array([r[key] for r in rows])
        result[key] = dict(mean=float(x.mean()), sd=float(x.std()), min=float(x.min()), max=float(x.max()))
    return result


def run(df: pd.DataFrame, trials: int = 15) -> dict:
    """Freeze the CV winner before any holdout scoring."""
    train, test = split(df)
    study = optimize(train, trials)
    folds = {name: validation(train, name, {}) for name in ["dummy", "logistic", "default"]}
    folds["optimized"] = study["folds"]
    cv = {k: float(np.mean(v)) for k, v in folds.items()}
    winner = max(cv, key=cv.get)
    x, y = features(train), target(train)
    xt, yt = features(test), target(test)
    out = dict(scope="Full history, independent of filters", features=NUM+CAT, study=study,
               folds=folds, cv=cv, winner=winner, holdout={}, seeds=[], curves={},
               improved=cv["optimized"] > cv["default"],
               counts={str(year): dict(lines=len(g), orders=g.order_id.nunique(), losses=int(target(g).sum()))
                       for year, g in df.groupby(df.order_date.dt.year)})
    for name in cv:
        params = study["best"] if name == "optimized" else {}
        for seed in SEEDS if name == winner else [42]:
            model = pipeline(name, params, seed).fit(x, y)
            prob = model.predict_proba(xt)[:, 1]
            score = evaluate(yt, model.predict(xt), prob)
            if name == winner:
                out["seeds"].append(dict(seed=seed, f1=score["f1"], auc=score["auc"]))
            if seed != 42:
                continue
            out["holdout"][name] = score
            fpr, tpr, _ = metrics.roc_curve(yt, prob)
            precision, recall, _ = metrics.precision_recall_curve(yt, prob)
            out["curves"][name] = dict(fpr=fpr.tolist(), tpr=tpr.tolist(),
                                       precision=precision.tolist(), recall=recall.tolist())
            if name == "dummy":
                continue
            names = model[0].get_feature_names_out()
            values = model[-1].coef_[0] if name == "logistic" else model[-1].feature_importances_
            out[name] = dict(sorted(zip(names.tolist(), values.tolist()), key=lambda p: -abs(p[1])))
    out["stability"] = stability(out["seeds"])
    out["interpretation"] = ("Deterministic classifier, seed variation is uninformative."
                             if winner in ("logistic", "dummy") else
                             "Seed variation measures fitting randomness on one split, not future drift.")
    return out


def figures(result: dict) -> dict:
    """Return comparison, interpretation and optimization figures."""
    from matplotlib.figure import Figure
    names = ["confusion", "roc", "pr", "importance", "history", "stability"]
    plots = {name: Figure(figsize=(8, 5), layout="constrained") for name in names}
    winner = result["winner"]
    ax = plots["confusion"].subplots()
    metrics.ConfusionMatrixDisplay(np.array(result["holdout"][winner]["confusion"]),
        display_labels=["Nonnegative", "Loss"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"2017 holdout | {winner} | seed 42")
    for key, x, y, title in [("roc", "fpr", "tpr", "ROC"), ("pr", "recall", "precision", "Precision–recall")]:
        ax = plots[key].subplots()
        for name, curve in result["curves"].items():
            if key == "pr":
                ax.step(curve[x], curve[y], where="post", label=name)
            else:
                ax.plot(curve[x], curve[y], label=name)
        ax.set(title=f"{title} | 2017 loss classification", xlabel=x.upper(), ylabel=y.upper())
        ax.legend()
    ax = plots["importance"].subplots()
    pairs = list(result["optimized"].items())[:10][::-1]
    ax.barh([k.split("__")[1] for k, v in pairs], [v for k, v in pairs], color="#147876")
    ax.set(title="Optimized forest | top ten encoded features", xlabel="Share of impurity reduction")
    ax = plots["history"].subplots()
    values = result["study"]["history"]
    trials = range(1, len(values)+1)
    ax.scatter(trials, values, label="Trial")
    ax.step(trials, np.maximum.accumulate(values), where="post", label="Best so far")
    ax.set(title="Optuna | expanding annual validation", xlabel="Trial", ylabel="Mean loss F1")
    ax.legend()
    for ax, key in zip(plots["stability"].subplots(2, 1), ["f1", "auc"]):
        ax.plot([str(r["seed"]) for r in result["seeds"]], [r[key] for r in result["seeds"]], "o-")
        ax.set(ylabel=key.upper(), xlabel="Seed")
        ax.ticklabel_format(useOffset=False, axis="y")
    plots["stability"].suptitle(f"Fixed 2017 holdout | {winner}")
    return plots
