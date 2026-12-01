"""The ExtraTrees yield model (everytrees.py), packaged for the dashboard.

Every school is predicted by a model that never saw it: schools are split into 5 groups, and each
group is predicted by a model trained on the other 4 (school-grouped 5-fold cross-validation).
Boston College is just one of the schools, so it is always predicted out-of-fold.
Predictors are last year's values of 8 variables plus year. Factor strength is permutation
importance on the held-out schools, averaged over the 5 folds.

For the forward-looking forecast and the what-if sliders, the same ExtraTrees settings are fit
on all schools.

The cross-validation is slow (about 25 model fits), so it is run ahead of time by
scripts/build_model_results.py and saved to data/model/. The dashboard only reads those files
and fits the one forecast model, which keeps it light enough for Streamlit Community Cloud.

To update: replace data/yield_data.csv with a new yield_data.csv (the one the script reads),
then run  python scripts/build_model_results.py  and commit data/model/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline

DATA_FILE = Path(__file__).parent / "data" / "yield_data.csv"
RESULTS = Path(__file__).parent / "data" / "model"
BC_ID = 164924
MIN_YEAR = 2010
K = 5            # folds
N_REPEATS = 5    # repeats of grouped k-fold for the accuracy numbers (same as everytrees.py)

# label -> (candidate Scorecard columns, take log?)   same as everytrees.py
VARIABLES = {
    "Median debt":           (["DEBT_MDN", "GRAD_DEBT_MDN"], True),
    "Net price $0-30k":      (["NPT41_PRIV"], True),
    "Federal loan share":    (["PCTFLOAN"], False),
    "Instruction $/student": (["INEXPFTE"], True),
    "Avg faculty salary":    (["AVGFACSAL"], True),
    "Net price (all)":       (["NPT4_PRIV"], True),
    "Student-faculty ratio": (["STUFACR"], False),
    "6-yr grad rate":        (["C150_4"], False),
}
# How each variable is shown to a person
FRIENDLY = {
    "Median debt": "Median student debt at graduation",
    "Net price $0-30k": "Yearly cost after aid, families earning under $30k",
    "Federal loan share": "Students taking federal loans",
    "Instruction $/student": "Instruction spending per student",
    "Avg faculty salary": "Average faculty salary (per month)",
    "Net price (all)": "Yearly cost after aid, average aided student",
    "Student-faculty ratio": "Students per faculty member",
    "6-yr grad rate": "Six-year graduation rate",
}
SHARES = {"Federal loan share", "6-yr grad rate"}
MODELS = ["Average yield (baseline)", "Average by year (baseline)", "ExtraTrees"]


def version():
    files = [DATA_FILE] + sorted(RESULTS.glob("*.csv"))
    return tuple(f.stat().st_mtime for f in files if f.exists())


def load():
    """Returns (data used for modeling, raw values by school-year, list of features, column used per feature)."""
    df = pd.read_csv(DATA_FILE, low_memory=False)
    df = df.sort_values(["UNITID", "fall"]).drop_duplicates(["UNITID", "fall"]).reset_index(drop=True)
    if "school" not in df.columns:
        df["school"] = df["UNITID"].astype(str)
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)
    fall = df["fall"]
    ok = (fall - df.groupby("UNITID")["fall"].shift(1)) == 1

    def lag(s):
        return s.groupby(df["UNITID"]).shift(1).where(ok)

    F, raw, used = pd.DataFrame(index=df.index), pd.DataFrame(index=df.index), {}
    for label, (cands, use_log) in VARIABLES.items():
        col = next((c for c in cands if c in df.columns and num(c).notna().any()), None)
        if col is None:
            continue
        used[label] = col
        raw[label] = num(col)
        s = np.log(raw[label].where(raw[label] > 0)) if use_log else raw[label]
        F[label] = lag(s)
    feats = list(F.columns)
    df = pd.concat([df, F], axis=1)
    df["y"] = num("yield")
    data = df[df["y"].notna() & (df["fall"] >= MIN_YEAR)].reset_index(drop=True)
    feats = [c for c in feats if data[c].notna().any()]
    raw = pd.concat([df[["UNITID", "school", "fall"]], raw], axis=1)
    return data, raw, feats, used


def transform(label, value):
    """A raw value (dollars, share, ratio) -> what the model uses."""
    use_log = VARIABLES[label][1]
    return float(np.log(value)) if use_log and value > 0 else (np.nan if use_log else float(value))


# ---------------------------------------------------------------- model (same settings as everytrees.py)
def make_extratrees(n_jobs=1):
    # n_jobs=1 by default: extra cores cost memory, and Streamlit Cloud stops apps that use too much
    return make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(
        n_estimators=400, min_samples_leaf=5, max_features=0.7, n_jobs=n_jobs, random_state=0))


class ExtraTrees:
    """ExtraTrees fit on a set of school-years; predict() takes rows with the factor columns + fall."""

    def __init__(self, tr, feats):
        self.cols = list(feats) + ["fall"]
        self.pipe = make_extratrees().fit(tr[self.cols], tr["y"])

    def predict(self, te):
        return np.clip(self.pipe.predict(te[self.cols]), 1, 100)


def _folds(data, rep):
    ids = data["UNITID"].unique().copy()
    np.random.RandomState(rep).shuffle(ids)
    return data["UNITID"].map({u: i % K for i, u in enumerate(ids)}).values


def evaluate(data, feats, n_jobs=-1):
    """The slow part: repeated school-grouped CV + permutation importance. Run offline (see the script)."""
    cols = list(feats) + ["fall"]
    y = data["y"].values
    rows, oof0, imp_folds = [], None, []
    for rep in range(N_REPEATS):
        fold = _folds(data, rep)
        oof = {m: np.zeros(len(data)) for m in MODELS}
        for k in range(K):
            tr_m, te_m = fold != k, fold == k
            tr, te = data[tr_m], data[te_m]
            oof["Average yield (baseline)"][te_m] = tr["y"].mean()
            oof["Average by year (baseline)"][te_m] = (te["fall"].map(tr.groupby("fall")["y"].mean())
                                                        .fillna(tr["y"].mean()).values)
            pipe = make_extratrees(n_jobs).fit(tr[cols], tr["y"])
            pipe[-1].set_params(n_jobs=1)   # small predict batches are faster on one core; results are identical
            oof["ExtraTrees"][te_m] = np.clip(pipe.predict(te[cols]), 1, 100)
            if rep == 0:
                pi = permutation_importance(pipe, te[cols], te["y"], n_repeats=10, random_state=0,
                                            scoring="neg_mean_absolute_error", n_jobs=1)
                imp_folds.append(pd.Series(pi.importances_mean, index=cols))
        for m in MODELS:
            rows.append({"repeat": rep, "model": m, "R2": r2_score(y, oof[m]), "MAE": mean_absolute_error(y, oof[m]),
                         "RMSE": float(np.sqrt(np.mean((y - oof[m]) ** 2)))})
        if rep == 0:
            oof0 = oof

    scores = pd.DataFrame(rows).groupby("model")[["R2", "MAE", "RMSE"]].mean().reindex(MODELS)
    out = data[["UNITID", "school", "fall", "y"]].rename(columns={"y": "actual"}).copy()
    out["predicted"] = oof0["ExtraTrees"]
    by_school = out.groupby(["UNITID", "school"], as_index=False)[["actual", "predicted"]].mean()
    school_r2 = r2_score(by_school["actual"], by_school["predicted"])
    imp_all = pd.concat(imp_folds, axis=1).mean(axis=1)
    importance = imp_all.drop("fall").sort_values(ascending=False)
    return dict(scores=scores, out=out, by_school=by_school, school_r2=school_r2,
                importance=importance, year_importance=float(imp_all["fall"]))


# ---------------------------------------------------------------- saved results (what the dashboard reads)
def save_results(res):
    RESULTS.mkdir(parents=True, exist_ok=True)
    res["scores"].rename_axis("model").to_csv(RESULTS / "scores.csv")
    res["out"].to_csv(RESULTS / "predictions.csv", index=False)
    res["by_school"].to_csv(RESULTS / "by_school.csv", index=False)
    imp = pd.concat([res["importance"], pd.Series({"fall": res["year_importance"]})])
    imp.rename_axis("factor").rename("importance").to_csv(RESULTS / "importance.csv")
    pd.Series({"school_r2": res["school_r2"]}).rename_axis("stat").rename("value").to_csv(RESULTS / "summary.csv")


def load_results():
    scores = pd.read_csv(RESULTS / "scores.csv", index_col="model")
    imp = pd.read_csv(RESULTS / "importance.csv", index_col="factor")["importance"]
    summary = pd.read_csv(RESULTS / "summary.csv", index_col="stat")["value"]
    return dict(scores=scores, out=pd.read_csv(RESULTS / "predictions.csv"),
                by_school=pd.read_csv(RESULTS / "by_school.csv"), school_r2=float(summary["school_r2"]),
                importance=imp.drop("fall").sort_values(ascending=False), year_importance=float(imp["fall"]))


def results_ready():
    return all((RESULTS / f).exists() for f in
               ["scores.csv", "predictions.csv", "by_school.csv", "importance.csv", "summary.csv"])
