"""Refit the AFQ A+B model on the released African benchmark split."""
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from urllib.request import urlopen
from pathlib import Path

if __package__:
    from . import cohort
else:
    import cohort

import netCDF4
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import KDTree
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OrdinalEncoder, PowerTransformer
from skopt import BayesSearchCV

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / ".cache"
ARCHIVE = "https://codeload.github.com/MaguedAlaghbary/AFQ/zip/refs/tags/v6.2"
REVISION = "0f9776c1cc3f5651247c2d642129f4b248c903d9"
SPLIT_HASHES = {
    "train": "3228f67022aa3325b3d4d1822f078d8127b1b1f487e39bb02bb198a0306d59d1",
    "test": "e822cb7c7257dc5e06633533017b6279e421c85fd327905d1ec1033d0838c411",
}
TARGET = "vertical_heat_flux"
# Feature order of the preprocessing notebook and final model in paper section 3.3.
ALL = "CTD LAB SI MOHO SV PV DEM GEOID EMAG2_CLASS FA BG RHO_L RHO_C VOLC_DIST_W REG GLIM".split()
FINAL = "MOHO RHO_L LAB GEOID FA BG DEM SV SI CTD PV".split()


def checked(path, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def download(url, dest, expected):
    if dest.exists():
        checked(dest, expected)
        return dest
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        checked(tmp, expected)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def split_file(split):
    name = f"vertical_heat_flux_NGHF_africa_AB_paper_{split}.dat"
    relative = Path("sandro/data/processed") / name
    snapshot = Path(os.environ.get("TE_DATA_DIR", ROOT.parent / "transparent-earth-data"))
    for path in (snapshot / relative, ROOT / relative):
        if path.is_file():
            checked(path, SPLIT_HASHES[split])
            return path
    repo = os.environ.get("TE_DATA_REPO")
    if not repo:
        raise SystemExit("Set TE_DATA_REPO to the Hugging Face dataset ID or TE_DATA_DIR to the local release.")
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(repo, str(relative), repo_type="dataset", revision=REVISION,
                                cache_dir=CACHE / "huggingface"))
    checked(path, SPLIT_HASHES[split])
    return path


def afq_grids():
    archive = download(ARCHIVE, CACHE / "AFQ-v6.2.zip",
                       "552ca7efda83ac842fc5d20f93b55c739e25d134aa30650a76eab77f30b735dc")
    with zipfile.ZipFile(archive) as source:
        # Reading only these fixed members also verifies their archive CRCs.
        return [netCDF4.Dataset(name, memory=source.read("AFQ-6.2/Grids/" + name))
                for name in ("Inputs/ds_afr.nc", "Outputs/ds_afr_rab.nc")]


def grid_features(grid, tree, rows):
    distance, index = tree.query(rows[["lon", "lat"]], distance_upper_bound=1 / 1.5)
    assert np.isfinite(distance).all()
    data = {name: np.ma.filled(grid[name][:].astype(float), np.nan).ravel()[index]
            for name in ALL}
    features = pd.DataFrame(data, index=rows.index)
    assert np.isfinite(features.values).all()
    return features


def score_detector(estimator, X):
    return estimator.score_samples(X).mean()


def coords(rows):
    return pd.MultiIndex.from_frame(rows[["lat", "lon", "depth"]].round(
        {"lat": 7, "lon": 7, "depth": 3}))


def detector():
    numeric = [name for name in ALL if name not in ("REG", "GLIM")]
    pre = ColumnTransformer([("num", PowerTransformer(), numeric),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                    unknown_value=-1), ["REG", "GLIM"])])
    return Pipeline([("preprocessor", pre), ("detector", IsolationForest(random_state=42))])


def tune(X):
    search = BayesSearchCV(detector(), {
        "detector__n_estimators": list(range(100, 500, 50)),
        "detector__bootstrap": [True, False],
        "detector__contamination": np.arange(.01, .03, .001).tolist(),
        "detector__max_features": list(range(1, 17)),
        "detector__max_samples": list(range(2, 4000, 5)),
    }, n_iter=50, cv=KFold(5, shuffle=True, random_state=42), n_jobs=5,
       scoring=score_detector, random_state=42, error_score="raise")
    search.fit(X)
    return search


def fit(X, y):
    forest = RandomForestRegressor(n_estimators=450, max_features=6, max_depth=20,
                                   min_samples_leaf=2, min_samples_split=7, random_state=42)
    model = make_pipeline(PowerTransformer(), TransformedTargetRegressor(
        regressor=forest, transformer=PowerTransformer()))
    return model.fit(X[FINAL], y)


def in_range(rows):
    return rows[rows[TARGET].between(10, 200)].sort_values(["lon", "lat"]).reset_index(drop=True)


def indicators(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.ma.asarray(pred, dtype=float).filled(np.nan)
    if pred.shape != y.shape or not np.all(np.isfinite(pred)):
        raise ValueError("Expected one finite AFQ prediction per reference observation")
    err = pred - y
    return {"normalized_rmse": float(np.sqrt(np.mean(err**2)) / y.mean()),
            "r_squared": float(1 - np.sum(err**2) / np.sum((y-y.mean())**2)),
            "overprediction_percent": float(100 * np.mean(err/y))}


def main():
    files = [split_file(split) for split in SPLIT_HASHES]
    original, test = map(pd.read_csv, files)
    assert (len(original), len(test)) == (1632, 182)
    train = original.loc[~coords(original).isin(coords(test))].copy()
    counts = {"supplied": len(original), "after_coordinate_holdout": len(train)}
    train = train.drop_duplicates()
    counts["after_deduplication"] = len(train)
    train = in_range(train)
    counts["after_physical_range"] = len(train)
    assert train.depth.max() < 1000
    # The union reconstructs the authors' reference population for the fit diagnostic.
    reference = in_range(pd.concat([original, test], ignore_index=True))
    grid, archived = afq_grids()
    with grid, archived:
        tree = KDTree(np.column_stack([grid[k][:].ravel() for k in ("lon", "lat")]))
        X = grid_features(grid, tree, train)
        Z = grid_features(grid, tree, test)
        ref_X = grid_features(grid, tree, reference)
        index = tree.query(reference[["lon", "lat"]])[1]
        archived_predictions = archived["RFE_11"][:].ravel()[index]

    search = tune(X)
    keep = search.best_estimator_.predict(X) == 1
    counts["after_isolation_forest"] = int(keep.sum())
    model = fit(X.loc[keep], train.loc[keep, TARGET])
    output = test.copy()
    output["afq"] = model.predict(Z[FINAL])
    output = cohort.select(output)
    paired_file = ROOT / "plots/bigbase5/v06_gradient_heat_flow_ablations/vertical_heat_flux_predictions.csv"
    if paired_file.is_file():
        paired = cohort.select(pd.read_csv(paired_file))
        np.testing.assert_allclose(output[["lat", "lon", "depth", TARGET]],
                                   paired[["latitude", "longitude", "depth", "truth"]], atol=1e-5, rtol=0)
        output["transparent_earth"] = paired.heldout_included
    rmse = {name: float(np.sqrt(np.mean((output[name] - output[TARGET])**2)))
            for name in output.columns if name in ("afq", "transparent_earth")}
    evaluation = ROOT / "plots/bigbase5/v06_evaluation_full_test_context_32_8_target_holdout"
    metrics = evaluation / "other_metrics.yaml"
    if "transparent_earth" in rmse and metrics.is_file():
        record = yaml.safe_load(metrics.read_text())
        if record["evaluation"].get("heat_flow_cohort") == cohort.fingerprint() or (evaluation / "heat_flow_metrics.yaml").is_file():
            checked_record = cohort.metric_document(record, evaluation)
            cached = checked_record["benchmarks"][TARGET]["pretrain_with_target"]
            # Independent CPU/GPU inference paths can differ below the reported precision.
            np.testing.assert_allclose(rmse["transparent_earth"], cached, atol=.005, rtol=0)

    ref_keep = detector().set_params(**search.best_params_).fit_predict(ref_X) == 1
    y = reference.loc[ref_keep, TARGET]
    ref_X = ref_X.loc[ref_keep]
    ref_model = fit(ref_X, y)
    figure7 = {
        "reference_count": len(y),
        "published": {"normalized_rmse": .21, "r_squared": .79, "overprediction_percent": 2.3},
        "archived_map": indicators(y, archived_predictions[ref_keep]),
        "refit": indicators(y, ref_model.predict(ref_X[FINAL])),
    }
    result = {"figure_7": figure7, "training_counts": counts, "test_count": len(output), "original_holdout": len(test), "cohort_sha256": cohort.fingerprint(),
              "rmse_mW_m2": rmse, "isolation_forest": dict(search.best_params_), "features": FINAL}
    output[[*cohort.COLS, "afq"]].to_csv(HERE / "cohort/afq_predictions.csv", index=False)
    output.to_csv(HERE / "predictions.csv", index=False)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
