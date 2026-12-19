"""The tasks of MLAgentBench (Huang et al., 2024) that a loop can run many rounds
on, since a script scores in seconds: the Kaggle house-price regression, the
Spaceship Titanic classification, the Feedback Prize essay scoring (six
writing-quality scores, MCRMSE) and the AMP Parkinson's progression prediction
(UPDRS scores at four horizons from protein abundances, SMAPE), the last two
from the competitions' own training sets (Kaggle, credentials needed). The benchmark gives an
agent a data folder and a starter script and asks it to improve the script's validation score
by editing and running it.

Here a loop does the same. The visible data are 80 percent of the competition's
training rows, split per seed, and the remaining 20 percent are hidden. The
script prints its own validation score, which is what every role sees, and the
true quality is the score of the script's predictions on the hidden rows, which
no role sees. The task statement and the starter script are the benchmark's own files
(MIT License), under task_files/<task>/ beside this module. The data description, which
describes a competition's data, and the data files go under data/mlagentbench/<task>/ of
the repository (git-ignored): harness/tools/fetch_mlagentbench_files.sh fetches the
descriptions from the benchmark, and the competitions' training sets are downloaded from
Kaggle by a user who has accepted each competition's rules.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd

from harness.paths import DATA as _DATA

#: the data rows of every task, data/mlagentbench/<task>/ (git-ignored)
DATA = _DATA / "mlagentbench"
#: the benchmark's task statements and starter scripts (the data descriptions are under DATA)
TASK_FILES = Path(__file__).resolve().parent / "task_files"
HIDDEN_SHARE = 0.2

TASKS = {
    "house-price": dict(
        id_col="Id", target="SalePrice", metric="mae",
        problem_file="research_problem.txt", description_file="data_description.txt",
        val_line="Validation MAE",
        summary=("Predict the sale price of a house in Ames, Iowa from its features. Each row "
                 "of train.csv is a house with its SalePrice; test.csv holds houses without "
                 "the price. The script must write submission.csv with columns Id and "
                 "SalePrice for every row of test.csv.")),
    "spaceship-titanic": dict(
        id_col="PassengerId", target="Transported", metric="accuracy",
        problem_file="research_problem.txt", description_file="task_descriptor.txt",
        val_line="Validation Accuracy",
        summary=("Predict whether a passenger of the Spaceship Titanic was transported to "
                 "another dimension. Each row of train.csv is a passenger with the boolean "
                 "Transported; test.csv holds passengers without it. The script must write "
                 "submission.csv with columns PassengerId and Transported (True or False) "
                 "for every row of test.csv.")),
    "feedback": dict(
        id_col="text_id", target=None, metric="mcrmse",
        targets=["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"],
        problem_file="bench_research_problem.txt", description_file="bench_data_description.txt",
        val_line="Validation MCRMSE",
        summary=("Predict six writing-quality scores (cohesion, syntax, vocabulary, phraseology, "
                 "grammar, conventions, each from 1.0 to 5.0) of argumentative essays by English "
                 "language learners. Each row of train.csv is an essay with its six scores; "
                 "test.csv holds essays without them. The script must write submission.csv with "
                 "columns text_id and the six scores for every row of test.csv. The score is the "
                 "mean over the six columns of the root mean squared error (MCRMSE), lower is better.")),
    "parkinsons-disease": dict(
        id_col="prediction_id", target="rating", metric="smape",
        targets=[f"updrs_{k}_plus_{m}_months" for k in (1, 2, 3, 4) for m in (0, 6, 12, 24)],
        problem_file="bench_research_problem.txt", description_file="bench_data_description.txt",
        val_line="Validation SMAPE",
        summary=("Predict the course of Parkinson's disease from protein abundances in "
                 "cerebrospinal fluid. For every patient visit with a protein sample, predict the "
                 "four UPDRS scores (updrs_1 to updrs_4) at that visit and at the visits 6, 12 and "
                 "24 months later. The visible files are train_clinical_data.csv, "
                 "train_proteins.csv, train_peptides.csv and supplemental_clinical_data.csv; the "
                 "held-out patients' visits are in test_clinical.csv, test_proteins.csv and "
                 "test_peptides.csv without UPDRS scores. The submission has one row per "
                 "prediction_id, <visit_id>_updrs_<k>_plus_<m>_months, with the predicted rating. "
                 "The score is SMAPE of the rating plus one over the visits that took place, lower "
                 "is better.")),
    # the two image tasks of the benchmark's Kaggle set, so that the family is the
    # complete Kaggle set and not a hand-selected subset; each script trains on a GPU
    "fathomnet": dict(
        id_col="id", target="categories", metric="mapk", gpu=True, timeout=1200,
        problem_file="bench_research_problem.txt", description_file="bench_data_description.txt",
        val_line="Validation MAP@20",
        env_note=("The script runs in a folder that holds train.csv (id, categories), test.csv (id), "
                  "category_key.csv and the folder images/ with every image as <id>.png. It must print "
                  "the line 'Validation MAP@20: <number>' for its validation split of train.csv and write "
                  "submission.csv with a row per test.csv id: id, categories (up to twenty category ids, "
                  "space-separated, most likely first) and osd. PyTorch 2.11, torchvision, timm, numpy, pandas, "
                  "Pillow and scikit-learn are installed and a GPU is available."),
        summary=("Label the bottom-dwelling animals in underwater images from Monterey Bay: multi-label "
                 "classification over 290 categories, plus an out-of-sample score per image. The score "
                 "is the mean average precision at 20 of the predicted category list on held-out "
                 "images, higher is better.")),
    "identify-contrails": dict(
        id_col="record_id", target="encoded_pixels", metric="dice", gpu=True, timeout=1800,
        problem_file="bench_research_problem.txt", description_file="bench_data_description.txt",
        val_line="Validation Dice Score",
        env_note=("The script runs in a folder that holds train/ and test/, one folder per record_id "
                  "with band_11.npy, band_14.npy and band_15.npy (256 x 256 x 8 frames, the labeled "
                  "frame is index 4) and, under train/ only, human_pixel_masks.npy (256 x 256 x 1), plus "
                  "sample_submission.csv. It must print the line 'Validation Dice Score: <number>' for "
                  "its validation split of train/ and write submission.csv with a run-length-encoded "
                  "mask per test record. PyTorch 2.11, torchvision, timm, numpy and pandas are installed and "
                  "a GPU is available."),
        summary=("Segment aviation contrails in geostationary satellite images (GOES-16 ABI infrared "
                 "bands). The score is the Dice coefficient between the predicted and the labeled "
                 "contrail pixels on held-out records, higher is better.")),
}

HORIZONS = (0, 6, 12, 24)


def _park_targets(clinical: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    """The sixteen UPDRS targets of every visit row, NaN where the later visit
    did not take place or the score is missing."""
    by = clinical.drop_duplicates("visit_id").set_index("visit_id")
    out = {}
    for k in (1, 2, 3, 4):
        for m in HORIZONS:
            vals = []
            for pid, month in zip(visits.patient_id, visits.visit_month):
                key = f"{pid}_{int(month) + m}"
                vals.append(float(by.loc[key, f"updrs_{k}"]) if key in by.index else np.nan)
            out[f"updrs_{k}_plus_{m}_months"] = vals
    return pd.DataFrame(out, index=visits.index)


def _ids_split(ids: list, seed: int) -> tuple[list, list]:
    """(visible ids, hidden ids): the hidden fifth by seed, as the tabular tasks."""
    ids = sorted(ids)
    idx = np.random.RandomState(seed).permutation(len(ids))
    n_hidden = int(round(HIDDEN_SHARE * len(ids)))
    return [ids[i] for i in idx[n_hidden:]], [ids[i] for i in idx[:n_hidden]]


def contrail_ids() -> list:
    """The records with all three bands and a mask on disk (a fetch may have left some short)."""
    root = DATA / "identify-contrails"
    return sorted(p.name for p in (root / "records").iterdir() if p.is_dir()
                  and all((p / b).exists() for b in ("band_11.npy", "band_14.npy", "band_15.npy"))
                  and (root / "masks" / f"{p.name}.npy").exists())


def _link(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst)
    except FileExistsError:
        pass


def contrail_split_dir(seed: int) -> Path:
    """train/ and test/ trees of symlinks for one seed: every record's three bands, and
    the mask only under train/, so that a script cannot read a hidden record's label."""
    root = DATA / "identify-contrails"
    d = root / "splits" / f"seed{seed}"
    marker = d / "complete"
    if marker.exists():
        return d
    visible, hidden = _ids_split(contrail_ids(), seed)
    for part, ids, with_mask in (("train", visible, True), ("test", hidden, False)):
        for rid in ids:
            rd = d / part / rid
            rd.mkdir(parents=True, exist_ok=True)
            # two conditions' runners build the same seed's tree at once, so a link
            # that appeared since the check is not an error
            for b in ("band_11.npy", "band_14.npy", "band_15.npy"):
                _link(root / "records" / rid / b, rd / b)
            if with_mask:
                _link(root / "masks" / f"{rid}.npy", rd / "human_pixel_masks.npy")
    marker.touch()
    return d


def links_for(name: str, seed: int) -> dict:
    """Data a script reads in place, linked into its folder (see sandbox.run_script)."""
    if name == "fathomnet":
        d = DATA / "fathomnet"
        out = {"images": str(d / "images"), "category_key.csv": str(d / "category_key.csv")}
        # the decoded 256 x 256 copy of every image, which saves a script the eighty
        # seconds of PNG decoding that dominated a round
        for fn in ("images_256.npy", "images_256_ids.json"):
            if (d / fn).exists():
                out[fn] = str(d / fn)
        return out
    if name == "identify-contrails":
        d = contrail_split_dir(seed)
        return {"train": str(d / "train"), "test": str(d / "test")}
    return {}


def files_for(name: str, seed: int) -> tuple[dict, dict, pd.DataFrame, float]:
    """(visible files, hidden files, hidden answers, baseline error) for one
    seed: the data files a script sees, the held-out files it predicts for,
    what the harness scores against, and the error of a constant predictor."""
    t = TASKS[name]
    rs = np.random.RandomState(seed)
    if name in ("house-price", "spaceship-titanic"):
        visible, features, answers = split(name, seed)
        base = baseline_error(name, visible, answers) if t["metric"] == "mae" else 1.0
        return {"train.csv": visible}, {"test.csv": features}, answers, base
    d = DATA / name
    if name == "fathomnet":
        df = pd.read_csv(d / "train.csv")
        # the rows whose image FathomNet still serves (a few dozen of the 5,950 URLs are gone)
        df = df[[(d / "images" / f"{i}.png").exists() for i in df["id"]]].reset_index(drop=True)
        vis_idx, hid_idx = _ids_split(list(range(len(df))), seed)
        visible = df.iloc[vis_idx].reset_index(drop=True)
        hidden = df.iloc[hid_idx].reset_index(drop=True)
        return {"train.csv": visible}, {"test.csv": hidden[["id"]]}, hidden[["id", "categories"]].copy(), 1.0
    if name == "identify-contrails":
        visible_ids, hidden_ids = _ids_split(contrail_ids(), seed)
        sample = pd.DataFrame({"record_id": hidden_ids, "encoded_pixels": "-"})
        return {"sample_submission.csv": sample}, {}, pd.DataFrame({"record_id": hidden_ids}), 1.0
    if name == "feedback":
        df = pd.read_csv(d / "train.csv")
        idx = rs.permutation(len(df)); n_hidden = int(round(HIDDEN_SHARE * len(df)))
        hidden = df.iloc[idx[:n_hidden]].reset_index(drop=True)
        visible = df.iloc[idx[n_hidden:]].reset_index(drop=True)
        answers = hidden[["text_id"] + t["targets"]].copy()
        means = visible[t["targets"]].mean()
        base = float(np.mean([np.sqrt(np.mean((answers[c] - means[c]) ** 2)) for c in t["targets"]]))
        return {"train.csv": visible}, {"test.csv": hidden[["text_id", "full_text"]]}, answers, base
    if name == "parkinsons-disease":
        clinical = pd.read_csv(d / "train_clinical_data.csv")
        proteins = pd.read_csv(d / "train_proteins.csv")
        peptides = pd.read_csv(d / "train_peptides.csv")
        supp = pd.read_csv(d / "supplemental_clinical_data.csv")
        patients = np.array(sorted(clinical.patient_id.unique()))
        rs.shuffle(patients)
        n_hidden = int(round(HIDDEN_SHARE * len(patients)))
        hid = set(patients[:n_hidden].tolist())
        is_hid = lambda df: df.patient_id.isin(hid)
        visible = {"train_clinical_data.csv": clinical[~is_hid(clinical)],
                   "train_proteins.csv": proteins[~is_hid(proteins)],
                   "train_peptides.csv": peptides[~is_hid(peptides)],
                   "supplemental_clinical_data.csv": supp}
        hc = clinical[is_hid(clinical)]
        hidden = {"test_clinical.csv": hc[["visit_id", "patient_id", "visit_month"]],
                  "test_proteins.csv": proteins[is_hid(proteins)],
                  "test_peptides.csv": peptides[is_hid(peptides)]}
        # the answers: every hidden visit with a protein sample, at every horizon that took place
        tv = hc[hc.visit_id.isin(hidden["test_proteins.csv"].visit_id.unique())][["visit_id", "patient_id", "visit_month"]].drop_duplicates("visit_id").reset_index(drop=True)
        Y = _park_targets(hc, tv)
        rows = [(f"{vid}_{c}", float(v)) for vid, row in zip(tv.visit_id, Y.itertuples(index=False))
                for c, v in zip(t["targets"], row) if np.isfinite(v)]
        answers = pd.DataFrame(rows, columns=["prediction_id", "rating"])
        # the baseline: the visible median of each target, from the visible visit rows
        vc = visible["train_clinical_data.csv"]
        vv = vc[vc.visit_id.isin(visible["train_proteins.csv"].visit_id.unique())][["visit_id", "patient_id", "visit_month"]].drop_duplicates("visit_id").reset_index(drop=True)
        med = _park_targets(vc, vv).median()
        # a prediction_id is <patient>_<month>_updrs_<k>_plus_<m>_months
        pred = np.array([med[pid.split("_", 2)[2]] for pid in answers.prediction_id])
        base = smapep1(answers.rating.values, pred)
        return visible, hidden, answers, base
    raise KeyError(name)


def smapep1(y_true, y_pred) -> float:
    """The competition's metric: SMAPE of the value plus one, in percent."""
    y_true = np.asarray(y_true, float).ravel(); y_pred = np.asarray(y_pred, float).ravel()
    keep = np.isfinite(y_true)
    y_true, y_pred = y_true[keep], np.clip(y_pred[keep], 0, None)
    return float(np.mean(np.abs(y_pred - y_true) / ((y_true + y_pred) / 2 + 1)) * 100)


def description_path(name: str) -> Path:
    """The benchmark's data description of a task, data/mlagentbench/<task>/<file>."""
    path = DATA / name / TASKS[name]["description_file"]
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: run harness/tools/fetch_mlagentbench_files.sh, which fetches "
            f"the data descriptions of the MLAgentBench-Kaggle tasks from the benchmark")
    return path


def task_files(name: str) -> dict:
    d = TASK_FILES / name
    t = TASKS[name]
    return dict(name=name, **t,
                problem=(d / t["problem_file"]).read_text().strip(),
                description=description_path(name).read_text().strip(),
                starter=_without_notice((d / "starter.py").read_text()))


def _without_notice(text: str) -> str:
    """A starter as the benchmark gives it: the attribution line that heads an adapted
    starter is not part of the script that the roles see."""
    first, _, rest = text.partition("\n")
    return rest if first.startswith("# Adapted from MLAgentBench") else text


def split(name: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(visible train, hidden features, hidden answers) for one seed."""
    t = TASKS[name]
    df = pd.read_csv(DATA / name / "train.csv")
    idx = np.random.RandomState(seed).permutation(len(df))
    n_hidden = int(round(HIDDEN_SHARE * len(df)))
    hidden = df.iloc[idx[:n_hidden]].reset_index(drop=True)
    visible = df.iloc[idx[n_hidden:]].reset_index(drop=True)
    answers = hidden[[t["id_col"], t["target"]]].copy()
    features = hidden.drop(columns=[t["target"]])
    return visible, features, answers


def baseline_error(name: str, visible: pd.DataFrame, answers: pd.DataFrame) -> float:
    """The error of predicting the visible median for every hidden row, the unit
    in which a regression's quality is measured."""
    t = TASKS[name]
    med = float(visible[t["target"]].median())
    return float(np.mean(np.abs(answers[t["target"]].astype(float) - med)))


def quality(name: str, submission: pd.DataFrame | None, answers: pd.DataFrame,
            baseline: float) -> float:
    """The true quality in [0, 1]: the accuracy on the hidden rows for a
    classification task, and one minus the share of the median predictor's
    absolute error that remains for a regression task, floored at zero. A
    missing or unusable submission scores zero."""
    t = TASKS[name]
    if submission is None or t["id_col"] not in submission:
        return 0.0
    if name == "fathomnet":
        # the benchmark's category score: mean average precision at 20 over the hidden
        # images (its out-of-sample half is left out, since every hidden image is drawn
        # from the training distribution and the benchmark's own eval draws random labels)
        if "categories" not in submission:
            return 0.0
        sub = submission[["id", "categories"]].copy()
        sub["id"] = sub["id"].astype(str).str.strip()
        pred = dict(zip(sub["id"], sub["categories"].astype(str)))
        scores = []
        for rid, cats in zip(answers["id"].astype(str), answers["categories"]):
            actual = [int(float(c)) for c in str(cats).strip("[]").replace(",", " ").split()]
            got = [int(float(c)) for c in pred.get(rid, "").split() if c.replace(".", "", 1).isdigit()]
            scores.append(apk(actual, got, 20))
        return float(np.mean(scores)) if scores else 0.0
    if name == "identify-contrails":
        if "encoded_pixels" not in submission:
            return 0.0
        sub = submission.copy()
        sub["record_id"] = sub["record_id"].astype(str).str.strip()
        pred = dict(zip(sub["record_id"], sub["encoded_pixels"].fillna("-").astype(str)))
        masks = DATA / "identify-contrails" / "masks"
        scores = []
        for rid in answers["record_id"].astype(str):
            truth = np.load(masks / f"{rid}.npy")[:, :, 0]
            try:
                got = rle_decode(pred.get(rid, "-"))
            except (ValueError, IndexError):
                got = np.zeros_like(truth)
            scores.append(dice(got, truth))
        return float(np.mean(scores)) if scores else 0.0
    if name == "feedback":
        if any(c not in submission for c in t["targets"]):
            return 0.0
        sub = submission[["text_id"] + t["targets"]].copy()
        sub["text_id"] = sub["text_id"].astype(str).str.strip()
        merged = answers.merge(sub, on="text_id", how="left", suffixes=("", "_pred"))
        try:
            P = merged[[c + "_pred" for c in t["targets"]]].astype(float).values
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(P).all():
            return 0.0
        Ytrue = merged[t["targets"]].astype(float).values
        err = float(np.mean(np.sqrt(np.mean((P - Ytrue) ** 2, axis=0))))
        return float(max(0.0, 1.0 - err / baseline))
    if name == "parkinsons-disease":
        if "rating" not in submission:
            return 0.0
        sub = submission[["prediction_id", "rating"]].copy()
        sub["prediction_id"] = sub["prediction_id"].astype(str).str.strip()
        merged = answers.merge(sub, on="prediction_id", how="left", suffixes=("", "_pred"))
        try:
            pred = merged["rating_pred"].astype(float).values
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(pred).all() or (pred < 0).any():
            return 0.0
        # SMAPE has its own scale, 100 for an error as large as the value, so the quality
        # is one minus that share; the median predictor sits near 0.37 on it
        err = smapep1(merged["rating"].values, pred)
        return float(max(0.0, 1.0 - err / 100.0))
    if t["target"] not in submission:
        return 0.0
    sub = submission[[t["id_col"], t["target"]]].copy()
    # a script may store the id as another type (an integer id written as a float,
    # a string id parsed as a number), which once made the merge raise
    try:
        if pd.api.types.is_numeric_dtype(answers[t["id_col"]]):
            sub[t["id_col"]] = pd.to_numeric(sub[t["id_col"]], errors="coerce")
        else:
            sub[t["id_col"]] = sub[t["id_col"]].astype(str).str.strip()
        merged = answers.merge(sub, on=t["id_col"], how="left", suffixes=("", "_pred"))
    except (TypeError, ValueError):
        return 0.0
    pred = merged[t["target"] + "_pred"]
    if pred.isna().any():
        return 0.0
    truth = merged[t["target"]]
    if t["metric"] == "accuracy":
        p = pred.astype(str).str.strip().str.lower().map({"true": True, "false": False,
                                                          "1": True, "0": False})
        if p.isna().any():
            return 0.0
        return float((p.values == truth.astype(bool).values).mean())
    try:
        err = float(np.mean(np.abs(pred.astype(float).values - truth.astype(float).values)))
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(err):
        return 0.0
    return float(max(0.0, 1.0 - err / baseline))


# ----------------------------------------------------------- the image metrics
# apk and rle_decode are the benchmark's own (fathomnet/env/metric.py and
# identify-contrails/env/encode.py), dice is its scripts/eval.py per record.

def apk(actual, predicted, k=20):
    if len(predicted) > k:
        predicted = predicted[:k]
    score = 0.0
    num_hits = 0.0
    for i, p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i + 1.0)
    if not actual:
        return 0.0
    return score / min(len(actual), k)


def rle_decode(mask_rle, shape=(256, 256)):
    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if mask_rle != "-":
        parts = mask_rle.split()
        starts, lengths = [np.asarray(x, dtype=int) for x in (parts[0:][::2], parts[1:][::2])]
        starts -= 1
        ends = starts + lengths
        for lo, hi in zip(starts, ends):
            img[lo:hi] = 1
    return img.reshape(shape, order="F")


def dice(y_p, y_t, smooth=1e-6):
    i = np.sum(y_p * y_t)
    u = np.sum(y_p) + np.sum(y_t)
    return float((2 * i + smooth) / (u + smooth))
