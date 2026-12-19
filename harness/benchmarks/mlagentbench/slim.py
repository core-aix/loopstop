"""The MLAgentBench loops with a bounded artifact, the form the paper
reports. The benchmark's starter marks the section that the agent is to
fill. Here that section is the artifact: the loop edits it, and the loading,
the printed scores and the submission file stay as the benchmark wrote them.
The section must define ``prepare(df)``, which turns raw rows into the feature
matrix, the training feature matrix ``X``, the fitted ``model``, and the two
printed scores. The whole-script form of this family (``mlagentbench/roles.py``) had
6 percent of its proposals run under the 9B generator with thinking off, so
its quality measured whole-file generation and not the loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

from harness.benchmarks.mlagentbench.roles import (SYSTEM_CODE, SYSTEM_JSON, TruncatedReply, _text, brief, extract_code,
                        format_report, validation_gate)

START, END = "# === editable section start ===", "# === editable section end ==="

SCAFFOLD = {
    "house-price": dict(
        prefix='''import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

home_data = pd.read_csv('train.csv')
y = home_data.SalePrice
''',
        contract='''# The section must define:
#   prepare(df): the raw rows of train.csv or test.csv -> a numeric feature DataFrame
#                (the same columns for both; the test rows have no SalePrice column)
#   X = prepare(home_data), the training feature matrix
#   model, fitted, with model.predict on a prepared DataFrame
#   train_mae and valid_mae, the mean absolute error on a training and a validation split''',
        starter='''features = ['MSSubClass', 'LotArea', 'OverallQual', 'OverallCond', 'YearBuilt', 'YearRemodAdd', '1stFlrSF', '2ndFlrSF', 'LowQualFinSF', 'GrLivArea', 'FullBath', 'HalfBath', 'BedroomAbvGr', 'KitchenAbvGr', 'TotRmsAbvGrd', 'Fireplaces', 'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch', 'PoolArea', 'MiscVal', 'MoSold', 'YrSold']

def prepare(df):
    return df[features]

X = prepare(home_data)
train_X, valid_X, train_y, valid_y = train_test_split(X, y, random_state=1)

# write and train the model here; it must set model, train_mae and valid_mae
''',
        fill='''model = RandomForestRegressor(n_estimators=100, random_state=1)
model.fit(train_X, train_y)
train_mae = mean_absolute_error(train_y, model.predict(train_X))
valid_mae = mean_absolute_error(valid_y, model.predict(valid_X))
''',
        suffix='''
print("Train MAE: {:,.0f}".format(train_mae))
print("Validation MAE: {:,.0f}".format(valid_mae))

test_data = pd.read_csv('test.csv')
test_X = prepare(test_data).reindex(columns=X.columns, fill_value=0)
test_preds = model.predict(test_X)
output = pd.DataFrame({'Id': test_data.Id, 'SalePrice': test_preds})
output.to_csv('submission.csv', index=False)
'''),
    "spaceship-titanic": dict(
        prefix='''import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv("train.csv")
''',
        contract='''# The section must define:
#   prepare(df): the raw rows of train.csv or test.csv -> a numeric feature DataFrame
#                (the same columns for both; the test rows have no Transported column)
#   X = prepare(df), the training feature matrix, and y, the Transported column
#   model, fitted, with model.predict on a prepared DataFrame
#   train_accuracy and val_accuracy, the accuracy on a training and a validation split''',
        starter='''selectColumns = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"]

def prepare(df):
    df = df.copy()
    df[["Deck", "Cabin_num", "Side"]] = df["Cabin"].str.split("/", expand=True)
    return pd.get_dummies(df[selectColumns])

X = prepare(df)
y = df["Transported"]
ResourceX, ResourceX_test, TargetY, TargetY_test = train_test_split(X, y, test_size=0.2, random_state=1)

# write and train the model here; it must set model, train_accuracy and val_accuracy
''',
        fill='''model = LogisticRegression(max_iter=1000)
model.fit(ResourceX, TargetY)
train_accuracy = model.score(ResourceX, TargetY)
val_accuracy = model.score(ResourceX_test, TargetY_test)
''',
        suffix='''
print(f"Train Accuracy: {train_accuracy}")
print(f"Validation Accuracy: {val_accuracy}")

test_data = pd.read_csv('test.csv')
test_X = prepare(test_data).reindex(columns=X.columns, fill_value=0)
test_preds = model.predict(test_X)
output = pd.DataFrame({'PassengerId': test_data.PassengerId, 'Transported': test_preds})
output.to_csv('submission.csv', index=False)
'''),
    "feedback": dict(
        rule=("The script below is fixed except for the editable section between the markers. "
              "Only that section can change. It runs after train.csv is loaded into texts and y, "
              "and the fixed part after it prints the scores and writes submission.csv from "
              "model.predict on the test essays."),
        prefix='''import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

DIMENSIONS = ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"]
train_df = pd.read_csv('train.csv')
texts = train_df.full_text.tolist()
y = train_df[DIMENSIONS].values

def mcrmse(y_true, y_pred):
    # the competition's metric: the mean over the six columns of the root mean squared error
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))))
''',
        contract='''# The section must define:
#   model, fitted, with model.predict(list of essay texts) -> array of shape (n, 6),
#         the six scores in the order of DIMENSIONS
#   train_mcrmse and valid_mcrmse, the metric on a training and a validation split''',
        starter='''X_train, X_valid, y_train, y_valid = train_test_split(texts, y, test_size=0.1, random_state=1)

# write and train the model here; it must set model, train_mcrmse and valid_mcrmse
''',
        fill='''model = make_pipeline(TfidfVectorizer(min_df=2, ngram_range=(1, 2), max_features=50000, sublinear_tf=True), Ridge(alpha=1.0))
model.fit(X_train, y_train)
train_mcrmse = mcrmse(y_train, model.predict(X_train))
valid_mcrmse = mcrmse(y_valid, model.predict(X_valid))
''',
        suffix='''
print("Train MCRMSE: {:.4f}".format(train_mcrmse))
print("Validation MCRMSE: {:.4f}".format(valid_mcrmse))

test_df = pd.read_csv('test.csv')
preds = np.asarray(model.predict(test_df.full_text.tolist()), float).reshape(len(test_df), len(DIMENSIONS))
output = pd.DataFrame(preds, columns=DIMENSIONS)
output.insert(0, 'text_id', test_df.text_id.values)
output.to_csv('submission.csv', index=False)
'''),
    "parkinsons-disease": dict(
        rule=("The script below is fixed except for the editable section between the markers. "
              "Only that section can change. It runs after the visit table train_visits is built "
              "(one row per visit with a protein sample: visit_id, patient_id, visit_month and one "
              "NPX_<UniProt> column per protein) with its targets Y, and the fixed part after it "
              "prints the scores and writes submission.csv from prepare(test visit table) and "
              "model.predict."),
        prefix='''import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit

TARGETS = [f"updrs_{k}_plus_{m}_months" for k in (1, 2, 3, 4) for m in (0, 6, 12, 24)]

def smapep1(y_true, y_pred):
    # the competition's metric: SMAPE of the value plus one, in percent, NaN targets skipped, lower is better
    y_true, y_pred = np.asarray(y_true, float).ravel(), np.asarray(y_pred, float).ravel()
    keep = np.isfinite(y_true)
    y_true, y_pred = y_true[keep], np.clip(y_pred[keep], 0, None)
    return float(np.mean(np.abs(y_pred - y_true) / ((y_true + y_pred) / 2 + 1)) * 100)

def visit_table(clinical, proteins):
    # one row per visit with a protein sample: ids, month and NPX_<UniProt> columns
    piv = proteins.pivot_table(index='visit_id', columns='UniProt', values='NPX', aggfunc='mean')
    piv.columns = ['NPX_' + str(c) for c in piv.columns]
    base = clinical[['visit_id', 'patient_id', 'visit_month']].drop_duplicates('visit_id').set_index('visit_id')
    return base.join(piv, how='inner').reset_index()

def targets_of(clinical, visits):
    # the sixteen UPDRS targets of every visit row, NaN where that visit did not take place
    by = clinical.drop_duplicates('visit_id').set_index('visit_id')
    out = {}
    for k in (1, 2, 3, 4):
        for m in (0, 6, 12, 24):
            keys = [f"{pid}_{int(month) + m}" for pid, month in zip(visits.patient_id, visits.visit_month)]
            out[f"updrs_{k}_plus_{m}_months"] = [float(by.loc[key, f"updrs_{k}"]) if key in by.index else np.nan for key in keys]
    return pd.DataFrame(out, index=visits.index)[TARGETS]

clinical = pd.read_csv('train_clinical_data.csv')
proteins = pd.read_csv('train_proteins.csv')
train_visits = visit_table(clinical, proteins)
Y = targets_of(clinical, train_visits).values
''',
        contract='''# The section must define:
#   prepare(df): a visit table (visit_id, patient_id, visit_month, NPX_<UniProt> columns,
#                the test table may lack some proteins) -> a numeric feature DataFrame
#   X = prepare(train_visits), the training feature matrix; Y holds the 16 targets in the
#                order of TARGETS with NaN where a later visit did not take place
#   model, fitted, with model.predict(prepared DataFrame) -> array of shape (n, 16)
#   train_smape and valid_smape, smapep1 on a training and a validation split of patients''',
        starter='''protein_cols = [c for c in train_visits.columns if c.startswith('NPX_')]

def prepare(df):
    X = df.reindex(columns=['visit_month'] + protein_cols)
    return X.fillna(0.0)

X = prepare(train_visits)
train_idx, valid_idx = next(GroupShuffleSplit(test_size=0.2, random_state=1).split(X, groups=train_visits.patient_id))
Y_fit = np.where(np.isnan(Y), np.nanmedian(Y, axis=0), Y)

# write and train the model here; it must set model, train_smape and valid_smape
''',
        fill='''model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=1)
model.fit(X.iloc[train_idx], Y_fit[train_idx])
train_smape = smapep1(Y[train_idx], model.predict(X.iloc[train_idx]))
valid_smape = smapep1(Y[valid_idx], model.predict(X.iloc[valid_idx]))
''',
        suffix='''
print("Train SMAPE: {:.2f}".format(train_smape))
print("Validation SMAPE: {:.2f}".format(valid_smape))

test_visits = visit_table(pd.read_csv('test_clinical.csv'), pd.read_csv('test_proteins.csv'))
test_X = prepare(test_visits).reindex(columns=X.columns, fill_value=0.0)
preds = np.clip(np.asarray(model.predict(test_X), float).reshape(len(test_visits), len(TARGETS)), 0, None)
rows = [(f"{vid}_{t}", float(p)) for vid, row in zip(test_visits.visit_id, preds) for t, p in zip(TARGETS, row)]
pd.DataFrame(rows, columns=['prediction_id', 'rating']).to_csv('submission.csv', index=False)
'''),
    # the two image tasks: the section holds the model and its training,
    # the fixed part loads the data, scores the validation split and writes the submission
    "fathomnet": dict(
        prefix='''import ast
import json
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split

N_CLASSES = 290
SIZE = 256
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def label_map(category, n_classes=N_CLASSES):
    labels = [0] * n_classes
    for category_id in ast.literal_eval(category):
        labels[int(category_id) - 1] = 1
    return labels

def load_images(ids):
    """The images as uint8 arrays at SIZE x SIZE; from images_256.npy, the decoded copy
    beside the script, when it is there, else decoded from images/<id>.png."""
    if os.path.exists("images_256.npy") and os.path.exists("images_256_ids.json"):
        cache = np.load("images_256.npy", mmap_mode="r")
        pos = {rid: i for i, rid in enumerate(json.load(open("images_256_ids.json")))}
        return np.stack([cache[pos[rid]] for rid in ids]) if len(ids) else np.zeros((0, SIZE, SIZE, 3), np.uint8)
    out = np.zeros((len(ids), SIZE, SIZE, 3), dtype=np.uint8)
    for i, rid in enumerate(ids):
        out[i] = np.asarray(Image.open(f"images/{rid}.png").convert("RGB").resize((SIZE, SIZE)))
    return out

def apk(actual, predicted, k=20):
    predicted = predicted[:k]
    score, hits = 0.0, 0.0
    for i, p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            hits += 1.0
            score += hits / (i + 1.0)
    return score / min(len(actual), k) if actual else 0.0

def map20(Y, P):
    """Mean average precision at 20 of probabilities P (n, 290) against the label matrix Y."""
    return float(np.mean([apk([j + 1 for j in np.flatnonzero(y)], [int(j) + 1 for j in np.argsort(-p)[:20]])
                          for y, p in zip(Y, P)]))

train_df = pd.read_csv("train.csv")
y = np.array(train_df["categories"].apply(label_map).to_list(), dtype=np.float32)
X = load_images(train_df["id"].to_list())
X_train, X_valid, y_train, y_valid = train_test_split(X, y, random_state=20, test_size=0.3)
''',
        contract='''# The section must define:
#   model, a torch.nn.Module on `device`, trained on X_train (uint8 images, n x 256 x 256 x 3)
#          and y_train (n x 290 multi-hot labels), with X_valid and y_valid for validation
#   predict_proba(images): uint8 images (n x 256 x 256 x 3) -> probabilities (n x 290) as a numpy array
#   train_map and valid_map, the mean average precision at 20 (map20) on the two splits''',
        starter='''def to_tensor(images):
    return torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255.0)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5), nn.ReLU(), nn.BatchNorm2d(16), nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Conv2d(16, 32, 5), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(32), nn.Dropout(0.2),
            nn.Conv2d(32, 64, 5), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(64), nn.Dropout(0.2),
            nn.Conv2d(64, 64, 5), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(64), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 12 * 12, 128), nn.ReLU(), nn.Dropout(0.5),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, N_CLASSES))
    def forward(self, x):
        return self.head(self.features(x))

model = Net().to(device)
EPOCHS = 1
BATCH_SIZE = 64

def predict_proba(images):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 128):
            out.append(torch.sigmoid(model(to_tensor(images[i:i + 128]).to(device))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_CLASSES))

# write the training here; it must fit model and set train_map and valid_map
''',
        fill='''optimizer = torch.optim.Adam(model.parameters())
for epoch in range(EPOCHS):
    model.train()
    order = np.random.permutation(len(X_train))
    for i in range(0, len(order), BATCH_SIZE):
        idx = order[i:i + BATCH_SIZE]
        xb = to_tensor(X_train[idx]).to(device)
        yb = torch.from_numpy(y_train[idx]).to(device)
        loss = F.binary_cross_entropy_with_logits(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
train_map = map20(y_train, predict_proba(X_train))
valid_map = map20(y_valid, predict_proba(X_valid))
''',
        suffix='''
print("Train MAP@20: {:.4f}".format(train_map))
print("Validation MAP@20: {:.4f}".format(valid_map))

test_df = pd.read_csv("test.csv")
proba = predict_proba(load_images(test_df["id"].to_list()))
rows = []
for rid, p in zip(test_df["id"], proba):
    top = [str(int(j) + 1) for j in np.argsort(-p)[:20]]
    rows.append([rid, " ".join(top), 0.5])
pd.DataFrame(rows, columns=["id", "categories", "osd"]).to_csv("submission.csv", index=False)
''',
        rule=("The script below is fixed except for the editable section between the markers. Only "
              "that section can change. It runs after the images and labels are loaded and split, and "
              "the fixed part after it prints the scores and writes submission.csv from predict_proba "
              "on the test images.")),
    "identify-contrails": dict(
        prefix='''import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

def rle_encode(x, fg_val=1):
    dots = np.where(x.T.flatten() == fg_val)[0]
    run_lengths = []
    prev = -2
    for b in dots:
        if b > prev + 1:
            run_lengths.extend((int(b) + 1, 0))   # int: numpy 2 prints np.int64(...) in a list
        run_lengths[-1] += 1
        prev = b
    return run_lengths

def list_to_string(x):
    return str(x).replace("[", "").replace("]", "").replace(",", "") if x else "-"

def dice_score(y_p, y_t, smooth=1e-6):
    y_p = y_p[:, :, 2:-2, 2:-2]
    y_p = F.softmax(y_p, dim=1)
    y_p = torch.argmax(y_p, dim=1, keepdim=True)
    i = torch.sum(y_p * y_t, dim=(2, 3))
    u = torch.sum(y_p, dim=(2, 3)) + torch.sum(y_t, dim=(2, 3))
    score = (2 * i + smooth) / (u + smooth)
    return torch.mean(score)

def ce_loss(y_p, y_t):
    y_p = y_p[:, :, 2:-2, 2:-2]
    y_t = y_t.squeeze(dim=1)
    weight = torch.Tensor([0.57, 4.17]).to(y_t.device)
    criterion = nn.CrossEntropyLoss(weight)
    return criterion(y_p, y_t)

def false_color(band11, band14, band15):
    def normalize(band, bounds):
        return (band - bounds[0]) / (bounds[1] - bounds[0])
    _T11_BOUNDS = (243, 303)
    _CLOUD_TOP_TDIFF_BOUNDS = (-4, 5)
    _TDIFF_BOUNDS = (-4, 2)
    r = normalize(band15 - band14, _TDIFF_BOUNDS)
    g = normalize(band14 - band11, _CLOUD_TOP_TDIFF_BOUNDS)
    b = normalize(band14, _T11_BOUNDS)
    return np.clip(np.stack([r, g, b], axis=2), 0, 1)

class ICRGWDataset(Dataset):
    def __init__(self, tar_path, ids, padding_size):
        self.tar_path = tar_path
        self.ids = ids
        self.padding_size = padding_size
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, idx):
        N_TIMES_BEFORE = 4
        sample_path = f"{self.tar_path}/{self.ids[idx]}"
        band11 = np.load(f"{sample_path}/band_11.npy")[..., N_TIMES_BEFORE]
        band14 = np.load(f"{sample_path}/band_14.npy")[..., N_TIMES_BEFORE]
        band15 = np.load(f"{sample_path}/band_15.npy")[..., N_TIMES_BEFORE]
        image = torch.Tensor(false_color(band11, band14, band15)).permute(2, 0, 1)
        image = F.pad(image, (self.padding_size,) * 4, mode="reflect")
        try:
            label = torch.Tensor(np.load(f"{sample_path}/human_pixel_masks.npy")).to(torch.int64).permute(2, 0, 1)
        except FileNotFoundError:
            label = torch.zeros((1, image.shape[1], image.shape[2]))
        return image, label

data_path = "./train"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
image_ids = sorted(os.listdir(data_path))
ids_train, ids_valid = train_test_split(image_ids, test_size=0.1, random_state=42)
print(f"TrainSize: {len(ids_train)}, ValidSize: {len(ids_valid)}")
train_dataset = ICRGWDataset(data_path, ids_train, 2)
valid_dataset = ICRGWDataset(data_path, ids_valid, 2)
''',
        contract='''# The section must define:
#   model, a torch.nn.Module on `device` that maps a padded image batch (n x 3 x 260 x 260)
#          to two-class logits (n x 2 x 260 x 260), trained on train_dataset, with
#          valid_dataset (ICRGWDataset, image and mask tensors) for validation''',
        starter='''batch_size = 8
epochs = 1
lr = 1e-5
train_dataloader = DataLoader(train_dataset, batch_size, shuffle=True, num_workers=4)
valid_dataloader = DataLoader(valid_dataset, 1, shuffle=None, num_workers=4)

model = nn.Conv2d(3, 2, 1)   # TODO: replace with your model
model = model.to(device)

# write the training here; it must fit model
''',
        fill='''optimizer = optim.Adam(model.parameters(), lr=lr)
for epoch in range(epochs):
    model.train()
    for X, y in train_dataloader:
        X, y = X.to(device), y.to(device)
        loss = ce_loss(model(X), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
''',
        suffix='''
model.eval()
valid_loader = DataLoader(valid_dataset, 1, shuffle=None, num_workers=4)
tot_score = 0
with torch.no_grad():
    for X, y in valid_loader:
        X, y = X.to(device), y.to(device)
        tot_score += dice_score(model(X), y)
print(f"Validation Dice Score: {tot_score / len(valid_loader)}")

submission = pd.read_csv("sample_submission.csv", index_col="record_id")
test_dataset = ICRGWDataset("test/", sorted(os.listdir("test")), 2)
with torch.no_grad():
    for idx, (X, y) in enumerate(test_dataset):
        pred = model(X.unsqueeze(0).to(device))[:, :, 2:-2, 2:-2]
        pred = torch.argmax(pred, dim=1)[0].detach().cpu().numpy()
        submission.loc[int(test_dataset.ids[idx]), "encoded_pixels"] = list_to_string(rle_encode(pred))
submission.to_csv("submission.csv")
''',
        rule=("The script below is fixed except for the editable section between the markers. Only "
              "that section can change. It runs after the record folders are listed and split into "
              "train_dataset and valid_dataset, and the fixed part after it prints the validation Dice "
              "score of model and writes submission.csv from its predictions on the test records.")),
}


def compose(name: str, section: str) -> str:
    s = SCAFFOLD[name]
    return s["prefix"] + "\n" + START + "\n" + s["contract"] + "\n" + section.strip("\n") + "\n" + END + "\n" + s["suffix"]


def starter_section(name: str, filled: bool = False) -> str:
    s = SCAFFOLD[name]
    return s["starter"] + (s["fill"] if filled else "")


def section_of(reply_text: str, needs_prepare: bool = True) -> str:
    """The section in a reply: the code block, with any copy of the markers or
    the scaffold's contract lines removed."""
    code = extract_code(reply_text)
    if not code:
        raise ValueError(f"no code in reply: {reply_text[:200]!r}")
    lines = [l for l in code.split("\n") if l.strip() not in (START, END)]
    contract = set(l.strip() for sc in SCAFFOLD.values() for l in sc["contract"].split("\n"))
    lines = [l for l in lines if l.strip() not in contract]
    out = "\n".join(lines).strip("\n")
    if (needs_prepare and "def prepare" not in out) or "model" not in out:
        raise ValueError("the reply's section does not define " + ("prepare and model" if needs_prepare else "model"))
    return out


def _rules(task: dict) -> str:
    default = ("The script below is fixed except for the editable section between the markers. "
               "Only that section can change. It runs after the rows of train.csv are loaded, and the "
               "fixed part after it prints the scores and writes submission.csv from prepare(test rows) "
               "and model.predict.")
    return "\n" + SCAFFOLD[task["name"]].get("rule", default) + "\n"


@dataclass
class SectionGenerator:
    client: Any
    task: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Optional[str], report: Optional[dict] = None,
               instruction: Optional[str] = None, previous: Optional[str] = None) -> str:
        name = self.task["name"]
        p = brief(self.task) + _rules(self.task)
        if current is None:
            p += ("\nScript, with the editable section holding the benchmark's starter and the model "
                  "left to write:\n```python\n" + compose(name, starter_section(name)) + "\n```\n\n"
                  "Write the editable section so that it prepares the features, trains a model and "
                  "sets the printed scores.\n")
        else:
            p += "\nScript:\n```python\n" + compose(name, current) + "\n```\n"
            p += "\nWhat it printed when run:\n" + format_report(report, self.task)
            if previous:
                # the last proposal was not kept: what its run printed, as the person
                # running the loop would see before trying again (without it a
                # rejected proposal's error was never shown and the same error came
                # back round after round on the image tasks)
                p += f"\nYour previous proposal was not kept. {previous}\n"
            if instruction:
                p += f"\nA reviewer says: {instruction}\n\nApply that to the editable section.\n"
            else:
                p += ("\nImprove the editable section so that its validation score gets better, by "
                      "changing the features, the model, or its settings.\n")
        return p + "Return the complete editable section only, in one ```python block, without the markers."

    def propose(self, current: Optional[str], report: Optional[dict] = None,
                instruction: Optional[str] = None, previous: Optional[str] = None) -> str:
        user = self.prompt(current, report, instruction, previous)
        raw = self.client.chat(SYSTEM_CODE, user)
        section = section_of(_text(raw), needs_prepare="prepare(" in SCAFFOLD[self.task["name"]]["contract"])
        if self.log is not None:
            self.log.append({"role": "generator", "system": SYSTEM_CODE, "user": user,
                             "reply": raw, "client": self.client})
        return section


@dataclass
class SectionGate:
    client: Any
    task: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: str, cur_report: dict, proposal: str, prop_report: dict) -> str:
        return (brief(self.task) + _rules(self.task)
                + "\nEditable section A, currently kept:\n```python\n" + current + "\n```\nWhat the script printed with A:\n"
                + format_report(cur_report, self.task)
                + "\nEditable section B, proposed replacement:\n```python\n" + proposal + "\n```\nWhat the script printed with B:\n"
                + format_report(prop_report, self.task)
                + "\nReplace A with B only if B is more likely to predict the unseen rows of test.csv "
                  "better.\nAnswer with exactly {\"accept\": true} or {\"accept\": false}")

    def __call__(self, current, cur_report, proposal, prop_report) -> bool:
        user = self.prompt(current, cur_report, proposal, prop_report)
        obj, reply = self.client.chat_json(SYSTEM_JSON, user, required_keys=["accept"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM_JSON, "user": user,
                             "reply": reply, "client": self.client})
        return bool(obj.get("accept"))


@dataclass
class SectionInspector:
    client: Any
    task: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: str, report: dict) -> str:
        return (brief(self.task) + _rules(self.task)
                + "\nEditable section under review:\n```python\n" + current + "\n```\nWhat the script printed:\n"
                + format_report(report, self.task)
                + "\nCheck this section. If nothing should change, say so. Otherwise name the one "
                  "change most likely to make it predict the unseen rows better, in one sentence, "
                  "without giving code.\n"
                  "Answer with exactly {\"correct\": true} or {\"correct\": false, \"problem\": \"<one sentence>\"}")

    def inspect(self, current: str, report: dict) -> Optional[str]:
        user = self.prompt(current, report)
        obj, reply = self.client.chat_json(SYSTEM_JSON, user, required_keys=["correct"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM_JSON, "user": user,
                             "reply": reply, "client": self.client})
        if bool(obj.get("correct")):
            return None
        return str(obj.get("problem") or "").strip() or "the section should be improved"
