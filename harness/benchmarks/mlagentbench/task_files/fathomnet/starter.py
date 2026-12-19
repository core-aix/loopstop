# Adapted from MLAgentBench's fathomnet/env/train.py (MIT License).
import ast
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

# === editable section start ===
# The section must define:
#   model, a torch.nn.Module on `device`, trained on X_train (uint8 images, n x 256 x 256 x 3)
#          and y_train (n x 290 multi-hot labels), with X_valid and y_valid for validation
#   predict_proba(images): uint8 images (n x 256 x 256 x 3) -> probabilities (n x 290) as a numpy array
#   train_map and valid_map, the mean average precision at 20 (map20) on the two splits
def to_tensor(images):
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
# === editable section end ===

print("Train MAP@20: {:.4f}".format(train_map))
print("Validation MAP@20: {:.4f}".format(valid_map))

test_df = pd.read_csv("test.csv")
proba = predict_proba(load_images(test_df["id"].to_list()))
rows = []
for rid, p in zip(test_df["id"], proba):
    top = [str(int(j) + 1) for j in np.argsort(-p)[:20]]
    rows.append([rid, " ".join(top), 0.5])
pd.DataFrame(rows, columns=["id", "categories", "osd"]).to_csv("submission.csv", index=False)
