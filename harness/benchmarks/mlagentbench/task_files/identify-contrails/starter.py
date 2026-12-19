# Adapted from MLAgentBench's identify-contrails/env/train.py (MIT License).
import os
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

# === editable section start ===
# The section must define:
#   model, a torch.nn.Module on `device` that maps a padded image batch (n x 3 x 260 x 260)
#          to two-class logits (n x 2 x 260 x 260), trained on train_dataset, with
#          valid_dataset (ICRGWDataset, image and mask tensors) for validation
batch_size = 8
epochs = 1
lr = 1e-5
train_dataloader = DataLoader(train_dataset, batch_size, shuffle=True, num_workers=4)
valid_dataloader = DataLoader(valid_dataset, 1, shuffle=None, num_workers=4)

model = nn.Conv2d(3, 2, 1)   # TODO: replace with your model
model = model.to(device)

# write the training here; it must fit model
# === editable section end ===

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
