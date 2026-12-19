"""The contrails records from Google's public OpenContrails TFRecords (the same data as
the Kaggle competition, gs://goes_contrails_dataset/20230419), converted to the
competition's per-record files: band_11.npy, band_14.npy, band_15.npy (256 x 256 x T
brightness temperatures, float32) and the mask (256 x 256 x 1), which is what the
benchmark's starter reads. Kaggle's API rate limit made its per-file download run at
two records a minute; a shard here is one 0.7 to 9 GB download.

    python harness/tools/convert_contrails.py --out data/mlagentbench/identify-contrails \
        --shards validation:0-99 train:0-8

The record id is numeric, a family digit (1 validation, 2 train), the shard number and the
position, since the TFRecords carry no Kaggle id and the benchmark's starter casts ids to int. A shard is downloaded to a scratch file, converted and deleted.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np

BUCKET = "https://storage.googleapis.com/goes_contrails_dataset/20230419/tfrecords"
# GOES-16 ABI bands 8 to 16 in the TFRecords' names; the competition's band_11, 14, 15
BANDS = {"band_11.npy": "cloud_top", "band_14.npy": "data_11um", "band_15.npy": "data_12um"}


def parse(serialized, tf):
    spec = {k: tf.io.FixedLenFeature([], tf.string) for k in ("cloud_top", "data_11um", "data_12um", "human_pixel_masks")}
    spec["n_times_before"] = tf.io.FixedLenFeature([], tf.int64)
    f = tf.io.parse_single_example(serialized, spec)
    out = {k: tf.io.parse_tensor(f[k], tf.double) for k in BANDS.values()}
    out["human_pixel_masks"] = tf.io.parse_tensor(f["human_pixel_masks"], tf.int32)
    out["n_times_before"] = f["n_times_before"]
    return out


def convert(family, k, out, scratch, tf):
    name = f"{family}.tfrecords-{k:05d}-of-00100"
    local = os.path.join(scratch, name)
    done = os.path.join(out, "converted", name)
    if os.path.exists(done):
        return 0
    t0 = time.time()
    subprocess.run(["curl", "-sf", "-o", local, f"{BUCKET}/{name}"], check=True)
    n = 0
    for i, raw in enumerate(tf.data.TFRecordDataset(local)):
        r = parse(raw, tf)
        # numeric, since the benchmark's starter casts a record id to int:
        # 1 for validation, 2 for train, then the shard and the position
        rid = f"{1 if family == 'validation' else 2}{k:02d}{i:04d}"
        d = os.path.join(out, "records", rid)
        os.makedirs(d, exist_ok=True)
        for fn, key in BANDS.items():
            np.save(os.path.join(d, fn), r[key].numpy().astype(np.float32))
        m = r["human_pixel_masks"].numpy().astype(np.int32)
        if m.ndim == 2:
            m = m[:, :, None]
        os.makedirs(os.path.join(out, "masks"), exist_ok=True)
        np.save(os.path.join(out, "masks", f"{rid}.npy"), m)
        n += 1
    os.remove(local)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    open(done, "w").write(str(n))
    print(f"  {name}: {n} records in {time.time() - t0:.0f}s", flush=True)
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--scratch", default=None)
    p.add_argument("--shards", nargs="+", default=["validation:0-99", "train:0-8"])
    a = p.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import tensorflow as tf
    scratch = a.scratch or os.path.join(a.out, "scratch")
    os.makedirs(scratch, exist_ok=True)
    total = 0
    for spec in a.shards:
        family, rng = spec.split(":")
        lo, hi = (int(x) for x in rng.split("-"))
        for k in range(lo, hi + 1):
            total += convert(family, k, a.out, scratch, tf)
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"{total} records converted under {os.path.abspath(a.out)}", flush=True)
    print("CONTRAILS_CONVERT_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
