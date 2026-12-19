"""A subset of the identify-contrails competition data, file by file through the Kaggle
API, since the whole competition is about 450 GB: the three bands the benchmark's starter
uses (11, 14, 15) and the mask of every validation record and of the first N training
records in the metadata's order. Resumable: a file already on disk is skipped.

    python harness/tools/fetch_contrails.py --out data/mlagentbench/identify-contrails --train 2000
"""
import argparse
import json
import threading
import os
import shutil
import sys
import time
import zipfile

COMP = "google-research-identify-contrails-reduce-global-warming"
LOCK = threading.Lock()
STATS = {"waits": 0}
BANDS = ("band_11.npy", "band_14.npy", "band_15.npy")


def fetch(api, name, dest):
    """One competition file into `dest` (the API may hand back a zip of it)."""
    if os.path.exists(dest):
        return False
    d = os.path.dirname(dest)
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".tmp-{threading.get_ident()}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    attempt = 0
    while True:
        try:
            api.competition_download_file(COMP, name, path=tmp, quiet=True)
            break
        except Exception as exc:                            # noqa: BLE001
            r = getattr(exc, "response", None)
            if r is not None and r.status_code == 429:
                # the API's rate limit answers with Retry-After (about 145 s);
                # waiting it out is the only way through, and such a
                # wait does not count as a failed attempt
                wait = int(r.headers.get("retry-after", 120)) + 5
                with LOCK:
                    STATS["waits"] += 1
                time.sleep(wait)
                continue
            attempt += 1
            if attempt >= 6:
                raise RuntimeError(f"could not fetch {name}: {str(exc)[:80]}")
            print(f"  retry {attempt} on {name}: {str(exc)[:80]}", flush=True)
            time.sleep(10 * attempt)
    got = os.listdir(tmp)
    src = os.path.join(tmp, got[0])
    if src.endswith(".zip"):
        with zipfile.ZipFile(src) as z:
            inner = z.namelist()[0]
            z.extract(inner, tmp)
            src = os.path.join(tmp, inner)
    os.replace(src, dest)
    shutil.rmtree(tmp, ignore_errors=True)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--train", type=int, default=2000, help="training records to fetch")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    os.makedirs(a.out, exist_ok=True)
    for meta in ("train_metadata.json", "validation_metadata.json"):
        fetch(api, meta, os.path.join(a.out, meta))
    plan = []
    val = json.load(open(os.path.join(a.out, "validation_metadata.json")))
    tr = json.load(open(os.path.join(a.out, "train_metadata.json")))
    ids = lambda m: [str(r["record_id"]) for r in (m if isinstance(m, list) else m.get("records", m))]
    plan += [("validation", r) for r in ids(val)]
    plan += [("train", r) for r in ids(tr)[:a.train]]
    print(f"{len(plan)} records ({len(ids(val))} validation, {a.train} train)", flush=True)
    # one API client per thread, since the records are independent and a single
    # sequential client managed about one record per fifteen seconds
    import threading
    local = threading.local()

    def client():
        if not hasattr(local, "api"):
            local.api = KaggleApi()
            local.api.authenticate()
        return local.api

    def record(job):
        part, rid = job
        n = 0
        try:
            for b in BANDS:
                n += fetch(client(), f"{part}/{rid}/{b}", os.path.join(a.out, "records", rid, b))
            n += fetch(client(), f"{part}/{rid}/human_pixel_masks.npy", os.path.join(a.out, "masks", f"{rid}.npy"))
        except Exception as exc:                            # noqa: BLE001
            print(f"  record {rid} failed: {exc}", flush=True)
            return -1
        return n

    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    todo = plan
    for sweep in range(4):     # a record that failed a sweep is tried again in the next
        n = 0
        failed = []
        with ThreadPoolExecutor(a.threads) as ex:
            for k, (job, got) in enumerate(zip(todo, ex.map(record, todo))):
                if got < 0:
                    failed.append(job)
                else:
                    n += got
                if (k + 1) % 50 == 0:
                    print(f"  sweep {sweep} [{k + 1}/{len(todo)}] {n} files fetched, {len(failed)} records failed, "
                          f"{STATS['waits']} rate-limit waits, {time.time() - t0:.0f}s", flush=True)
        print(f"sweep {sweep}: {len(failed)} records failed", flush=True)
        if not failed:
            break
        todo = failed
        time.sleep(300)
    print(f"the records are under {os.path.abspath(a.out)}", flush=True)
    print("CONTRAILS_DONE" if not failed else "CONTRAILS_INCOMPLETE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
