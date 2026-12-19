"""The fathomnet training images from FathomNet's public URLs (the coco_url of every
image in object_detection/train.json, on the database.fathomnet.org host), sixteen at a time, resumable. The benchmark's
own download_images.py fetches them one by one at about five seconds each.

    python harness/tools/fetch_fathomnet_images.py --root data/mlagentbench/fathomnet
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def fetch(session, url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "kept"
    for attempt in range(5):
        try:
            r = session.get(url, timeout=60)
            # the host must serve a PNG: the old fathomnet.org paths redirect to a page
            # that answers 404 with an HTML body, which must not be saved as an image
            if r.status_code == 200 and r.content[:8] == b"\x89PNG\r\n\x1a\n":
                tmp = dest + ".part"
                with open(tmp, "wb") as f:
                    f.write(r.content)
                os.replace(tmp, dest)
                return "fetched"
            status = r.status_code
        except requests.RequestException as exc:                 # noqa: BLE001
            status = type(exc).__name__
        time.sleep(3 * (attempt + 1))
    return f"failed:{status}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args()
    images = json.load(open(os.path.join(a.root, "object_detection", "train.json")))["images"]
    out = os.path.join(a.root, "images")
    os.makedirs(out, exist_ok=True)
    session = requests.Session()
    # FathomNet moved its static images from fathomnet.org to database.fathomnet.org
    # (as the fathomnet API's find_by_uuid reports); the paths are unchanged
    jobs = [(im["coco_url"].replace("https://fathomnet.org/", "https://database.fathomnet.org/"),
             os.path.join(out, im["file_name"])) for im in images]
    counts = {}
    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        for k, res in enumerate(ex.map(lambda j: fetch(session, *j), jobs)):
            counts[res.split(":")[0]] = counts.get(res.split(":")[0], 0) + 1
            if res.startswith("failed"):
                print(f"  {res} {jobs[k][0]}", flush=True)
            if (k + 1) % 250 == 0:
                print(f"  [{k + 1}/{len(jobs)}] {counts} {time.time() - t0:.0f}s", flush=True)
    print(f"images under {os.path.abspath(out)}: {counts}", flush=True)
    print("FATHOMNET_DONE" if not counts.get("failed") else "FATHOMNET_INCOMPLETE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
