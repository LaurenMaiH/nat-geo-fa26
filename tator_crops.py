#!/usr/bin/env python3
"""
Labeled crops straight from the NatGeo Tator project's expert boxes.

For every "Box" annotation in the chosen expeditions: look the Scientific Name up in WoRMS,
keep it if it's identified to Family or finer, download that video frame from Tator (full 4K)
and cut the same square crop crop_frames.py makes (1.3 x the box's longer side, at least 224 px).

Writes <out>/crops/<mission>/<deployment>/<id>.jpg and <out>/tator_labels.csv, whose columns
match checkpoints/labeled_crops/image_labels.csv (plus tator_* bookkeeping and a `split` column:
"test" for PNG, "train" for the rest).

Read-only on Tator. Needs TATOR_TOKEN (from .env or the environment).

  python tator_crops.py --out /path/to/tator_pacific [--limit-per-mission 20]
"""

import argparse
import csv
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from worms_taxonomy import Worms  # noqa: E402

HOST = "https://cloud.tator.io"
PROJECT = 26            # NGS-ExTech Project (view only)
BOX_TYPE = 48           # localization type "Box" (dropcam)

# mission code -> Tator section path prefix (dropcam deployments only); split
EXPEDITIONS = {
    "HAW": ("DOEX0086_HAW_2023.dscm.", "train"),
    "NIU": ("DOEX0087_NIU_2023.dscm.", "train"),
    "RMI": ("DOEX0090_RMI_2023.dscm.", "train"),
    "FSM": ("DOEX0094_FSM_2023.dscm.", "train"),
    "PNG": ("DOEX0100_PNG_2024.dscm.", "test"),
}

DEEP_RANKS = {"Family", "Subfamily", "Tribe", "Genus", "Subgenus", "Species", "Subspecies"}   # as crop_frames.py
LEVELS = ["phylum", "class", "order", "family", "genus", "species"]
PAD, MIN_CROP, MIN_SIDE = 1.3, 224, 20   # crop_frames.py defaults (px at 4K)

COLUMNS = ["key", "scientificName", "taxonRank", "phylum", "class", "order", "family", "genus", "species",
           "morphospecies", "deployment", "clip", "mission", "n_images",
           "split", "tator_localization_id", "tator_media_id", "frame", "qualifier", "box_w_px", "box_h_px"]


def load_env():
    env = HERE / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


_local = threading.local()


def api():
    """One Tator client per thread."""
    if not hasattr(_local, "api"):
        import tator
        token = os.environ.get("TATOR_TOKEN")
        if not token:
            sys.exit("Set TATOR_TOKEN (in .env locally, or Colab's Secrets panel).")
        _local.api = tator.get_api(host=os.environ.get("TATOR_HOST", HOST), token=token)
    return _local.api


def square_crop(box, w, h, scale=PAD, min_side=MIN_CROP):
    """Same as crop_frames.square_crop."""
    x1, y1, x2, y2 = box
    side = min(max(max(x2 - x1, y2 - y1) * scale, min_side), w, h)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X1 = int(round(min(max(0, cx - side / 2), w - side)))
    Y1 = int(round(min(max(0, cy - side / 2), h - side)))
    return X1, Y1, X1 + int(side), Y1 + int(side)


def taxonomy(worms, name):
    """{taxonRank, phylum, ..., species} from WoRMS, or None if not found."""
    lin = worms.lineage_by_name(name)
    if not lin:
        return None
    out = {"taxonRank": lin[-1]["rank"]}
    by_rank = {t["rank"]: t["name"] for t in lin}
    for lvl in LEVELS:
        out[lvl] = by_rank.get(lvl.capitalize(), "")
    return out


def list_boxes(missions, limit=None, log=print):
    sections = api().get_section_list(PROJECT)
    rows = []
    for mission in missions:
        prefix, split = EXPEDITIONS[mission]
        deps = sorted((s for s in sections if (s.path or "").startswith(prefix)), key=lambda s: s.name)
        n0 = len(rows)
        for s in deps:
            for loc in api().get_localization_list(PROJECT, type=BOX_TYPE, section=s.id):
                a = loc.attributes or {}
                rows.append({"mission": mission, "split": split, "deployment": s.name, "loc": loc,
                             "name": (a.get("Scientific Name") or "").strip(),
                             "qualifier": a.get("Qualifier") or "", "morphospecies": a.get("Morphospecies") or ""})
            if limit and len(rows) - n0 >= limit:
                break
        if limit:
            del rows[n0 + limit:]
        log(f"{mission}: {len(rows) - n0} boxes from {len(deps)} deployments")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--missions", default=",".join(EXPEDITIONS))
    ap.add_argument("--limit-per-mission", type=int, help="smoke test: only the first N boxes per mission")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--worms-cache", help="default <out>/worms_cache.json")
    args = ap.parse_args(argv)
    load_env()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    worms = Worms(args.worms_cache or out / "worms_cache.json")

    t0 = time.time()
    rows = list_boxes([m.strip() for m in args.missions.split(",") if m.strip()], args.limit_per_mission)
    print(f"{len(rows)} boxes listed in {time.time() - t0:.0f}s")

    # 1. labels: WoRMS lineage per distinct name (cached), keep Family or finer
    reasons = Counter()
    names = sorted({r["name"] for r in rows if r["name"]})
    with ThreadPoolExecutor(4) as ex:
        tax = dict(zip(names, ex.map(lambda n: taxonomy(worms, n), names)))
    worms.save()
    keep = []
    for r in rows:
        t = tax.get(r["name"]) if r["name"] else None
        loc = r["loc"]
        if not r["name"]:
            reasons["no_name"] += 1
        elif t is None:
            reasons["not_in_worms"] += 1
        elif t["taxonRank"] not in DEEP_RANKS or not t["family"]:
            reasons["coarse_taxon"] += 1
        elif min(loc.width * 3840, loc.height * 2160) < MIN_SIDE:
            reasons["too_small"] += 1
        else:
            r["tax"] = t
            keep.append(r)
    print(f"{len(names)} distinct names; kept {len(keep)} of {len(rows)} boxes; dropped {dict(reasons)}")

    # 2. crops: one frame download per (media, frame), cut every kept box in it
    from PIL import Image
    by_frame = {}
    for r in keep:
        by_frame.setdefault((r["loc"].media, r["loc"].frame), []).append(r)
    media_names, lock = {}, threading.Lock()

    def media_name(mid):
        with lock:
            if mid in media_names:
                return media_names[mid]
        n = Path(api().get_media(mid).name).stem
        with lock:
            media_names[mid] = n
        return n

    def do_frame(item):
        (mid, frame), rs = item
        todo = [r for r in rs if not (out / "crops" / r["mission"] / r["deployment"] / f"{r['loc'].id}.jpg").exists()]
        clip = media_name(mid)
        if todo:
            for attempt in range(3):
                try:
                    path = api().get_frame(mid, frames=[frame])
                    break
                except Exception:
                    if attempt == 2:
                        return [], rs
                    time.sleep(2 * (attempt + 1))
            img = Image.open(path).convert("RGB")
            W, H = img.size
            for r in todo:
                l = r["loc"]
                box = (l.x * W, l.y * H, (l.x + l.width) * W, (l.y + l.height) * H)
                dst = out / "crops" / r["mission"] / r["deployment"] / f"{l.id}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                img.crop(square_crop(box, W, H)).save(dst, quality=95)
            try:
                os.remove(path)
            except OSError:
                pass
        for r in rs:
            r["clip"] = clip
        return rs, []

    t0 = time.time()
    done, failed = [], []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, (ok, bad) in enumerate(ex.map(do_frame, by_frame.items()), 1):
            done += ok
            failed += bad
            if i % 200 == 0:
                print(f"  {i}/{len(by_frame)} frames, {time.time() - t0:.0f}s")
    print(f"{len(done)} crops from {len(by_frame)} frames in {time.time() - t0:.0f}s; {len(failed)} failed downloads")

    # 3. labels CSV
    with open(out / "tator_labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for r in sorted(done, key=lambda r: (r["mission"], r["deployment"], r["loc"].id)):
            l, t = r["loc"], r["tax"]
            w.writerow({"key": f"{r['deployment']}__loc{l.id}", "scientificName": r["name"],
                        **{k: t[k] for k in ["taxonRank"] + LEVELS},
                        "morphospecies": r["morphospecies"], "deployment": r["deployment"], "clip": r["clip"],
                        "mission": r["mission"], "n_images": 1, "split": r["split"],
                        "tator_localization_id": l.id, "tator_media_id": l.media, "frame": l.frame,
                        "qualifier": r["qualifier"], "box_w_px": round(l.width * 3840), "box_h_px": round(l.height * 2160)})
    print("wrote", out / "tator_labels.csv")
    print(Counter((r["mission"], r["split"]) for r in done))


if __name__ == "__main__":
    main()
