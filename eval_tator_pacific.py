#!/usr/bin/env python3
"""
Does adding the Tator Pacific crops (HAW, NIU, RMI_2023, FSM) improve the name classifier?

checkpoints/labeled_crops/ holds both: the crop_frames.py crops (FJI, SLB, TUV, VUT) and the
Tator crops (HAW, NIU, RMI, FSM). PNG is test-only, in checkpoints/tator_pacific/png_test_*.

Compares the CURRENT model (FJI, SLB, TUV, VUT only) with a NEW model
(the same + the Tator training crops) on identical test crops, with the deliverable's settings
(application/classifier_training.fit: C=0.3, no class weighting; a class needs 5+ original
crops; augmented copies are training-only).

  Test 1  PNG_2024 (Tator boxes, never trained on): both models trained on everything else.
  Test 2  FJI / SLB / TUV / VUT held out one at a time; both models trained on the other three,
          the new one also on the Tator crops. Same test crops as the slide (classes with 5+
          crops in the current data), so the CURRENT column must reproduce 0.695 / 0.628.

A test crop whose class a model doesn't have counts as wrong.

  python eval_tator_pacific.py [--tator-dir checkpoints/tator_pacific]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "application"))
from classifier_training import fit, l2_rows  # noqa: E402

LEVELS = ["family", "genus"]
TATOR_MISSIONS = {"HAW", "NIU", "RMI", "FSM"}   # added from Tator (tator_crops.py); the rest is the current data
CUTOFF = 0.75
MIN = 5


def load(labels_csv, emb_json):
    emb = json.loads(Path(emb_json).read_text())
    df = pd.read_csv(labels_csv, low_memory=False)
    df = df[df["key"].astype(str).isin(emb)].copy()
    if "augmented_from" not in df:
        df["augmented_from"] = np.nan
    df["aug"] = df["augmented_from"].notna() & (df["augmented_from"].astype(str).str.strip() != "")
    return df, emb


def has(df, level):
    return df[level].notna() & (df[level].astype(str).str.strip() != "")


def classes_with_min(df, level):
    c = df.loc[~df["aug"] & has(df, level), level].astype(str).value_counts()
    return set(c[c >= MIN].index)


def train(df, emb, level, classes):
    d = df[has(df, level) & df[level].astype(str).isin(classes)]
    X = l2_rows(np.asarray([emb[k] for k in d["key"]], dtype=np.float32))
    return fit(X, d[level].astype(str).to_numpy()), len(d), int((~d["aug"]).sum())


def score(clf, test, emb, level):
    X = l2_rows(np.asarray([emb[k] for k in test["key"]], dtype=np.float32))
    P = clf.predict_proba(X)
    order = np.argsort(P, 1)[:, ::-1]
    y = test[level].astype(str).to_numpy()
    pred = clf.classes_[order[:, 0]]
    return pd.DataFrame({"true": y, "pred": pred, "ok": pred == y, "maxp": P.max(1),
                         "top3": [t in clf.classes_[o[:3]] for t, o in zip(y, order)]}, index=test.index)


def summary(r):
    shown = r["maxp"] >= CUTOFF
    return {"n": len(r), "acc": r["ok"].mean(), "top3": r["top3"].mean(),
            "balanced": balanced_accuracy_score(r["true"], r["pred"]) if len(r) else np.nan,
            "shown@.75": shown.mean(), "right_when_shown": r.loc[shown, "ok"].mean() if shown.any() else np.nan}


def fmt(s):
    return (f"n={s['n']:>5}  acc {s['acc']:.3f}  top3 {s['top3']:.3f}  balanced {s['balanced']:.3f}  "
            f"shown@0.75 {s['shown@.75']:.1%} right {s['right_when_shown']:.3f}")


def size_bin(n):
    return "50+" if n >= 50 else "10-49" if n >= 10 else "5-9" if n >= 5 else "1-4" if n >= 1 else "0 (new to us)"


def compare(cur, new, bins):
    """Print current vs new overall, on classes both know, and by class size."""
    print(f"    current: {fmt(summary(cur))}")
    print(f"    new:     {fmt(summary(new))}")
    print("    accuracy by the class's original crops in the CURRENT data:")
    for b in ["50+", "10-49", "5-9", "1-4", "0 (new to us)"]:
        m = bins == b
        if m.any():
            print(f"      {b:<14} n={m.sum():>5}  current {cur.loc[m, 'ok'].mean():.3f}  new {new.loc[m, 'ok'].mean():.3f}"
                  f"   (top3 {cur.loc[m, 'top3'].mean():.3f} -> {new.loc[m, 'top3'].mean():.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled-dir", default=str(HERE / "checkpoints" / "labeled_crops"))
    ap.add_argument("--tator-dir", default=str(HERE / "checkpoints" / "tator_pacific"))
    args = ap.parse_args()
    L, T = Path(args.labeled_dir), Path(args.tator_dir)

    lab, emb = load(L / "image_labels.csv", L / "images_embeddings.json")
    lab_aug, e2 = load(L / "augmented_labels.csv", L / "augmented_embeddings.json")
    png, e3 = load(T / "png_test_labels.csv", T / "png_test_embeddings.json")
    emb = {**emb, **e2, **e3}
    lab = pd.concat([lab, lab_aug], ignore_index=True)
    is_new = lab["mission"].isin(TATOR_MISSIONS)
    old, new_train = lab[~is_new], lab[is_new]   # current model's data vs the added Tator crops
    assert not png["mission"].isin(lab["mission"]).any(), "PNG must not be in the training data"
    print(f"current data: {(~old['aug']).sum()} crops (+{old['aug'].sum()} augmented), missions "
          f"{sorted(old['mission'].unique())}")
    print(f"tator train:  {(~new_train['aug']).sum()} crops (+{new_train['aug'].sum()} augmented), "
          f"{new_train[~new_train['aug']]['mission'].value_counts().to_dict()}")
    print(f"tator test:   {len(png)} PNG crops")

    for level in LEVELS:
        old_counts = old.loc[~old["aug"] & has(old, level), level].astype(str).value_counts()
        cls_cur = classes_with_min(old, level)
        cls_new = classes_with_min(pd.concat([old, new_train]), level)
        print(f"\n================ {level.upper()}: current model {len(cls_cur)} classes, new model {len(cls_new)} "
              f"({len(cls_new - cls_cur)} added: {', '.join(sorted(cls_new - cls_cur)[:15])}"
              f"{' ...' if len(cls_new - cls_cur) > 15 else ''})")

        # Test 1: PNG
        test = png[has(png, level)]
        cur_clf, *_ = train(old, emb, level, cls_cur)
        new_clf, *_ = train(pd.concat([old, new_train]), emb, level, cls_new)
        cur, new = score(cur_clf, test, emb, level), score(new_clf, test, emb, level)
        bins = test[level].astype(str).map(lambda c: size_bin(old_counts.get(c, 0)))
        print(f"\n  TEST 1: PNG_2024 held out ({len(test)} crops with a {level})")
        compare(cur, new, bins)
        both = test[level].astype(str).isin(cls_cur & cls_new)
        print(f"    only classes both models know (n={both.sum()}): current {cur.loc[both, 'ok'].mean():.3f}  "
              f"new {new.loc[both, 'ok'].mean():.3f}")
        print(f"    PNG crops whose {level} neither model knows: {(~test[level].astype(str).isin(cls_cur | cls_new)).sum()}")

        # Test 2: each current mission held out (same test crops as the slide)
        print(f"\n  TEST 2: each current expedition held out (test = its crops of the {len(cls_cur)} current classes)")
        all_cur, all_new, all_bins = [], [], []
        for m in sorted(old["mission"].unique()):
            test = old[(old["mission"] == m) & ~old["aug"] & old[level].astype(str).isin(cls_cur)]
            rest = old[old["mission"] != m]
            cur_clf, *_ = train(rest, emb, level, cls_cur)
            new_clf, *_ = train(pd.concat([rest, new_train]), emb, level, cls_new)
            c, n = score(cur_clf, test, emb, level), score(new_clf, test, emb, level)
            print(f"    {m}: n={len(test):>4}  acc {c['ok'].mean():.3f} -> {n['ok'].mean():.3f}   "
                  f"top3 {c['top3'].mean():.3f} -> {n['top3'].mean():.3f}")
            all_cur.append(c); all_new.append(n)
            all_bins.append(test[level].astype(str).map(lambda x: size_bin(old_counts.get(x, 0))))
        print("    all four pooled:")
        compare(pd.concat(all_cur), pd.concat(all_new), pd.concat(all_bins))


if __name__ == "__main__":
    main()
