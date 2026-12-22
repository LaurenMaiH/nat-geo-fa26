from flask import Flask, jsonify, request, send_file, render_template, Response
from pathlib import Path
from collections import defaultdict, Counter
import csv
import json
import os
import re
import sys
import shutil
import time
import numpy as np
import hdbscan as hdbscan_lib
import threading
import subprocess
import tempfile
import uuid
from urllib.parse import quote
from datetime import datetime
from dotenv import load_dotenv
from werkzeug.utils import secure_filename

from video_sources import (
    DropboxSource, Video, check_stem_collisions, completed_videos, connect_dropbox, has_completion_records,
    legacy_completion,
    is_video_name, load_manifest, local_video_root, make_source, source_config, video_stem,
    write_json_atomic,
    SOURCE_TYPES, load_manifest, local_video_root, make_source, source_config, video_stem,
)
from classifier import load_classifier, suggest_for_tracks
import feedback
from feedback import Retrainer, sync_feedback
from tator_sync import (
    TatorConfig, TatorRestClient, TatorSyncError, preview_mission, transfer_mission,
)

app = Flask(__name__)

BASE_DIR = Path(__file__).parent.parent  # nat-geo/ (clustering-ui lives inside nat-geo/)
load_dotenv(BASE_DIR / ".env")

# Logistic regression on BioCLIP embeddings that suggests a family/genus per cluster
# (train_cluster_classifier.py). Optional: without the file the app just shows no suggestions.
CLUSTER_CLASSIFIER_PATH = Path(os.environ.get(
    "CLUSTER_CLASSIFIER_PATH", BASE_DIR / "checkpoints" / "cluster_classifier.json"))
CLUSTER_CLASSIFIER_DRIVE_ID = os.environ.get("CLUSTER_CLASSIFIER_DRIVE_ID")  # Google Drive file id, optional
BIOCLIP_CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best.pt"
# Names reviewers give clusters are training data (feedback.py). The model retrains on the base
# labeled crops + those names and is saved next to the base model as *.retrained.json.
# Base data defaults to checkpoints/labeled_crops/ (files from embed_csv_images.py).
CLASSIFIER_BASE_LABELS = os.environ.get("CLASSIFIER_BASE_LABELS")
CLASSIFIER_BASE_EMBEDDINGS = os.environ.get("CLASSIFIER_BASE_EMBEDDINGS")
# The Docker image carries the classifier and its labeled crops here, because docker-compose
# mounts model_cache over checkpoints/ and would otherwise hide the repo's copies (Dockerfile)
BUNDLED_CHECKPOINTS_DIR = BASE_DIR / "bundled_checkpoints"


def seed_checkpoints(bundled=BUNDLED_CHECKPOINTS_DIR, target=None) -> list:
    """Copy each bundled file the checkpoints folder lacks; never overwrites (retrained
    versions and anyone's own files stay). Returns the copied paths, relative to `target`."""
    bundled, target = Path(bundled), Path(target or CLUSTER_CLASSIFIER_PATH.parent)
    copied = []
    for src in sorted(p for p in bundled.rglob("*") if p.is_file()) if bundled.is_dir() else []:
        dest = target / src.relative_to(bundled)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            copied.append(dest.relative_to(target).as_posix())
    return copied


try:
    _seeded = seed_checkpoints()
    if _seeded:
        print(f"Copied the bundled name-suggestion files into {CLUSTER_CLASSIFIER_PATH.parent}: {', '.join(_seeded)}")
except OSError as e:
    print(f"Warning: could not copy the bundled name-suggestion files ({e}); suggestions may be off")

# Deployment and mission ids become folder names under processed_missions/
_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_AUTO_NAME_RE = re.compile(r"^(Cluster \d+|Unassigned)?$")   # no name a person gave (also empty)


def _is_safe_name(name) -> bool:
    """A single file/folder name from the client (a video name): no path separators,
    '..', drive colons or NULs, so it can't point outside the folder it's joined to."""
    return (isinstance(name, str) and bool(name) and ".." not in name
            and not any(c in name for c in "/\\:\0"))


def _is_inside(path: Path, base: Path) -> bool:
    return path.resolve().is_relative_to(base.resolve())


def _split_track_key(key):
    """'<video>__<track_id>' → (video, track_id), or None if it isn't a safe track key."""
    if not isinstance(key, str):
        return None
    video, sep, track_id = key.rpartition("__")
    if not sep or not _is_safe_name(video) or not _ID_RE.match(track_id):
        return None
    return video, track_id


@app.before_request
def _reject_unsafe_path_args():
    """URL parts that end up in file paths (/api/video/<video_name>/..., /api/crop/<video>/<track_id>)."""
    args = request.view_args or {}
    for key in ("video_name", "video"):
        if key in args and not _is_safe_name(args[key]):
            return jsonify({"error": f"Invalid video name {args[key]!r}"}), 400
    if "track_id" in args and not _ID_RE.match(args["track_id"]):
        return jsonify({"error": f"Invalid track id {args['track_id']!r}"}), 400


# ── Deployments ────────────────────────────────────────────────────────────────
# processed_missions/<deployment_id>/deployment.json  → {"deployment_id", "source": {"type", "root"}, ...}
#   (older files have "dropbox_root" instead of "source" — read as a Dropbox source)
# processed_missions/<deployment_id>/<mission_id>/     → unchanged per-mission data

def _deployments_root() -> Path:
    return BASE_DIR / "processed_missions"


def _local_upload_root() -> Path:
    root = Path(os.environ.get("LOCAL_UPLOAD_ROOT", _deployments_root() / ".local_uploads")).resolve()
    os.environ.setdefault("LOCAL_UPLOAD_ROOT", str(root))
    return root


def _deployment_dir(deployment_id) -> Path:
    # Falsy deployment_id happens when no deployment exists yet (fresh install) —
    # return a path that's guaranteed not to exist rather than crashing.
    return _deployments_root() / (deployment_id or "__none__")


def _list_deployments():
    root = _deployments_root()
    if not root.exists():
        return []
    return sorted(
        d.name for d in root.iterdir()
        if d.is_dir() and (d / "deployment.json").exists()
    )


def _load_deployment(deployment_id):
    if not deployment_id:
        return None
    path = _deployment_dir(deployment_id) / "deployment.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _ensure_deployment(deployment_id: str, source: dict):
    """Create (or verify) a deployment folder + config. Called the first time
    the pipeline targets a given deployment. `source` is {"type", "root"}."""
    if not _ID_RE.match(deployment_id or ""):
        raise ValueError(f"Invalid deployment id: {deployment_id!r}")
    d = _deployment_dir(deployment_id)
    d.mkdir(parents=True, exist_ok=True)
    config_path = d / "deployment.json"
    if not config_path.exists():
        config_path.write_text(json.dumps({
            "deployment_id": deployment_id,
            "source": {"type": source["type"], "root": source["root"]},
            "created_at": datetime.now().isoformat(),
        }, indent=2))
    return _load_deployment(deployment_id)


def _default_deployment_id():
    deployments = _list_deployments()
    return deployments[0] if deployments else None


def _default_mission_id(deployment_id):
    """First mission (by name) under a deployment that has an embeddings file."""
    if not deployment_id:
        return None
    d = _deployment_dir(deployment_id)
    if not d.exists():
        return None
    for mission_dir in sorted(d.iterdir()):
        if mission_dir.is_dir() and next(mission_dir.glob("*_embeddings.json"), None):
            return mission_dir.name
    return None


_current_deployment_id = _default_deployment_id()
_review_mission_id      = _default_mission_id(_current_deployment_id)


def _review_paths(mission_id=None):
    # Falsy m happens when the current deployment has no missions yet —
    # fall back to a sentinel so load_state()/load_embeddings() see "doesn't
    # exist" and return their empty defaults instead of crashing.
    m = mission_id or _review_mission_id or "__none__"
    d = _deployment_dir(_current_deployment_id) / m
    return d / f"{m}_embeddings.json", d / "state.json"


_dbx_instance = None  # only created when a Dropbox deployment needs it
_proxy_status: dict[str, str] = {}  # str(proxy path) → "generating" | "ready" | "error"
_proxy_lock = threading.Lock()


def _iter_detection_rows(csv_file):
    """Parsed rows of a detections CSV. Malformed rows (e.g. a sentinel row or a
    half-written last line left by a crashed run) are skipped with one warning."""
    bad = 0
    with open(csv_file, newline='') as f:
        for row in csv.DictReader(f):
            try:
                parsed = {
                    'video':    video_stem(row['media_id']),
                    'frame':    int(row['frame']),
                    'track_id': int(row['track_id']),
                    'class':    row['class'] or '',
                    'x':        float(row['x']),
                    'y':        float(row['y']),
                    'w':        float(row['width']),
                    'h':        float(row['height']),
                    'conf':     float(row['confidence']),
                }
            except (KeyError, TypeError, ValueError, AttributeError):
                bad += 1
                continue
            yield parsed
    if bad:
        print(f"Warning: skipped {bad} unreadable row(s) in {csv_file}")


def _load_deployment_detections(deployment_id):
    """Load detections CSVs from every mission under the given deployment."""
    cache = {}
    if not deployment_id:
        return cache
    d = _deployment_dir(deployment_id)
    if not d.exists():
        return cache
    for mission_dir in sorted(d.iterdir()):
        if not mission_dir.is_dir():
            continue
        csv_file = next(mission_dir.glob("*_detections.csv"), None)
        if not csv_file or not csv_file.exists():
            continue
        for r in _iter_detection_rows(csv_file):
            cache.setdefault(r['video'], {}).setdefault(r['frame'], []).append({
                'track_id': r['track_id'],
                'class':    r['class'],
                'x':        r['x'],
                'y':        r['y'],
                'w':        r['w'],
                'h':        r['h'],
                'conf':     round(r['conf'], 3),
            })
    return cache


DETECTIONS_CACHE = _load_deployment_detections(_current_deployment_id)


def get_proxy_fps(video_name):
    proxy = _proxy_path(video_name)
    if proxy.exists():
        try:
            out = subprocess.run(
                ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_streams', str(proxy)],
                capture_output=True, text=True,
            )
            data = json.loads(out.stdout)
            for s in data.get('streams', []):
                if s.get('codec_type') == 'video':
                    num, den = s.get('avg_frame_rate', '30/1').split('/')
                    return float(num) / float(den)
        except Exception:
            pass
    return 30.0


def get_black_frame_offset(video_name):
    proxy = _proxy_path(video_name)
    if proxy.exists():
        try:
            out = subprocess.run(
                ['ffmpeg', '-i', str(proxy), '-vf', 'blackdetect=d=0:pix_th=0.1',
                 '-an', '-f', 'null', '/dev/null'],
                capture_output=True, text=True,
            )
            for line in out.stderr.splitlines():
                if 'black_start:0' in line and 'black_end:' in line:
                    for part in line.split():
                        if part.startswith('black_end:'):
                            return float(part.split(':')[1])
        except Exception:
            pass
    return 0.0


COLORS = [
    "#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6",
    "#EC4899", "#14B8A6", "#F97316", "#84CC16", "#06B6D4",
    "#A855F7", "#F43F5E", "#0EA5E9", "#22C55E", "#EAB308",
]


# ── State ──────────────────────────────────────────────────────────────────────

_DEFAULT_TRASH = lambda: {"track_keys": [], "metadata": {}}


def load_state():
    _, state_path = _review_paths()
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if "trash" not in state:
            state["trash"] = _DEFAULT_TRASH()
        return state
    return {
        "initialized": False,
        "seed_video": None,
        "hdbscan_params": {"min_cluster_size": 2, "min_samples": 1},
        "cosine_threshold": 0.25,
        "classifier_min_prob": None,   # None: use the classifier's own default
        "videos": {},
        "clusters": {
            "noise": {
                "id": "noise", "name": "Unassigned", "color": "#6B7280",
                "track_keys": [], "centroid": None, "representative": None,
            }
        },
        "track_assignments": {},
        "current_video": None,
        "trash": _DEFAULT_TRASH(),
    }


def save_state(state):
    _, state_path = _review_paths()
    state_path.write_text(json.dumps(state, indent=2))


def load_embeddings():
    emb_path, _ = _review_paths()
    if not emb_path.exists():
        return {}
    return json.loads(emb_path.read_text())


# ── Helpers ────────────────────────────────────────────────────────────────────

def l2_norm(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return (v / n).tolist() if n > 0 else v.tolist()


def compute_centroid(track_keys, emb_dict):
    vecs = [emb_dict[k] for k in track_keys if k in emb_dict]
    if not vecs:
        return None
    return l2_norm(np.mean(vecs, axis=0))


def find_representative(track_keys, centroid, emb_dict):
    if not centroid or not track_keys:
        return None
    c = np.array(centroid, dtype=np.float32)
    best, best_dist = None, float("inf")
    for k in track_keys:
        if k in emb_dict:
            d = 1.0 - float(np.dot(np.array(l2_norm(emb_dict[k])), c))
            if d < best_dist:
                best, best_dist = k, d
    return best


def prune_empty_clusters(state):
    empty = [cid for cid, c in state["clusters"].items()
             if cid != "noise" and not c.get("track_keys")]
    for cid in empty:
        del state["clusters"][cid]
        for k, v in state["track_assignments"].items():
            if v == cid:
                state["track_assignments"][k] = "noise"
                if k not in state["clusters"]["noise"]["track_keys"]:
                    state["clusters"]["noise"]["track_keys"].append(k)


# ── Name suggestions (logistic regression on embeddings) ──────────────────────

def get_cluster_classifier():
    """The cached classifier bundle, or None. Downloads it once if a Drive id is configured."""
    if not CLUSTER_CLASSIFIER_PATH.exists() and CLUSTER_CLASSIFIER_DRIVE_ID:
        try:
            import gdown
            CLUSTER_CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
            gdown.download(id=CLUSTER_CLASSIFIER_DRIVE_ID, output=str(CLUSTER_CLASSIFIER_PATH), quiet=True)
        except Exception as e:
            print(f"Cluster classifier download failed ({type(e).__name__}: {e})")
    path = _retrainer.store().path()   # the newest model version (v1 = this base file)
    if path != CLUSTER_CLASSIFIER_PATH:
        bundle = load_classifier(path, BIOCLIP_CHECKPOINT_PATH)
        if bundle is not None:
            return bundle
    return load_classifier(CLUSTER_CLASSIFIER_PATH, BIOCLIP_CHECKPOINT_PATH)


def _retrain_config():
    """Paths for the retrainer, read at run time (tests point CLUSTER_CLASSIFIER_PATH elsewhere)."""
    d = CLUSTER_CLASSIFIER_PATH.parent
    return {
        "base_model": CLUSTER_CLASSIFIER_PATH,
        "models_dir": d / "models",
        "feedback_dir": d / "feedback",
        "base_labels": Path(CLASSIFIER_BASE_LABELS or d / "labeled_crops" / "image_labels.csv"),
        "base_embeddings": Path(CLASSIFIER_BASE_EMBEDDINGS or d / "labeled_crops" / "images_embeddings.json"),
        "worms_cache": d / "worms_cache.json",
        "aug_labels": d / "labeled_crops" / "augmented_labels.csv",
        "aug_embeddings": d / "labeled_crops" / "augmented_embeddings.json",
    }


_retrainer = Retrainer(_retrain_config)


def _import_legacy_retrained():
    """Before model versions existed, retrains overwrote cluster_classifier.retrained.json:
    keep that model as v2 so nothing learned is lost."""
    legacy = CLUSTER_CLASSIFIER_PATH.with_name(CLUSTER_CLASSIFIER_PATH.stem + ".retrained.json")
    store = _retrainer.store()
    if legacy.exists() and len(store.versions()) == 1:
        try:
            bundle = json.loads(legacy.read_text())
            store.add(bundle, n_labels=bundle.get("n_feedback_clusters", 0), n_feedback=bundle.get("n_feedback", 0),
                      new_classes=bundle.get("new_classes", []), changes=[],
                      reason="model retrained before versions existed")
            legacy.unlink()
        except (OSError, ValueError) as e:
            print(f"Could not import {legacy} ({type(e).__name__}: {e})")


_import_legacy_retrained()


def _feedback_path(deployment_id=None, mission_id=None):
    dep, mission = deployment_id or _current_deployment_id, mission_id or _review_mission_id
    if not dep or not mission:
        return None
    return _retrain_config()["feedback_dir"] / f"{dep}__{mission}.json"


def record_training_labels(state, emb_dict, deployment_id=None, mission_id=None):
    """
    Snapshot a mission's named clusters as training examples (the open mission by
    default) and retrain in the background if anything changed. Called after every
    edit that can change a named cluster's tracks or name.
    """
    dep, mission = deployment_id or _current_deployment_id, mission_id or _review_mission_id
    path = _feedback_path(dep, mission)
    if path is None:
        return
    if sync_feedback(state, emb_dict, path, dep, mission):
        _retrainer.schedule()


# ── Confirmed labels: any mission, history, undo ──────────────────────────────

def _mission_paths(deployment_id, mission_id):
    """(embeddings, state.json) of any mission, or None if the ids aren't safe folder names."""
    if not (isinstance(deployment_id, str) and isinstance(mission_id, str)
            and _ID_RE.match(deployment_id) and _ID_RE.match(mission_id)):
        return None
    d = _deployment_dir(deployment_id) / mission_id
    return d / f"{mission_id}_embeddings.json", d / "state.json"


def _is_open_mission(deployment_id, mission_id):
    return deployment_id == _current_deployment_id and mission_id == _review_mission_id


def _training_label(cluster):
    """The name a cluster currently teaches the model with, or None."""
    name = (cluster.get("name") or "").strip()
    return name if feedback.is_training_name(name) and not cluster.get("train_excluded") else None


def _set_cluster_name(cluster, deployment_id, mission_id, cid, name, via, log=True):
    """Rename a cluster; if that changes what it teaches the model, log it (unless the
    caller logs the whole change itself). Returns the history entry (for the undo toast) or None."""
    old_name, old_label = cluster.get("name"), _training_label(cluster)
    old_via, old_excluded = cluster.get("name_via"), bool(cluster.get("train_excluded"))
    cluster["name"] = name
    if (old_name or "").strip() == (name or "").strip():
        return None
    cluster["name_via"] = "accept" if via == "accept" else "rename"
    cluster["name_at"] = datetime.now().isoformat(timespec="seconds")
    cluster.pop("train_excluded", None)        # a new name is a new label
    new_label = _training_label(cluster)
    if not log or (not old_label and not new_label):
        return None
    action = "confirm" if not old_label else "unconfirm" if not new_label else "rename"
    return feedback.append_history(
        _retrain_config()["feedback_dir"], action=action, deployment=deployment_id, mission=mission_id,
        cluster_id=cid, **{"from": old_name, "to": name}, via=cluster["name_via"],
        from_via=old_via, from_excluded=old_excluded)


def _label_change_info(entry):
    """What the undo toast says about a label change."""
    if entry is None:
        return None
    info = {"history_id": entry["id"], "cluster_id": entry["cluster_id"], "action": entry["action"],
            "from": entry.get("from"), "to": entry.get("to"), "name": entry.get("name")}
    if entry["action"] == "classify":
        info.update(kind=entry.get("kind"), trains=entry.get("trains", False), note=entry.get("note"))
        return info
    name = entry.get("name") if entry["action"] in ("exclude", "include") else entry.get("to")
    info["taxon"] = _resolve_now(name) if entry["action"] != "unconfirm" else None
    return info


def _resolve_now(name):
    """Taxon for a name without waiting for WoRMS: cached answer or the model's own classes.
    {"genus", "family"}, None (not a taxon), or "checking" (needs a WoRMS lookup)."""
    names = feedback._read_json(_retrain_config()["feedback_dir"] / feedback.NAMES_FILE, {})
    name = (name or "").strip()
    if name in names:
        return names[name]
    try:
        return feedback.resolve_label(name, load_classifier(CLUSTER_CLASSIFIER_PATH), lookup=None)
    except feedback.LookupUnavailable:
        return "checking"


def _catch_up_labels():
    """At startup: names given before retraining existed, or edited by hand, become training
    data (each mission's feedback file is brought in line with its state.json)."""
    for dep in _list_deployments():
        for mdir in sorted(p for p in _deployment_dir(dep).iterdir() if p.is_dir()):
            paths = _mission_paths(dep, mdir.name)
            if paths is None or not paths[1].exists() or not paths[0].exists():
                continue
            try:
                record_training_labels(json.loads(paths[1].read_text()), json.loads(paths[0].read_text()),
                                       dep, mdir.name)
            except (OSError, ValueError) as e:
                print(f"Label catch-up skipped {dep}/{mdir.name} ({type(e).__name__}: {e})")


def _save_mission_and_sync(state, deployment_id, mission_id):
    emb_path, state_path = _mission_paths(deployment_id, mission_id)
    state_path.write_text(json.dumps(state, indent=2))
    emb = json.loads(emb_path.read_text()) if emb_path.exists() else {}
    record_training_labels(state, emb, deployment_id, mission_id)


def refresh_suggestions(state, emb_dict, cids=None):
    """
    Recompute the suggested name for the given clusters (all when cids is None).
    Called after clustering and after every edit that changes a cluster's tracks.
    Never touches the cluster's name or membership.
    """
    bundle = get_cluster_classifier()
    if cids is None:
        cids = list(state["clusters"])
    for cid in cids:
        cluster = state["clusters"].get(cid)
        if cid == "noise" or cluster is None:
            continue
        suggestion = suggest_for_tracks(
            cluster.get("track_keys", []), emb_dict, bundle, state.get("classifier_min_prob"))
        if suggestion is None:
            cluster.pop("suggestion", None)
        else:
            cluster["suggestion"] = suggestion


def _load_mission_manifest(deployment_id, mission_id) -> dict:
    if not deployment_id or not mission_id:
        return {}
    path = _deployment_dir(deployment_id) / mission_id / f"{mission_id}_manifest.json"
    try:
        return load_manifest(path)
    except (OSError, ValueError) as e:
        print(f"Warning: could not read {path}: {e}")
        return {}


def _mission_completion(mission_dir: Path, mission_id: str, source, all_videos):
    """({stem: n_tracks} for the videos a run skips as done, the video the detections CSV
    ends at when that was inferred from it, else None). The pipeline's own rule: a mission
    without completion records (processed before they existed) is done up to the CSV's last row."""
    manifest = load_manifest(mission_dir / f"{mission_id}_manifest.json")
    csv_path = mission_dir / f"{mission_id}_detections.csv"
    if has_completion_records(manifest) or not csv_path.exists():
        return completed_videos(manifest), None
    emb_path = mission_dir / f"{mission_id}_embeddings.json"
    embeddings = json.loads(emb_path.read_text()) if emb_path.exists() else {}   # for the track counts
    legacy = legacy_completion(source, all_videos, manifest, csv_path, embeddings)
    if not legacy:
        return completed_videos(manifest), None
    return completed_videos({**manifest, **legacy}), list(legacy.values())[-1]["filename"]


def _mission_source_config(deployment_id, mission_id) -> dict:
    """The mission's video source {"type", "root"}: saved in its mission.json when a run
    started it, else the deployment's (every mission processed before mission.json existed)."""
    path = _deployment_dir(deployment_id) / (mission_id or "") / "mission.json"
    if mission_id and path.exists():
        try:
            src = json.loads(path.read_text()).get("source") or {}
            if src.get("type") in SOURCE_TYPES and src.get("root"):
                return {"type": src["type"], "root": src["root"]}
        except (OSError, ValueError) as e:
            print(f"Warning: could not read {path}: {e}")
    return source_config(_load_deployment(deployment_id) or {})


def _same_source(a: dict, b: dict) -> bool:
    return a["type"] == b["type"] and str(a["root"]).strip().rstrip("/\\") == str(b["root"]).strip().rstrip("/\\")


def mission_track_counts(emb_dict):
    """{video: n_tracks} for the review mission, sorted by video. Includes clips the
    pipeline finished with zero tracks (from the manifest's completion records); a
    mission without them (e.g. processed before manifests) lists embeddings only."""
    counts = Counter(k.rsplit("__", 1)[0] for k in emb_dict)
    for video in completed_videos(_load_mission_manifest(_current_deployment_id, _review_mission_id)):
        counts.setdefault(video, 0)
    return dict(sorted(counts.items()))


def sorted_videos(emb_dict):
    return list(mission_track_counts(emb_dict))


def _mission_id_for_video(video_name: str):
    """Extract the owning mission id from a `<mission>_c<NNN>` video name."""
    parts = video_name.rsplit('_c', 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return None


def _crops_dir_for_video(video):
    """Resolve the crops directory for a video clip, within the current deployment."""
    mission_id = _mission_id_for_video(video)
    if mission_id:
        candidate = _deployment_dir(_current_deployment_id) / mission_id / f"{mission_id}_crops"
        if candidate.exists():
            return candidate
    return _deployment_dir(_current_deployment_id) / (_review_mission_id or "") / f"{_review_mission_id}_crops"


def _owning_mission_id(video_name: str):
    """Mission folder holding this clip: parsed from `<mission>_c<NNN>` when that
    folder exists, else the mission under review (local clips can have any name)."""
    mission_id = _mission_id_for_video(video_name)
    if mission_id and _ID_RE.match(mission_id) and (_deployment_dir(_current_deployment_id) / mission_id).is_dir():
        return mission_id
    return _review_mission_id


def _proxy_dir_for_video(video_name: str) -> Path:
    """Return (and create) the proxy_videos dir for the mission owning this video clip."""
    mission_id = _owning_mission_id(video_name)
    parent = _deployment_dir(_current_deployment_id) / (mission_id or "")
    parent.mkdir(parents=True, exist_ok=True)
    candidate = parent / "proxy_videos"
    candidate.mkdir(exist_ok=True)
    return candidate


def _proxy_path(video_name: str) -> Path:
    path = _proxy_dir_for_video(video_name) / f"{video_stem(video_name)}_proxy.mp4"
    if not _is_inside(path, _deployment_dir(_current_deployment_id)):
        raise ValueError(f"Invalid video name {video_name!r}")
    return path


def _dropbox_mission_path_for(video_name: str, deployment_id, review_mission_id) -> str:
    """Return the Dropbox folder path for the mission owning this video clip.

    Root comes from the deployment's config, not a hardcoded string,
    so this works regardless of which Dropbox account/folder a deployment uses.
    """
    mission_id = _mission_id_for_video(video_name) or review_mission_id
    deployment = _load_deployment(deployment_id) or {}
    root = source_config(deployment)["root"]
    if mission_id:
        segs = mission_id.split('_', 1)
        mission_upper = segs[0].upper() + ('_' + segs[1] if len(segs) > 1 else '')
        return f"{root}/{mission_upper}/Video"
    return root


def best_crop_path(video, track_id):
    video_dir = _crops_dir_for_video(video) / video
    if not video_dir.exists() or not _is_inside(video_dir, _deployment_dir(_current_deployment_id)):
        return None
    try:
        id_prefix = f"id{int(track_id):04d}"
    except ValueError:
        id_prefix = track_id
    matches = sorted(video_dir.glob(f"{id_prefix}_*_mid.jpg"))
    if not matches:
        matches = sorted(video_dir.glob(f"{id_prefix}_*.jpg"))
    return matches[0] if matches else None


def track_sort_key(tid):
    try:
        return int(tid.lstrip("id") or 0)
    except ValueError:
        return 0


def next_color(state):
    """Pick the first color from COLORS not already in use."""
    used = {c["color"] for c in state["clusters"].values()}
    return next((c for c in COLORS if c not in used), COLORS[len(state["clusters"]) % len(COLORS)])


def next_cluster_num(state):
    """Return the next unused cluster integer. Ids of clusters waiting in the trash count as
    used, so restoring their tracks can't land in a newer cluster that took the same id."""
    trashed = state.get("trash", {}).get("metadata", {}).get("clusters", {})
    nums = [
        int(k.split("_")[1])
        for k in [*state["clusters"], *trashed]
        if k.startswith("cluster_") and k.split("_")[1].isdigit()
    ]
    return max(nums) + 1 if nums else 0


# ── Sequential HDBSCAN helpers ────────────────────────────────────────────────

def hdbscan_video(track_keys, emb_dict, min_cluster_size, min_samples):
    """
    Run HDBSCAN on a single video's tracks.
    Returns {local_label: [track_key, ...]}
    Noise points (label == -1) get individual singleton entries.
    """
    if not track_keys:
        return {}

    embs = np.array([emb_dict[k] for k in track_keys], dtype=np.float32)

    if len(track_keys) == 1:
        return {"0": track_keys}

    labels = hdbscan_lib.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        core_dist_n_jobs=-1,
    ).fit_predict(embs)

    result = defaultdict(list)
    noise_idx = 0
    for key, label in zip(track_keys, labels):
        if label == -1:
            result[f"noise_{noise_idx}"].append(key)
            noise_idx += 1
        else:
            result[str(label)].append(key)

    return dict(result)


def match_local_to_global(local_centroid, clusters, threshold):
    """
    Find the closest existing global cluster by cosine distance.
    Returns (cluster_id, distance).
    If nothing is close enough (or no clusters exist), returns (None, inf).
    """
    best_cid, best_dist = None, float("inf")
    for cid, cluster in clusters.items():
        if cid == "noise" or not cluster.get("centroid"):
            continue
        c = np.array(cluster["centroid"], dtype=np.float32)
        lc = np.array(local_centroid, dtype=np.float32)
        dist = 1.0 - float(np.dot(lc, c))
        if dist < best_dist:
            best_dist, best_cid = dist, cid

    if best_cid is None or best_dist > threshold:
        return None, best_dist

    return best_cid, best_dist


def _send_to_noise(state, track_key, affected_cids):
    """Move a track to Unassigned, cleaning up its old cluster."""
    old_cid = state["track_assignments"].get(track_key)
    if old_cid and old_cid != "noise":
        old_keys = state["clusters"].get(old_cid, {}).get("track_keys", [])
        if track_key in old_keys:
            old_keys.remove(track_key)
        affected_cids.add(old_cid)
    if track_key not in state["clusters"]["noise"]["track_keys"]:
        state["clusters"]["noise"]["track_keys"].append(track_key)
    state["track_assignments"][track_key] = "noise"


def _assign_track(state, track_key, target_cid, affected_cids):
    """Move a track to target_cid, cleaning up its old cluster."""
    old_cid = state["track_assignments"].get(track_key)
    if old_cid and old_cid != target_cid:
        old_keys = state["clusters"].get(old_cid, {}).get("track_keys", [])
        if track_key in old_keys:
            old_keys.remove(track_key)
        affected_cids.add(old_cid)
    if track_key not in state["clusters"][target_cid]["track_keys"]:
        state["clusters"][target_cid]["track_keys"].append(track_key)
    state["track_assignments"][track_key] = target_cid
    affected_cids.add(target_cid)


# ── Video proxy helpers ───────────────────────────────────────────────────────

def get_dbx():
    global _dbx_instance
    if _dbx_instance is None:
        _dbx_instance = connect_dropbox()
    return _dbx_instance


def _proxy_source_video(video_name: str, deployment_id, mission_id, review_mission_id):
    """(source, Video) to build this clip's proxy from.

    Uses the mission manifest written by the pipeline; the path in it is relative
    to the source root, so it is resolved against the mission's source (its
    mission.json, else the deployment's). Missions processed before manifests
    existed (e.g. the Palau sample) fall back to rebuilding the Dropbox path from
    the video name.
    """
    cfg = _mission_source_config(deployment_id, mission_id)
    manifest = _load_mission_manifest(deployment_id, mission_id)
    entry = manifest.get(video_name)
    if cfg["type"] == "dropbox":
        source = DropboxSource(cfg["root"], dbx=get_dbx())
    else:
        source = make_source(cfg)
    if entry:
        return source, Video(entry["filename"], entry["path"])
    if cfg["type"] != "dropbox":
        raise FileNotFoundError(f"{video_name} is not in the {mission_id} manifest")
    # plw_dscm_12_c001 → PLW_dscm_12_c001.mp4
    parts = video_name.split("_")
    filename = parts[0].upper() + "_" + "_".join(parts[1:]) + ".mp4"
    folder = _dropbox_mission_path_for(video_name, deployment_id, review_mission_id)
    return source, Video(filename, f"{folder}/{filename}")


def _generate_proxy(video_name: str, proxy_path: Path, deployment_id, mission_id, review_mission_id):
    """Runs in a thread; everything it needs is resolved by the request that started it,
    so switching deployment/mission meanwhile doesn't change where it reads or writes."""
    key = str(proxy_path)
    if proxy_path.exists():
        with _proxy_lock:
            _proxy_status[key] = "ready"
        return
    # One generation per proxy path at a time (see api_proxy_start), so a fixed name is safe;
    # leftovers from a hard stop are removed at startup (_cleanup_stale_temp_files).
    ffmpeg_tmp = proxy_path.with_name(f"{video_stem(video_name)}_proxy.tmp.mp4")
    try:
        source, video = _proxy_source_video(video_name, deployment_id, mission_id, review_mission_id)
        # Local: ffmpeg reads the source file in place. Dropbox: a temp download.
        with source.local_copy(video) as src_path:
            subprocess.run(
                [
                    "ffmpeg", "-i", str(src_path),
                    "-vf", "scale=-2:480",
                    "-c:v", "libx264", "-crf", "30", "-preset", "ultrafast",
                    "-movflags", "+faststart",
                    "-y", str(ffmpeg_tmp),
                ],
                check=True,
                capture_output=True,
            )
        ffmpeg_tmp.replace(proxy_path)
        with _proxy_lock:
            _proxy_status[key] = "ready"
    except Exception as e:
        print(f"Proxy generation failed for {video_name}: {e}")
        with _proxy_lock:
            _proxy_status[key] = "error"
    finally:
        ffmpeg_tmp.unlink(missing_ok=True)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    state = load_state()
    emb = load_embeddings()
    for v, n in mission_track_counts(emb).items():
        entry = state["videos"].get(v, {"name": v, "status": "pending"})
        entry["track_count"] = n
        entry["no_detections"] = n == 0
        state["videos"][v] = entry
    return jsonify(state)


@app.route("/api/videos")
def api_videos():
    state = load_state()
    emb = load_embeddings()
    return jsonify([
        {
            "name": v,
            "status": state["videos"].get(v, {}).get("status", "pending"),
            "track_count": n,
            "no_detections": n == 0,   # processed clip with no tracks (MaxN = 0)
        }
        for v, n in mission_track_counts(emb).items()
    ])


def frames_count_from_video_start(video_name) -> bool:
    """True when this clip's detection frame numbers count from frame 0 of the video file
    (pipeline runs that record "frame_origin": "video_start" in the manifest, or CSVs
    converted by scripts/convert_frame_numbers.py). Older runs counted from the first
    non-black frame, so the player has to skip the black intro to line boxes up."""
    mission_id = _owning_mission_id(video_name)
    entry = _load_mission_manifest(_current_deployment_id, mission_id).get(video_stem(video_name)) \
        if mission_id else None
    return isinstance(entry, dict) and entry.get("frame_origin") == "video_start"


@app.route("/api/video/<video_name>/detections")
def api_video_detections(video_name):
    return jsonify({
        "fps":            get_proxy_fps(video_name),
        "black_duration": 0.0 if frames_count_from_video_start(video_name)
                          else get_black_frame_offset(video_name),
        "detections":     DETECTIONS_CACHE.get(video_name, {}),
    })


@app.route("/api/video/<video_name>/tracks")
def api_video_tracks(video_name):
    state = load_state()
    emb = load_embeddings()
    trash_keys = set(state.get("trash", {}).get("track_keys", []))
    track_ids = sorted(
        [k.rsplit("__", 1)[1] for k in emb if k.rsplit("__", 1)[0] == video_name],
        key=track_sort_key,
    )
    detections = DETECTIONS_CACHE.get(video_name, {})
    timing = defaultdict(lambda: {"first_frame": None, "last_frame": None, "confidence": []})
    for frame, boxes in detections.items():
        for box in boxes:
            tid = str(box.get("track_id"))
            rec = timing[tid]
            frame_num = int(frame)
            rec["first_frame"] = frame_num if rec["first_frame"] is None else min(rec["first_frame"], frame_num)
            rec["last_frame"] = frame_num if rec["last_frame"] is None else max(rec["last_frame"], frame_num)
            if box.get("conf") is not None:
                rec["confidence"].append(float(box["conf"]))
    result = []
    for tid in track_ids:
        key = f"{video_name}__{tid}"
        if key in trash_keys:
            continue
        rec = timing.get(str(tid), {})
        confidences = rec.get("confidence", [])
        result.append({
            "track_key": key,
            "track_id": tid,
            "cluster_id": state["track_assignments"].get(key, "noise"),
            "first_frame": rec.get("first_frame"),
            "last_frame": rec.get("last_frame"),
            "confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
        })
    return jsonify(result)


@app.route("/api/video/<video_name>/stats")
def api_video_stats(video_name):
    state = load_state()
    detections = DETECTIONS_CACHE.get(video_name, {})

    # Build track_id (int) → cluster_id for this video
    track_to_cluster = {}
    for track_key, cid in state.get("track_assignments", {}).items():
        vid, tid = track_key.rsplit("__", 1)
        if vid == video_name:
            try:
                track_to_cluster[int(tid)] = cid
            except ValueError:
                pass

    cluster_objs = state.get("clusters", {})
    all_cids = list(cluster_objs.keys())

    # Per-frame accumulation
    frame_cluster_tracks = {}   # frame → {cid → set of track_ids}
    class_dist = defaultdict(int)
    conf_by_frame = defaultdict(lambda: [0.0, 0])   # frame → [sum, count]
    spatial_grid = defaultdict(int)                  # (gx, gy) → count
    track_first = {}
    track_last = {}
    GRID = 10

    for frame, boxes in detections.items():
        fc = defaultdict(set)
        for box in boxes:
            tid = box["track_id"]
            cid = track_to_cluster.get(tid, "noise")
            fc[cid].add(tid)
            class_dist[box["class"]] += 1
            conf_by_frame[frame][0] += box["conf"]
            conf_by_frame[frame][1] += 1
            gx = min(int(box["x"] * GRID), GRID - 1)
            gy = min(int(box["y"] * GRID), GRID - 1)
            spatial_grid[(gx, gy)] += 1
            if tid not in track_first:
                track_first[tid] = frame
            track_last[tid] = frame
        frame_cluster_tracks[frame] = fc

    # frames_data: one entry per frame, all cluster IDs present
    frames_data = []
    for frame in sorted(frame_cluster_tracks.keys()):
        entry = {"frame": frame}
        for cid in all_cids:
            entry[cid] = len(frame_cluster_tracks[frame].get(cid, set()))
        frames_data.append(entry)

    # Confidence timeline (every frame, averaged)
    confidence_timeline = [
        {"frame": f, "avg_conf": round(s / c, 4)}
        for f, (s, c) in sorted(conf_by_frame.items()) if c > 0
    ]

    # Track durations (in frames)
    track_durations = [
        track_last[tid] - track_first[tid] + 1
        for tid in track_first
    ]

    cluster_meta = [
        {"id": cid, "name": cluster_objs[cid].get("name", cid), "color": cluster_objs[cid].get("color", "#6B7280")}
        for cid in all_cids
    ]

    return jsonify({
        "frames_data": frames_data,
        "cluster_meta": cluster_meta,
        "class_distribution": dict(class_dist),
        "confidence_timeline": confidence_timeline,
        "spatial_heatmap": [{"gx": gx, "gy": gy, "count": cnt} for (gx, gy), cnt in spatial_grid.items()],
        "track_durations": track_durations,
        "total_detections": sum(len(b) for b in detections.values()),
        "total_tracks": len(track_first),
    })


@app.route("/api/initialize", methods=["POST"])
def api_initialize():
    """
    Seed the clustering state by running HDBSCAN on the seed video only.
    Each cluster found becomes a global cluster with a centroid.
    Noise tracks go to Unassigned.
    All subsequent videos are queued as pending.
    """
    body = request.get_json()
    seed_video       = body["seed_video"]
    min_cluster_size = int(body.get("min_cluster_size", 2))
    min_samples      = int(body.get("min_samples", 1))
    cosine_threshold = float(body.get("cosine_threshold", 0.25))

    emb_dict = load_embeddings()
    track_counts = mission_track_counts(emb_dict)
    all_vids = list(track_counts)
    if seed_video not in all_vids:
        return jsonify({"error": "Unknown video"}), 400

    # ── HDBSCAN on seed video only ────────────────────────────────────────────
    track_keys    = [k for k in emb_dict if k.rsplit("__", 1)[0] == seed_video]
    if not track_keys:
        return jsonify({"error": f"{seed_video} has no detections, so it can't seed the clusters. "
                                 "Pick a seed video that has tracks."}), 400
    local_clusters = hdbscan_video(track_keys, emb_dict, min_cluster_size, min_samples)

    clusters    = {
        "noise": {
            "id": "noise", "name": "Unassigned", "color": "#6B7280",
            "track_keys": [], "centroid": None, "representative": None,
        }
    }
    assignments = {}
    color_idx   = 0

    # First pass — build real clusters from HDBSCAN non-noise labels
    noise_keys = []
    for local_label, keys in sorted(local_clusters.items()):
        if local_label.startswith("noise_"):
            noise_keys.extend(keys)
            continue
        cid      = f"cluster_{color_idx}"
        centroid = compute_centroid(keys, emb_dict)
        clusters[cid] = {
            "id":             cid,
            "name":           f"Cluster {color_idx}",
            "color":          COLORS[color_idx % len(COLORS)],
            "track_keys":     keys,
            "centroid":       centroid,
            "representative": find_representative(keys, centroid, emb_dict),
        }
        for k in keys:
            assignments[k] = cid
        color_idx += 1

    # Second pass — give noise points a chance to join an existing cluster
    # or become their own singleton cluster rather than going straight to Unassigned
    for k in noise_keys:
        centroid = l2_norm(emb_dict[k]) if k in emb_dict else None
        if centroid is None:
            clusters["noise"]["track_keys"].append(k)
            assignments[k] = "noise"
            continue

        matched_cid, _ = match_local_to_global(centroid, clusters, cosine_threshold)

        if matched_cid is not None:
            # Close enough to an existing cluster — merge in
            clusters[matched_cid]["track_keys"].append(k)
            assignments[k] = matched_cid
        else:
            # Genuinely isolated — give it its own singleton cluster
            new_cid = f"cluster_{color_idx}"
            clusters[new_cid] = {
                "id":             new_cid,
                "name":           f"Cluster {color_idx}",
                "color":          COLORS[color_idx % len(COLORS)],
                "track_keys":     [k],
                "centroid":       centroid,
                "representative": k,
            }
            assignments[k] = new_cid
            color_idx += 1

    # Recompute centroids for any clusters that absorbed noise points
    for cid, cluster in clusters.items():
        if cid != "noise" and cluster.get("track_keys"):
            cluster["centroid"] = compute_centroid(cluster["track_keys"], emb_dict)
            cluster["representative"] = find_representative(
                cluster["track_keys"], cluster["centroid"], emb_dict
            )

    videos = {
        v: {
            "name":        v,
            "status":      "approved" if v == seed_video else "pending",
            "track_count": track_counts[v],
        }
        for v in all_vids
    }
    current_video = next((v for v in all_vids if videos[v]["status"] == "pending"), None)

    state = {
        "initialized":    True,
        "seed_video":     seed_video,
        "hdbscan_params": {"min_cluster_size": min_cluster_size, "min_samples": min_samples},
        "cosine_threshold": cosine_threshold,
        "classifier_min_prob": body.get("classifier_min_prob"),
        "videos":         videos,
        "clusters":       clusters,
        "track_assignments": assignments,
        "current_video":  current_video,
    }
    refresh_suggestions(state, emb_dict)
    record_training_labels(state, emb_dict)
    save_state(state)
    return jsonify(state)


@app.route("/api/process-video", methods=["POST"])
def api_process_video():
    """
    Process a new video using sequential HDBSCAN:
      1. Run HDBSCAN on this video's tracks independently.
      2. Compute a centroid per local cluster.
      3. Match each local cluster to the nearest global cluster by cosine distance.
         - Close enough  → merge into existing cluster, update centroid.
         - Too far away  → create a new global cluster (new species candidate).
      4. HDBSCAN noise singletons → Unassigned.
    """
    body       = request.get_json()
    video_name = body["video_name"]
    state      = load_state()
    emb_dict   = load_embeddings()

    min_cluster_size = state["hdbscan_params"]["min_cluster_size"]
    min_samples      = state["hdbscan_params"]["min_samples"]
    threshold        = float(body.get("threshold", state.get("cosine_threshold", 0.25)))

    track_keys    = [k for k in emb_dict if k.rsplit("__", 1)[0] == video_name]
    local_clusters = hdbscan_video(track_keys, emb_dict, min_cluster_size, min_samples)

    affected_cids = set()

    for local_label, keys in local_clusters.items():
        is_noise = local_label.startswith("noise_")

        if is_noise:
            # Don't immediately send to Unassigned — try centroid matching first
            for k in keys:
                noise_centroid = l2_norm(emb_dict[k]) if k in emb_dict else None
                if noise_centroid is None:
                    _send_to_noise(state, k, affected_cids)
                    continue

                matched_cid, _ = match_local_to_global(
                    noise_centroid, state["clusters"], threshold
                )

                if matched_cid is not None:
                    # Close enough to an existing cluster — merge in
                    _assign_track(state, k, matched_cid, affected_cids)
                else:
                    # Genuinely isolated — new singleton cluster
                    new_num = next_cluster_num(state)
                    new_cid = f"cluster_{new_num}"
                    state["clusters"][new_cid] = {
                        "id":             new_cid,
                        "name":           f"Cluster {new_num}",
                        "color":          next_color(state),
                        "track_keys":     [k],
                        "centroid":       noise_centroid,
                        "representative": k,
                    }
                    state["track_assignments"][k] = new_cid
                    affected_cids.add(new_cid)
            continue

        local_centroid = compute_centroid(keys, emb_dict)
        if local_centroid is None:
            continue

        matched_cid, dist = match_local_to_global(
            local_centroid, state["clusters"], threshold
        )

        if matched_cid is None:
            # ── New species candidate — create a new global cluster ───────────
            new_num = next_cluster_num(state)
            new_cid = f"cluster_{new_num}"
            state["clusters"][new_cid] = {
                "id":           new_cid,
                "name":         f"Cluster {new_num}",
                "color":        next_color(state),
                "track_keys":   list(keys),
                "centroid":     local_centroid,
                "representative": find_representative(keys, local_centroid, emb_dict),
            }
            for k in keys:
                state["track_assignments"][k] = new_cid
            affected_cids.add(new_cid)
        else:
            # ── Merge into existing global cluster ────────────────────────────
            cluster = state["clusters"][matched_cid]
            for k in keys:
                _assign_track(state, k, matched_cid, affected_cids)

    # ── Recompute centroids and representatives for all touched clusters ──────
    for cid in affected_cids:
        if cid == "noise" or cid not in state["clusters"]:
            continue
        cluster = state["clusters"][cid]
        cluster["centroid"] = compute_centroid(cluster["track_keys"], emb_dict)
        cluster["representative"] = find_representative(
            cluster["track_keys"], cluster["centroid"], emb_dict
        )

    prune_empty_clusters(state)
    refresh_suggestions(state, emb_dict, affected_cids)
    record_training_labels(state, emb_dict)

    track_count = len(track_keys)
    state["videos"][video_name] = {
        "name": video_name, "status": "processed", "track_count": track_count
    }
    state["current_video"] = video_name
    save_state(state)
    return jsonify(state)


@app.route("/api/reassign", methods=["POST"])
def api_reassign():
    body = request.get_json()
    target_cid = body["target_cluster_id"]
    track_keys = body["track_keys"]

    state = load_state()
    emb_dict = load_embeddings()

    if target_cid not in state["clusters"]:
        return jsonify({"error": "Unknown cluster"}), 400

    affected = set()
    for key in track_keys:
        old_cid = state["track_assignments"].get(key, "noise")
        if old_cid == target_cid:
            continue
        old_keys = state["clusters"].get(old_cid, {}).get("track_keys", [])
        if key in old_keys:
            old_keys.remove(key)
        state["clusters"][target_cid]["track_keys"].append(key)
        state["track_assignments"][key] = target_cid
        affected.update([old_cid, target_cid])

    for cid in affected:
        if cid == "noise" or cid not in state["clusters"]:
            continue
        cluster = state["clusters"][cid]
        cluster["centroid"] = compute_centroid(cluster["track_keys"], emb_dict)
        cluster["representative"] = find_representative(
            cluster["track_keys"], cluster["centroid"], emb_dict
        )

    # NEW: Revert video status to 'processed' if it was previously approved
    if track_keys:
        video_name = track_keys[0].rsplit("__", 1)[0]
        if video_name in state["videos"] and state["videos"][video_name]["status"] == "approved":
            state["videos"][video_name]["status"] = "processed"

    prune_empty_clusters(state)
    refresh_suggestions(state, emb_dict, affected)
    record_training_labels(state, emb_dict)
    save_state(state)
    return jsonify(state)


@app.route("/api/approve", methods=["POST"])
def api_approve():
    body = request.get_json()
    video_name = body["video_name"]
    state = load_state()

    track_counts = mission_track_counts(load_embeddings())
    all_vids = list(track_counts)

    # 1. Update the status of the current video (a clip the pipeline added after
    #    initialization, e.g. one with no detections, may not be in the state yet)
    if video_name in state["videos"]:
        state["videos"][video_name]["status"] = "approved"
    elif video_name in track_counts:
        state["videos"][video_name] = {
            "name": video_name, "status": "approved", "track_count": track_counts[video_name],
        }

    # 2. Sequential Navigation logic
    if video_name in all_vids:
        current_idx = all_vids.index(video_name)
        if current_idx + 1 < len(all_vids):
            # Move to the sequentially next video
            state["current_video"] = all_vids[current_idx + 1]
        else:
            state["current_video"] = None  # Reached the end
    else:
        # Fallback if the requested video somehow doesn't exist
        state["current_video"] = next(
            (v for v in all_vids if state["videos"].get(v, {}).get("status") != "approved"), None
        )

    save_state(state)
    return jsonify(state)

@app.route("/api/previous", methods=["POST"])
def api_previous():
    body = request.get_json()
    video_name = body["video_name"]
    state = load_state()
    all_vids = sorted_videos(load_embeddings())

    if video_name in all_vids:
        current_idx = all_vids.index(video_name)
        if current_idx > 0:
            # Move to the sequentially previous video
            state["current_video"] = all_vids[current_idx - 1]

    save_state(state)
    return jsonify(state)

@app.route("/api/rename", methods=["POST"])
def api_rename():
    body = request.get_json()
    state = load_state()
    cid = body["cluster_id"]
    change = None
    if cid in state["clusters"]:
        # A name that's a genus/family teaches the suggestion model (feedback.py)
        change = _set_cluster_name(state["clusters"][cid], _current_deployment_id, _review_mission_id,
                                   cid, body["name"], body.get("via"))
        record_training_labels(state, load_embeddings())
    save_state(state)
    return jsonify({**state, "_label_change": _label_change_info(change)})   # not saved: for the undo toast


@app.route("/api/new-cluster", methods=["POST"])
def api_new_cluster():
    body = request.get_json()
    track_key = body["track_key"]

    state = load_state()
    emb_dict = load_embeddings()

    new_num = next_cluster_num(state)
    new_cid = f"cluster_{new_num}"

    old_cid = state["track_assignments"].get(track_key, "noise")
    old_keys = state["clusters"].get(old_cid, {}).get("track_keys", [])
    if track_key in old_keys:
        old_keys.remove(track_key)
    if old_cid != "noise" and old_cid in state["clusters"]:
        cluster = state["clusters"][old_cid]
        cluster["centroid"] = compute_centroid(cluster["track_keys"], emb_dict)
        cluster["representative"] = find_representative(
            cluster["track_keys"], cluster["centroid"], emb_dict
        )

    centroid = l2_norm(emb_dict[track_key]) if track_key in emb_dict else None
    state["clusters"][new_cid] = {
        "id":           new_cid,
        "name":         f"Cluster {new_num}",
        "color":        next_color(state),
        "track_keys":   [track_key],
        "centroid":     centroid,
        "representative": track_key,
    }
    state["track_assignments"][track_key] = new_cid

    # NEW: Revert video status to 'processed' if it was previously approved
    video_name = track_key.rsplit("__", 1)[0]
    if video_name in state["videos"] and state["videos"][video_name]["status"] == "approved":
        state["videos"][video_name]["status"] = "processed"

    prune_empty_clusters(state)
    refresh_suggestions(state, emb_dict, [old_cid, new_cid])
    record_training_labels(state, emb_dict)
    save_state(state)
    return jsonify(state)


@app.route("/api/trash/add", methods=["POST"])
def api_trash_add():
    body = request.get_json()
    track_keys = body["track_keys"]
    state = load_state()
    emb_dict = load_embeddings()

    affected = set()
    for key in track_keys:
        if key in state["trash"]["track_keys"]:
            continue
        old_cid = state["track_assignments"].get(key, "noise")
        old_cluster = state["clusters"].get(old_cid, {})
        state["trash"]["metadata"][key] = {
            "source_cluster_id": old_cid,
            "source_cluster_name": old_cluster.get("name", old_cid),
        }
        old_keys = old_cluster.get("track_keys", [])
        if key in old_keys:
            old_keys.remove(key)
        state["track_assignments"].pop(key, None)
        state["trash"]["track_keys"].append(key)
        affected.add(old_cid)

    for cid in affected:
        if cid == "noise" or cid not in state["clusters"]:
            continue
        cluster = state["clusters"][cid]
        cluster["centroid"] = compute_centroid(cluster["track_keys"], emb_dict)
        cluster["representative"] = find_representative(
            cluster["track_keys"], cluster["centroid"], emb_dict
        )
        if not cluster["track_keys"]:
            # Emptied, so about to be pruned: keep a small copy for restore to bring it back
            state["trash"]["metadata"].setdefault("clusters", {})[cid] = _trashed_cluster_copy(cid, cluster)

    prune_empty_clusters(state)
    refresh_suggestions(state, emb_dict, affected)
    record_training_labels(state, emb_dict)
    save_state(state)
    return jsonify(state)


def _trashed_cluster_copy(cid, cluster):
    """What restore needs to recreate a cluster the trash emptied: its id, colour and
    name/taxonomy/verification fields. Never centroid, representative, suggestion or
    track_keys: those are recomputed from the restored tracks."""
    fields = ("color", *_CLASSIFICATION_FIELDS, "original_prediction")
    return {"id": cid, **{k: cluster[k] for k in fields if k in cluster}}


def _drop_unused_cluster_copies(state):
    """Remove saved cluster copies that no trashed track points at any more."""
    metadata = state["trash"]["metadata"]
    saved = metadata.get("clusters")
    if saved is None:
        return
    pointed_at = {m.get("source_cluster_id") for k, m in metadata.items() if k != "clusters"}
    for cid in [c for c in saved if c not in pointed_at]:
        del saved[cid]
    if not saved:
        del metadata["clusters"]


@app.route("/api/trash/restore", methods=["POST"])
def api_trash_restore():
    body = request.get_json()
    track_keys = body["track_keys"]
    state = load_state()
    emb_dict = load_embeddings()

    affected = set()
    for key in track_keys:
        if key not in state["trash"]["track_keys"]:
            continue
        meta = state["trash"]["metadata"].get(key, {})
        src_cid = meta.get("source_cluster_id", "noise")
        saved = state["trash"]["metadata"].get("clusters", {})
        if src_cid not in state["clusters"] and src_cid in saved:
            # The trash emptied this cluster: recreate it; centroid, representative and
            # suggestion are recomputed below from its restored tracks
            state["clusters"][src_cid] = {**saved.pop(src_cid), "track_keys": [],
                                          "centroid": None, "representative": None}
        if src_cid not in state["clusters"]:
            src_cid = "noise"
        cluster = state["clusters"][src_cid]
        if key not in cluster["track_keys"]:
            cluster["track_keys"].append(key)
        state["track_assignments"][key] = src_cid
        state["trash"]["track_keys"].remove(key)
        state["trash"]["metadata"].pop(key, None)
        affected.add(src_cid)

    for cid in affected:
        if cid == "noise" or cid not in state["clusters"]:
            continue
        cluster = state["clusters"][cid]
        cluster["centroid"] = compute_centroid(cluster["track_keys"], emb_dict)
        cluster["representative"] = find_representative(
            cluster["track_keys"], cluster["centroid"], emb_dict
        )

    _drop_unused_cluster_copies(state)
    refresh_suggestions(state, emb_dict, affected)
    record_training_labels(state, emb_dict)
    save_state(state)
    return jsonify(state)


@app.route("/api/suggestions/refresh", methods=["POST"])
def api_suggestions_refresh():
    """Recompute every cluster's suggested name, optionally with a new confidence cutoff
    (body: {"min_prob": 0.6}, or null for the classifier's default). Also fills in
    suggestions for a state.json made before the classifier existed."""
    body = request.get_json(silent=True) or {}
    state = load_state()
    if not state.get("initialized"):   # e.g. the UI polling after a retrain, before clustering
        return jsonify(state)
    if "min_prob" in body:
        mp = body["min_prob"]
        if mp is not None:
            try:
                mp = float(mp)
            except (TypeError, ValueError):
                return jsonify({"error": "min_prob must be a number between 0 and 1"}), 400
            if not 0 <= mp <= 1:
                return jsonify({"error": "min_prob must be a number between 0 and 1"}), 400
        state["classifier_min_prob"] = mp
    emb_dict = load_embeddings()
    refresh_suggestions(state, emb_dict)
    record_training_labels(state, emb_dict)   # names given before retraining existed count too
    save_state(state)
    return jsonify(state)


@app.route("/api/trash/delete", methods=["POST"])
def api_trash_delete():
    body = request.get_json()
    track_keys = body["track_keys"]
    bad = [k for k in track_keys if _split_track_key(k) is None]
    if bad:
        return jsonify({"error": f"Invalid track key(s): {', '.join(map(repr, bad))}"}), 400
    state = load_state()
    # Only tracks that are actually in the trash may be deleted. A stale tab (or a script)
    # could send a key that was restored, or never trashed; deleting it would erase a live
    # track's crops and embedding while it stays in its cluster. Refuse the whole request.
    in_trash = set(state["trash"]["track_keys"])
    not_in_trash = [k for k in track_keys if k not in in_trash]
    if not_in_trash:
        return jsonify({"error": "Not in the trash (maybe restored in another tab), so nothing "
                                 f"was deleted: {', '.join(not_in_trash)}"}), 409
    emb_dict = load_embeddings()

    modified_emb = False
    for key in track_keys:
        state["trash"]["track_keys"] = [k for k in state["trash"]["track_keys"] if k != key]
        state["trash"]["metadata"].pop(key, None)
        if key in emb_dict:
            del emb_dict[key]
            modified_emb = True
        video, track_id = _split_track_key(key)
        video_dir = _crops_dir_for_video(video) / video
        if video_dir.exists() and _is_inside(video_dir, _deployment_dir(_current_deployment_id)):
            try:
                id_prefix = f"id{int(track_id):04d}"
            except ValueError:
                id_prefix = track_id
            for f in video_dir.glob(f"{id_prefix}_*.jpg"):
                f.unlink(missing_ok=True)

    if modified_emb:
        emb_path, _ = _review_paths()
        emb_path.write_text(json.dumps(emb_dict))

    _drop_unused_cluster_copies(state)   # gone for good, so their saved cluster copies go too
    save_state(state)
    return jsonify(state)


@app.route("/api/classifier/status")
def api_classifier_status():
    """Retraining progress. `version` changes when a retrained model is swapped in;
    `names` maps each reviewer name to the taxon it trains (null: not a taxon)."""
    return jsonify(_retrainer.status())


@app.route("/api/classifier/retrain", methods=["POST"])
def api_classifier_retrain():
    """Retrain now (e.g. after copying in base data or regaining internet for WoRMS)."""
    _retrainer.schedule()
    return jsonify(_retrainer.status())


@app.route("/api/classifier/reset", methods=["POST"])
def api_classifier_reset():
    """Go back to the original model (v1). Saved versions and reviewer labels are kept;
    the next label change trains a new version from all labels again."""
    _retrainer.store().set_current(1)
    feedback.append_history(_retrain_config()["feedback_dir"], action="reset")
    _retrainer._set(state="idle", message="Using the original model (v1).")
    return jsonify(_retrainer.status())


@app.route("/api/classifier/versions")
def api_classifier_versions():
    store = _retrainer.store()
    versions = [{k: v for k, v in e.items() if k != "labels"} | {"n_labels": e.get("n_labels", 0)}
                for e in store.versions()]
    return jsonify({"current": store.current(), "versions": versions[::-1]})


@app.route("/api/labels")
def api_labels():
    """Every reviewer-named cluster in every mission: what it teaches the model (or why not)."""
    cfg = _retrain_config()
    names = feedback._read_json(cfg["feedback_dir"] / feedback.NAMES_FILE, {})
    in_model = _retrainer.store().current_entry().get("labels", {})
    rows = []
    for dep in _list_deployments():
        for mdir in sorted(p for p in _deployment_dir(dep).iterdir() if p.is_dir()):
            state_path = mdir / "state.json"
            if not state_path.exists():
                continue
            try:
                state = json.loads(state_path.read_text())
            except ValueError:
                continue
            fb = feedback._read_json(_feedback_path(dep, mdir.name), {}).get("clusters", {})
            for cid, c in state.get("clusters", {}).items():
                name = (c.get("name") or "").strip()
                if cid == "noise" or not feedback.is_training_name(name):
                    continue
                taxon = names[name] if name in names else _resolve_now(name)
                verification = c.get("verification_status")
                if verification == "uncertain":
                    status = "uncertain"
                elif c.get("train_excluded") and verification == "awaiting_verification":
                    status = "awaiting"
                elif c.get("train_excluded"):
                    status = "excluded"
                elif taxon == "checking":
                    status = "checking"
                elif taxon:
                    status = "confirmed"
                else:
                    status = "not_taxon"
                ex = fb.get(cid, {}).get("examples", {})
                key = feedback.label_key(dep, mdir.name, cid)
                rows.append({
                    "deployment": dep, "mission": mdir.name, "cluster_id": cid, "name": name,
                    "color": c.get("color"), "via": c.get("name_via"), "named_at": c.get("name_at"),
                    "n_tracks": len(c.get("track_keys", [])), "status": status,
                    "taxon": taxon if isinstance(taxon, dict) else None,
                    "in_model": in_model.get(key) == name,
                    "examples": sorted(ex, key=lambda k: -ex[k].get("weight", 1)),
                    "representative": c.get("representative"),
                    "is_open_mission": _is_open_mission(dep, mdir.name),
                    "verification_status": verification, "label_source": c.get("label_source"),
                    "taxonomy": c.get("taxonomy"), "tentative": bool(c.get("tentative_id")),
                })
    return jsonify({"labels": rows, "current_version": _retrainer.store().current()})


# ── Scientific taxonomy library and correction workflow ────────────────────────────────

_TAXONOMY_FIELDS = (
    "scientificName", "taxonRank", "aphiaId", "phylum", "class", "subclass",
    "order", "suborder", "family", "subfamily", "genus", "subgenus", "species",
    "subspecies", "morphospecies",
)
_NON_BIOLOGICAL_LABELS = {
    "shadow", "shadows", "debris", "camera artifact", "camera artifacts", "artifact",
    "equipment", "marine snow", "sand", "detritus", "false positive",
}
_taxonomy_search_cache = {}
_taxonomy_search_lock = threading.Lock()


def _clean_taxonomy(value):
    value = value if isinstance(value, dict) else {}
    out = {key: value.get(key) for key in _TAXONOMY_FIELDS}
    if out.get("aphiaId") is not None:
        try:
            out["aphiaId"] = int(out["aphiaId"])
        except (TypeError, ValueError):
            out["aphiaId"] = None
    out["scientificName"] = (out.get("scientificName") or "").strip()
    out["taxonRank"] = (out.get("taxonRank") or "Unranked").strip().title()
    return out


def _taxonomy_from_worms_record(record, lineage=None):
    """Normalize a WoRMS AphiaRecord and optional lineage into our persisted schema."""
    record = record or {}
    accepted_id = record.get("valid_AphiaID") or record.get("AphiaID")
    scientific_name = record.get("valid_name") or record.get("scientificname") or ""
    out = {
        "scientificName": scientific_name,
        "taxonRank": record.get("rank") or "Unranked",
        "aphiaId": accepted_id,
    }
    # AphiaRecord already includes the most useful ranks. The classification call
    # fills less common levels such as subclass, suborder, and subfamily.
    for field in _TAXONOMY_FIELDS[3:]:
        out[field] = record.get(field)
    for node in lineage or []:
        rank = (node.get("rank") or "").lower()
        if rank in out and node.get("scientificname"):
            out[rank] = node["scientificname"]
    rank_key = (out.get("taxonRank") or "").lower()
    if rank_key in out and not out.get(rank_key):
        out[rank_key] = scientific_name
    return _clean_taxonomy(out)


def _standalone_species_path(deployment_id=None):
    return _deployment_dir(deployment_id or _current_deployment_id) / "species_library.json"


def _standalone_species(deployment_id=None):
    path = _standalone_species_path(deployment_id)
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _save_standalone_species(records, deployment_id=None):
    path = _standalone_species_path(deployment_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(records, indent=2))
    os.replace(tmp, path)


def _taxon_key(taxonomy, fallback):
    aid = (taxonomy or {}).get("aphiaId")
    return f"aphia:{aid}" if aid else f"name:{(fallback or '').strip().lower()}"


def _species_records():
    """Group persisted cluster classifications into taxon records without duplicating taxonomy."""
    grouped = {}
    model_labels = _retrainer.store().current_entry().get("labels", {})
    for dep in _list_deployments():
        for standalone in _standalone_species(dep):
            taxonomy = _clean_taxonomy(standalone.get("taxonomy", standalone))
            name = taxonomy.get("scientificName") or standalone.get("name")
            if not name:
                continue
            key = _taxon_key(taxonomy, name)
            grouped[key] = {
                "id": key, "name": name, "taxonomy": taxonomy,
                "verificationStatus": standalone.get("verificationStatus", "awaiting_verification"),
                "trackCount": 0, "observationCount": 0, "trainingExamples": 0,
                "trainingStatus": "No training examples", "representative": None,
                "deployments": [], "observations": [], "lastUpdated": standalone.get("lastUpdated"),
                "notes": standalone.get("notes"), "standalone": True,
            }
        dep_dir = _deployment_dir(dep)
        for mdir in sorted(p for p in dep_dir.iterdir() if p.is_dir()):
            state_path = mdir / "state.json"
            if not state_path.exists():
                continue
            try:
                state = json.loads(state_path.read_text())
            except (OSError, ValueError):
                continue
            feedback_clusters = feedback._read_json(_feedback_path(dep, mdir.name), {}).get("clusters", {})
            for cid, cluster in state.get("clusters", {}).items():
                name = (cluster.get("name") or "").strip()
                if (cid == "noise" or not feedback.is_training_name(name)
                        or name.lower() in _NON_BIOLOGICAL_LABELS):
                    continue
                taxonomy = _clean_taxonomy(cluster.get("taxonomy") or {"scientificName": name})
                key = _taxon_key(taxonomy, name)
                rec = grouped.setdefault(key, {
                    "id": key, "name": taxonomy.get("scientificName") or name, "taxonomy": taxonomy,
                    "verificationStatus": cluster.get("verification_status", "awaiting_verification"),
                    "trackCount": 0, "observationCount": 0, "trainingExamples": 0,
                    "trainingStatus": "Awaiting verification", "representative": None,
                    "deployments": [], "observations": [], "lastUpdated": cluster.get("name_at"),
                    "notes": cluster.get("research_notes"), "standalone": False,
                })
                # Prefer the richest taxonomy record if a later observation has an AphiaID.
                if taxonomy.get("aphiaId") and not rec["taxonomy"].get("aphiaId"):
                    rec["taxonomy"] = taxonomy
                    rec["name"] = taxonomy.get("scientificName") or name
                keys = list(cluster.get("track_keys", []))
                rec["trackCount"] += len(keys)
                rec["observationCount"] += len(keys)
                if dep not in rec["deployments"]:
                    rec["deployments"].append(dep)
                fb_examples = feedback_clusters.get(cid, {}).get("examples", {})
                rec["trainingExamples"] += len(fb_examples)
                label_key = feedback.label_key(dep, mdir.name, cid)
                verified = cluster.get("verification_status") in ("verified", "human_confirmed")
                if verified:
                    rec["verificationStatus"] = "verified"
                if model_labels.get(label_key) == name:
                    rec["trainingStatus"] = "Included in training"
                elif verified and not cluster.get("train_excluded"):
                    rec["trainingStatus"] = "Pending training" if len(fb_examples) else "Insufficient training data"
                elif rec["trainingStatus"] != "Included in training":
                    rec["trainingStatus"] = "Awaiting verification"
                if not rec.get("representative") and cluster.get("representative"):
                    rec["representative"] = cluster["representative"]
                    rec["representativeDeployment"] = dep
                    rec["representativeMission"] = mdir.name
                updated = cluster.get("name_at")
                if updated and (not rec.get("lastUpdated") or updated > rec["lastUpdated"]):
                    rec["lastUpdated"] = updated
                for key_name in keys:
                    parsed = _split_track_key(key_name)
                    if not parsed:
                        continue
                    video, track_id = parsed
                    rec["observations"].append({
                        "deployment": dep, "mission": mdir.name, "video": video,
                        "trackId": track_id, "clusterId": cid,
                    })
    return sorted(grouped.values(), key=lambda r: (-r["trackCount"], r["name"].lower()))


@app.route("/api/species")
def api_species():
    return jsonify({"species": _species_records(), "modelVersion": _retrainer.store().current()})


@app.route("/api/species", methods=["POST"])
def api_species_add():
    body = request.get_json(silent=True) or {}
    taxonomy = _clean_taxonomy(body.get("taxonomy") or body)
    if not taxonomy.get("scientificName"):
        return jsonify({"error": "scientificName required"}), 400
    records = _standalone_species()
    key = _taxon_key(taxonomy, taxonomy["scientificName"])
    if any(_taxon_key(_clean_taxonomy(r.get("taxonomy", r)), r.get("name")) == key for r in records):
        return jsonify({"error": "This taxon is already in the Species library"}), 409
    record = {
        "taxonomy": taxonomy,
        "verificationStatus": "verified" if taxonomy.get("aphiaId") and not body.get("tentative") else "awaiting_verification",
        "notes": (body.get("notes") or "").strip() or None,
        "lastUpdated": datetime.now().isoformat(timespec="seconds"),
    }
    records.append(record)
    _save_standalone_species(records)
    return jsonify({"ok": True, "species": _species_records()}), 201


@app.route("/api/species/export.json")
def api_species_export_json():
    return Response(json.dumps(_species_records(), indent=2), mimetype="application/json",
                    headers={"Content-Disposition": "attachment; filename=species_library.json"})


@app.route("/api/species/export.csv")
def api_species_export_csv():
    rows = []
    for record in _species_records():
        taxonomy = record["taxonomy"]
        rows.append([taxonomy.get(field) for field in _TAXONOMY_FIELDS] + [
            record["verificationStatus"], record["trainingStatus"], record["trackCount"],
            record["observationCount"], ";".join(record["deployments"]), record.get("lastUpdated"),
        ])
    return _csv_response([*_TAXONOMY_FIELDS, "verificationStatus", "trainingStatus", "trackCount",
                          "observationCount", "deployments", "lastUpdated"],
                         rows, f"species_library_{datetime.now().strftime('%Y%m%d')}.csv")


def _worms_get(path):
    import requests
    response = requests.get(f"https://www.marinespecies.org/rest/{path}", timeout=12)
    if response.status_code == 204:
        return None
    response.raise_for_status()
    return response.json()


def _search_worms(query):
    """Prefix + vernacular search, with TAXAMATCH as a fuzzy fallback."""
    cache_key = query.strip().lower()
    with _taxonomy_search_lock:
        if cache_key in _taxonomy_search_cache:
            return _taxonomy_search_cache[cache_key]
    candidates = []
    seen = set()
    paths = [
        f"AjaxAphiaRecordsByNamePart/{quote(query)}",
        f"AphiaRecordsByName/{quote(query)}?like=true&marine_only=true&offset=1",
        f"AphiaRecordsByVernacular/{quote(query)}?like=true&offset=1",
    ]
    for path in paths:
        try:
            payload = _worms_get(path) or []
        except Exception:
            continue
        if isinstance(payload, dict):
            payload = [payload]
        for record in payload:
            if not isinstance(record, dict):
                continue
            aid = record.get("valid_AphiaID") or record.get("AphiaID")
            if not aid or aid in seen:
                continue
            seen.add(aid)
            candidates.append(record)
        if len(candidates) >= 12:
            break
    if len(candidates) < 4:
        try:
            payload = _worms_get(
                f"AphiaRecordsByMatchNames?scientificnames%5B%5D={quote(query)}&marine_only=true"
            ) or []
            if payload and isinstance(payload[0], list):
                payload = payload[0]
            for record in payload:
                aid = record and (record.get("valid_AphiaID") or record.get("AphiaID"))
                if aid and aid not in seen:
                    seen.add(aid)
                    candidates.append(record)
        except Exception:
            pass
    results = [_taxonomy_from_worms_record(record) for record in candidates[:20]]
    with _taxonomy_search_lock:
        _taxonomy_search_cache[cache_key] = results
    return results


@app.route("/api/taxonomy/search")
def api_taxonomy_search():
    query = " ".join((request.args.get("q") or "").split())
    if len(query) < 2:
        return jsonify({"results": [], "source": "local"})
    local = []
    for record in _species_records():
        taxonomy = record["taxonomy"]
        haystack = " ".join(str(taxonomy.get(k) or "") for k in ("scientificName", "family", "genus", "species"))
        if query.lower() in haystack.lower():
            local.append({**taxonomy, "source": "library", "recent": bool(record.get("lastUpdated"))})
    try:
        remote = [{**record, "source": "worms"} for record in _search_worms(query)]
        source = "worms"
    except Exception:
        remote, source = [], "unavailable"
    seen = {r.get("aphiaId") or (r.get("scientificName") or "").lower() for r in local}
    merged = local[:8]
    for record in remote:
        key = record.get("aphiaId") or (record.get("scientificName") or "").lower()
        if key not in seen:
            seen.add(key)
            merged.append(record)
    return jsonify({"results": merged[:20], "source": source})


def _worms_lineage(aphia_id):
    """WoRMS classification of a taxon as a list of nodes, top rank first."""
    nodes, node = [], _worms_get(f"AphiaClassificationByAphiaID/{aphia_id}")
    while isinstance(node, dict):
        nodes.append(node)
        node = node.get("child")
    return nodes


def _worms_exact(name):
    """Full WoRMS taxonomy for an exact scientific name ('Heterocarpus', 'Munida sp. A' → Munida),
    following synonyms to the accepted taxon. None if WoRMS doesn't know it; raises if unreachable."""
    root = str(BASE_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)
    from worms_taxonomy import clean_label

    cleaned = clean_label((name or "").strip()[:1].upper() + (name or "").strip()[1:])
    if not cleaned:
        return None
    records = _worms_get(f"AphiaRecordsByName/{quote(cleaned)}?like=false&marine_only=false") or []
    record = next((r for r in records if r.get("status") == "accepted"), records[0] if records else None)
    if not record:
        return None
    valid_id = record.get("valid_AphiaID") or record.get("AphiaID")
    if valid_id != record.get("AphiaID"):
        record = _worms_get(f"AphiaRecordByAphiaID/{valid_id}") or record
    return _taxonomy_from_worms_record(record, _worms_lineage(valid_id))


@app.route("/api/taxonomy/<int:aphia_id>")
def api_taxonomy_detail(aphia_id):
    try:
        record = _worms_get(f"AphiaRecordByAphiaID/{aphia_id}")
        if not record:
            return jsonify({"error": "Taxon not found"}), 404
        valid_id = record.get("valid_AphiaID") or aphia_id
        return jsonify({"taxonomy": _taxonomy_from_worms_record(record, _worms_lineage(valid_id))})
    except Exception as exc:
        return jsonify({"error": f"WoRMS is temporarily unavailable: {type(exc).__name__}"}), 503


@app.route("/api/classifications", methods=["POST"])
def api_classifications():
    body = request.get_json(silent=True) or {}
    cid = body.get("cluster_id")
    action = body.get("action")
    # The open mission by default; the Training page edits labels in any mission.
    dep = body.get("deployment") or _current_deployment_id
    mission = body.get("mission") or _review_mission_id
    is_open = _is_open_mission(dep, mission)
    if is_open:
        state = load_state()
    else:
        paths = _mission_paths(dep, mission)
        if paths is None or not paths[1].exists():
            return jsonify({"error": "mission not found"}), 404
        state = json.loads(paths[1].read_text())
    cluster = state.get("clusters", {}).get(cid)
    if not cluster:
        return jsonify({"error": "Cluster not found"}), 404
    if action not in ("confirm", "correct", "uncertain"):
        return jsonify({"error": "Unknown classification action"}), 400

    # A correction can be limited to selected tracks. Split those tracks into a new
    # cluster so distinct organisms are never merged merely because labels match.
    selected = [k for k in body.get("track_keys", []) if k in cluster.get("track_keys", [])]
    shown = cluster   # what the panel shows; for selected tracks, the cluster they're split from
    if body.get("scope") == "selected_tracks" and selected and len(selected) < len(cluster.get("track_keys", [])):
        emb = load_embeddings() if is_open else json.loads(_mission_paths(dep, mission)[0].read_text())
        new_num = next_cluster_num(state)
        new_cid = f"cluster_{new_num}"
        cluster["track_keys"] = [k for k in cluster["track_keys"] if k not in selected]
        cluster["centroid"] = compute_centroid(cluster["track_keys"], emb)
        cluster["representative"] = find_representative(cluster["track_keys"], cluster["centroid"], emb)
        state["clusters"][new_cid] = {
            "id": new_cid, "name": f"Cluster {new_num}", "color": next_color(state),
            "track_keys": selected, "centroid": compute_centroid(selected, emb),
        }
        new_cluster = state["clusters"][new_cid]
        if cluster.get("suggestion"):
            new_cluster["suggestion"] = dict(cluster["suggestion"])
        new_cluster["representative"] = find_representative(selected, new_cluster["centroid"], emb)
        for key in selected:
            state["track_assignments"][key] = new_cid
        split_from, cid, cluster = cid, new_cid, new_cluster
    else:
        split_from = None

    before = _classification_snapshot(cluster)
    note = None
    suggestion = cluster.get("suggestion") or {}
    if not cluster.get("original_prediction") and suggestion:
        cluster["original_prediction"] = {
            "label": suggestion.get("label"), "level": suggestion.get("level"),
            "confidence": suggestion.get("prob"), "family": suggestion.get("family"),
        }
    change = None
    if action == "uncertain":
        cluster["verification_status"] = "uncertain"
        cluster["label_source"] = "human_review"
        cluster["training_eligible"] = False
        cluster["train_excluded"] = True
    else:
        taxonomy = _clean_taxonomy(body.get("taxonomy") or {})
        kept = None   # the cluster whose identification is re-confirmed as it is
        if action == "confirm" and not taxonomy.get("scientificName"):
            # Confirm what the panel shows: a name a reviewer gave comes first, then the model's
            # suggestion ("unknown" means no guess reached the threshold), then a typed cluster name
            label = suggestion.get("label")
            if (shown.get("taxonomy") or {}).get("scientificName"):
                kept = shown
                taxonomy = dict(shown["taxonomy"])
            elif label and label != "unknown":
                taxonomy = _clean_taxonomy({
                    "scientificName": label,
                    "taxonRank": suggestion.get("level") or "Unranked",
                    "family": suggestion.get("family_name"),   # "family" is the model's ranked list
                })
            elif not _AUTO_NAME_RE.match((shown.get("name") or "").strip()):
                taxonomy = _clean_taxonomy({"scientificName": shown.get("name")})
            if not taxonomy.get("scientificName"):
                return jsonify({"error": "Nothing to confirm yet: name this cluster first."}), 400
        if not taxonomy.get("scientificName"):
            return jsonify({"error": "Select or enter a taxon before saving"}), 400
        # Re-confirming an identification keeps its notes and tentative flag unless the request sends them
        if kept is not None and "tentative" not in body:
            tentative = bool(kept.get("tentative_id"))
        else:
            tentative = bool(body.get("tentative"))
        if kept is not None and "notes" not in body:
            notes = kept.get("research_notes")
        else:
            notes = (body.get("notes") or "").strip() or None
        if kept is not None and not taxonomy.get("aphiaId") and not tentative:
            # A name a reviewer saved unverified (e.g. "Pandalidae sp. A") stays exactly as they typed it
            note = (f"Kept \"{taxonomy['scientificName']}\" as it is. It isn't verified in WoRMS, so it isn't "
                    f"used for training. Use Reject to pick the taxon from the WoRMS search.")
        elif action == "confirm" and kept is None and not taxonomy.get("aphiaId"):
            # Confirming the model's suggestion: look the name up in WoRMS so it can be verified and teach the model
            try:
                found = _worms_exact(taxonomy["scientificName"])
            except Exception as e:  # noqa: BLE001  (network / WoRMS errors)
                found, note = None, (f"Saved, but WoRMS couldn't be reached ({type(e).__name__}), so it isn't "
                                     f"used for training yet. Use Reject to pick the taxon when you're online.")
            if found and found.get("aphiaId"):
                taxonomy = found
            elif note is None:
                note = (f"Saved, but \"{taxonomy['scientificName']}\" isn't in WoRMS, so it isn't used for "
                        f"training. Use Reject to pick the taxon from the WoRMS search.")
        _set_cluster_name(cluster, dep, mission, cid, taxonomy["scientificName"],
                          "accept" if action == "confirm" else "rename", log=False)
        cluster["taxonomy"] = taxonomy
        verified = bool(taxonomy.get("aphiaId")) and not tentative
        cluster["verification_status"] = "verified" if verified else "awaiting_verification"
        cluster["label_source"] = "human_confirmed" if action == "confirm" else "human_corrected"
        cluster["training_eligible"] = verified
        cluster["research_notes"] = notes
        cluster["tentative_id"] = tentative
        if not verified:
            cluster["train_excluded"] = True
            if tentative and note is None:
                note = "Saved as tentative, so it isn't used for training."
        else:
            cluster.pop("train_excluded", None)
    after = _classification_snapshot(cluster)
    if after != before:
        change = feedback.append_history(
            _retrain_config()["feedback_dir"], action="classify", kind=action, deployment=dep, mission=mission,
            cluster_id=cid, **{"from": before.get("name"), "to": after.get("name")}, before=before, after=after,
            split_from=split_from, trains=not after.get("train_excluded"), note=note)
    if is_open:
        save_state(state)
        record_training_labels(state, load_embeddings())
    else:
        _save_mission_and_sync(state, dep, mission)
    return jsonify({"ok": True, "state": state, "cluster_id": cid, "open_mission_changed": is_open,
                    "species": _species_records(), "_label_change": _label_change_info(change), "note": note})


# Everything a classification can change, so undo can put all of it back
_CLASSIFICATION_FIELDS = ("name", "name_via", "name_at", "train_excluded", "taxonomy", "verification_status",
                          "label_source", "training_eligible", "research_notes", "tentative_id")


def _classification_snapshot(cluster):
    return {k: cluster.get(k) for k in _CLASSIFICATION_FIELDS}





def _find_cluster(body):
    """(state, cluster, error response) for a {deployment, mission, cluster_id} request."""
    paths = _mission_paths(body.get("deployment"), body.get("mission"))
    if paths is None or not paths[1].exists():
        return None, None, (jsonify({"error": "mission not found"}), 404)
    state = json.loads(paths[1].read_text())
    cluster = state["clusters"].get(body.get("cluster_id"))
    if cluster is None:
        return state, None, (jsonify({"error": "cluster not found (it may have been merged or emptied)"}), 404)
    return state, cluster, None


@app.route("/api/labels/rename", methods=["POST"])
def api_labels_rename():
    body = request.get_json() or {}
    name = (body.get("name") or "").strip()
    if not name:
        return jsonify({"error": "name required"}), 400
    state, cluster, err = _find_cluster(body)
    if err:
        return err
    change = _set_cluster_name(cluster, body["deployment"], body["mission"], body["cluster_id"], name, "rename")
    _save_mission_and_sync(state, body["deployment"], body["mission"])
    return jsonify({"ok": True, "_label_change": _label_change_info(change),
                    "open_mission_changed": _is_open_mission(body["deployment"], body["mission"])})


@app.route("/api/labels/exclude", methods=["POST"])
def api_labels_exclude():
    """Stop (excluded: true) or resume (false) training on a cluster's name; the name stays."""
    body = request.get_json() or {}
    state, cluster, err = _find_cluster(body)
    if err:
        return err
    excluded = bool(body.get("excluded", True))
    change = None
    if bool(cluster.get("train_excluded")) != excluded:
        if excluded:
            cluster["train_excluded"] = True
        else:
            cluster.pop("train_excluded", None)
        change = feedback.append_history(
            _retrain_config()["feedback_dir"], action="exclude" if excluded else "include",
            deployment=body["deployment"], mission=body["mission"], cluster_id=body["cluster_id"],
            name=cluster.get("name"))
    _save_mission_and_sync(state, body["deployment"], body["mission"])
    return jsonify({"ok": True, "_label_change": _label_change_info(change),
                    "open_mission_changed": _is_open_mission(body["deployment"], body["mission"])})


@app.route("/api/labels/history")
def api_labels_history():
    events = feedback.read_history(_retrain_config()["feedback_dir"])
    undone = {e.get("undoes") for e in events if e.get("action") == "undo"}
    out = []
    for e in events[::-1]:
        out.append({**e, "text": feedback.describe(e), "undone": e["id"] in undone,
                    "undoable": e.get("action") in _UNDOABLE and e["id"] not in undone})
    return jsonify(out)


_UNDOABLE = ("confirm", "rename", "unconfirm", "exclude", "include", "classify")


def _undo_entry(entry, events):
    """Reverse one label change if its cluster hasn't changed since. Returns (ok, message)."""
    if entry is None or entry.get("action") not in _UNDOABLE:
        return False, "nothing to undo"
    if any(e.get("undoes") == entry["id"] for e in events):
        return False, "already undone"
    paths = _mission_paths(entry.get("deployment"), entry.get("mission"))
    if paths is None or not paths[1].exists():
        return False, "its mission no longer exists"
    state = json.loads(paths[1].read_text())
    cluster = state["clusters"].get(entry.get("cluster_id"))
    if cluster is None:
        return False, "its cluster no longer exists (merged or emptied)"
    action = entry["action"]
    if action == "classify":
        if _classification_snapshot(cluster) != entry["after"]:
            return False, f"\"{cluster.get('name')}\" was changed again since; edit it instead"
        for k, v in entry["before"].items():   # tracks split off by the change stay split
            if v is None:
                cluster.pop(k, None)
            else:
                cluster[k] = v
    elif action in ("exclude", "include"):
        if bool(cluster.get("train_excluded")) != (action == "exclude"):
            return False, "this label was changed again since; edit it instead"
        if action == "exclude":
            cluster.pop("train_excluded", None)
        else:
            cluster["train_excluded"] = True
    else:
        if (cluster.get("name") or "").strip() != (entry.get("to") or "").strip():
            return False, f"cluster was renamed again since (now \"{cluster.get('name')}\"); edit it instead"
        cluster["name"] = entry.get("from")
        cluster["name_via"] = entry.get("from_via") or "rename"
        if entry.get("from_excluded"):
            cluster["train_excluded"] = True
        else:
            cluster.pop("train_excluded", None)
    feedback.append_history(_retrain_config()["feedback_dir"], action="undo", undoes=entry["id"],
                            summary=feedback.describe(entry), deployment=entry["deployment"],
                            mission=entry["mission"], cluster_id=entry["cluster_id"])
    _save_mission_and_sync(state, entry["deployment"], entry["mission"])
    return True, None


@app.route("/api/labels/undo", methods=["POST"])
def api_labels_undo():
    """Reverse one label change, if the cluster hasn't changed since."""
    hid = (request.get_json() or {}).get("history_id")
    events = feedback.read_history(_retrain_config()["feedback_dir"])
    entry = next((e for e in events if e.get("id") == hid), None)
    ok, message = _undo_entry(entry, events)
    if not ok:
        return jsonify({"error": message}), 404 if entry is None else 409
    return jsonify({"ok": True, "open_mission_changed": _is_open_mission(entry["deployment"], entry["mission"])})


def _timeline_groups(events):
    """History grouped by the model version each change went into: (pending, [groups oldest first]).
    A group is {"event": the version event, "items": label events since the previous version}."""
    undone = {e.get("undoes") for e in events if e.get("action") == "undo"}
    groups, current = [], []
    for e in events:
        if e.get("action") == "version":
            groups.append({"event": e, "items": current})
            current = []
            continue
        current.append({**e, "text": feedback.describe(e), "undone": e["id"] in undone,
                        "undoable": e.get("action") in _UNDOABLE and e["id"] not in undone})
    return current, groups


@app.route("/api/training/timeline")
def api_training_timeline():
    """Every label change, grouped under the model version that learned it (newest first),
    with the changes waiting for the next version on top."""
    events = feedback.read_history(_retrain_config()["feedback_dir"])
    pending, groups = _timeline_groups(events)
    store = _retrainer.store()
    meta = {v["version"]: v for v in store.versions()}
    out = []
    for g in groups[::-1]:
        v = g["event"].get("to")
        m = meta.get(v, {})
        out.append({"id": g["event"]["id"], "version": v, "at": g["event"].get("at"),
                    "summary": g["event"].get("summary"), "n_labels": m.get("n_labels", 0),
                    "new_classes": m.get("new_classes", []), "items": g["items"][::-1],
                    "revertable": any(i["undoable"] for i in g["items"])})
    status = _retrainer.status()
    return jsonify({"current": store.current(), "state": status.get("state"), "message": status.get("message"),
                    "pending": pending[::-1], "versions": out,
                    "original": {"version": 1, "summary": "Original model: expert labeled crops only"}})


@app.route("/api/training/revert", methods=["POST"])
def api_training_revert():
    """Undo every change that went into one model version (newest first), skipping any
    whose cluster changed since. A new version is trained without them."""
    vid = (request.get_json() or {}).get("version_event_id")
    events = feedback.read_history(_retrain_config()["feedback_dir"])
    _, groups = _timeline_groups(events)
    group = next((g for g in groups if g["event"]["id"] == vid), None)
    if group is None:
        return jsonify({"error": "version not found"}), 404
    reverted, skipped, open_changed = [], [], False
    for item in group["items"][::-1]:
        if not item["undoable"]:
            continue
        ok, message = _undo_entry(item, feedback.read_history(_retrain_config()["feedback_dir"]))
        (reverted if ok else skipped).append({"text": item["text"], **({} if ok else {"reason": message})})
        open_changed |= ok and _is_open_mission(item.get("deployment"), item.get("mission"))
    return jsonify({"ok": True, "reverted": reverted, "skipped": skipped, "open_mission_changed": open_changed})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    _, state_path = _review_paths()
    if state_path.exists():
        state_path.unlink()
    # The mission's names are gone, so they stop being training data
    path = _feedback_path()
    if path is not None and path.exists():
        path.unlink()
        feedback.append_history(_retrain_config()["feedback_dir"], action="mission_reset",
                                deployment=_current_deployment_id, mission=_review_mission_id)
        _retrainer.schedule()
    return jsonify(load_state())


# ── Export ─────────────────────────────────────────────────────────────────────

_tator_transfer_lock = threading.Lock()
_tator_transfer_state = {
    "status": "idle", "started_at": None, "finished_at": None,
    "deployment_id": None, "mission_id": None, "result": None, "error": None, "progress": None,
}


def _run_tator_transfer(mission_dir, deployment_id, mission_id, reviewed_only=False):
    try:
        def on_progress(progress):
            with _tator_transfer_lock:
                _tator_transfer_state["progress"] = progress

        result = transfer_mission(
            Path(mission_dir), deployment_id, mission_id, on_progress=on_progress, reviewed_only=reviewed_only,
        )
        finished_at = datetime.now().isoformat()
        history_path = Path(mission_dir) / "tator_export_history.json"
        try:
            history = json.loads(history_path.read_text()) if history_path.exists() else {"exports": []}
        except (OSError, ValueError):
            history = {"exports": []}
        history.setdefault("exports", []).append({**result, "finished_at": finished_at})
        write_json_atomic(history_path, history, indent=2)
        with _tator_transfer_lock:
            _tator_transfer_state.update({
                "status": "complete", "finished_at": finished_at,
                "result": result, "error": None,
            })
    except Exception as exc:
        message = str(exc) if isinstance(exc, TatorSyncError) else f"{type(exc).__name__}: {exc}"
        with _tator_transfer_lock:
            _tator_transfer_state.update({
                "status": "error", "finished_at": datetime.now().isoformat(),
                "result": None, "error": message,
            })


@app.route("/api/tator/status")
def api_tator_status():
    try:
        config = TatorConfig.from_env()
        configured = True
        host, project_id = config.host, config.project_id
    except TatorSyncError:
        configured, host, project_id = False, os.environ.get("TATOR_HOST", "https://cloud.tator.io"), None
    with _tator_transfer_lock:
        state = dict(_tator_transfer_state)
    return jsonify({**state, "configured": configured, "host": host, "project_id": project_id})


@app.route("/api/tator/test", methods=["POST"])
def api_tator_test():
    try:
        client = TatorRestClient(TatorConfig.from_env())
        project = client.get_project()
    except TatorSyncError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({
        "ok": True, "host": client.config.host, "project_id": client.config.project_id,
        "project_name": project.get("name") or f"Project {client.config.project_id}",
    })


@app.route("/api/tator/preview", methods=["POST"])
def api_tator_preview():
    if not _current_deployment_id or not _review_mission_id:
        return jsonify({"error": "Select a deployment and mission first."}), 400
    mission_dir = _deployment_dir(_current_deployment_id) / _review_mission_id
    if not mission_dir.is_dir():
        return jsonify({"error": "The selected mission folder does not exist."}), 404
    try:
        reviewed_only = bool((request.get_json(silent=True) or {}).get("reviewed_only"))
        preview = preview_mission(mission_dir, _current_deployment_id, _review_mission_id, reviewed_only=reviewed_only)
    except TatorSyncError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(preview)


@app.route("/api/tator/history")
def api_tator_history():
    if not _current_deployment_id or not _review_mission_id:
        return jsonify({"exports": []})
    path = _deployment_dir(_current_deployment_id) / _review_mission_id / "tator_export_history.json"
    if not path.exists():
        return jsonify({"exports": []})
    try:
        history = json.loads(path.read_text())
    except (OSError, ValueError):
        return jsonify({"exports": [], "warning": "Export history is unreadable."})
    return jsonify(history)


@app.route("/api/tator/transfer", methods=["POST"])
def api_tator_transfer():
    if not _current_deployment_id or not _review_mission_id:
        return jsonify({"error": "Select a deployment and mission first."}), 400
    try:
        TatorConfig.from_env()
    except TatorSyncError as exc:
        return jsonify({"error": str(exc)}), 400
    mission_dir = _deployment_dir(_current_deployment_id) / _review_mission_id
    if not mission_dir.is_dir():
        return jsonify({"error": "The selected mission folder does not exist."}), 404
    with _tator_transfer_lock:
        if _tator_transfer_state["status"] == "running":
            return jsonify({"error": "A Tator transfer is already running."}), 409
        _tator_transfer_state.update({
            "status": "running", "started_at": datetime.now().isoformat(), "finished_at": None,
            "deployment_id": _current_deployment_id, "mission_id": _review_mission_id,
            "result": None, "error": None, "progress": None,
        })
    threading.Thread(
        target=_run_tator_transfer,
        args=(mission_dir, _current_deployment_id, _review_mission_id,
              bool((request.get_json(silent=True) or {}).get("reviewed_only"))),
        daemon=True, name="tator-transfer",
    ).start()
    return jsonify(dict(_tator_transfer_state)), 202

def _export_detection_aggregates():
    """
    One pass over the current review mission's detections CSV.
    Returns (track_aggs, frame_tracks):
      track_aggs:   video → track_id(str) → {n, first, last, classes, max_conf, sum_conf}
      frame_tracks: video → frame(int) → set(track_id str)
    Reads fresh from disk so exports reflect the CSV even if it changed
    after app startup.
    """
    track_aggs   = defaultdict(dict)
    frame_tracks = defaultdict(lambda: defaultdict(set))
    emb_path, _ = _review_paths()
    csv_file = next(emb_path.parent.glob("*_detections.csv"), None)
    if not csv_file or not csv_file.exists():
        return track_aggs, frame_tracks
    for r in _iter_detection_rows(csv_file):
        tid   = str(r['track_id'])
        frame = r['frame']
        conf  = r['conf']
        vid   = r['video']
        agg = track_aggs[vid].get(tid)
        if agg is None:
            agg = track_aggs[vid][tid] = {
                "n": 0, "first": frame, "last": frame,
                "classes": Counter(), "max_conf": 0.0, "sum_conf": 0.0,
            }
        agg["n"]        += 1
        agg["first"]     = min(agg["first"], frame)
        agg["last"]      = max(agg["last"], frame)
        agg["max_conf"]  = max(agg["max_conf"], conf)
        agg["sum_conf"] += conf
        agg["classes"][r['class']] += 1
        frame_tracks[vid][frame].add(tid)
    return track_aggs, frame_tracks


def _csv_response(header, rows, filename):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(header)
    writer.writerows(rows)
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


SUGGESTION_COLUMNS = ["suggested_label", "suggested_level", "suggested_prob", "suggested_family"]


def suggestion_columns(cluster):
    """The cluster's suggested name as export columns (blank when there's none)."""
    s = (cluster or {}).get("suggestion")
    if not s:
        return ["", "", "", ""]
    return [s["label"], s["level"] or "", "" if s["prob"] is None else s["prob"], s.get("family_name") or ""]


@app.route("/api/export/tracks.csv")
def api_export_tracks_csv():
    state = load_state()
    emb   = load_embeddings()
    track_aggs, _ = _export_detection_aggregates()

    trash_keys = set(state.get("trash", {}).get("track_keys", []))
    trash_meta = state.get("trash", {}).get("metadata", {})
    all_keys = sorted(
        set(emb) | trash_keys,
        key=lambda k: (k.rsplit("__", 1)[0], track_sort_key(k.rsplit("__", 1)[1])),
    )

    rows = []
    for key in all_keys:
        video, tid = key.rsplit("__", 1)
        if key in trash_keys:
            status = "trash"
            cid    = trash_meta.get(key, {}).get("source_cluster_id", "")
            cname  = trash_meta.get(key, {}).get("source_cluster_name", "")
        else:
            cid    = state["track_assignments"].get(key, "noise")
            status = "unassigned" if cid == "noise" else "clustered"
            cname  = state["clusters"].get(cid, {}).get("name", cid)

        agg = track_aggs.get(video, {}).get(tid)
        if agg:
            n_det     = agg["n"]
            first     = agg["first"]
            last      = agg["last"]
            duration  = last - first + 1
            top_class = agg["classes"].most_common(1)[0][0]
            max_conf  = round(agg["max_conf"], 4)
            mean_conf = round(agg["sum_conf"] / agg["n"], 4)
        else:
            n_det = first = last = duration = top_class = max_conf = mean_conf = ""

        rows.append([
            _review_mission_id, video, tid, status, cid, cname,
            n_det, first, last, duration, top_class, max_conf, mean_conf,
            state.get("videos", {}).get(video, {}).get("status", ""),
            *suggestion_columns(None if status == "trash" else state["clusters"].get(cid)),
        ])

    return _csv_response(
        ["mission_id", "video", "track_id", "status", "cluster_id", "cluster_name",
         "n_detections", "first_frame", "last_frame", "duration_frames",
         "top_class", "max_confidence", "mean_confidence", "video_status",
         *SUGGESTION_COLUMNS],
        rows,
        f"{_review_mission_id}_tracks_{datetime.now().strftime('%Y%m%d')}.csv",
    )


def zero_track_videos(state, emb):
    """Videos in the mission with no tracks left: clips the pipeline finished with no
    detections, or whose tracks were all trashed. Real survey data (MaxN = 0)."""
    trash_keys = set(state.get("trash", {}).get("track_keys", []))
    live = Counter(k.rsplit("__", 1)[0] for k in emb if k not in trash_keys)
    return [v for v in mission_track_counts(emb) if not live[v]]


@app.route("/api/export/summary.csv")
def api_export_summary_csv():
    state = load_state()
    track_aggs, frame_tracks = _export_detection_aggregates()
    assignments = state.get("track_assignments", {})
    clusters    = state.get("clusters", {})

    # (video, cid) → counts; trashed tracks are already absent from assignments
    per = defaultdict(lambda: {"n_tracks": 0, "n_detections": 0, "max_n": 0})
    for key, cid in assignments.items():
        video, tid = key.rsplit("__", 1)
        entry = per[(video, cid)]
        entry["n_tracks"] += 1
        agg = track_aggs.get(video, {}).get(tid)
        if agg:
            entry["n_detections"] += agg["n"]

    # MaxN: max simultaneous tracks of a cluster in any single frame
    for video, frames in frame_tracks.items():
        for frame, tids in frames.items():
            counts = Counter(
                cid for tid in tids
                if (cid := assignments.get(f"{video}__{tid}")) is not None
            )
            for cid, n in counts.items():
                entry = per[(video, cid)]
                entry["max_n"] = max(entry["max_n"], n)

    # Per-video rows, then mission totals as video=ALL
    totals = defaultdict(lambda: {"n_tracks": 0, "n_detections": 0, "max_n": 0})
    rows = []
    for (video, cid) in sorted(per, key=lambda vc: (vc[0], vc[1] == "noise", vc[1])):
        entry = per[(video, cid)]
        cname = clusters.get(cid, {}).get("name", cid)
        rows.append([_review_mission_id, video, cid, cname,
                     entry["n_tracks"], entry["n_detections"], entry["max_n"],
                     *suggestion_columns(clusters.get(cid))])
        t = totals[cid]
        t["n_tracks"]     += entry["n_tracks"]
        t["n_detections"] += entry["n_detections"]
        t["max_n"]         = max(t["max_n"], entry["max_n"])

    # One row per clip with no tracks, so it isn't missing from the survey
    for video in zero_track_videos(state, load_embeddings()):
        rows.append([_review_mission_id, video, "none", "", 0, 0, 0, *suggestion_columns(None)])
    rows.sort(key=lambda r: r[1])   # stable: keeps the cluster order within a video

    for cid in sorted(totals, key=lambda c: (c == "noise", c)):
        t = totals[cid]
        rows.append([_review_mission_id, "ALL", cid, clusters.get(cid, {}).get("name", cid),
                     t["n_tracks"], t["n_detections"], t["max_n"],
                     *suggestion_columns(clusters.get(cid))])

    return _csv_response(
        ["mission_id", "video", "cluster_id", "cluster_name",
         "n_tracks", "n_detections", "max_n", *SUGGESTION_COLUMNS],
        rows,
        f"{_review_mission_id}_summary_{datetime.now().strftime('%Y%m%d')}.csv",
    )


@app.route("/api/deployments")
def api_deployments():
    result = []
    for dep_id in _list_deployments():
        dep = _load_deployment(dep_id) or {}
        src = source_config(dep)
        n_missions = sum(1 for d in _deployment_dir(dep_id).iterdir() if d.is_dir())
        result.append({
            "deployment_id": dep_id,
            "source_type":   src["type"],
            "source_root":   src["root"],
            "dropbox_root":  src["root"] if src["type"] == "dropbox" else "",
            "n_missions":    n_missions,
            "is_current":    dep_id == _current_deployment_id,
        })
    return jsonify(result)


@app.route("/api/video-sources")
def api_video_sources():
    """What the New-deployment form needs to explain local paths."""
    root = local_video_root()
    return jsonify({
        "local_video_root":   str(root) if root else None,
        "dropbox_configured": all(os.environ.get(k) for k in
                                  ("DROPBOX_APP_KEY", "DROPBOX_APP_SECRET", "DROPBOX_REFRESH_TOKEN")),
        "tator_configured":   bool(os.environ.get("TATOR_TOKEN")),
    })


_connection_checks = {}


@app.route("/api/connections/status")
def api_connections_status():
    dropbox_configured = all(os.environ.get(key) for key in
                             ("DROPBOX_APP_KEY", "DROPBOX_APP_SECRET", "DROPBOX_REFRESH_TOKEN"))
    try:
        tator_config = TatorConfig.from_env()
        tator_configured = True
        tator_project = tator_config.project_id
    except TatorSyncError:
        tator_configured = False
        tator_project = None
    return jsonify({
        "backend": {"configured": True, "status": "connected", "label": "Backend"},
        "dropbox": {
            "configured": dropbox_configured,
            "status": _connection_checks.get("dropbox", {}).get("status", "configured" if dropbox_configured else "not_configured"),
            "last_checked": _connection_checks.get("dropbox", {}).get("last_checked"),
            "label": "Dropbox",
        },
        "tator": {
            "configured": tator_configured,
            "status": _connection_checks.get("tator", {}).get("status", "configured" if tator_configured else "not_configured"),
            "last_checked": _connection_checks.get("tator", {}).get("last_checked"),
            "project_id": tator_project,
            "label": "Tator",
        },
        "models": {
            "configured": True,
            "status": "ready" if (BASE_DIR / "checkpoints" / "best.pt").exists() else "download_required",
            "label": "Models",
        },
    })


@app.route("/api/connections/test", methods=["POST"])
def api_connections_test():
    integration = (request.get_json(silent=True) or {}).get("integration")
    checked_at = datetime.now().isoformat()
    try:
        if integration == "dropbox":
            connect_dropbox()
            result = {"ok": True, "status": "connected", "label": "Dropbox"}
        elif integration == "tator":
            client = TatorRestClient(TatorConfig.from_env())
            project = client.get_project()
            result = {
                "ok": True, "status": "connected", "label": "Tator",
                "project_id": client.config.project_id,
                "project_name": project.get("name") or f"Project {client.config.project_id}",
            }
        else:
            return jsonify({"error": "integration must be 'dropbox' or 'tator'"}), 400
    except (RuntimeError, TatorSyncError) as exc:
        _connection_checks[integration] = {"status": "error", "last_checked": checked_at}
        return jsonify({"ok": False, "status": "error", "error": str(exc), "last_checked": checked_at}), 400
    _connection_checks[integration] = {"status": "connected", "last_checked": checked_at}
    return jsonify({**result, "last_checked": checked_at})


@app.route("/api/select-deployment", methods=["POST"])
def api_select_deployment():
    global _current_deployment_id, _review_mission_id, DETECTIONS_CACHE
    body = request.get_json()
    deployment_id = body.get("deployment_id")
    if not deployment_id or deployment_id not in _list_deployments():
        return jsonify({"error": f"Unknown deployment {deployment_id!r}"}), 404
    _current_deployment_id = deployment_id
    _review_mission_id     = _default_mission_id(deployment_id)
    DETECTIONS_CACHE        = _load_deployment_detections(deployment_id)
    return jsonify({"ok": True, "deployment_id": deployment_id, "mission_id": _review_mission_id})


@app.route("/api/select-review-mission", methods=["POST"])
def api_select_review_mission():
    global _review_mission_id, DETECTIONS_CACHE
    body = request.get_json()
    mission_id = body.get("mission_id")
    if not mission_id:
        return jsonify({"error": "mission_id required"}), 400
    if not isinstance(mission_id, str) or not _ID_RE.match(mission_id):
        return jsonify({"error": f"Invalid mission ID {mission_id!r} (letters, digits, _ and - only)"}), 400
    emb_path, _ = _review_paths(mission_id)
    if not emb_path.exists():
        return jsonify({"error": f"No embeddings found for mission {mission_id}"}), 404
    _review_mission_id = mission_id
    # A pipeline run can finish while this deployment is already selected. Reload
    # its detection CSVs when entering the processed mission so Review immediately
    # sees new boxes, track IDs and timestamps without restarting the app.
    DETECTIONS_CACHE = _load_deployment_detections(_current_deployment_id)
    return jsonify({"ok": True, "mission_id": mission_id})


@app.route("/api/review/missions")
def api_review_missions():
    dep_dir = _deployment_dir(_current_deployment_id) if _current_deployment_id else None
    if not dep_dir or not dep_dir.exists():
        return jsonify([])
    result = []
    for d in sorted(dep_dir.iterdir()):
        if not d.is_dir():
            continue
        if not any(d.glob("*_crops")):
            continue
        result.append({
            "mission_id": d.name,
            "is_current": d.name == _review_mission_id,
        })
    return jsonify(result)


@app.route("/api/crop/<video>/<track_id>")
def api_crop(video, track_id):
    variant = request.args.get("variant")

    def choose(matches):
        if not matches:
            return None
        if variant:
            exact = [p for p in matches if f"_{variant}.jpg" in p.name]
            if exact:
                return exact[0]
        mids = [p for p in matches if "_mid.jpg" in p.name]
        return mids[0] if mids else matches[0]

    dep, mission = request.args.get("deployment"), request.args.get("mission")
    if dep or mission:   # a crop from any mission (the Labels tab)
        paths = _mission_paths(dep, mission)
        if paths is None:
            return "Not found", 404
        mdir = paths[1].parent
        video_dir = mdir / f"{mission}_crops" / video
        if not video_dir.exists() or not _is_inside(video_dir, mdir):
            return "Not found", 404
        try:
            prefix = f"id{int(track_id):04d}"
        except ValueError:
            prefix = track_id
        matches = sorted(video_dir.glob(f"{prefix}_*.jpg"))
        path = choose(matches)
        return send_file(path, mimetype="image/jpeg") if path else ("Not found", 404)
    video_dir = _crops_dir_for_video(video) / video
    try:
        prefix = f"id{int(track_id):04d}"
    except ValueError:
        prefix = track_id
    path = choose(sorted(video_dir.glob(f"{prefix}_*.jpg"))) if video_dir.exists() else None
    if not path:
        return "Not found", 404
    return send_file(path, mimetype="image/jpeg")


@app.route("/api/video/<video_name>/proxy-status")
def api_proxy_status(video_name):
    proxy_path = _proxy_path(video_name)
    if proxy_path.exists():
        return jsonify({"status": "ready"})
    with _proxy_lock:
        status = _proxy_status.get(str(proxy_path), "missing")
    # "ready" but the file is gone (deleted by hand): let the player start it again
    return jsonify({"status": "missing" if status == "ready" else status})


@app.route("/api/video/<video_name>/proxy/start", methods=["POST"])
def api_proxy_start(video_name):
    proxy_path = _proxy_path(video_name)
    if proxy_path.exists():
        return jsonify({"status": "ready"})
    key = str(proxy_path)
    with _proxy_lock:
        if _proxy_status.get(key) == "generating":
            return jsonify({"status": "generating"})
        _proxy_status[key] = "generating"
    args = (video_name, proxy_path, _current_deployment_id,
            _owning_mission_id(video_name), _review_mission_id)
    threading.Thread(target=_generate_proxy, args=args, daemon=True).start()
    return jsonify({"status": "generating"})


@app.route("/api/video/<video_name>/proxy")
def api_proxy_serve(video_name):
    proxy_path = _proxy_path(video_name)
    if not proxy_path.exists():
        return "Proxy not ready", 404
    return send_file(proxy_path, mimetype="video/mp4", conditional=True)



# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE — routes and state management
# All clustering routes above are completely untouched.
# ══════════════════════════════════════════════════════════════════════════════

import sys
import io
from collections import deque

# ── Pipeline shared state ─────────────────────────────────────────────────────

_pipeline_lock  = threading.Lock()
_stop_event     = threading.Event()
_log_buffer     = deque(maxlen=300)

_pipeline_state = {
    "running":          False,
    "mission_id":       None,
    "current_video":    None,
    "current_stage":    None,
    "frame_progress":   None,
    "video_stage_pct":  0.0,
    "videos_done":      0,
    "videos_total":     0,
    "tracks_found":     0,
    "embeddings_total": 0,
    "embedding_weights": None,   # "finetuned" | "pretrained" | "placeholder", once loaded
    "errors":           [],
    "queue":            [],
    "plan":             None,
    "started_at":       None,
    "finished_at":      None,
}

_STAGE_START_PCT = {
    "downloading": 0.0,
    "resizing":    0.0,
    "detecting":   0.0,
    "cropping":    1/3,
    "embedding":   2/3,
}


# ── PipelineReporter ──────────────────────────────────────────────────────────

def _queue_item(video_name: str):
    """The run's queue row for a video: the pipeline reports stems ("PLW_c001"), the queue lists file names."""
    return next((item for item in _pipeline_state.get("queue", [])
                 if video_name in (item["name"], video_stem(item["name"]))), None)


class PipelineReporter:
    def log(self, msg: str):
        ts   = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with _pipeline_lock:
            _log_buffer.append(line)

    def begin_video(self, video_name: str, idx: int, total: int):
        with _pipeline_lock:
            _pipeline_state["current_video"]  = video_name
            _pipeline_state["current_stage"]  = "downloading"
            _pipeline_state["videos_total"]   = total
            _pipeline_state["frame_progress"] = None
            _pipeline_state["video_stage_pct"] = 0.0
            item = _queue_item(video_name)
            if item:
                item["status"] = "processing"
        self.log(f"▶ [{idx}/{total}] {video_name}")

    def stage(self, stage: str):
        with _pipeline_lock:
            _pipeline_state["current_stage"]  = stage
            _pipeline_state["video_stage_pct"] = _STAGE_START_PCT.get(stage, 0.0)
            _pipeline_state["frame_progress"] = None
        self.log(f"  → {stage}")

    def frame_progress(self, current: int, total: int):
        with _pipeline_lock:
            _pipeline_state["frame_progress"] = {"current": current, "total": total}
            if total > 0:
                _pipeline_state["video_stage_pct"] = (current / total) * (1/3)

    def set_video_pct(self, pct: float):
        with _pipeline_lock:
            _pipeline_state["video_stage_pct"] = round(min(max(pct, 0.0), 1.0), 4)

    def update_embeddings(self, total: int):
        with _pipeline_lock:
            _pipeline_state["embeddings_total"] = total

    def embedding_weights(self, weights: str):
        """"finetuned" | "pretrained" | "placeholder" — shown as a warning unless finetuned."""
        with _pipeline_lock:
            _pipeline_state["embedding_weights"] = weights
        if weights != "finetuned":
            self.log(f"⚠ WARNING: embeddings use {weights} weights, not the fine-tuned BioCLIP checkpoint")

    def video_done(self, video_name: str, n_tracks: int, n_embeddings: int):
        with _pipeline_lock:
            _pipeline_state["videos_done"]      += 1
            _pipeline_state["tracks_found"]     += n_tracks
            _pipeline_state["embeddings_total"]  = n_embeddings
            _pipeline_state["frame_progress"]    = None
            _pipeline_state["video_stage_pct"]   = 1.0
            item = _queue_item(video_name)
            if item:
                item.update({"status": "complete", "tracks": n_tracks})
        self.log(f"  ✓ done — {n_tracks} tracks, {n_embeddings} total embeddings")

    def video_error(self, video_name: str, error: str):
        with _pipeline_lock:
            _pipeline_state["errors"].append({"video": video_name, "error": error})
            item = _queue_item(video_name)
            if item:
                item.update({"status": "failed", "error": error})
        self.log(f"  ✗ ERROR: {error}")

    def pipeline_done(self, n_videos: int, n_embeddings: int):
        with _pipeline_lock:
            _pipeline_state["running"]       = False
            _pipeline_state["current_stage"] = "done"
            _pipeline_state["finished_at"]   = datetime.now().isoformat()
        self.log(f"Pipeline complete — {n_videos} videos, {n_embeddings} embeddings")

    def should_stop(self) -> bool:
        return _stop_event.is_set()


# ── Log capture ───────────────────────────────────────────────────────────────

class _LogCapture(io.TextIOBase):
    def __init__(self, original, reporter: PipelineReporter):
        self._orig     = original
        self._reporter = reporter

    def write(self, s: str):
        self._orig.write(s)
        self._orig.flush()
        stripped = s.rstrip("\n")
        if stripped:
            self._reporter.log(stripped)
        return len(s)

    def flush(self):
        self._orig.flush()


# ── Thread target ─────────────────────────────────────────────────────────────

def _pipeline_source(source_cfg: dict, config: dict):
    """(source, mission folder) for a run. The optional mission path overrides
    the default <root>/<mission_id>/Video — relative to the deployment root
    (or an absolute Dropbox path)."""
    source = make_source(source_cfg)
    folder = (config.get("mission_path") or "").strip() or source.default_mission_folder(config["mission_id"])
    return source, folder


def _run_pipeline(config: dict):
    reporter    = PipelineReporter()
    orig_stdout = sys.stdout
    sys.stdout  = _LogCapture(orig_stdout, reporter)

    try:
        import importlib.util
        import traceback

        pipeline_path = BASE_DIR / "overnight_pipeline_optimized.py"
        reporter.log(f"Pipeline script path: {pipeline_path}")
        reporter.log(f"Exists: {pipeline_path.exists()}")

        if not pipeline_path.exists():
            raise FileNotFoundError(
                f"overnight_pipeline_optimized.py not found at {pipeline_path}. "
                f"Expected it at nat-geo/overnight_pipeline_optimized.py"
            )

        reporter.log("Loading pipeline module...")
        spec = importlib.util.spec_from_file_location("pipeline", pipeline_path)
        mod  = importlib.util.module_from_spec(spec)

        source_cfg = config.get("_source") or _mission_source_config(config["deployment_id"], config["mission_id"])
        mission_dir = _deployment_dir(config["deployment_id"]) / config["mission_id"]
        # The mission remembers its source, so later runs and Review find its videos again
        if not (mission_dir / "mission.json").exists():
            write_json_atomic(mission_dir / "mission.json", {"source": source_cfg}, indent=2)
        source, folder = _pipeline_source(source_cfg, config)
        overrides = {
            "MISSION_ID":      config["mission_id"],
            "SOURCE":          source,
            "MISSION_PATH":    folder,
            "OUTPUT_DIR":      mission_dir,
            "START_FROM":      config.get("start_from") or None,
            "END_AT":          config.get("end_at") or None,
            "SELECTED_VIDEOS": config.get("selected_videos") or None,
            "CONF_THRESHOLD":  float(config.get("conf_threshold",  0.15)),
            "IOU_THRESHOLD":   float(config.get("iou_threshold",   0.70)),
            "MIN_TRACK_LEN":   int(config.get("min_track_len",     3)),
            "CROPS_PER_TRACK": int(config.get("crops_per_track",   3)),
        }

        # The module only defines defaults at import; main() reads them when it runs,
        # so setting them after import is all it takes (and nothing is created here).
        reporter.log("Importing pipeline module...")
        spec.loader.exec_module(mod)
        reporter.log("Module loaded. Applying config...")
        for k, v in overrides.items():
            setattr(mod, k, v)

        reporter.log(f"Video source: {source.describe(folder)}")
        reporter.log(f"Output dir: {mission_dir}")
        reporter.log("Calling main()...")
        mod.main(reporter=reporter)

    except Exception as e:
        tb = traceback.format_exc()
        reporter.log(f"FATAL: {e}")
        for line in tb.splitlines():
            reporter.log(line)
        with _pipeline_lock:
            _pipeline_state["running"]     = False
            _pipeline_state["finished_at"] = datetime.now().isoformat()
            _pipeline_state["errors"].append({"video": "—", "error": str(e)})
    finally:
        sys.stdout = orig_stdout


# ── Pipeline routes ───────────────────────────────────────────────────────────

@app.route("/api/pipeline/status")
def api_pipeline_status():
    with _pipeline_lock:
        return jsonify(dict(_pipeline_state))


@app.route("/api/pipeline/log")
def api_pipeline_log():
    with _pipeline_lock:
        lines = list(_log_buffer)
    return jsonify({"lines": lines})


@app.route("/api/pipeline/local-upload", methods=["POST"])
def api_pipeline_local_upload():
    """Stage browser-selected videos as a LocalSource without exposing client paths."""
    uploads = request.files.getlist("videos")
    if not uploads or not any(item.filename for item in uploads):
        return jsonify({"error": "Choose at least one .mp4 or .mov video."}), 400
    if len(uploads) > 500:
        return jsonify({"error": "Choose 500 videos or fewer at a time."}), 400

    names = []
    seen = set()
    for item in uploads:
        name = secure_filename(Path(item.filename or "").name)
        if not name or not is_video_name(name):
            return jsonify({"error": f"{item.filename!r} is not a supported .mp4 or .mov video."}), 400
        folded = video_stem(name).casefold()
        if folded in seen:
            return jsonify({"error": f"More than one selected video uses the stem {video_stem(name)!r}."}), 400
        seen.add(folded)
        names.append(name)

    # With an expedition and mission, files go to <upload root>/<deployment>/<mission>/Video,
    # so every local mission of a deployment shares one root and the default mission folder
    # finds them; a later batch for the same mission joins the first. Without: a new folder.
    deployment_id, mission_id = request.form.get("deployment_id"), request.form.get("mission_id")
    if deployment_id or mission_id:
        if not all(isinstance(v, str) and _ID_RE.match(v) for v in (deployment_id, mission_id)):
            return jsonify({"error": "Expedition and mission IDs may use letters, digits, _ and - only."}), 400
        upload_root, mission_path = _local_upload_root() / deployment_id, f"{mission_id}/Video"
    else:
        upload_root, mission_path = _local_upload_root() / uuid.uuid4().hex, "Video"
    video_dir = upload_root / mission_path
    cleanup = None if video_dir.exists() else (upload_root if mission_path == "Video" else video_dir.parent)
    try:
        video_dir.mkdir(parents=True, exist_ok=True)
        for item, name in zip(uploads, names):
            partial = video_dir / f".{name}.part"
            item.save(partial)
            partial.replace(video_dir / name)
    except OSError as exc:
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)
        return jsonify({"error": f"Could not stage the selected videos: {exc}"}), 500

    return jsonify({
        "source_root": str(upload_root), "mission_path": mission_path,
        "videos": sorted(names, key=str.casefold), "n_videos": len(names),
    })


@app.route("/api/pipeline/source-videos", methods=["POST"])
def api_pipeline_source_videos():
    """Videos a run can pick from, the ones this mission already finished ("done"), and
    a Tator project's sections. The Mission ID is optional: without it there is no "done"."""
    config = request.get_json(silent=True) or {}
    deployment_id = config.get("deployment_id")
    mission_id = config.get("mission_id")
    if not isinstance(mission_id, str) or not _ID_RE.match(mission_id):
        mission_id = None
    if deployment_id in _list_deployments() and not (config.get("source_root") or "").strip():
        source_cfg = _mission_source_config(deployment_id, mission_id)
    else:
        source_cfg = {
            "type": config.get("source_type") or "dropbox",
            "root": (config.get("source_root") or "").strip(),
        }
    if source_cfg["type"] not in SOURCE_TYPES or not source_cfg["root"]:
        return jsonify({"videos": []})
    if not mission_id and not (config.get("mission_path") or "").strip() and source_cfg["type"] != "tator":
        return jsonify({"videos": []})          # the default folder is named after the mission
    try:
        source, folder = _pipeline_source(source_cfg, {**config, "mission_id": mission_id or ""})
        videos = source.list_videos(folder)
        check_stem_collisions(videos)
        sections = ([{"id": s.id, "name": s.name} for s in source.api.get_section_list(source.project)]
                    if source_cfg["type"] == "tator" else [])
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    done = []
    if mission_id and deployment_id in _list_deployments():
        mission_dir = _deployment_dir(deployment_id) / mission_id
        complete, _ = _mission_completion(mission_dir, mission_id, source, videos)
        done = [video.name for video in videos if video.stem in complete]
    return jsonify({"videos": [video.name for video in videos], "done": done, "sections": sections})


def _pipeline_request_plan(config: dict) -> dict:
    mission_id = config.get("mission_id")
    if not mission_id:
        raise ValueError("mission_id required")
    if not isinstance(mission_id, str) or not _ID_RE.match(mission_id):
        raise ValueError(f"Invalid mission ID {mission_id!r} (letters, digits, _ and - only)")
    deployment_id = config.get("deployment_id")
    if not deployment_id:
        raise ValueError("deployment_id required")
    if not isinstance(deployment_id, str) or not _ID_RE.match(deployment_id):
        raise ValueError(f"Invalid deployment name {deployment_id!r} (letters, digits, _ and - only)")

    is_new = deployment_id not in _list_deployments()
    requested_root = (config.get("source_root") or config.get("dropbox_root") or "").strip()
    if is_new or requested_root:
        # A new deployment needs a source; an existing one may take a different source
        # for this mission (saved with the mission when the run starts)
        source_cfg = {"type": config.get("source_type") or "dropbox", "root": requested_root}
        if source_cfg["type"] not in SOURCE_TYPES:
            raise ValueError(f"Unknown source type {source_cfg['type']!r}")
        if not source_cfg["root"]:
            label = {"local": "folder", "tator": "Tator project ID"}.get(source_cfg["type"], "Dropbox root")
            raise ValueError(f"New deployment {deployment_id!r} needs a {label}")
    else:
        source_cfg = _mission_source_config(deployment_id, mission_id)

    # One source per mission: its videos are found again (e.g. to play them in Review)
    # through the source it was first run with
    if not is_new:
        mission_dir = _deployment_dir(deployment_id) / mission_id
        has_source = (mission_dir / "mission.json").exists() or completed_videos(
            load_manifest(mission_dir / f"{mission_id}_manifest.json"))
        current = _mission_source_config(deployment_id, mission_id)
        if has_source and not _same_source(source_cfg, current):
            where = {"dropbox": f"Dropbox {current['root']}", "local": "this computer",
                     "tator": f"Tator project {current['root']}"}.get(current["type"], current["type"])
            raise ValueError(f"Mission {mission_id} gets its videos from {where}; "
                             "use a new Mission ID for footage from another source.")

    try:
        if source_cfg["type"] == "tator":
            make_source(source_cfg)
        source, folder = _pipeline_source(source_cfg, config)
        if source_cfg["type"] == "local":
            if not source.root.is_dir():
                raise FileNotFoundError(f"Folder not found: {source.root}")
            source.check_folder(folder)
        source_videos = source.list_videos(folder)
        check_stem_collisions(source_videos)
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Could not list source videos: {exc}") from exc
    if not source_videos:
        raise ValueError("The selected source folder contains no .mp4 or .mov videos.")
    video_count = len(source_videos)
    all_videos = source_videos   # what's done is worked out over the whole folder, as the run does

    # Videos picked one by one; matched like start/end, and passed on by their exact
    # names because the pipeline's SELECTED_VIDEOS compares names exactly
    requested = config.get("selected_videos")
    if requested is not None:
        if not isinstance(requested, list) or not all(isinstance(name, str) for name in requested):
            raise ValueError("selected_videos must be a list of video names.")
        if not requested:
            raise ValueError("Select at least one video.")
        by_key = {}
        for video in source_videos:
            by_key.setdefault(video.name.casefold(), video)
            by_key.setdefault(video.stem.casefold(), video)
        chosen = set()
        for name in requested:
            video = by_key.get(name.strip().casefold())
            if video is None:
                raise ValueError(f"Video {name!r} was not found in the selected source.")
            chosen.add(video.name)
        source_videos = [video for video in source_videos if video.name in chosen]
        config["selected_videos"] = [video.name for video in source_videos]

    def canonical(field: str, label: str):
        value = (config.get(field) or "").strip()
        if not value:
            return None
        matches = [video for video in source_videos
                   if value.casefold() in (video.name.casefold(), video.stem.casefold())]
        if not matches:
            raise ValueError(f"{label} {value!r} was not found in the selected mission.")
        config[field] = matches[0].name
        return matches[0].name

    start_from = canonical("start_from", "Start video")
    end_at = canonical("end_at", "End video")
    names = [video.name for video in source_videos]
    start_index = names.index(start_from) if start_from else 0
    end_index = names.index(end_at) if end_at else len(names) - 1
    if end_index < start_index:
        raise ValueError("End video must come after the selected start video.")
    selected = source_videos[start_index:end_index + 1]

    mission_dir = _deployment_dir(deployment_id) / mission_id
    complete, inferred_up_to = _mission_completion(mission_dir, mission_id, source, all_videos)
    queue = [
        {"name": video.name, "status": "skipped" if video.stem in complete else "queued",
         "tracks": complete.get(video.stem)}
        for video in selected
    ]
    queued_count = sum(item["status"] == "queued" for item in queue)
    root = _deployments_root()   # a fresh install may not have it yet; the first expedition creates it
    free_gb = shutil.disk_usage(root if root.exists() else BASE_DIR).free / (1024 ** 3)
    checkpoint = BASE_DIR / "checkpoints" / "best.pt"
    state_path = mission_dir / "state.json"
    annotations_preserved = state_path.exists()
    checks = [
        {"id": "backend", "label": "Application backend", "status": "ready",
         "detail": "API and output storage are available."},
        {"id": "source", "label": "Video source", "status": "ready",
         "detail": f"{source.describe(folder)} is accessible."},
        {"id": "videos", "label": "Videos", "status": "ready",
         "detail": f"{len(selected)} selected; {queued_count} to process and {len(selected) - queued_count} already complete"
                   + (f" (inferred from an earlier run's detections CSV, which ends at {inferred_up_to})."
                      if inferred_up_to and queued_count < len(selected) else ".")},
        {"id": "storage", "label": "Output storage", "status": "ready" if free_gb >= 5 else "warning",
         "detail": f"{free_gb:.1f} GB free."},
        {"id": "model", "label": "Fine-tuned BioCLIP model", "status": "ready" if checkpoint.exists() else "warning",
         "detail": "Checkpoint is cached." if checkpoint.exists() else "Checkpoint is not cached and will be downloaded when processing starts."},
        {"id": "annotations", "label": "Existing researcher work", "status": "ready",
         "detail": "Existing state.json corrections will be preserved." if annotations_preserved else "No existing review annotations were found."},
    ]
    return {
        "ok": True, "deployment_id": deployment_id, "mission_id": mission_id,
        "is_new": is_new, "source_cfg": source_cfg, "source_type": source_cfg["type"],
        "source_description": source.describe(folder), "folder": folder,
        "video_count": video_count, "selected_count": len(selected),
        "queued_count": queued_count, "skipped_count": len(selected) - queued_count,
        "start_from": start_from, "end_at": end_at, "queue": queue, "checks": checks,
        "annotations_preserved": annotations_preserved,
    }


@app.route("/api/pipeline/preflight", methods=["POST"])
def api_pipeline_preflight():
    config = request.get_json(silent=True) or {}
    try:
        plan = _pipeline_request_plan(config)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc), "checks": [
            {"id": "setup", "label": "Pipeline setup", "status": "blocked", "detail": str(exc)},
        ]}), 400
    return jsonify({key: value for key, value in plan.items() if key not in ("source_cfg", "folder")})


@app.route("/api/pipeline/start", methods=["POST"])
def api_pipeline_start():
    # Everything is validated before anything is written; the deployment folder is
    # only created once the run is actually starting.
    with _pipeline_lock:
        if _pipeline_state["running"]:
            return jsonify({"error": "Pipeline already running"}), 409

    config = request.get_json(silent=True) or {}
    try:
        plan = _pipeline_request_plan(config)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    deployment_id = plan["deployment_id"]
    is_new = plan["is_new"]
    source_cfg = plan["source_cfg"]

    with _pipeline_lock:
        if _pipeline_state["running"]:
            return jsonify({"error": "Pipeline already running"}), 409

        if is_new:
            try:
                _ensure_deployment(deployment_id, source_cfg)
            except (ValueError, OSError) as e:
                return jsonify({"error": f"Could not create deployment {deployment_id!r}: {e}"}), 500

        _stop_event.clear()
        _log_buffer.clear()
        _pipeline_state.update({
            "running":          True,
            "mission_id":       config["mission_id"],
            "current_video":    None,
            "current_stage":    "starting",
            "frame_progress":   None,
            "videos_done":      0,
            "videos_total":     plan["queued_count"],
            "tracks_found":     0,
            "embeddings_total": 0,
            "embedding_weights": None,
            "errors":           [],
            "queue":            plan["queue"],
            "plan":             {key: plan[key] for key in (
                "deployment_id", "mission_id", "source_type", "source_description",
                "selected_count", "queued_count", "skipped_count", "start_from", "end_at",
                "annotations_preserved",
            )},
            "started_at":       datetime.now().isoformat(),
            "finished_at":      None,
        })

    # The run's source (possibly not the deployment's) goes to the thread, which saves it with the mission
    threading.Thread(target=_run_pipeline, args=({**config, "_source": source_cfg},), daemon=True).start()
    return jsonify({"ok": True, "started": True})


@app.route("/api/pipeline/stop", methods=["POST"])
def api_pipeline_stop():
    _stop_event.set()
    return jsonify({"ok": True, "message": "Stop signal sent — will finish after current video."})


@app.route("/api/pipeline/missions")
def api_pipeline_missions():
    deployment_id = request.args.get("deployment_id") or _current_deployment_id
    if deployment_id and not _ID_RE.match(deployment_id):
        return jsonify({"error": f"Invalid deployment name {deployment_id!r}"}), 400
    missions_root = _deployment_dir(deployment_id) if deployment_id else None
    if not missions_root or not missions_root.exists():
        return jsonify([])
    missions = []
    for d in sorted(missions_root.iterdir()):
        if not d.is_dir():
            continue
        emb_file = next(d.glob("*_embeddings.json"), None)
        crop_dir = next(d.glob("*_crops"), None)
        n_emb    = 0
        if emb_file and emb_file.exists():
            try:
                n_emb = len(json.loads(emb_file.read_text()))
            except Exception:
                pass
        missions.append({
            "mission_id":   d.name,
            "has_crops":    crop_dir is not None and crop_dir.exists(),
            "n_embeddings": n_emb,
            "emb_path":     str(emb_file) if emb_file else None,
            "source":       _mission_source_config(deployment_id, d.name),
        })
    return jsonify(missions)


@app.route("/api/pipeline/runs")
def api_pipeline_runs():
    deployment_id = request.args.get("deployment_id") or _current_deployment_id
    mission_id = request.args.get("mission_id") or _review_mission_id
    if not deployment_id or not mission_id:
        return jsonify({"runs": []})
    if not _ID_RE.match(deployment_id) or not _ID_RE.match(mission_id):
        return jsonify({"error": "Invalid deployment or mission ID."}), 400
    mission_dir = _deployment_dir(deployment_id) / mission_id
    path = mission_dir / f"{mission_id}_run_log.json"
    if not path.exists():
        return jsonify({"runs": []})
    try:
        runs = (json.loads(path.read_text()).get("runs") or [])[-20:]
    except (OSError, ValueError):
        return jsonify({"runs": [], "warning": "Run history is unreadable."})
    return jsonify({"runs": list(reversed(runs))})


# ── Startup cleanup ───────────────────────────────────────────────────────────

_STALE_TEMP_AGE_S = 10 * 60


def _newest_mtime(path: Path) -> float:
    newest = path.stat().st_mtime
    if path.is_dir():
        for dirpath, _, filenames in os.walk(path):
            for name in filenames:
                try:
                    newest = max(newest, os.stat(os.path.join(dirpath, name)).st_mtime)
                except OSError:
                    pass
    return newest


def _cleanup_stale_temp_files(min_age_s=_STALE_TEMP_AGE_S):
    """Remove what a hard stop (container killed mid-run) leaves behind: half-written
    review proxies in proxy_videos/, and natgeo_* video downloads / pipeline work dirs
    in the temp folder. Only items untouched for min_age_s, and never during a run."""
    with _pipeline_lock:
        if _pipeline_state["running"]:
            return
    stale = []
    root = _deployments_root()
    if root.exists():
        # <deployment>/<mission>/proxy_videos, plus older <mission>/proxy_videos;
        # ".*_proxy_*.mp4" is the temp name used before "_proxy.tmp.mp4"
        for pattern in ("*_proxy.tmp.mp4", ".*_proxy_*.mp4"):
            stale += root.glob(f"*/*/proxy_videos/{pattern}")
            stale += root.glob(f"*/proxy_videos/{pattern}")
    stale += Path(tempfile.gettempdir()).glob("natgeo_*")

    cutoff = time.time() - min_age_s
    removed = 0
    for path in stale:
        try:
            if _newest_mtime(path) > cutoff:
                continue
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            removed += 1
        except OSError as e:
            print(f"Could not remove stale temp item {path}: {e}")
    if removed:
        print(f"Removed {removed} stale temp item(s) left by an earlier run")


if __name__ == "__main__":
    _cleanup_stale_temp_files()
    threading.Thread(target=_catch_up_labels, daemon=True, name="label-catch-up").start()
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(debug=debug, use_reloader=False, port=int(os.environ.get("PORT", "5000")), host='0.0.0.0')
