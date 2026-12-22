import csv
import io
import json
import os
import time

import pytest

VEC_A = [1.0, 0.0, 0.0]
VEC_B = [0.0, 1.0, 0.0]


def _csv_rows(resp):
    return list(csv.reader(io.StringIO(resp.get_data(as_text=True))))


# ── ID / path validation ──────────────────────────────────────────────────────

@pytest.mark.parametrize("body", [
    {"mission_id": "../x", "deployment_id": "dep"},
    {"mission_id": "..\\x", "deployment_id": "dep"},
    {"mission_id": "M1", "deployment_id": "../x"},
    {"mission_id": "M 1", "deployment_id": "dep"},
])
def test_pipeline_start_rejects_bad_ids(app_env, body):
    body = {**body, "source_type": "dropbox", "source_root": "/X"}
    resp = app_env.client.post("/api/pipeline/start", json=body)
    assert resp.status_code == 400
    assert "Invalid" in resp.get_json()["error"]
    assert list(app_env.root.iterdir()) == []
    assert not (app_env.root.parent / "x").exists()


def test_select_review_mission_rejects_bad_id(app_env):
    app_env.make_mission("dep", "M1")
    app_env.select("dep", "M1")
    for bad in ("../x", "..\\M1", "M1/..", "C:M1"):
        resp = app_env.client.post("/api/select-review-mission", json={"mission_id": bad})
        assert resp.status_code == 400, bad
    assert app_env.client.post("/api/select-review-mission", json={"mission_id": "M1"}).status_code == 200


def test_select_review_mission_refreshes_pipeline_detections(app_env):
    mission = app_env.make_mission("dep", "M1", embeddings={"clip__1": VEC_A})
    app_env.select("dep", "M1")
    assert app_env.app.DETECTIONS_CACHE == {}
    (mission / "M1_detections.csv").write_text(
        "media_id,frame,track_id,class,x,y,width,height,confidence\n"
        "clip.mp4,12,1,fish,0.1,0.2,0.3,0.4,0.9\n"
    )
    response = app_env.client.post("/api/select-review-mission", json={"mission_id": "M1"})
    assert response.status_code == 200
    assert app_env.app.DETECTIONS_CACHE["clip"][12][0]["track_id"] == 1


def test_tator_transfer_starts_for_selected_mission(app_env, monkeypatch):
    mission = app_env.make_mission("dep", "M1")
    app_env.select("dep", "M1")
    monkeypatch.setenv("TATOR_TOKEN", "secret")
    monkeypatch.setenv("TATOR_PROJECT_ID", "42")
    started = []
    monkeypatch.setattr(app_env.app.threading, "Thread", lambda **kwargs: type(
        "Thread", (), {"start": lambda self: started.append(kwargs)})())
    monkeypatch.setitem(app_env.app._tator_transfer_state, "status", "idle")

    response = app_env.client.post("/api/tator/transfer", json={})

    assert response.status_code == 202
    assert started[0]["args"] == (mission, "dep", "M1", False)   # reviewed_only off by default
    status = app_env.client.get("/api/tator/status").get_json()
    assert status["configured"] and status["project_id"] == 42


def test_tator_transfer_requires_configuration(app_env, monkeypatch):
    app_env.make_mission("dep", "M1")
    app_env.select("dep", "M1")
    monkeypatch.delenv("TATOR_TOKEN", raising=False)
    monkeypatch.delenv("TATOR_PROJECT_ID", raising=False)
    response = app_env.client.post("/api/tator/transfer", json={})
    assert response.status_code == 400
    assert "TATOR_TOKEN" in response.get_json()["error"]


def test_tator_preview_uses_selected_mission(app_env, monkeypatch):
    mission = app_env.make_mission("dep", "M1")
    app_env.select("dep", "M1")
    seen = []
    monkeypatch.setattr(app_env.app, "preview_mission", lambda *args, **kwargs: (
        seen.append((args, kwargs)) or {"ok": True, "detection_count": 9, "mapping": []}
    ))

    response = app_env.client.post("/api/tator/preview", json={})
    reviewed = app_env.client.post("/api/tator/preview", json={"reviewed_only": True})

    assert response.status_code == 200 and reviewed.status_code == 200
    assert response.get_json()["detection_count"] == 9
    assert seen == [((mission, "dep", "M1"), {"reviewed_only": False}),
                    ((mission, "dep", "M1"), {"reviewed_only": True})]


def test_connection_status_never_exposes_credentials(app_env, monkeypatch):
    monkeypatch.setenv("TATOR_TOKEN", "do-not-return-this")
    monkeypatch.setenv("TATOR_PROJECT_ID", "42")
    monkeypatch.setenv("DROPBOX_APP_KEY", "dropbox-key")
    monkeypatch.setenv("DROPBOX_APP_SECRET", "dropbox-secret")
    monkeypatch.setenv("DROPBOX_REFRESH_TOKEN", "dropbox-refresh")

    response = app_env.client.get("/api/connections/status")
    payload = response.get_data(as_text=True)

    assert response.status_code == 200
    assert response.get_json()["tator"]["project_id"] == 42
    assert "do-not-return-this" not in payload
    assert "dropbox-secret" not in payload
    assert "dropbox-refresh" not in payload


def test_pipeline_missions_rejects_bad_deployment(app_env):
    assert app_env.client.get("/api/pipeline/missions?deployment_id=../x").status_code == 400


@pytest.mark.parametrize("key", [
    "../../outside__1", "..\\..\\outside__1", "a/b__1", "C:x__1", "vid__..", "vid__1/2", "no_separator",
])
def test_trash_delete_rejects_crafted_keys(app_env, key):
    m = app_env.make_mission("dep", "M1", embeddings={"vid__1": VEC_A})
    app_env.select("dep", "M1")
    before = (m / "M1_embeddings.json").read_text()
    resp = app_env.client.post("/api/trash/delete", json={"track_keys": [key]})
    assert resp.status_code == 400
    assert "Invalid track key" in resp.get_json()["error"]
    assert (m / "M1_embeddings.json").read_text() == before


def test_trash_delete_valid_key_still_works(app_env):
    m = app_env.make_mission("dep", "M1", embeddings={"vid__1": VEC_A, "vid__2": VEC_B})
    crop = m / "M1_crops" / "vid" / "id0001_fish_f00010_mid.jpg"
    crop.parent.mkdir()
    crop.write_bytes(b"jpg")
    app_env.select("dep", "M1")
    app_env.client.post("/api/trash/add", json={"track_keys": ["vid__1"]})
    resp = app_env.client.post("/api/trash/delete", json={"track_keys": ["vid__1"]})
    assert resp.status_code == 200
    assert not crop.exists()
    assert set(json.loads((m / "M1_embeddings.json").read_text())) == {"vid__2"}


@pytest.mark.parametrize("url", [
    "/api/crop/..%5C..%5Coutside/1",
    "/api/crop/vid/..",
    "/api/crop/vid/*",
    "/api/crop/a..b/1",
    "/api/video/..%5Coutside/proxy-status",
    "/api/video/C:outside/proxy",
    "/api/video/..%5Coutside/detections",
])
def test_url_names_with_path_parts_rejected(app_env, url):
    app_env.make_mission("dep", "M1")
    app_env.select("dep", "M1")
    resp = app_env.client.get(url)
    assert resp.status_code == 400
    assert "Invalid" in resp.get_json()["error"]


# ── Detections CSV: extensions and bad rows ───────────────────────────────────

CSV_MP4_UPPER = (
    "clip.MP4,0,1,fish,0.1,0.1,0.2,0.2,0.9\n"
    "clip.MP4,1,1,fish,0.1,0.1,0.2,0.2,0.8\n"
    "clip.MP4,2,1,eel,0.1,0.1,0.2,0.2,0.7\n"
    "clip.MP4,-1,,,,,,,\n"            # sentinel row left by an older crashed run
    "clip.MP4,3,1,fi\n"               # half-written last line
)


def test_detections_loader_handles_uppercase_extension_and_bad_rows(app_env, capsys):
    app_env.make_mission("dep", "M1", embeddings={"clip__1": VEC_A}, csv_text=CSV_MP4_UPPER)
    app_env.select("dep", "M1")
    assert "skipped 2 unreadable row(s)" in capsys.readouterr().out
    assert sorted(app_env.app.DETECTIONS_CACHE["clip"]) == [0, 1, 2]

    dets = app_env.client.get("/api/video/clip/detections").get_json()["detections"]
    assert sorted(int(f) for f in dets) == [0, 1, 2]

    header, *rows = _csv_rows(app_env.client.get("/api/export/tracks.csv"))
    row = dict(zip(header, rows[0]))
    assert (row["video"], row["track_id"], row["n_detections"], row["top_class"]) == ("clip", "1", "3", "fish")


# ── Zero-track clips: review navigation and summary export ────────────────────

def _zero_track_mission(app_env):
    emb = {"v1__1": VEC_A, "v1__2": VEC_A, "v3__1": VEC_B}
    manifest = {
        "v0": {"filename": "v0.mp4", "path": "M1/v0.mp4", "status": "complete", "n_tracks": 0},
        "v1": {"filename": "v1.mp4", "path": "M1/v1.mp4", "status": "complete", "n_tracks": 2},
        "v2": {"filename": "v2.MOV", "path": "M1/v2.MOV", "status": "complete", "n_tracks": 0},
        "v3": {"filename": "v3.mp4", "path": "M1/v3.mp4", "status": "complete", "n_tracks": 1},
        "v4": {"filename": "v4.mp4", "path": "M1/v4.mp4", "status": "in_progress"},
    }
    csv_text = "".join(f"v1.mp4,{f},{t},fish,0.1,0.1,0.2,0.2,0.9\n" for f in range(3) for t in (1, 2))
    csv_text += "v3.mp4,0,1,eel,0.1,0.1,0.2,0.2,0.9\n"
    m = app_env.make_mission("dep", "M1", embeddings=emb, csv_text=csv_text, manifest=manifest)
    app_env.select("dep", "M1")
    return m


def test_zero_track_clips_are_listed(app_env):
    _zero_track_mission(app_env)
    videos = {v["name"]: v for v in app_env.client.get("/api/videos").get_json()}
    assert list(videos) == ["v0", "v1", "v2", "v3"]          # v4 isn't finished
    assert videos["v0"]["no_detections"] and videos["v0"]["track_count"] == 0
    assert not videos["v1"]["no_detections"] and videos["v1"]["track_count"] == 2
    state = app_env.client.get("/api/state").get_json()
    assert state["videos"]["v2"]["no_detections"]


def test_zero_track_seed_rejected(app_env):
    _zero_track_mission(app_env)
    resp = app_env.client.post("/api/initialize", json={"seed_video": "v0"})
    assert resp.status_code == 400
    assert "no detections" in resp.get_json()["error"]


def test_review_navigation_through_zero_track_clips(app_env):
    _zero_track_mission(app_env)
    c = app_env.client
    state = c.post("/api/initialize", json={"seed_video": "v1"}).get_json()
    assert state["current_video"] == "v0"
    assert set(state["videos"]) == {"v0", "v1", "v2", "v3"}

    state = c.post("/api/process-video", json={"video_name": "v0"}).get_json()
    assert state["videos"]["v0"] == {"name": "v0", "status": "processed", "track_count": 0}
    state = c.post("/api/approve", json={"video_name": "v0"}).get_json()
    assert state["videos"]["v0"]["status"] == "approved" and state["current_video"] == "v1"
    assert c.get("/api/video/v0/tracks").get_json() == []

    state = c.post("/api/approve", json={"video_name": "v1"}).get_json()
    assert state["current_video"] == "v2"
    state = c.post("/api/process-video", json={"video_name": "v2"}).get_json()
    state = c.post("/api/approve", json={"video_name": "v2"}).get_json()
    assert state["current_video"] == "v3"
    assert c.post("/api/previous", json={"video_name": "v3"}).get_json()["current_video"] == "v2"
    assert c.post("/api/previous", json={"video_name": "v1"}).get_json()["current_video"] == "v0"


def test_approve_clip_added_after_initialization(app_env):
    m = _zero_track_mission(app_env)
    c = app_env.client
    c.post("/api/initialize", json={"seed_video": "v1"})
    manifest = json.loads((m / "M1_manifest.json").read_text())
    manifest["v9"] = {"filename": "v9.mp4", "path": "M1/v9.mp4", "status": "complete", "n_tracks": 0}
    (m / "M1_manifest.json").write_text(json.dumps(manifest))
    state = c.post("/api/approve", json={"video_name": "v9"}).get_json()
    assert state["videos"]["v9"]["status"] == "approved"
    assert state["current_video"] is None


def test_summary_export_has_none_rows_for_zero_track_clips(app_env):
    _zero_track_mission(app_env)
    c = app_env.client
    c.post("/api/initialize", json={"seed_video": "v1"})
    header, *rows = _csv_rows(c.get("/api/export/summary.csv"))
    assert header == ["mission_id", "video", "cluster_id", "cluster_name", "n_tracks", "n_detections", "max_n",
                      "suggested_label", "suggested_level", "suggested_prob", "suggested_family"]
    per_video = [r for r in rows if r[1] != "ALL"]
    assert ["M1", "v0", "none", "", "0", "0", "0", "", "", "", ""] in per_video
    assert ["M1", "v2", "none", "", "0", "0", "0", "", "", "", ""] in per_video
    assert [r[1] for r in per_video] == sorted(r[1] for r in per_video)
    v1 = [r for r in per_video if r[1] == "v1"]
    assert sum(int(r[4]) for r in v1) == 2 and sum(int(r[5]) for r in v1) == 6
    assert not any(r[1] in ("v3", "v4") for r in per_video)   # v3 unreviewed, v4 unfinished
    assert not any(r[2] == "none" for r in rows if r[1] == "ALL")


def test_summary_export_none_row_when_all_tracks_trashed(app_env):
    _zero_track_mission(app_env)
    c = app_env.client
    c.post("/api/initialize", json={"seed_video": "v1"})
    c.post("/api/trash/add", json={"track_keys": ["v1__1", "v1__2"]})
    rows = _csv_rows(c.get("/api/export/summary.csv"))[1:]
    assert ["M1", "v1", "none", "", "0", "0", "0", "", "", "", ""] in rows


def test_mission_without_manifest_lists_embeddings_only(app_env):
    """Missions processed before manifests (e.g. the Palau sample) behave as before."""
    app_env.make_mission("dep", "M1", embeddings={"a__1": VEC_A, "b__1": VEC_B, "b__2": VEC_B})
    app_env.select("dep", "M1")
    videos = app_env.client.get("/api/videos").get_json()
    assert [(v["name"], v["track_count"], v["no_detections"]) for v in videos] == [
        ("a", 1, False), ("b", 2, False)]
    app_env.client.post("/api/initialize", json={"seed_video": "a"})
    rows = _csv_rows(app_env.client.get("/api/export/summary.csv"))[1:]
    assert not any(r[2] == "none" for r in rows)


# ── Pipeline start ordering ───────────────────────────────────────────────────

def _local_videos(tmp_path, names):
    folder = tmp_path / "videos" / "M1" / "Video"
    folder.mkdir(parents=True)
    for n in names:
        (folder / n).write_bytes(b"")
    return tmp_path / "videos"


def _start_body(root, deployment_id="newdep"):
    return {"mission_id": "M1", "deployment_id": deployment_id,
            "source_type": "local", "source_root": str(root)}


def test_local_upload_stages_browser_selected_videos(app_env, tmp_path, monkeypatch):
    upload_root = tmp_path / "browser_uploads"
    monkeypatch.setenv("LOCAL_UPLOAD_ROOT", str(upload_root))
    response = app_env.client.post("/api/pipeline/local-upload", data={
        "videos": [
            (io.BytesIO(b"first"), "reef-a.mp4"),
            (io.BytesIO(b"second"), "reef-b.MOV"),
        ],
    }, content_type="multipart/form-data")

    assert response.status_code == 200
    data = response.get_json()
    staged = os.path.realpath(data["source_root"])
    assert os.path.commonpath([staged, str(upload_root)]) == str(upload_root)
    assert data["mission_path"] == "Video"
    assert data["videos"] == ["reef-a.mp4", "reef-b.MOV"]
    assert (upload_root / os.path.basename(staged) / "Video" / "reef-a.mp4").read_bytes() == b"first"
    assert (upload_root / os.path.basename(staged) / "Video" / "reef-b.MOV").read_bytes() == b"second"


@pytest.mark.parametrize("files, message", [
    ([(b"x", "notes.txt")], "not a supported"),
    ([(b"x", "clip.mp4"), (b"y", "clip.MOV")], "uses the stem"),
])
def test_local_upload_rejects_invalid_selection(app_env, tmp_path, monkeypatch, files, message):
    monkeypatch.setenv("LOCAL_UPLOAD_ROOT", str(tmp_path / "browser_uploads"))
    response = app_env.client.post("/api/pipeline/local-upload", data={
        "videos": [(io.BytesIO(contents), name) for contents, name in files],
    }, content_type="multipart/form-data")
    assert response.status_code == 400
    assert message in response.get_json()["error"]


# ── A mission's own video source: any source can feed any expedition ─────────

def test_existing_expedition_accepts_another_source_for_a_new_mission(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    app_env.make_mission("dep", "M0")                        # a Dropbox expedition
    root = _local_videos(tmp_path, ["a.mp4"])
    resp = app_env.client.post("/api/pipeline/preflight", json=_start_body(root, deployment_id="dep"))
    assert resp.status_code == 200
    assert resp.get_json()["source_type"] == "local"


def test_run_saves_the_missions_source_and_later_lookups_use_it(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    app_env.make_mission("dep", "M0")
    root = _local_videos(tmp_path, ["a.mp4"])
    started = []
    monkeypatch.setattr(app_env.app.threading, "Thread",
                        lambda target, args, daemon: type("T", (), {"start": lambda self: started.append(args)})())
    assert app_env.client.post("/api/pipeline/start", json=_start_body(root, deployment_id="dep")).status_code == 200
    config = started[0][0]
    local = {"type": "local", "root": str(root)}
    assert config["_source"] == local

    # Run the thread's code with a stand-in pipeline script
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "overnight_pipeline_optimized.py").write_text("def main(reporter=None):\n    pass\n")
    monkeypatch.setattr(app_env.app, "BASE_DIR", stub)
    app_env.app._run_pipeline(config)

    assert json.loads((app_env.root / "dep" / "M1" / "mission.json").read_text()) == {"source": local}
    assert app_env.app._mission_source_config("dep", "M1") == local
    assert app_env.app._mission_source_config("dep", "M0") == {"type": "dropbox", "root": "/dep"}   # no mission.json


def test_a_mission_keeps_the_source_it_was_first_run_with(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    root = _local_videos(tmp_path, ["a.mp4"])
    m = app_env.make_mission("dep", "M1")
    (m / "mission.json").write_text(json.dumps({"source": {"type": "local", "root": str(root)}}))
    other = {"mission_id": "M1", "deployment_id": "dep", "source_type": "dropbox", "source_root": "/elsewhere"}

    resp = app_env.client.post("/api/pipeline/preflight", json=other)
    assert resp.status_code == 400
    assert "use a new Mission ID" in resp.get_json()["error"]
    # Its own source, named or not, is fine
    assert app_env.client.post("/api/pipeline/preflight", json=_start_body(root, deployment_id="dep")).status_code == 200
    assert app_env.client.post("/api/pipeline/preflight", json={"mission_id": "M1", "deployment_id": "dep"}).status_code == 200
    # A mission processed before mission.json existed keeps the expedition's source
    app_env.make_mission("dep", "M2", manifest={"x": {"filename": "x.mp4", "status": "complete", "n_tracks": 0}})
    resp = app_env.client.post("/api/pipeline/preflight", json={**_start_body(root, deployment_id="dep"), "mission_id": "M2"})
    assert resp.status_code == 400 and "Dropbox /dep" in resp.get_json()["error"]


def test_review_finds_videos_through_the_missions_source(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    root = _local_videos(tmp_path, ["a.mp4"])
    m = app_env.make_mission("dep", "M1", manifest={
        "a": {"filename": "a.mp4", "path": "M1/Video/a.mp4", "status": "complete", "n_tracks": 0}})
    (m / "mission.json").write_text(json.dumps({"source": {"type": "local", "root": str(root)}}))

    source, video = app_env.app._proxy_source_video("a", "dep", "M1", "M1")
    assert source.type == "local"                            # not the expedition's Dropbox
    assert os.path.realpath(source.root) == os.path.realpath(root)
    assert video.rel_path == "M1/Video/a.mp4"


def test_local_upload_for_a_mission_collects_in_its_own_folder(app_env, tmp_path, monkeypatch):
    upload_root = tmp_path / "browser_uploads"
    monkeypatch.setenv("LOCAL_UPLOAD_ROOT", str(upload_root))

    def upload(name, deployment_id="dep"):
        return app_env.client.post("/api/pipeline/local-upload", data={
            "deployment_id": deployment_id, "mission_id": "M2", "videos": [(io.BytesIO(b"x"), name)],
        }, content_type="multipart/form-data")

    first, second = upload("a.mp4"), upload("b.mp4")
    assert first.status_code == second.status_code == 200
    data = second.get_json()
    assert os.path.realpath(data["source_root"]) == os.path.realpath(upload_root / "dep")   # one root per expedition
    assert data["mission_path"] == "M2/Video"
    assert sorted(p.name for p in (upload_root / "dep" / "M2" / "Video").iterdir()) == ["a.mp4", "b.mp4"]   # joined the first
    assert upload("c.mp4", deployment_id="../escape").status_code == 400


def test_pipeline_source_videos_lists_start_points(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    root = _local_videos(tmp_path, ["b.MOV", "a.mp4"])
    response = app_env.client.post("/api/pipeline/source-videos", json=_start_body(root))
    assert response.status_code == 200
    assert response.get_json()["videos"] == ["a.mp4", "b.MOV"]


def test_pipeline_preflight_reports_inclusive_range_and_resume(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    root = _local_videos(tmp_path, ["a.mp4", "b.MOV", "c.mp4"])
    mission = app_env.make_mission("dep", "M1", source={"type": "local", "root": str(root)})
    (mission / "M1_manifest.json").write_text(json.dumps({
        "b": {"filename": "b.MOV", "status": "complete", "n_tracks": 4},
    }))

    response = app_env.client.post("/api/pipeline/preflight", json={
        **_start_body(root, deployment_id="dep"), "start_from": "b", "end_at": "c",
    })
    plan = response.get_json()

    assert response.status_code == 200
    assert (plan["start_from"], plan["end_at"]) == ("b.MOV", "c.mp4")
    assert (plan["selected_count"], plan["queued_count"], plan["skipped_count"]) == (2, 1, 1)
    assert plan["queue"] == [
        {"name": "b.MOV", "status": "skipped", "tracks": 4},
        {"name": "c.mp4", "status": "queued", "tracks": None},
    ]


# A mission processed before completion records existed: the run counts every video up to the
# detections CSV's last row as done, so the pre-run check and the Videos picker must too

def _mission_without_records(app_env, tmp_path, monkeypatch, last_video, manifest=None):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    root = _local_videos(tmp_path, ["a.mp4", "b.mp4", "c.mp4"])
    app_env.make_mission("dep", "M1", source={"type": "local", "root": str(root)}, manifest=manifest,
                         csv_text=f"a.mp4,1,1,fish,0.9,0,0,1,1\n{last_video},5,2,fish,0.9,0,0,1,1\n",
                         embeddings={"a__1": [1.0], "a__2": [1.0], "b__2": [1.0]})
    return root


def _preflight(app_env, root, **extra):
    response = app_env.client.post("/api/pipeline/preflight", json={**_start_body(root, deployment_id="dep"), **extra})
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def test_preflight_skips_what_the_run_skips_when_the_csv_ends_on_the_last_video(app_env, tmp_path, monkeypatch):
    plan = _preflight(app_env, _mission_without_records(app_env, tmp_path, monkeypatch, "c.mp4"))
    assert plan["queued_count"] == 0 and {q["status"] for q in plan["queue"]} == {"skipped"}
    detail = next(c["detail"] for c in plan["checks"] if c["id"] == "videos")
    assert "detections CSV, which ends at c.mp4" in detail


def test_preflight_infers_done_videos_up_to_the_csvs_last_row(app_env, tmp_path, monkeypatch):
    plan = _preflight(app_env, _mission_without_records(app_env, tmp_path, monkeypatch, "b.mp4"))
    assert plan["queue"] == [
        {"name": "a.mp4", "status": "skipped", "tracks": 2},
        {"name": "b.mp4", "status": "skipped", "tracks": 1},
        {"name": "c.mp4", "status": "queued", "tracks": None},
    ]


def test_preflight_infers_done_videos_over_the_whole_folder_like_the_run(app_env, tmp_path, monkeypatch):
    root = _mission_without_records(app_env, tmp_path, monkeypatch, "b.mp4")
    plan = _preflight(app_env, root, selected_videos=["a.mp4", "c.mp4"])
    assert [(q["name"], q["status"]) for q in plan["queue"]] == [("a.mp4", "skipped"), ("c.mp4", "queued")]


def test_picker_marks_inferred_videos_done(app_env, tmp_path, monkeypatch):
    root = _mission_without_records(app_env, tmp_path, monkeypatch, "b.mp4")
    data = app_env.client.post("/api/pipeline/source-videos", json=_start_body(root, deployment_id="dep")).get_json()
    assert data["done"] == ["a.mp4", "b.mp4"]


def test_completion_records_win_over_the_detections_csv(app_env, tmp_path, monkeypatch):
    root = _mission_without_records(app_env, tmp_path, monkeypatch, "c.mp4",
                                    manifest={"a": {"filename": "a.mp4", "status": "complete", "n_tracks": 2}})
    plan = _preflight(app_env, root)
    assert [q["status"] for q in plan["queue"]] == ["skipped", "queued", "queued"]
    assert "detections CSV" not in next(c["detail"] for c in plan["checks"] if c["id"] == "videos")


# The pipeline reports each video by its stem; the Processing queue lists file names

def _queue(app_env, monkeypatch):
    queue = [{"name": "a.mp4", "status": "queued", "tracks": None},
             {"name": "b.MOV", "status": "queued", "tracks": None}]
    monkeypatch.setitem(app_env.app._pipeline_state, "queue", queue)
    monkeypatch.setitem(app_env.app._pipeline_state, "errors", [])
    monkeypatch.setitem(app_env.app._pipeline_state, "videos_done", 0)
    monkeypatch.setitem(app_env.app._pipeline_state, "tracks_found", 0)
    return queue


def test_processing_queue_rows_follow_the_run(app_env, monkeypatch):
    queue = _queue(app_env, monkeypatch)
    reporter = app_env.app.PipelineReporter()
    reporter.begin_video("a", 1, 2)
    assert [q["status"] for q in queue] == ["processing", "queued"]
    reporter.video_done("a", 3, 10)
    assert queue[0] == {"name": "a.mp4", "status": "complete", "tracks": 3}
    assert queue[1]["status"] == "queued"


def test_processing_queue_row_shows_a_failed_video(app_env, monkeypatch):
    queue = _queue(app_env, monkeypatch)
    app_env.app.PipelineReporter().video_error("b", "boom")
    assert (queue[1]["status"], queue[1]["error"]) == ("failed", "boom")
    assert queue[0]["status"] == "queued"


# A mistyped Dropbox mission: a sentence on screen, never the Dropbox SDK's repr

def _dropbox_without_mission_folder(app_env, monkeypatch):
    import video_sources
    from test_video_sources import FailingDropbox, dropbox_path_error
    app_env.make_mission("dep", "M1")   # a Dropbox expedition, root /dep
    monkeypatch.setattr(video_sources, "connect_dropbox", lambda: FailingDropbox(dropbox_path_error("not_found")))


def test_picker_says_when_a_dropbox_mission_folder_is_missing(app_env, monkeypatch):
    _dropbox_without_mission_folder(app_env, monkeypatch)
    response = app_env.client.post("/api/pipeline/source-videos", json={"deployment_id": "dep", "mission_id": "M9"})
    error = response.get_json()["error"]
    assert response.status_code == 400
    assert error.startswith("No video folder found in Dropbox at /dep/M9/Video.") and "ApiError" not in error


def test_preflight_says_when_a_dropbox_mission_folder_is_missing(app_env, monkeypatch):
    _dropbox_without_mission_folder(app_env, monkeypatch)
    response = app_env.client.post("/api/pipeline/preflight", json={"deployment_id": "dep", "mission_id": "M9"})
    error = response.get_json()["error"]
    assert response.status_code == 400
    assert error.startswith("Could not list source videos: No video folder found in Dropbox at /dep/M9/Video.")
    assert "ApiError" not in error


# A fresh install: no expeditions, then the first one created by Add footage and reviewed

def test_first_expedition_from_a_fresh_install_can_be_opened_and_reviewed(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    monkeypatch.setattr(app_env.app.threading, "Thread",
                        lambda target, args, daemon: type("T", (), {"start": lambda self: None})())
    c = app_env.client
    assert c.get("/api/deployments").get_json() == [] and c.get("/api/review/missions").get_json() == []
    root = _local_videos(tmp_path, ["a.mp4"])
    assert c.post("/api/pipeline/start", json=_start_body(root, deployment_id="demo")).status_code == 200
    # The run creates the expedition but doesn't select it: the page selects it (refreshCore)
    assert [(d["deployment_id"], d["is_current"]) for d in c.get("/api/deployments").get_json()] == [("demo", False)]

    mission = app_env.root / "demo" / "M1"            # what the pipeline writes for the first video
    (mission / "M1_crops" / "a").mkdir(parents=True)
    (mission / "M1_crops" / "a" / "id0001_fish_f00010_mid.jpg").write_bytes(b"jpg")
    (mission / "M1_embeddings.json").write_text(json.dumps({"a__1": VEC_A, "a__2": VEC_A, "a__3": VEC_B}))
    (mission / "M1_manifest.json").write_text(json.dumps({"a": {"filename": "a.mp4", "status": "complete", "n_tracks": 3}}))
    assert c.post("/api/select-review-mission", json={"mission_id": "M1"}).status_code == 404   # what you saw

    assert c.post("/api/select-deployment", json={"deployment_id": "demo"}).get_json()["mission_id"] == "M1"
    assert c.post("/api/select-review-mission", json={"mission_id": "M1"}).status_code == 200
    assert [v["name"] for v in c.get("/api/videos").get_json()] == ["a"]
    state = c.post("/api/initialize", json={"seed_video": "a", "min_cluster_size": 2}).get_json()
    assert state["initialized"] and len([cid for cid in state["clusters"] if cid != "noise"]) >= 1


def test_preflight_works_before_processed_missions_exists(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    app_env.root.rmdir()
    root = _local_videos(tmp_path, ["a.mp4"])
    response = app_env.client.post("/api/pipeline/preflight", json=_start_body(root, deployment_id="demo"))
    assert response.status_code == 200
    assert any(check["id"] == "storage" for check in response.get_json()["checks"])
    assert not app_env.root.exists()   # the check creates nothing; the first expedition does


def test_start_while_running_returns_409_and_creates_no_deployment(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    root = _local_videos(tmp_path, ["a.mp4"])
    monkeypatch.setitem(app_env.app._pipeline_state, "running", True)
    resp = app_env.client.post("/api/pipeline/start", json=_start_body(root))
    assert resp.status_code == 409
    assert not (app_env.root / "newdep").exists()


def test_start_creates_deployment_only_when_starting(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    started = []
    monkeypatch.setattr(app_env.app.threading, "Thread",
                        lambda target, args, daemon: type("T", (), {"start": lambda self: started.append(args)})())
    root = _local_videos(tmp_path, ["a.mp4"])
    # validation failure: nothing created
    resp = app_env.client.post("/api/pipeline/start", json={**_start_body(root), "mission_path": "nope"})
    assert resp.status_code == 400 and not (app_env.root / "newdep").exists()
    resp = app_env.client.post("/api/pipeline/start", json=_start_body(root))
    assert resp.status_code == 200 and started
    assert (app_env.root / "newdep" / "deployment.json").exists()
    assert not (app_env.root / "newdep" / "M1").exists()   # the pipeline creates it, not the route


def test_start_rejects_stem_collisions(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    root = _local_videos(tmp_path, ["a.mp4", "a.MOV", "b.mp4"])
    resp = app_env.client.post("/api/pipeline/start", json=_start_body(root))
    assert resp.status_code == 400
    assert "a.MOV and a.mp4" in resp.get_json()["error"]
    assert not (app_env.root / "newdep").exists()


def test_start_from_is_validated_and_forwarded(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    started = []
    monkeypatch.setattr(app_env.app.threading, "Thread",
                        lambda target, args, daemon: type("T", (), {"start": lambda self: started.append(args)})())
    root = _local_videos(tmp_path, ["a.mp4", "b.MOV", "c.mp4"])

    missing = app_env.client.post("/api/pipeline/start", json={
        **_start_body(root), "start_from": "missing.mp4",
    })
    assert missing.status_code == 400
    assert "was not found" in missing.get_json()["error"]
    assert not (app_env.root / "newdep").exists()

    response = app_env.client.post("/api/pipeline/start", json={
        **_start_body(root), "start_from": "b", "end_at": "c",
    })
    assert response.status_code == 200
    assert started[0][0]["start_from"] == "b.MOV"
    assert started[0][0]["end_at"] == "c.mp4"


def test_pipeline_rejects_reversed_video_range(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    root = _local_videos(tmp_path, ["a.mp4", "b.MOV", "c.mp4"])

    response = app_env.client.post("/api/pipeline/preflight", json={
        **_start_body(root), "start_from": "c", "end_at": "a",
    })

    assert response.status_code == 400
    assert "after the selected start" in response.get_json()["error"]


# ── Proxy status per deployment ───────────────────────────────────────────────

def test_proxy_status_is_per_deployment(app_env):
    a = app_env.make_mission("depA", "M1")
    app_env.make_mission("depB", "M1")
    c = app_env.client

    app_env.select("depA", "M1")
    (a / "proxy_videos").mkdir()
    (a / "proxy_videos" / "clip_proxy.mp4").write_bytes(b"mp4")
    assert c.get("/api/video/clip/proxy-status").get_json()["status"] == "ready"
    app_env.app._proxy_status[str(a / "proxy_videos" / "clip_proxy.mp4")] = "ready"

    app_env.select("depB", "M1")
    assert c.get("/api/video/clip/proxy-status").get_json()["status"] == "missing"
    assert c.get("/api/video/clip/proxy").status_code == 404

    app_env.select("depA", "M1")
    assert c.get("/api/video/clip/proxy").status_code == 200


# ── Startup cleanup ───────────────────────────────────────────────────────────

def test_cleanup_stale_temp_files(app_env, tmp_path, monkeypatch):
    old = time.time() - 3600
    proxies = app_env.make_mission("dep", "M1") / "proxy_videos"
    proxies.mkdir()
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(app_env.app.tempfile, "gettempdir", lambda: str(tmp))

    def make(path, is_dir=False, mtime=old):
        if is_dir:
            path.mkdir()
            (path / "video.mp4").write_bytes(b"x")
            os.utime(path / "video.mp4", (mtime, mtime))
        else:
            path.write_bytes(b"x")
        os.utime(path, (mtime, mtime))
        return path

    stale = [make(proxies / "a_proxy.tmp.mp4"), make(proxies / ".a_proxy_k2j3h.mp4"),
             make(tmp / "natgeo_abc", is_dir=True), make(tmp / "natgeo_dl_x", is_dir=True),
             make(tmp / "natgeo_file.mp4")]
    keep = [make(proxies / "a_proxy.mp4"), make(proxies / "b_proxy.tmp.mp4", mtime=time.time()),
            make(tmp / "natgeo_running", is_dir=True, mtime=time.time()),
            make(tmp / "other_tool", is_dir=True)]

    monkeypatch.setitem(app_env.app._pipeline_state, "running", True)
    app_env.app._cleanup_stale_temp_files()
    assert all(p.exists() for p in stale + keep)

    monkeypatch.setitem(app_env.app._pipeline_state, "running", False)
    app_env.app._cleanup_stale_temp_files()
    assert not any(p.exists() for p in stale)
    assert all(p.exists() for p in keep)


def _initialized_mission_with_crop(app_env):
    m = app_env.make_mission("dep", "M1", embeddings={"vid__1": VEC_A, "vid__2": VEC_A, "vid__3": VEC_B})
    crop = m / "M1_crops" / "vid" / "id0001_fish_f00010_mid.jpg"
    crop.parent.mkdir()
    crop.write_bytes(b"jpg")
    app_env.select("dep", "M1")
    app_env.client.post("/api/initialize", json={"seed_video": "vid", "min_cluster_size": 2})
    return m, crop


def test_trash_delete_rejects_live_track(app_env):
    """A track that was never trashed (or was restored in another tab) must not be erased."""
    m, crop = _initialized_mission_with_crop(app_env)
    before = app_env.client.get("/api/state").get_json()
    resp = app_env.client.post("/api/trash/delete", json={"track_keys": ["vid__1"]})
    assert resp.status_code == 409
    assert "vid__1" in resp.get_json()["error"]
    assert crop.exists()
    assert "vid__1" in json.loads((m / "M1_embeddings.json").read_text())
    after = app_env.client.get("/api/state").get_json()
    assert after["track_assignments"] == before["track_assignments"]


def test_trash_delete_mixed_keys_deletes_nothing(app_env):
    m, crop = _initialized_mission_with_crop(app_env)
    app_env.client.post("/api/trash/add", json={"track_keys": ["vid__2"]})
    resp = app_env.client.post("/api/trash/delete", json={"track_keys": ["vid__2", "vid__1"]})
    assert resp.status_code == 409
    assert {"vid__1", "vid__2"} <= set(json.loads((m / "M1_embeddings.json").read_text()))
    assert "vid__2" in app_env.client.get("/api/state").get_json()["trash"]["track_keys"]


def test_trash_delete_removes_trashed_track(app_env):
    m, crop = _initialized_mission_with_crop(app_env)
    app_env.client.post("/api/trash/add", json={"track_keys": ["vid__1"]})
    resp = app_env.client.post("/api/trash/delete", json={"track_keys": ["vid__1"]})
    assert resp.status_code == 200
    assert not crop.exists()
    assert "vid__1" not in json.loads((m / "M1_embeddings.json").read_text())
    assert "vid__1" not in resp.get_json()["trash"]["track_keys"]


def test_trash_restore_brings_back_a_cluster_the_trash_emptied(app_env):
    """'Not an animal' trashes a whole cluster; Undo must bring back that same cluster."""
    _initialized_mission_with_crop(app_env)
    c = app_env.client
    state = c.get("/api/state").get_json()
    cid = state["track_assignments"]["vid__1"]
    assert cid != "noise"
    c.post("/api/rename", json={"cluster_id": cid, "name": "Munida"})
    c.post("/api/classifications", json={"action": "uncertain", "cluster_id": cid, "scope": "cluster"})
    before = c.get("/api/state").get_json()["clusters"][cid]
    keys = before["track_keys"]

    trashed = c.post("/api/trash/add", json={"track_keys": keys}).get_json()
    assert cid not in trashed["clusters"]
    saved = trashed["trash"]["metadata"]["clusters"][cid]
    assert not {"centroid", "representative", "suggestion", "track_keys"} & set(saved)

    restored = c.post("/api/trash/restore", json={"track_keys": keys}).get_json()
    after = restored["clusters"][cid]
    for field in ("id", "name", "color", "verification_status"):
        assert after[field] == before[field], field
    assert sorted(after["track_keys"]) == sorted(keys)
    assert after["centroid"] is not None
    assert "clusters" not in restored["trash"]["metadata"]

    # Deleted for good: the saved copy goes too
    c.post("/api/trash/add", json={"track_keys": keys})
    deleted = c.post("/api/trash/delete", json={"track_keys": keys}).get_json()
    assert "clusters" not in deleted["trash"]["metadata"]


def test_detections_skip_black_intro_only_for_old_frame_numbers(app_env, monkeypatch):
    """Clips the pipeline numbered from frame 0 of the file need no black-intro offset in
    the player; clips from older runs (counted from the first non-black frame) still do."""
    monkeypatch.setattr(app_env.app, "get_black_frame_offset", lambda v: 2.5)
    app_env.make_mission("dep", "M1", csv_text="new.mp4,40,1,fish,0,0,0.1,0.1,0.9\nold.mp4,4,1,fish,0,0,0.1,0.1,0.9\n",
                         manifest={"new": {"status": "complete", "frame_origin": "video_start"},
                                   "old": {"status": "complete"}})
    app_env.select("dep", "M1")
    new = app_env.client.get("/api/video/new/detections").get_json()
    old = app_env.client.get("/api/video/old/detections").get_json()
    assert new["black_duration"] == 0 and "40" in new["detections"]
    assert old["black_duration"] == 2.5


def test_pipeline_start_accepts_tator_and_checks_project_id(app_env, monkeypatch):
    started = []
    monkeypatch.setattr(app_env.app.threading, "Thread",
                        lambda target, args, daemon: type("T", (), {"start": lambda self: started.append(args)})())
    body = {"mission_id": "M1", "deployment_id": "tatordep", "source_type": "tator", "source_root": "sample"}
    resp = app_env.client.post("/api/pipeline/start", json=body)
    assert resp.status_code == 400 and "numeric project ID" in resp.get_json()["error"]
    assert not (app_env.root / "tatordep").exists()
    resp = app_env.client.post("/api/pipeline/start", json={**body, "source_root": "42"})
    assert resp.status_code == 200 and started
    dep = json.loads((app_env.root / "tatordep" / "deployment.json").read_text())
    assert dep["source"] == {"type": "tator", "root": "42"}
# ── Taxonomy correction and Species library ──────────────────────────────────

def _classification_mission(app_env):
    mission = app_env.make_mission("dep", "M1", embeddings={"clip__1": VEC_A, "clip__2": VEC_B})
    state = {
        "initialized": True, "seed_video": "clip", "cosine_threshold": .25,
        "hdbscan_params": {"min_cluster_size": 2, "min_samples": 1},
        "classifier_min_prob": None,
        "videos": {"clip": {"name": "clip", "status": "processed", "track_count": 2}},
        "clusters": {
            "noise": {"id": "noise", "name": "Unassigned", "color": "#6B7280", "track_keys": [],
                      "centroid": None, "representative": None},
            "cluster_0": {"id": "cluster_0", "name": "Cluster 0", "color": "#3B82F6",
                          "track_keys": ["clip__1", "clip__2"], "centroid": VEC_A,
                          "representative": "clip__1",
                          "suggestion": {"label": "Heterocarpus", "level": "genus", "prob": .82,
                                         "family": "Pandalidae"}},
        },
        "track_assignments": {"clip__1": "cluster_0", "clip__2": "cluster_0"},
        "current_video": "clip", "trash": {"track_keys": [], "metadata": {}},
    }
    (mission / "state.json").write_text(json.dumps(state))
    app_env.select("dep", "M1")
    return mission


def test_manual_correction_persists_but_is_excluded_from_training(app_env):
    mission = _classification_mission(app_env)
    response = app_env.client.post("/api/classifications", json={
        "action": "correct", "cluster_id": "cluster_0",
        "taxonomy": {"scientificName": "Pandalidae sp. A", "taxonRank": "Morphospecies",
                     "family": "Pandalidae"},
        "notes": "Rostrum unclear", "tentative": False, "scope": "cluster",
    })
    assert response.status_code == 200
    cluster = json.loads((mission / "state.json").read_text())["clusters"]["cluster_0"]
    assert cluster["taxonomy"]["scientificName"] == "Pandalidae sp. A"
    assert cluster["verification_status"] == "awaiting_verification"
    assert cluster["train_excluded"] is True and cluster["training_eligible"] is False
    assert cluster["original_prediction"]["label"] == "Heterocarpus"
    library = app_env.client.get("/api/species").get_json()["species"]
    assert library[0]["name"] == "Pandalidae sp. A"


def test_worms_recognized_correction_is_training_eligible(app_env):
    _classification_mission(app_env)
    response = app_env.client.post("/api/classifications", json={
        "action": "correct", "cluster_id": "cluster_0", "scope": "cluster",
        "taxonomy": {"scientificName": "Heterocarpus ensifer", "taxonRank": "Species",
                     "aphiaId": 107576, "family": "Pandalidae", "genus": "Heterocarpus",
                     "species": "Heterocarpus ensifer"},
    })
    cluster = response.get_json()["state"]["clusters"]["cluster_0"]
    assert cluster["verification_status"] == "verified"
    assert cluster["training_eligible"] is True
    assert "train_excluded" not in cluster


def test_selected_track_correction_splits_cluster(app_env):
    _classification_mission(app_env)
    response = app_env.client.post("/api/classifications", json={
        "action": "correct", "cluster_id": "cluster_0", "scope": "selected_tracks",
        "track_keys": ["clip__2"],
        "taxonomy": {"scientificName": "Pandalidae", "taxonRank": "Family", "aphiaId": 106789},
    })
    data = response.get_json()
    assert data["cluster_id"] != "cluster_0"
    assert data["state"]["clusters"]["cluster_0"]["track_keys"] == ["clip__1"]
    assert data["state"]["clusters"][data["cluster_id"]]["track_keys"] == ["clip__2"]


def test_standalone_species_deduplicates_by_aphia_id(app_env):
    _classification_mission(app_env)
    body = {"taxonomy": {"scientificName": "Heterocarpus ensifer", "taxonRank": "Species",
                         "aphiaId": 107576}}
    assert app_env.client.post("/api/species", json=body).status_code == 201
    assert app_env.client.post("/api/species", json=body).status_code == 409


def _fake_tator(monkeypatch, media, sections=()):
    import video_sources
    from test_tator_source import FakeTatorApi
    api = FakeTatorApi(media, sections)
    monkeypatch.setattr(video_sources, "connect_tator", lambda: api)
    return api


def test_source_videos_lists_a_tator_project_and_its_sections(app_env, monkeypatch):
    from types import SimpleNamespace as NS
    from test_tator_source import _video
    _fake_tator(monkeypatch, [_video(2, "b.mp4", section=10), _video(1, "a.mp4", section=11)],
                sections=[NS(id=10, name="Dive 1"), NS(id=11, name="Dive 2")])
    body = {"deployment_id": "newdep", "source_type": "tator", "source_root": "284"}

    response = app_env.client.post("/api/pipeline/source-videos", json=body)   # no Mission ID needed
    data = response.get_json()
    assert response.status_code == 200
    assert data["videos"] == ["a.mp4", "b.mp4"]
    assert data["sections"] == [{"id": 10, "name": "Dive 1"}, {"id": 11, "name": "Dive 2"}]
    assert data["done"] == []

    one = app_env.client.post("/api/pipeline/source-videos", json={**body, "mission_path": "Dive 1"})
    assert one.get_json()["videos"] == ["b.mp4"]
    unknown = app_env.client.post("/api/pipeline/source-videos", json={**body, "mission_path": "Dive 9"})
    assert unknown.status_code == 400 and "No section named" in unknown.get_json()["error"]


def test_source_videos_marks_what_the_mission_already_finished(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    root = _local_videos(tmp_path, ["a.mp4", "b.MOV"])
    app_env.make_mission("dep", "M1", source={"type": "local", "root": str(root)},
                         manifest={"b": {"filename": "b.MOV", "status": "complete", "n_tracks": 2}})

    data = app_env.client.post("/api/pipeline/source-videos", json={"deployment_id": "dep", "mission_id": "M1"}).get_json()
    assert data["videos"] == ["a.mp4", "b.MOV"] and data["done"] == ["b.MOV"]
    # Without a Mission ID: the expedition's source, nothing marked done
    data = app_env.client.post("/api/pipeline/source-videos", json={
        "deployment_id": "dep", "source_type": "local", "source_root": str(root), "mission_path": "M1/Video"}).get_json()
    assert data["videos"] == ["a.mp4", "b.MOV"] and data["done"] == []


def test_preflight_queues_only_the_selected_videos(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    root = _local_videos(tmp_path, ["a.mp4", "b.MOV", "c.mp4", "d.mp4"])
    mission = app_env.make_mission("dep", "M1", source={"type": "local", "root": str(root)})
    (mission / "M1_manifest.json").write_text(json.dumps({
        "c": {"filename": "c.mp4", "status": "complete", "n_tracks": 1},
    }))
    body = {**_start_body(root, deployment_id="dep"), "selected_videos": ["d.mp4", "b", "c.mp4"]}

    plan = app_env.client.post("/api/pipeline/preflight", json=body).get_json()
    assert (plan["video_count"], plan["selected_count"], plan["queued_count"], plan["skipped_count"]) == (4, 3, 2, 1)
    assert [item["name"] for item in plan["queue"]] == ["b.MOV", "c.mp4", "d.mp4"]

    missing = app_env.client.post("/api/pipeline/preflight", json={**body, "selected_videos": ["a.mp4", "z.mp4"]})
    assert missing.status_code == 400 and "was not found" in missing.get_json()["error"]


def test_start_passes_the_selected_videos_on_by_exact_name(app_env, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_VIDEO_ROOT", raising=False)
    started = []
    monkeypatch.setattr(app_env.app.threading, "Thread",
                        lambda target, args, daemon: type("T", (), {"start": lambda self: started.append(args)})())
    root = _local_videos(tmp_path, ["a.mp4", "b.MOV", "c.mp4"])

    empty = app_env.client.post("/api/pipeline/start", json={**_start_body(root), "selected_videos": []})
    assert empty.status_code == 400 and "at least one video" in empty.get_json()["error"]
    assert not started

    resp = app_env.client.post("/api/pipeline/start", json={**_start_body(root), "selected_videos": ["c", "B.mov"]})
    assert resp.status_code == 200
    assert started[0][0]["selected_videos"] == ["b.MOV", "c.mp4"]


def test_seed_checkpoints_copies_only_what_is_missing(app_env, tmp_path):
    bundled, target = tmp_path / "bundled", tmp_path / "checkpoints"
    (bundled / "labeled_crops").mkdir(parents=True)
    (bundled / "cluster_classifier.json").write_text("bundled model")
    (bundled / "labeled_crops" / "image_labels.csv").write_text("bundled labels")
    (target / "labeled_crops").mkdir(parents=True)
    (target / "labeled_crops" / "image_labels.csv").write_text("my labels")   # already there: kept

    copied = app_env.app.seed_checkpoints(bundled, target)

    assert copied == ["cluster_classifier.json"]
    assert (target / "cluster_classifier.json").read_text() == "bundled model"
    assert (target / "labeled_crops" / "image_labels.csv").read_text() == "my labels"
    assert app_env.app.seed_checkpoints(bundled, target) == []                 # nothing left to copy
    assert app_env.app.seed_checkpoints(tmp_path / "missing", target) == []   # no bundle (not Docker)
