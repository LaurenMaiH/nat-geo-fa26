import json

import numpy as np

from classifier_training import export_linear, fit
from test_classifier import _vec, bundle_path  # noqa: F401  (fixture)
from test_feedback import app_fb  # noqa: F401  (fixture)


def _labels(c):
    return {(r["mission"], r["cluster_id"]): r for r in c.get("/api/labels").get_json()["labels"]}


# ── Warm start ────────────────────────────────────────────────────────────────

def test_warm_start_matches_a_fresh_fit_with_a_new_class():
    rng = np.random.default_rng(0)
    X = np.array([_vec(a, rng, 0.3) for a in [0, 1, 2, 3] for _ in range(30)])
    y = np.repeat(["a", "b", "c", "d"], 30)
    prev = export_linear(fit(X[y != "d"], y[y != "d"]))         # the previous version didn't know "d"
    warm, cold = fit(X, y, init=prev), fit(X, y)
    assert warm.warm_started and not cold.warm_started
    assert np.abs(warm.predict_proba(X) - cold.predict_proba(X)).max() < 0.02


# ── Versions ──────────────────────────────────────────────────────────────────

def test_each_label_change_makes_a_new_version_built_on_the_last(app_fb, bundle_path):
    c, r = app_fb.client, app_fb.app._retrainer
    base = bundle_path.read_bytes()
    c.post("/api/rename", json={"cluster_id": app_fb.big, "name": "Munida"})
    assert r.run_once() == 2
    state = c.get("/api/state").get_json()
    other = next(cid for cid, cl in state["clusters"].items() if cid not in ("noise", app_fb.big))
    c.post("/api/rename", json={"cluster_id": other, "name": "Centrophorus"})
    assert r.run_once() == 3

    v = c.get("/api/classifier/versions").get_json()
    assert v["current"] == 3
    assert [(e["version"], e["parent"]) for e in v["versions"]] == [(3, 2), (2, 1), (1, None)]
    assert v["versions"][0]["n_labels"] == 2 and "Centrophorus" in v["versions"][0]["reason"]
    assert bundle_path.read_bytes() == base                      # v1 is the untouched base file
    assert r.run_once() is None                                  # same labels: no new version

    c.post("/api/classifier/reset")
    assert c.get("/api/classifier/status").get_json()["version"] == 1
    assert (app_fb.models / "v0003.json").exists()               # versions are kept


# ── Undo ──────────────────────────────────────────────────────────────────────

def test_undo_before_the_retrain_makes_no_new_version(app_fb):
    c = app_fb.client
    state = c.post("/api/rename", json={"cluster_id": app_fb.big, "name": "Munida", "via": "accept"}).get_json()
    change = state["_label_change"]
    assert change["action"] == "confirm" and change["to"] == "Munida"
    assert "_label_change" not in json.loads(
        (app_fb.root / "dep" / "M1" / "state.json").read_text())   # toast info isn't saved

    assert c.post("/api/labels/undo", json={"history_id": change["history_id"]}).status_code == 200
    assert c.get("/api/state").get_json()["clusters"][app_fb.big]["name"].startswith("Cluster ")
    assert not app_fb.fb_path.exists()
    assert app_fb.app._retrainer.run_once() is None             # nothing to learn: still v1


def test_undo_after_a_retrain_removes_the_label_from_the_model(app_fb):
    c, r = app_fb.client, app_fb.app._retrainer
    hid = c.post("/api/rename", json={"cluster_id": app_fb.big, "name": "Munida"}).get_json()["_label_change"]["history_id"]
    assert r.run_once() == 2
    c.post("/api/labels/undo", json={"history_id": hid})
    assert r.run_once() == 1                                     # no labels left: the original model again
    assert c.post("/api/labels/undo", json={"history_id": hid}).status_code == 409   # already undone


def test_undo_is_refused_after_a_later_rename(app_fb):
    c = app_fb.client
    hid = c.post("/api/rename", json={"cluster_id": app_fb.big, "name": "Munida"}).get_json()["_label_change"]["history_id"]
    c.post("/api/rename", json={"cluster_id": app_fb.big, "name": "Munididae"})
    res = c.post("/api/labels/undo", json={"history_id": hid})
    assert res.status_code == 409 and "Munididae" in res.get_json()["error"]


def test_renames_that_dont_change_the_label_are_not_logged(app_fb):
    c = app_fb.client
    assert c.post("/api/rename", json={"cluster_id": app_fb.big, "name": "Cluster 99"}).get_json()["_label_change"] is None
    assert c.get("/api/labels/history").get_json() == []


# ── The Labels tab ────────────────────────────────────────────────────────────

def test_labels_list_and_edits_in_a_mission_that_isnt_open(app_fb):
    c, env = app_fb.client, app_fb
    rng = np.random.default_rng(9)
    env.make_mission("dep", "M2", embeddings={f"v2__{i}": _vec(6, rng) for i in range(1, 9)})
    env.select("dep", "M2")
    s2 = c.post("/api/initialize", json={"seed_video": "v2"}).get_json()
    m2 = next(cid for cid in s2["clusters"] if cid != "noise")
    c.post("/api/rename", json={"cluster_id": m2, "name": "Shadows"})
    env.select("dep", "M1")
    c.post("/api/rename", json={"cluster_id": app_fb.big, "name": "Munida"})
    app_fb.app._retrainer.run_once()

    rows = _labels(c)
    assert rows[("M1", app_fb.big)]["status"] == "confirmed"
    assert rows[("M1", app_fb.big)]["taxon"]["family"] == "Munididae" and rows[("M1", app_fb.big)]["in_model"]
    assert len(rows[("M1", app_fb.big)]["examples"]) == 20
    assert rows[("M2", m2)]["status"] == "not_taxon" and not rows[("M2", m2)]["is_open_mission"]

    # rename M2's cluster from the Labels tab (M1 stays open), then remove it from training, then undo that
    res = c.post("/api/labels/rename", json={"deployment": "dep", "mission": "M2", "cluster_id": m2, "name": "Munida"})
    assert res.get_json()["_label_change"]["action"] == "rename" and not res.get_json()["open_mission_changed"]
    assert (app_fb.fb_path.parent / "dep__M2.json").exists()
    res = c.post("/api/labels/exclude", json={"deployment": "dep", "mission": "M2", "cluster_id": m2, "excluded": True})
    assert _labels(c)[("M2", m2)]["status"] == "excluded"
    m2_file = app_fb.fb_path.parent / "dep__M2.json"
    assert not m2_file.exists() or m2 not in json.loads(m2_file.read_text())["clusters"]
    c.post("/api/labels/undo", json={"history_id": res.get_json()["_label_change"]["history_id"]})
    assert _labels(c)[("M2", m2)]["status"] == "confirmed"

    history = c.get("/api/labels/history").get_json()
    assert [h["action"] for h in history if h["action"] != "version"][:3] == ["undo", "exclude", "rename"]
    excl = next(h for h in history if h["action"] == "exclude")
    assert excl["undone"] and not excl["undoable"]


def test_crops_from_other_missions_reject_unsafe_ids(app_fb):
    assert app_fb.client.get("/api/crop/v1/1?deployment=dep&mission=../M1").status_code == 404
    assert app_fb.client.get("/api/crop/v1/1?deployment=dep&mission=M1").status_code == 404   # no crop files here


# ── Review actions in the workspace UI (/api/classifications) ─────────────────

MUNIDA = {"scientificName": "Munida", "taxonRank": "Genus", "aphiaId": 106835, "family": "Munididae", "genus": "Munida"}


def _classify(c, cid, action, **kw):
    return c.post("/api/classifications", json={"action": action, "cluster_id": cid, "scope": "cluster", **kw})


def test_confirm_looks_the_name_up_in_worms_and_trains(app_fb, monkeypatch):
    looked_up = []
    monkeypatch.setattr(app_fb.app, "_worms_exact", lambda name: looked_up.append(name) or dict(MUNIDA))
    r = _classify(app_fb.client, app_fb.big, "confirm").get_json()
    cl = r["state"]["clusters"][app_fb.big]
    assert looked_up and r["note"] is None
    assert (cl["name"], cl["verification_status"], cl["taxonomy"]["aphiaId"]) == ("Munida", "verified", 106835)
    assert not cl.get("train_excluded") and r["_label_change"]["trains"]
    assert app_fb.big in json.loads(app_fb.fb_path.read_text())["clusters"]


def test_confirm_of_a_name_worms_doesnt_know_is_saved_but_not_trained(app_fb, monkeypatch):
    monkeypatch.setattr(app_fb.app, "_worms_exact", lambda name: None)
    r = _classify(app_fb.client, app_fb.big, "confirm", taxonomy={"scientificName": "Shrimp"}).get_json()
    assert "isn't in WoRMS" in r["note"] and not r["_label_change"]["trains"]
    assert r["state"]["clusters"][app_fb.big]["verification_status"] == "awaiting_verification"
    assert _labels(app_fb.client)[("M1", app_fb.big)]["status"] == "awaiting"

    def offline(name):
        raise ConnectionError("no internet")
    monkeypatch.setattr(app_fb.app, "_worms_exact", offline)
    r = _classify(app_fb.client, app_fb.big, "confirm", taxonomy={"scientificName": "Munida"}).get_json()
    assert "couldn't be reached" in r["note"]


# ── Confirm never overwrites what a reviewer already named ───────────────────

def _worms_knows_only_munida(monkeypatch, app):
    asked = []
    monkeypatch.setattr(app, "_worms_exact", lambda name: asked.append(name) or (dict(MUNIDA) if name == "Munida" else None))
    return asked


def _no_confident_guess(c):
    """Every suggestion becomes "unknown", as when no guess reaches the classifier's threshold."""
    state = c.post("/api/suggestions/refresh", json={"min_prob": 1.0}).get_json()
    assert {cl["suggestion"]["label"] for cid, cl in state["clusters"].items() if cid != "noise"} == {"unknown"}


def test_confirm_keeps_a_reviewers_name_when_the_model_has_no_guess(app_fb, monkeypatch):
    c = app_fb.client
    _classify(c, app_fb.big, "correct", taxonomy=dict(MUNIDA))
    _no_confident_guess(c)
    asked = _worms_knows_only_munida(monkeypatch, app_fb.app)
    cl = _classify(c, app_fb.big, "confirm").get_json()["state"]["clusters"][app_fb.big]
    assert (cl["name"], cl["taxonomy"]["scientificName"], cl["verification_status"]) == ("Munida", "Munida", "verified")
    assert not cl.get("train_excluded") and asked == []


def test_confirm_keeps_a_reviewers_name_over_a_confident_suggestion(app_fb, monkeypatch):
    c = app_fb.client
    assert c.get("/api/state").get_json()["clusters"][app_fb.big]["suggestion"]["label"] == "Pandalidae"
    _classify(c, app_fb.big, "correct", taxonomy=dict(MUNIDA))
    asked = _worms_knows_only_munida(monkeypatch, app_fb.app)
    cl = _classify(c, app_fb.big, "confirm").get_json()["state"]["clusters"][app_fb.big]
    assert (cl["name"], cl["taxonomy"]["aphiaId"]) == ("Munida", 106835) and asked == []


def test_confirm_keeps_notes_and_a_tentative_id(app_fb, monkeypatch):
    c = app_fb.client
    _classify(c, app_fb.big, "correct", taxonomy={"scientificName": "Pandalidae sp. A", "taxonRank": "Morphospecies"},
              notes="Rostrum unclear", tentative=True)
    asked = _worms_knows_only_munida(monkeypatch, app_fb.app)
    r = _classify(c, app_fb.big, "confirm").get_json()
    cl = r["state"]["clusters"][app_fb.big]
    assert (cl["name"], cl["research_notes"], cl["tentative_id"]) == ("Pandalidae sp. A", "Rostrum unclear", True)
    assert cl["train_excluded"] and not cl["training_eligible"] and asked == []
    assert "tentative" in r["note"]


def test_confirm_keeps_an_unverified_name_exactly_as_typed(app_fb, monkeypatch):
    c = app_fb.client
    _classify(c, app_fb.big, "correct", taxonomy={"scientificName": "Pandalidae sp. A", "taxonRank": "Morphospecies"})
    asked = _worms_knows_only_munida(monkeypatch, app_fb.app)
    r = _classify(c, app_fb.big, "confirm").get_json()
    cl = r["state"]["clusters"][app_fb.big]
    assert (cl["name"], cl["verification_status"]) == ("Pandalidae sp. A", "awaiting_verification")
    assert "Kept" in r["note"] and asked == []


def test_confirm_uses_a_typed_cluster_name_when_the_model_has_no_guess(app_fb, monkeypatch):
    c = app_fb.client
    c.post("/api/rename", json={"cluster_id": app_fb.big, "name": "Munida"})
    _no_confident_guess(c)
    _worms_knows_only_munida(monkeypatch, app_fb.app)
    cl = _classify(c, app_fb.big, "confirm").get_json()["state"]["clusters"][app_fb.big]
    assert (cl["name"], cl["verification_status"]) == ("Munida", "verified")


def test_confirm_of_an_unnamed_cluster_with_no_guess_changes_nothing(app_fb, monkeypatch):
    c = app_fb.client
    _no_confident_guess(c)
    asked = _worms_knows_only_munida(monkeypatch, app_fb.app)
    before = c.get("/api/state").get_json()["clusters"][app_fb.big]
    r = _classify(c, app_fb.big, "confirm")
    assert r.status_code == 400 and "name this cluster" in r.get_json()["error"]
    assert c.get("/api/state").get_json()["clusters"][app_fb.big] == before and asked == []


def test_confirming_selected_tracks_keeps_the_clusters_name(app_fb, monkeypatch):
    c = app_fb.client
    _classify(c, app_fb.big, "correct", taxonomy=dict(MUNIDA))
    _worms_knows_only_munida(monkeypatch, app_fb.app)
    keys = c.get("/api/state").get_json()["clusters"][app_fb.big]["track_keys"][:5]
    r = _classify(c, app_fb.big, "confirm", scope="selected_tracks", track_keys=keys).get_json()
    new = r["state"]["clusters"][r["cluster_id"]]
    assert r["cluster_id"] != app_fb.big
    assert (new["name"], new["verification_status"]) == ("Munida", "verified")


def test_confirming_a_suggestion_worms_doesnt_know_stores_one_family(app_fb, monkeypatch):
    monkeypatch.setattr(app_fb.app, "_worms_exact", lambda name: None)
    cl = _classify(app_fb.client, app_fb.big, "confirm").get_json()["state"]["clusters"][app_fb.big]
    assert (cl["name"], cl["taxonomy"]["family"]) == ("Pandalidae", "Pandalidae")


def test_undo_restores_everything_a_classification_changed(app_fb, monkeypatch):
    monkeypatch.setattr(app_fb.app, "_worms_exact", lambda name: dict(MUNIDA))
    c = app_fb.client
    hid = _classify(c, app_fb.big, "confirm").get_json()["_label_change"]["history_id"]
    assert c.post("/api/labels/undo", json={"history_id": hid}).status_code == 200
    cl = c.get("/api/state").get_json()["clusters"][app_fb.big]
    assert cl["name"].startswith("Cluster ")
    assert not any(cl.get(k) for k in ("taxonomy", "verification_status", "label_source", "training_eligible"))
    assert not app_fb.fb_path.exists()

    # uncertain, then undo
    hid = _classify(c, app_fb.big, "uncertain").get_json()["_label_change"]["history_id"]
    c.post("/api/labels/undo", json={"history_id": hid})
    assert c.get("/api/state").get_json()["clusters"][app_fb.big].get("verification_status") is None


def test_undo_is_refused_after_the_label_changed_again(app_fb, monkeypatch):
    monkeypatch.setattr(app_fb.app, "_worms_exact", lambda name: dict(MUNIDA))
    c = app_fb.client
    hid = _classify(c, app_fb.big, "confirm").get_json()["_label_change"]["history_id"]
    _classify(c, app_fb.big, "uncertain")
    res = c.post("/api/labels/undo", json={"history_id": hid})
    assert res.status_code == 409 and "changed again" in res.get_json()["error"]


def test_undoing_a_selected_tracks_correction_keeps_the_split(app_fb):
    c = app_fb.client
    keys = c.get("/api/state").get_json()["clusters"][app_fb.big]["track_keys"][:5]
    r = c.post("/api/classifications", json={"action": "correct", "cluster_id": app_fb.big, "track_keys": keys,
                                             "scope": "selected_tracks", "taxonomy": dict(MUNIDA)}).get_json()
    new = r["cluster_id"]
    assert new != app_fb.big and r["state"]["clusters"][new]["name"] == "Munida"
    c.post("/api/labels/undo", json={"history_id": r["_label_change"]["history_id"]})
    cl = c.get("/api/state").get_json()["clusters"][new]
    assert cl["name"].startswith("Cluster ") and sorted(cl["track_keys"]) == sorted(keys)


def test_classifications_can_edit_a_mission_that_isnt_open(app_fb):
    env, c = app_fb, app_fb.client
    rng = np.random.default_rng(4)
    env.make_mission("dep", "M2", embeddings={f"v2__{i}": _vec(6, rng) for i in range(1, 9)})
    env.select("dep", "M2")
    m2 = next(cid for cid in c.post("/api/initialize", json={"seed_video": "v2"}).get_json()["clusters"] if cid != "noise")
    env.select("dep", "M1")
    r = c.post("/api/classifications", json={"action": "correct", "cluster_id": m2, "deployment": "dep",
                                             "mission": "M2", "taxonomy": dict(MUNIDA)}).get_json()
    assert not r["open_mission_changed"]
    saved = json.loads((env.root / "dep" / "M2" / "state.json").read_text())["clusters"][m2]
    assert saved["name"] == "Munida" and saved["verification_status"] == "verified"
    assert not c.get("/api/state").get_json()["clusters"].get(m2, {}).get("name") == "Munida"


def test_timeline_groups_changes_by_version_and_revert_undoes_one(app_fb, monkeypatch):
    monkeypatch.setattr(app_fb.app, "_worms_exact", lambda name: dict(MUNIDA))
    c, r = app_fb.client, app_fb.app._retrainer
    _classify(c, app_fb.big, "confirm")
    assert r.run_once() == 2
    other = next(cid for cid in c.get("/api/state").get_json()["clusters"] if cid not in ("noise", app_fb.big))
    _classify(c, other, "correct", taxonomy=dict(MUNIDA, scientificName="Munididae", taxonRank="Family", aphiaId=106835 + 1, genus=None))
    t = c.get("/api/training/timeline").get_json()
    assert len(t["pending"]) == 1 and [g["version"] for g in t["versions"]] == [2]
    assert r.run_once() == 3
    t = c.get("/api/training/timeline").get_json()
    assert t["pending"] == [] and [g["version"] for g in t["versions"]] == [3, 2]
    assert "Munididae" in t["versions"][0]["items"][0]["text"] and t["versions"][0]["revertable"]

    res = c.post("/api/training/revert", json={"version_event_id": t["versions"][0]["id"]}).get_json()
    assert len(res["reverted"]) == 1 and res["skipped"] == []
    assert c.get("/api/state").get_json()["clusters"][other]["name"].startswith("Cluster ")
    assert r.run_once() == 4

    # v2's change was edited again since: revert skips it and says why
    _classify(c, app_fb.big, "uncertain")
    v2 = next(g for g in c.get("/api/training/timeline").get_json()["versions"] if g["version"] == 2)
    res = c.post("/api/training/revert", json={"version_event_id": v2["id"]}).get_json()
    assert res["reverted"] == [] and "changed again" in res["skipped"][0]["reason"]
