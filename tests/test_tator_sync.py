import json
import uuid

import pytest

import tator_sync

from tator_sync import TatorConfig, TatorRestClient, TatorSyncError, preview_mission, transfer_mission


class FakeResponse:
    ok = True
    content = b"[]"

    def json(self):
        return []


class RecordingSession:
    def __init__(self):
        self.headers = {}
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return FakeResponse()


def test_configuration_lists_do_not_send_pagination_parameters():
    session = RecordingSession()
    client = TatorRestClient(TatorConfig("https://cloud.tator.io", "secret", 42), session=session)

    client.list_versions()
    client.list_localization_types()
    client.list_state_types()

    assert [call[2]["params"] for call in session.calls] == [None, None, None]


class FakeTator:
    def __init__(self, media=True):
        self.config = TatorConfig("https://cloud.tator.io", "secret", 42)
        self.media = {"clip.mp4": {"id": 7, "name": "clip.mp4", "type": 3}} if media else {}
        self.localization_types = []
        self.state_types = []
        self.versions = []
        self.localizations = []
        self.states = []
        self.created_localization_specs = []
        self.created_state_specs = []

    def get_project(self):
        return {"id": 42, "name": "Marine Survey"}

    def find_media(self, names):
        return next((self.media[name] for name in names if name in self.media), None)

    def list_localization_types(self):
        return self.localization_types

    def create_localization_type(self, spec):
        self.localization_types.append({"id": 11, **spec})
        return {"id": 11}

    def list_state_types(self):
        return self.state_types

    def create_state_type(self, spec):
        self.state_types.append({"id": 12, **spec})
        return {"id": 12}

    def list_versions(self):
        return self.versions

    def create_version(self, spec):
        self.versions.append({"id": 13, **spec})
        return {"id": 13}

    def list_localizations(self, *, media_id, type_id, version_id):
        return [x for x in self.localizations if x["media"] == media_id and x["type"] == type_id and x["version"] == version_id]

    def create_localizations(self, specs):
        self.created_localization_specs.extend(specs)
        ids = []
        for spec in specs:
            object_id = 100 + len(self.localizations)
            ids.append(object_id)
            self.localizations.append({
                "id": object_id, "media": spec["media_id"], "type": spec["type"],
                "version": spec["version"], "elemental_id": spec["elemental_id"],
            })
        return ids

    def list_states(self, *, media_id, type_id, version_id):
        return [x for x in self.states if media_id in x["media"] and x["type"] == type_id and x["version"] == version_id]

    def create_states(self, specs):
        self.created_state_specs.extend(specs)
        ids = []
        for spec in specs:
            object_id = 200 + len(self.states)
            ids.append(object_id)
            self.states.append({
                "id": object_id, "media": spec["media_ids"], "type": spec["type"],
                "version": spec["version"], "elemental_id": spec["elemental_id"],
                "localizations": list(spec["localization_ids"]),
            })
        return ids

    def update_state(self, state_id, body):
        state = next(item for item in self.states if item["id"] == state_id)
        state["localizations"].extend(body.get("localization_ids_add", []))


def make_mission(tmp_path):
    mission = tmp_path / "M1"
    mission.mkdir()
    (mission / "M1_manifest.json").write_text(json.dumps({
        "clip": {"filename": "clip.mp4", "status": "complete"},
    }))
    (mission / "M1_detections.csv").write_text(
        "media_id,frame,track_id,class,x,y,width,height,confidence\n"
        "clip.mp4,10,1,fish,0.10,0.20,0.30,0.40,0.90\n"
        "clip.mp4,11,1,fish,0.11,0.21,0.30,0.40,0.80\n"
    )
    (mission / "state.json").write_text(json.dumps({
        "initialized": True,
        "track_assignments": {"clip__1": "cluster_1"},
        "clusters": {
            "cluster_1": {
                "id": "cluster_1", "name": "Aetobatus narinari",
                "label_source": "human_correction", "verification_status": "verified",
                "taxonomy": {
                    "scientificName": "Aetobatus narinari", "taxonRank": "Species",
                    "family": "Aetobatidae", "genus": "Aetobatus",
                    "species": "Aetobatus narinari", "aphiaId": 217425,
                },
            },
        },
    }))
    return mission


def _mission_with_skippable_tracks(tmp_path):
    """Track 1 is reviewed, 2 was deleted in Review, 3 is in no cluster, 4 is in an unreviewed cluster."""
    mission = make_mission(tmp_path)
    with (mission / "M1_detections.csv").open("a") as handle:
        handle.write("clip.mp4,12,2,fish,0.1,0.2,0.3,0.4,0.9\n"
                     "clip.mp4,13,3,fish,0.1,0.2,0.3,0.4,0.9\n"
                     "clip.mp4,14,4,fish,0.1,0.2,0.3,0.4,0.9\n")
    state = json.loads((mission / "state.json").read_text())
    state["track_assignments"]["clip__4"] = "cluster_2"
    state["clusters"]["cluster_2"] = {"id": "cluster_2", "name": "Cluster 2", "taxonomy": {}}
    state["trash"] = {"track_keys": ["clip__2"], "metadata": {}}
    (mission / "state.json").write_text(json.dumps(state))
    return mission


def test_transfer_leaves_out_trashed_and_unclustered_tracks(tmp_path):
    mission = _mission_with_skippable_tracks(tmp_path)
    client = FakeTator()

    result = transfer_mission(mission, "dep", "M1", client)

    assert sorted(spec["attributes"]["Track ID"] for spec in client.created_state_specs) == ["1", "4"]
    assert {box["attributes"]["Track ID"] for box in client.created_localization_specs} == {"1", "4"}
    assert result["skipped_tracks"] == {"trashed": 1, "noise": 1, "not_reviewed": 1}
    assert result["reviewed_only"] is False


def test_reviewed_only_export_keeps_reviewed_clusters_in_its_own_version(tmp_path):
    mission = _mission_with_skippable_tracks(tmp_path)
    client = FakeTator()

    preview = preview_mission(mission, "dep", "M1", client, reviewed_only=True)
    assert preview["track_count"] == 1 and preview["detection_count"] == 2
    assert preview["skipped_tracks"]["not_reviewed"] == 1

    reviewed = transfer_mission(mission, "dep", "M1", client, reviewed_only=True)
    assert [spec["attributes"]["Track ID"] for spec in client.created_state_specs] == ["1"]
    transfer_mission(mission, "dep", "M1", client)
    assert len(client.versions) == 2   # the full export didn't reuse the reviewed-only version
    assert client.versions[0]["elemental_id"] != client.versions[1]["elemental_id"]


def test_reviewed_only_with_nothing_reviewed_explains_what_to_do(tmp_path):
    mission = _mission_with_skippable_tracks(tmp_path)
    state = json.loads((mission / "state.json").read_text())
    state["clusters"]["cluster_1"].pop("verification_status")
    (mission / "state.json").write_text(json.dumps(state))

    with pytest.raises(TatorSyncError, match="no reviewed clusters"):
        transfer_mission(mission, "dep", "M1", FakeTator(), reviewed_only=True)

def test_transfer_reports_progress_per_step_and_on_a_repeat(tmp_path):
    mission = make_mission(tmp_path)
    client = FakeTator()
    events = []

    transfer_mission(mission, "dep", "M1", client, on_progress=events.append)

    assert events[0] == {"step": "preparing", "done": 0, "total": 0}
    boxes = [e for e in events if e["step"] == "boxes"]
    tracks = [e for e in events if e["step"] == "tracks"]
    assert boxes[-1] == {"step": "boxes", "done": 2, "total": 2}
    assert tracks[-1] == {"step": "tracks", "done": 1, "total": 1}
    assert all(0 <= e["done"] <= e["total"] for e in boxes + tracks)
    assert events.index(boxes[-1]) < events.index(tracks[0])

    repeat = []   # nothing new to upload: everything counts as done straight away
    transfer_mission(mission, "dep", "M1", client, on_progress=repeat.append)
    assert repeat[-1] == {"step": "tracks", "done": 1, "total": 1}
    assert {"step": "boxes", "done": 2, "total": 2} in repeat

def test_transfer_creates_boxes_track_types_and_version(tmp_path):
    mission = make_mission(tmp_path)
    client = FakeTator()

    result = transfer_mission(mission, "dep", "M1", client)

    assert result["detection_count"] == 2
    assert result["track_count"] == 1
    assert result["created_localizations"] == 2
    assert result["created_tracks"] == 1
    assert client.localization_types[0]["dtype"] == "box"
    assert client.state_types[0]["association"] == "Localization"
    assert "default_localization" not in client.state_types[0]   # Tator can reject it on create
    assert uuid.UUID(client.versions[0]["elemental_id"])   # Tator requires UUIDs

    box = client.created_localization_specs[0]
    assert (box["frame"], box["x"], box["y"], box["width"], box["height"]) == (10, .1, .2, .3, .4)
    assert box["attributes"]["Scientific Name"] == "Aetobatus narinari"
    assert box["elemental_id"] == tator_sync.elemental_id("natgeo:dep:M1:clip:track:1:frame:10")
    assert uuid.UUID(box["elemental_id"]) and uuid.UUID(client.states[0]["elemental_id"])

    track = client.created_state_specs[0]
    assert track["attributes"]["Scientific Name"] == "Aetobatus narinari"
    assert track["attributes"]["WoRMS AphiaID"] == "217425"
    assert "Scientific Name" not in track and "Scientific Name" not in box   # Tator ignores top-level keys
    assert track["attributes"]["Detection Count"] == 2
    assert track["localization_ids"] == [100, 101]


def test_unchanged_transfer_is_idempotent(tmp_path):
    mission = make_mission(tmp_path)
    client = FakeTator()
    first = transfer_mission(mission, "dep", "M1", client)
    second = transfer_mission(mission, "dep", "M1", client)

    assert first["version_id"] == second["version_id"]
    assert second["already_present"]
    assert len(client.versions) == 1
    assert len(client.localizations) == 2
    assert len(client.states) == 1


def test_changed_labels_create_new_version_with_same_elemental_ids(tmp_path):
    mission = make_mission(tmp_path)
    client = FakeTator()
    transfer_mission(mission, "dep", "M1", client)
    state = json.loads((mission / "state.json").read_text())
    state["clusters"]["cluster_1"]["taxonomy"]["scientificName"] = "Aetobatus ocellatus"
    (mission / "state.json").write_text(json.dumps(state))

    # Fake the next server-generated version ID.
    original = client.create_version
    client.create_version = lambda spec: (client.versions.append({"id": 14, **spec}) or {"id": 14})
    result = transfer_mission(mission, "dep", "M1", client)

    assert result["version_id"] == 14
    assert len(client.versions) == 2
    assert client.localizations[0]["elemental_id"] == client.localizations[2]["elemental_id"]
    assert original  # keep the bound method referenced for clarity in failure output


def test_review_cursor_changes_do_not_create_new_tator_version(tmp_path):
    mission = make_mission(tmp_path)
    client = FakeTator()
    first = transfer_mission(mission, "dep", "M1", client)
    state = json.loads((mission / "state.json").read_text())
    state["current_video"] = "clip"
    state["videos"] = {"clip": {"status": "approved"}}
    (mission / "state.json").write_text(json.dumps(state))

    second = transfer_mission(mission, "dep", "M1", client)

    assert second["version_id"] == first["version_id"]
    assert len(client.versions) == 1


def test_rerun_preserves_researcher_edited_track_membership(tmp_path):
    mission = make_mission(tmp_path)
    client = FakeTator()
    transfer_mission(mission, "dep", "M1", client)
    client.states[0]["localizations"] = [100]

    result = transfer_mission(mission, "dep", "M1", client)

    assert result["preserved_track_conflicts"] == 1
    assert client.states[0]["localizations"] == [100]


def test_preview_describes_schema_mapping_without_writes(tmp_path):
    mission = make_mission(tmp_path)
    client = FakeTator()

    preview = preview_mission(mission, "dep", "M1", client)

    assert preview["ok"]
    assert preview["project_name"] == "Marine Survey"
    assert (preview["detection_count"], preview["track_count"], preview["cluster_count"]) == (2, 1, 1)
    assert preview["species_labels"] == ["Aetobatus narinari"]
    assert preview["localization_type"]["action"] == "create"
    assert preview["track_type"]["action"] == "create"
    assert preview["version"]["action"] == "create"
    assert [row["source"] for row in preview["mapping"]] == [
        "Detections", "Tracks", "Clusters", "Species labels",
    ]
    assert not client.localization_types and not client.state_types and not client.versions


def test_transfer_reports_missing_tator_media(tmp_path):
    mission = make_mission(tmp_path)
    with pytest.raises(TatorSyncError, match="not found in the Tator project: clip"):
        transfer_mission(mission, "dep", "M1", FakeTator(media=False))


def test_config_never_requires_type_ids(monkeypatch):
    monkeypatch.setenv("TATOR_TOKEN", "secret")
    monkeypatch.setenv("TATOR_PROJECT_ID", "42")
    config = TatorConfig.from_env()
    assert config.host == "https://cloud.tator.io"
    assert config.localization_type_id is None
