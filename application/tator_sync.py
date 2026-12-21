"""Transfer completed NatGeo detections and labels into a Tator project.

The exporter deliberately creates one immutable Tator Version per unique set of
pipeline outputs. Re-running an unchanged export fills in anything missing but
never overwrites marks made by a researcher in Tator. When the local outputs
change, a new Version is created with the same elemental IDs, so Tator can
relate the variants while preserving the earlier result.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Iterable
import csv
import json
import os
import uuid

import requests


LOCALIZATION_TYPE_NAME = "NatGeo Organism Detection"
TRACK_TYPE_NAME = "NatGeo Organism Track"
PAGE_SIZE = 5000
CREATE_CHUNK_SIZE = 500


class TatorSyncError(RuntimeError):
    """A configuration, validation, or Tator API error safe to show in the UI."""


@dataclass(frozen=True)
class TatorConfig:
    host: str
    token: str
    project_id: int
    media_type_id: int | None = None
    localization_type_id: int | None = None
    track_state_type_id: int | None = None
    base_version_id: int | None = None

    @classmethod
    def from_env(cls) -> "TatorConfig":
        missing = [name for name in ("TATOR_TOKEN", "TATOR_PROJECT_ID") if not os.environ.get(name)]
        if missing:
            raise TatorSyncError(f"Tator is not configured. Set {', '.join(missing)} in .env.")

        def optional_int(name: str) -> int | None:
            value = os.environ.get(name)
            if not value:
                return None
            try:
                return int(value)
            except ValueError as exc:
                raise TatorSyncError(f"{name} must be an integer.") from exc

        try:
            project_id = int(os.environ["TATOR_PROJECT_ID"])
        except ValueError as exc:
            raise TatorSyncError("TATOR_PROJECT_ID must be an integer.") from exc
        return cls(
            host=os.environ.get("TATOR_HOST", "https://cloud.tator.io").rstrip("/"),
            token=os.environ["TATOR_TOKEN"],
            project_id=project_id,
            media_type_id=optional_int("TATOR_MEDIA_TYPE_ID"),
            localization_type_id=optional_int("TATOR_LOCALIZATION_TYPE_ID"),
            track_state_type_id=optional_int("TATOR_TRACK_STATE_TYPE_ID"),
            base_version_id=optional_int("TATOR_BASE_VERSION_ID"),
        )


class TatorRestClient:
    """Small REST client covering only the Tator endpoints used by this exporter."""

    def __init__(self, config: TatorConfig, session: requests.Session | None = None):
        self.config = config
        self.session = session or requests.Session()
        self.session.headers.update({
            "Authorization": f"Token {config.token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        })
        self._media_by_casefolded_name: dict[str, list[dict[str, Any]]] | None = None

    def _request(self, method: str, path: str, *, params=None, json_body=None):
        try:
            response = self.session.request(
                method, f"{self.config.host}{path}", params=params, json=json_body, timeout=60,
            )
        except requests.RequestException as exc:
            raise TatorSyncError(f"Could not reach Tator: {exc}") from exc
        if not response.ok:
            detail = response.text.strip()
            try:
                payload = response.json()
                detail = payload.get("detail") or payload.get("message") or payload.get("error") or detail
            except ValueError:
                pass
            raise TatorSyncError(f"Tator API {method} {path} failed ({response.status_code}): {detail}")
        if not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise TatorSyncError(f"Tator returned invalid JSON for {method} {path}.") from exc

    def _list(self, path: str, **params) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        start = 0
        while True:
            page = self._request("GET", path, params={**params, "start": start, "stop": start + PAGE_SIZE})
            if not isinstance(page, list):
                raise TatorSyncError(f"Tator returned an unexpected list response for {path}.")
            results.extend(page)
            if len(page) < PAGE_SIZE:
                return results
            start += PAGE_SIZE

    def _list_all(self, path: str, **params) -> list[dict[str, Any]]:
        """Fetch configuration collections whose Tator endpoints do not paginate."""
        result = self._request("GET", path, params=params or None)
        if not isinstance(result, list):
            raise TatorSyncError(f"Tator returned an unexpected list response for {path}.")
        return result

    def find_media(self, names: Iterable[str]) -> dict[str, Any] | None:
        unique_names = list(dict.fromkeys(n for n in names if n))
        for name in unique_names:
            matches = self._list(f"/rest/Medias/{self.config.project_id}", name=name)
            exact = [item for item in matches if item.get("name") == name]
            if len(exact) > 1:
                raise TatorSyncError(f"Tator has more than one media item named {name!r}; media names must be unique.")
            if exact:
                return exact[0]
        # Mission exports and Tator uploads sometimes normalize only the extension
        # or camera marker (C019 vs c019). Tator's `name` filter is case-sensitive,
        # so make one cached project-wide pass before declaring the media missing.
        if self._media_by_casefolded_name is None:
            self._media_by_casefolded_name = {}
            for item in self._list(f"/rest/Medias/{self.config.project_id}"):
                self._media_by_casefolded_name.setdefault((item.get("name") or "").casefold(), []).append(item)
        for name in unique_names:
            matches = self._media_by_casefolded_name.get(name.casefold(), [])
            if len(matches) > 1:
                raise TatorSyncError(
                    f"Tator has more than one case-insensitive media match for {name!r}; media names must be unique."
                )
            if matches:
                return matches[0]
        return None

    def list_versions(self) -> list[dict[str, Any]]:
        return self._list_all(f"/rest/Versions/{self.config.project_id}")

    def get_project(self) -> dict[str, Any]:
        project = self._request("GET", f"/rest/Project/{self.config.project_id}")
        if not isinstance(project, dict):
            raise TatorSyncError("Tator returned an unexpected project response.")
        return project

    def create_version(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/rest/Versions/{self.config.project_id}", json_body=spec)

    def list_localization_types(self) -> list[dict[str, Any]]:
        return self._list_all(f"/rest/LocalizationTypes/{self.config.project_id}")

    def create_localization_type(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/rest/LocalizationTypes/{self.config.project_id}", json_body=spec)

    def list_state_types(self) -> list[dict[str, Any]]:
        return self._list_all(f"/rest/StateTypes/{self.config.project_id}")

    def create_state_type(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", f"/rest/StateTypes/{self.config.project_id}", json_body=spec)

    def list_localizations(self, *, media_id: int, type_id: int, version_id: int) -> list[dict[str, Any]]:
        return self._list(
            f"/rest/Localizations/{self.config.project_id}", media_id=media_id,
            type=type_id, version=version_id, merge=0, show_deleted=1,
        )

    def create_localizations(self, specs: list[dict[str, Any]]) -> list[int]:
        return self._create_chunks(f"/rest/Localizations/{self.config.project_id}", specs)

    def list_states(self, *, media_id: int, type_id: int, version_id: int) -> list[dict[str, Any]]:
        return self._list(
            f"/rest/States/{self.config.project_id}", media_id=media_id,
            type=type_id, version=version_id, merge=0, show_deleted=1,
        )

    def create_states(self, specs: list[dict[str, Any]]) -> list[int]:
        return self._create_chunks(f"/rest/States/{self.config.project_id}", specs)

    def update_state(self, state_id: int, body: dict[str, Any]):
        self._request("PATCH", f"/rest/State/{state_id}", json_body=body)

    def _create_chunks(self, path: str, specs: list[dict[str, Any]]) -> list[int]:
        ids: list[int] = []
        for offset in range(0, len(specs), CREATE_CHUNK_SIZE):
            response = self._request("POST", path, json_body=specs[offset:offset + CREATE_CHUNK_SIZE])
            chunk_ids = response.get("id", []) if isinstance(response, dict) else []
            if isinstance(chunk_ids, int):
                chunk_ids = [chunk_ids]
            if len(chunk_ids) != len(specs[offset:offset + CREATE_CHUNK_SIZE]):
                raise TatorSyncError(f"Tator created an unexpected number of objects at {path}.")
            ids.extend(int(value) for value in chunk_ids)
        return ids


LOCALIZATION_ATTRIBUTES = [
    ("Track ID", "string"), ("Detector Class", "string"),
    ("Detection Confidence", "float"), ("Cluster ID", "string"),
    ("Scientific Name", "string"), ("Label Source", "string"),
    ("Verification Status", "string"), ("Deployment ID", "string"),
    ("Mission ID", "string"),
]
TRACK_ATTRIBUTES = [
    ("Track ID", "string"), ("Cluster ID", "string"),
    ("Scientific Name", "string"), ("Taxon Rank", "string"),
    ("WoRMS AphiaID", "string"), ("Family", "string"),
    ("Genus", "string"), ("Species", "string"),
    ("Label Source", "string"), ("Verification Status", "string"),
    ("Detection Count", "int"), ("Mean Confidence", "float"),
    ("Deployment ID", "string"), ("Mission ID", "string"),
]


def _attribute_types(definitions: list[tuple[str, str]]) -> list[dict[str, Any]]:
    return [{"name": name, "dtype": dtype, "order": order} for order, (name, dtype) in enumerate(definitions)]


def _response_id(response: dict[str, Any], what: str) -> int:
    value = response.get("id") if isinstance(response, dict) else None
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        raise TatorSyncError(f"Tator did not return an ID after creating {what}.")
    return int(value)


def _attribute_names(type_spec: dict[str, Any]) -> set[str]:
    return {item.get("name") for item in type_spec.get("attribute_types", []) if item.get("name")}


def _validate_annotation_type(
    type_spec: dict[str, Any], *, media_type_id: int, kind: str,
    required_attributes: list[tuple[str, str]],
):
    media_types = {int(value) for value in type_spec.get("media_types") or []}
    if media_types and media_type_id not in media_types:
        raise TatorSyncError(
            f"Existing Tator {kind} type {type_spec.get('name')!r} is not enabled for media type {media_type_id}."
        )
    missing = {name for name, _ in required_attributes} - _attribute_names(type_spec)
    if missing:
        raise TatorSyncError(
            f"Existing Tator {kind} type {type_spec.get('name')!r} is missing attributes: "
            + ", ".join(sorted(missing))
            + ". Configure explicit TATOR_*_TYPE_ID values or update the type in Tator."
        )


def ensure_annotation_types(client: TatorRestClient, media_type_id: int) -> tuple[int, int]:
    config = client.config
    localization_type_id = config.localization_type_id
    if localization_type_id is not None:
        matches = [t for t in client.list_localization_types() if int(t.get("id", -1)) == localization_type_id]
        if not matches:
            raise TatorSyncError(f"TATOR_LOCALIZATION_TYPE_ID {localization_type_id} was not found in this project.")
        if str(matches[0].get("dtype", "")).casefold() != "box":
            raise TatorSyncError(f"TATOR_LOCALIZATION_TYPE_ID {localization_type_id} is not a box type.")
        _validate_annotation_type(
            matches[0], media_type_id=media_type_id, kind="localization",
            required_attributes=LOCALIZATION_ATTRIBUTES,
        )
    else:
        matches = [t for t in client.list_localization_types() if t.get("name") == LOCALIZATION_TYPE_NAME]
        if matches:
            if len(matches) > 1:
                raise TatorSyncError(f"Tator contains more than one localization type named {LOCALIZATION_TYPE_NAME!r}.")
            if str(matches[0].get("dtype", "")).casefold() != "box":
                raise TatorSyncError(f"Existing Tator type {LOCALIZATION_TYPE_NAME!r} is not a box localization type.")
            _validate_annotation_type(
                matches[0], media_type_id=media_type_id, kind="localization",
                required_attributes=LOCALIZATION_ATTRIBUTES,
            )
            localization_type_id = int(matches[0]["id"])
        else:
            localization_type_id = _response_id(client.create_localization_type({
                "name": LOCALIZATION_TYPE_NAME,
                "description": "Bounding boxes exported from the National Geographic marine species pipeline.",
                "dtype": "box", "media_types": [media_type_id], "visible": True,
                "drawable": True, "attribute_types": _attribute_types(LOCALIZATION_ATTRIBUTES),
            }), "localization type")

    track_type_id = config.track_state_type_id
    if track_type_id is not None:
        matches = [t for t in client.list_state_types() if int(t.get("id", -1)) == track_type_id]
        if not matches:
            raise TatorSyncError(f"TATOR_TRACK_STATE_TYPE_ID {track_type_id} was not found in this project.")
        if str(matches[0].get("association", "")).casefold() != "localization":
            raise TatorSyncError(f"TATOR_TRACK_STATE_TYPE_ID {track_type_id} is not localization-associated.")
        _validate_annotation_type(
            matches[0], media_type_id=media_type_id, kind="state",
            required_attributes=TRACK_ATTRIBUTES,
        )
    else:
        matches = [t for t in client.list_state_types() if t.get("name") == TRACK_TYPE_NAME]
        if matches:
            if len(matches) > 1:
                raise TatorSyncError(f"Tator contains more than one state type named {TRACK_TYPE_NAME!r}.")
            if str(matches[0].get("association", "")).casefold() != "localization":
                raise TatorSyncError(f"Existing Tator type {TRACK_TYPE_NAME!r} is not localization-associated.")
            _validate_annotation_type(
                matches[0], media_type_id=media_type_id, kind="state",
                required_attributes=TRACK_ATTRIBUTES,
            )
            track_type_id = int(matches[0]["id"])
        else:
            track_type_id = _response_id(client.create_state_type({
                "name": TRACK_TYPE_NAME,
                "description": "Tracked organisms with cluster and expert species labels from the NatGeo pipeline.",
                # No "default_localization": some Tator versions reject it on create ("must be a
                # LocalizationType instance"), and each track links its own boxes anyway
                "association": "Localization", "media_types": [media_type_id], "visible": True,
                "attribute_types": _attribute_types(TRACK_ATTRIBUTES),
            }), "track state type")
    return localization_type_id, track_type_id


def _load_manifest_names(mission_dir: Path, mission_id: str) -> dict[str, list[str]]:
    path = mission_dir / f"{mission_id}_manifest.json"
    if not path.exists():
        return {}
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    result: dict[str, list[str]] = {}
    for key, entry in manifest.items():
        if not isinstance(entry, dict):
            continue
        filename = entry.get("filename") or Path(entry.get("path", "")).name
        stem = Path(filename).stem if filename else Path(key).stem
        result.setdefault(stem, []).extend([filename, key])
    return result


def _source_fingerprint(csv_path: Path, state: dict[str, Any], reviewed_only: bool = False) -> str:
    """Hash only fields exported to Tator, not UI navigation/review cursor state."""
    digest = sha256()
    # 2: attributes nested, as Tator requires. 3: trashed and unclustered tracks left out.
    digest.update(b"export-format:3")
    if reviewed_only:   # a different set of tracks, so its own version
        digest.update(b"reviewed-only")
    digest.update(json.dumps(sorted((state.get("trash") or {}).get("track_keys") or [])).encode())
    digest.update(csv_path.name.encode())
    digest.update(csv_path.read_bytes())
    assignments = state.get("track_assignments") or {}
    referenced_clusters = sorted(set(assignments.values()))
    clusters = state.get("clusters") or {}
    export_state = {
        "track_assignments": assignments,
        "clusters": {
            cluster_id: {
                key: clusters.get(cluster_id, {}).get(key)
                for key in ("name", "name_via", "label_source", "verification_status", "taxonomy", "suggestion")
            }
            for cluster_id in referenced_clusters
        },
    }
    digest.update(json.dumps(export_state, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()[:16]


def _clean_box(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _label_for_track(state: dict[str, Any], track_key: str) -> dict[str, Any]:
    cluster_id = state.get("track_assignments", {}).get(track_key, "noise")
    cluster = state.get("clusters", {}).get(cluster_id, {})
    taxonomy = cluster.get("taxonomy") or {}
    suggestion = cluster.get("suggestion") or {}
    name = taxonomy.get("scientificName")
    source = cluster.get("label_source") or cluster.get("name_via") or ""
    if not name and source in ("rename", "accept", "human", "human_correction"):
        name = cluster.get("name")
    if not name and suggestion.get("label"):
        name, source = suggestion["label"], "model_suggestion"
    return {
        "cluster_id": cluster_id,
        "scientific_name": name or "",
        "label_source": source,
        "verification_status": cluster.get("verification_status") or "not_reviewed",
        "taxonomy": taxonomy,
    }


def _skip_reason(state: dict[str, Any], track_key: str, trashed: set[str]) -> str | None:
    """Why a track is left out of the export: deleted in Review, or in no cluster."""
    if track_key in trashed:
        return "trashed"
    cluster_id = (state.get("track_assignments") or {}).get(track_key)
    if not cluster_id or cluster_id == "noise" or cluster_id not in (state.get("clusters") or {}):
        return "noise"
    return None


def _read_detections(
    csv_path: Path, state: dict[str, Any], deployment_id: str, mission_id: str,
    reviewed_only: bool = False, skipped: dict[str, set[str]] | None = None,
):
    """Detections to export. skipped, if given, collects left-out track keys by reason:
    trashed, noise and not_reviewed (the last counted even when they're exported)."""
    skipped = skipped if skipped is not None else {}
    for reason in ("trashed", "noise", "not_reviewed"):
        skipped.setdefault(reason, set())
    trashed = set((state.get("trash") or {}).get("track_keys") or [])
    detections: list[dict[str, Any]] = []
    per_track: dict[str, list[dict[str, Any]]] = {}
    ordinals: dict[tuple[str, str, int], int] = {}
    with csv_path.open(newline="") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            try:
                raw_media = row["media_id"]
                video = Path(raw_media).stem
                frame = int(row["frame"])
                track_id = str(int(row["track_id"]))
                x, y = _clean_box(row["x"]), _clean_box(row["y"])
                width, height = _clean_box(row["width"]), _clean_box(row["height"])
                confidence = float(row["confidence"])
            except (KeyError, TypeError, ValueError) as exc:
                raise TatorSyncError(f"Invalid detection row {line_number} in {csv_path.name}.") from exc
            if frame < 0 or width <= 0 or height <= 0:
                continue
            width, height = min(width, 1.0 - x), min(height, 1.0 - y)
            if width <= 0 or height <= 0:
                continue
            track_key = f"{video}__{track_id}"
            reason = _skip_reason(state, track_key, trashed)
            if reason:
                skipped[reason].add(track_key)
                continue
            cluster = state["clusters"][state["track_assignments"][track_key]]
            if not cluster.get("verification_status"):
                skipped["not_reviewed"].add(track_key)
                if reviewed_only:
                    continue
            label = _label_for_track(state, track_key)
            ordinal_key = (video, track_id, frame)
            ordinal = ordinals.get(ordinal_key, 0)
            ordinals[ordinal_key] = ordinal + 1
            suffix = f":{ordinal}" if ordinal else ""
            item = {
                "video": video, "raw_media": raw_media, "frame": frame, "track_id": track_id,
                "track_key": track_key, "elemental_id": elemental_id(
                    f"natgeo:{deployment_id}:{mission_id}:{video}:track:{track_id}:frame:{frame}{suffix}"),
                "x": x, "y": y, "width": width, "height": height,
                "confidence": confidence, "detector_class": row.get("class") or "", **label,
            }
            detections.append(item)
            per_track.setdefault(track_key, []).append(item)
    return detections, per_track


# Tator requires elemental IDs to be UUIDs. Each one is derived from a readable key (name-based
# UUID5), so the same detection, track or version always gets the same ID across exports.
_ELEMENTAL_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "natgeo-pipeline")


def elemental_id(key: str) -> str:
    return str(uuid.uuid5(_ELEMENTAL_NAMESPACE, key))


def _version(client: TatorRestClient, deployment_id: str, mission_id: str, fingerprint: str) -> int:
    elemental_id_ = elemental_id(f"natgeo-pipeline:{deployment_id}:{mission_id}:{fingerprint}")
    versions = client.list_versions()
    existing = next((v for v in versions if v.get("elemental_id") == elemental_id_), None)
    if existing:
        return int(existing["id"])
    bases = [client.config.base_version_id] if client.config.base_version_id is not None else []
    response = client.create_version({
        "name": f"NatGeo {mission_id} {fingerprint[:8]}", "elemental_id": elemental_id_,
        "description": f"Automated detections, tracks, clusters, and classifications for {deployment_id}/{mission_id}.",
        "bases": bases, "show_empty": False,
    })
    return _response_id(response, "version")


def _mission_export_data(mission_dir: Path, deployment_id: str, mission_id: str, reviewed_only: bool = False):
    csv_path = next(mission_dir.glob("*_detections.csv"), None)
    state_path = mission_dir / "state.json"
    if csv_path is None or not csv_path.exists():
        raise TatorSyncError(f"No detections CSV exists for mission {mission_id}.")
    if not state_path.exists():
        raise TatorSyncError(f"Mission {mission_id} has no review state; initialize clustering before transfer.")
    try:
        state = json.loads(state_path.read_text())
    except (OSError, ValueError) as exc:
        raise TatorSyncError(f"Mission {mission_id} has an unreadable review state.") from exc
    if not state.get("initialized"):
        raise TatorSyncError(f"Mission {mission_id} has not been clustered and labeled yet.")
    skipped: dict[str, set[str]] = {}
    detections, per_track = _read_detections(
        csv_path, state, deployment_id, mission_id, reviewed_only=reviewed_only, skipped=skipped,
    )
    if not detections and reviewed_only and skipped["not_reviewed"]:
        raise TatorSyncError(
            f"Mission {mission_id} has no reviewed clusters yet. Confirm, reject or mark clusters "
            "uncertain in Review, or untick Only reviewed clusters."
        )
    if not detections:
        raise TatorSyncError(f"Mission {mission_id} contains no valid detections to transfer.")
    counts = {reason: len(keys) for reason, keys in skipped.items()}
    return csv_path, state, detections, per_track, counts


def _match_media(
    client: TatorRestClient, mission_dir: Path, mission_id: str,
    detections: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    manifest_names = _load_manifest_names(mission_dir, mission_id)
    media_by_video: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for video in sorted({item["video"] for item in detections}):
        raw_names = [item["raw_media"] for item in detections if item["video"] == video]
        candidates = [*manifest_names.get(video, []), *raw_names, video]
        media = client.find_media(candidates)
        if media is None:
            missing.append(video)
        else:
            media_by_video[video] = media
    return media_by_video, missing


def _media_type_id(client: TatorRestClient, media_by_video: dict[str, dict[str, Any]]) -> int:
    media_type_ids = {int(media["type"]) for media in media_by_video.values()}
    configured = client.config.media_type_id
    if configured is not None and media_type_ids != {configured}:
        raise TatorSyncError("Matched Tator media do not use TATOR_MEDIA_TYPE_ID.")
    if len(media_type_ids) != 1:
        raise TatorSyncError("Matched videos span multiple Tator media types; transfer one media type at a time.")
    return configured or next(iter(media_type_ids))


def preview_mission(
    mission_dir: Path, deployment_id: str, mission_id: str,
    client: TatorRestClient | None = None, reviewed_only: bool = False,
) -> dict[str, Any]:
    """Read-only export plan used by the UI before publishing anything."""
    client = client or TatorRestClient(TatorConfig.from_env())
    project = client.get_project()
    csv_path, state, detections, per_track, skipped = _mission_export_data(
        mission_dir, deployment_id, mission_id, reviewed_only,
    )
    media_by_video, missing = _match_media(client, mission_dir, mission_id, detections)
    fingerprint = _source_fingerprint(csv_path, state, reviewed_only)
    versions = client.list_versions()
    version_elemental = elemental_id(f"natgeo-pipeline:{deployment_id}:{mission_id}:{fingerprint}")
    existing_version = next((item for item in versions if item.get("elemental_id") == version_elemental), None)
    localization_types = client.list_localization_types()
    state_types = client.list_state_types()
    loc_match = next((item for item in localization_types if item.get("id") == client.config.localization_type_id), None) \
        if client.config.localization_type_id is not None else next(
            (item for item in localization_types if item.get("name") == LOCALIZATION_TYPE_NAME), None,
        )
    track_match = next((item for item in state_types if item.get("id") == client.config.track_state_type_id), None) \
        if client.config.track_state_type_id is not None else next(
            (item for item in state_types if item.get("name") == TRACK_TYPE_NAME), None,
        )
    if client.config.localization_type_id is not None and loc_match is None:
        raise TatorSyncError(
            f"TATOR_LOCALIZATION_TYPE_ID {client.config.localization_type_id} was not found in this project."
        )
    if client.config.track_state_type_id is not None and track_match is None:
        raise TatorSyncError(
            f"TATOR_TRACK_STATE_TYPE_ID {client.config.track_state_type_id} was not found in this project."
        )
    media_type_id = None
    if media_by_video and not missing:
        media_type_id = _media_type_id(client, media_by_video)
        if loc_match:
            if str(loc_match.get("dtype", "")).casefold() != "box":
                raise TatorSyncError("Configured Tator localization type is not a box type.")
            _validate_annotation_type(
                loc_match, media_type_id=media_type_id, kind="localization",
                required_attributes=LOCALIZATION_ATTRIBUTES,
            )
        if track_match:
            if str(track_match.get("association", "")).casefold() != "localization":
                raise TatorSyncError("Configured Tator track type is not localization-associated.")
            _validate_annotation_type(
                track_match, media_type_id=media_type_id, kind="state",
                required_attributes=TRACK_ATTRIBUTES,
            )
    cluster_ids = {item["cluster_id"] for item in detections if item["cluster_id"] != "noise"}
    species = {item["scientific_name"] for item in detections if item["scientific_name"]}
    labeled_tracks = sum(1 for items in per_track.values() if items[0]["scientific_name"])
    return {
        "ok": not missing,
        "project_id": client.config.project_id,
        "project_name": project.get("name") or f"Project {client.config.project_id}",
        "deployment_id": deployment_id,
        "mission_id": mission_id,
        "fingerprint": fingerprint,
        "media_count": len(media_by_video),
        "media_total": len(media_by_video) + len(missing),
        "matched_media": [
            {"video": video, "media_id": int(media["id"]), "name": media.get("name") or video}
            for video, media in sorted(media_by_video.items())
        ],
        "missing_media": missing,
        "detection_count": len(detections),
        "track_count": len(per_track),
        "reviewed_only": reviewed_only,
        "skipped_tracks": skipped,
        "cluster_count": len(cluster_ids),
        "species_count": len(species),
        "species_labels": sorted(species),
        "labeled_track_count": labeled_tracks,
        "media_type_id": media_type_id,
        "localization_type": {
            "id": int(loc_match["id"]) if loc_match else None,
            "name": loc_match.get("name") if loc_match else LOCALIZATION_TYPE_NAME,
            "action": "reuse" if loc_match else "create",
        },
        "track_type": {
            "id": int(track_match["id"]) if track_match else None,
            "name": track_match.get("name") if track_match else TRACK_TYPE_NAME,
            "action": "reuse" if track_match else "create",
        },
        "version": {
            "id": int(existing_version["id"]) if existing_version else None,
            "name": existing_version.get("name") if existing_version else f"NatGeo {mission_id} {fingerprint[:8]}",
            "action": "reuse" if existing_version else "create",
            "elemental_id": version_elemental,
        },
        "mapping": [
            {"source": "Detections", "target": "Box localizations", "detail": "frame + normalized x/y/width/height"},
            {"source": "Tracks", "target": "Localization-associated states", "detail": "localization IDs grouped by track"},
            {"source": "Clusters", "target": "Cluster ID attributes", "detail": "stored on boxes and tracks"},
            {"source": "Species labels", "target": "Taxonomy attributes", "detail": "scientific name, rank, WoRMS and verification"},
        ],
    }


def transfer_mission(
    mission_dir: Path, deployment_id: str, mission_id: str,
    client: TatorRestClient | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    reviewed_only: bool = False,
) -> dict[str, Any]:
    """Transfer one completed mission and return a serializable summary.

    on_progress, if given, receives {"step": "preparing" | "boxes" | "tracks", "done", "total"}
    after each upload batch, so a caller can show how far the export has got.
    """
    client = client or TatorRestClient(TatorConfig.from_env())

    def report(step: str, done: int = 0, total: int = 0):
        if on_progress:
            on_progress({"step": step, "done": done, "total": total})

    def create_in_batches(create, specs, step, done, total):
        ids = []
        for offset in range(0, len(specs), CREATE_CHUNK_SIZE):
            ids.extend(create(specs[offset:offset + CREATE_CHUNK_SIZE]))
            report(step, done + len(ids), total)
        return ids

    report("preparing")
    csv_path, state, detections, per_track, skipped = _mission_export_data(
        mission_dir, deployment_id, mission_id, reviewed_only,
    )
    media_by_video, missing = _match_media(client, mission_dir, mission_id, detections)
    if missing:
        raise TatorSyncError(
            "These processed videos were not found in the Tator project: " + ", ".join(missing[:20])
            + (f" (and {len(missing) - 20} more)" if len(missing) > 20 else "")
        )

    media_type_id = _media_type_id(client, media_by_video)
    localization_type_id, track_type_id = ensure_annotation_types(client, media_type_id)
    fingerprint = _source_fingerprint(csv_path, state, reviewed_only)
    version_id = _version(client, deployment_id, mission_id, fingerprint)

    loc_ids_by_elemental: dict[str, int] = {}
    boxes_done = 0
    report("boxes", 0, len(detections))
    created_localizations = 0
    preserved_localizations = 0
    preserved_deleted = 0
    for video, media in media_by_video.items():
        existing = client.list_localizations(
            media_id=int(media["id"]), type_id=localization_type_id, version_id=version_id,
        )
        existing_by_elemental = {item["elemental_id"]: item for item in existing if item.get("elemental_id")}
        loc_ids_by_elemental.update({key: int(item["id"]) for key, item in existing_by_elemental.items()})
        relevant_existing = [item for item in detections if item["video"] == video and item["elemental_id"] in existing_by_elemental]
        preserved_localizations += len(relevant_existing)
        preserved_deleted += sum(
            1 for item in relevant_existing
            if existing_by_elemental[item["elemental_id"]].get("variant_deleted")
        )
        pending_items = [d for d in detections if d["video"] == video and d["elemental_id"] not in loc_ids_by_elemental]
        boxes_done += sum(1 for d in detections if d["video"] == video) - len(pending_items)
        report("boxes", boxes_done, len(detections))
        specs = []
        for item in pending_items:
            specs.append({
                "media_id": int(media["id"]), "type": localization_type_id, "version": version_id,
                "elemental_id": item["elemental_id"], "frame": item["frame"],
                "x": item["x"], "y": item["y"], "width": item["width"], "height": item["height"],
                # Tator stores only what's inside "attributes"; top-level keys are ignored.
                "attributes": {
                    "Track ID": item["track_id"], "Detector Class": item["detector_class"],
                    "Detection Confidence": item["confidence"], "Cluster ID": item["cluster_id"],
                    "Scientific Name": item["scientific_name"], "Label Source": item["label_source"],
                    "Verification Status": item["verification_status"],
                    "Deployment ID": deployment_id, "Mission ID": mission_id,
                },
            })
        new_ids = create_in_batches(client.create_localizations, specs, "boxes", boxes_done, len(detections))
        boxes_done += len(new_ids)
        for item, localization_id in zip(pending_items, new_ids):
            loc_ids_by_elemental[item["elemental_id"]] = localization_id
        created_localizations += len(new_ids)

    created_states = 0
    tracks_done = 0
    report("tracks", 0, len(per_track))
    preserved_tracks = 0
    preserved_track_conflicts = 0
    for video, media in media_by_video.items():
        existing_states = client.list_states(
            media_id=int(media["id"]), type_id=track_type_id, version_id=version_id,
        )
        state_by_elemental = {item["elemental_id"]: item for item in existing_states if item.get("elemental_id")}
        new_specs = []
        for track_key, items in sorted(per_track.items()):
            if items[0]["video"] != video:
                continue
            track_id = items[0]["track_id"]
            track_elemental = elemental_id(f"natgeo:{deployment_id}:{mission_id}:{video}:track:{track_id}")
            localization_ids = [loc_ids_by_elemental[item["elemental_id"]] for item in items]
            existing = state_by_elemental.get(track_elemental)
            if existing:
                missing_ids = sorted(set(localization_ids) - set(existing.get("localizations") or []))
                if missing_ids:
                    # Never PATCH a researcher-edited Tator track. A PATCH creates a
                    # new mark on the same version and could undo an intentional edit.
                    preserved_track_conflicts += 1
                preserved_tracks += 1
                continue
            label = items[0]
            taxonomy = label["taxonomy"]
            new_specs.append({
                "type": track_type_id, "version": version_id, "elemental_id": track_elemental,
                "media_ids": [int(media["id"])], "localization_ids": localization_ids,
                "attributes": {
                    "Track ID": track_id, "Cluster ID": label["cluster_id"],
                    "Scientific Name": label["scientific_name"],
                    "Taxon Rank": taxonomy.get("taxonRank") or "",
                    "WoRMS AphiaID": str(taxonomy.get("aphiaId") or ""),
                    "Family": taxonomy.get("family") or "", "Genus": taxonomy.get("genus") or "",
                    "Species": taxonomy.get("species") or "", "Label Source": label["label_source"],
                    "Verification Status": label["verification_status"], "Detection Count": len(items),
                    "Mean Confidence": sum(item["confidence"] for item in items) / len(items),
                    "Deployment ID": deployment_id, "Mission ID": mission_id,
                },
            })
        tracks_done += sum(1 for items in per_track.values() if items[0]["video"] == video) - len(new_specs)
        created = len(create_in_batches(client.create_states, new_specs, "tracks", tracks_done, len(per_track)))
        created_states += created
        tracks_done += created
        report("tracks", tracks_done, len(per_track))

    return {
        "ok": True, "deployment_id": deployment_id, "mission_id": mission_id,
        "project_id": client.config.project_id, "version_id": version_id,
        "localization_type_id": localization_type_id, "track_state_type_id": track_type_id,
        "media_count": len(media_by_video), "detection_count": len(detections),
        "track_count": len(per_track), "created_localizations": created_localizations,
        "reviewed_only": reviewed_only, "skipped_tracks": skipped,
        "cluster_count": len({item["cluster_id"] for item in detections if item["cluster_id"] != "noise"}),
        "species_count": len({item["scientific_name"] for item in detections if item["scientific_name"]}),
        "created_tracks": created_states,
        "preserved_localizations": preserved_localizations,
        "preserved_tracks": preserved_tracks,
        "preserved_deleted": preserved_deleted,
        "preserved_track_conflicts": preserved_track_conflicts,
        "already_present": created_localizations == 0 and created_states == 0,
    }
