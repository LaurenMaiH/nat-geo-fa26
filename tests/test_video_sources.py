import pytest
from dropbox.exceptions import ApiError
from dropbox.files import DownloadError, ListFolderError, LookupError as DropboxLookupError

from video_sources import (
    DropboxSource, Video, check_stem_collisions, completed_videos, has_completion_records, is_complete,
    resolve_local_root, stem_collisions, video_stem,
)


@pytest.mark.parametrize("name, stem", [
    ("PLW_dscm_03_c001.mp4", "PLW_dscm_03_c001"),
    ("PLW_dscm_03_c001.MP4", "PLW_dscm_03_c001"),
    ("clip.MOV", "clip"),
    ("clip.Mov", "clip"),
    ("clip.mp4.mov", "clip.mp4"),
    ("PLW_dscm_03_c001", "PLW_dscm_03_c001"),   # already a stem
    ("notes.txt", "notes.txt"),                 # not a video: unchanged
])
def test_video_stem(name, stem):
    assert video_stem(name) == stem


def test_stem_collisions_names_the_files():
    videos = [Video(n, n) for n in ("a.mp4", "a.MOV", "b.mp4", "B.mov", "c.mp4")]
    assert stem_collisions(videos) == [["a.MOV", "a.mp4"], ["B.mov", "b.mp4"]]
    with pytest.raises(ValueError, match=r"a\.MOV and a\.mp4.*B\.mov and b\.mp4"):
        check_stem_collisions(videos)


def test_no_collisions():
    check_stem_collisions([Video(n, n) for n in ("a.mp4", "b.MOV")])


def test_browser_upload_root_is_allowed_alongside_local_video_root(tmp_path, monkeypatch):
    local_root = tmp_path / "mounted_videos"
    upload_root = tmp_path / "browser_uploads"
    local_root.mkdir()
    upload_root.mkdir()
    staged = upload_root / "session"
    staged.mkdir()
    monkeypatch.setenv("LOCAL_VIDEO_ROOT", str(local_root))
    monkeypatch.setenv("LOCAL_UPLOAD_ROOT", str(upload_root))

    assert resolve_local_root(str(staged)) == staged
    with pytest.raises(ValueError, match="outside LOCAL_VIDEO_ROOT"):
        resolve_local_root(str(tmp_path / "somewhere_else"))


def test_completion_records():
    manifest = {
        "a": {"filename": "a.mp4", "status": "complete", "n_tracks": 3},
        "b": {"filename": "b.mp4", "status": "complete", "n_tracks": 0},
        "c": {"filename": "c.mp4", "status": "in_progress"},
        "d": {"filename": "d.mp4", "status": "failed", "error": "boom"},
    }
    assert completed_videos(manifest) == {"a": 3, "b": 0}
    assert is_complete(manifest["b"]) and not is_complete(manifest["c"]) and not is_complete(None)
    assert has_completion_records(manifest)
    assert not has_completion_records({"a": {"filename": "a.mp4", "path": "x/a.mp4"}})
    assert not has_completion_records({})


def test_replace_file_retries_while_target_is_locked(tmp_path, monkeypatch):
    import os
    import video_sources
    src, dst = tmp_path / "new.tmp", tmp_path / "manifest.json"
    src.write_text("new")
    dst.write_text("old")
    real_replace, calls = os.replace, []

    def flaky(a, b):
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError(5, "Access is denied")   # OneDrive / antivirus holding the file
        real_replace(a, b)

    monkeypatch.setattr(video_sources.os, "replace", flaky)
    monkeypatch.setattr(video_sources.time, "sleep", lambda s: None)
    video_sources.replace_file(src, dst)
    assert dst.read_text() == "new" and len(calls) == 3

    calls.clear()
    monkeypatch.setattr(video_sources.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError(5, "denied")))
    src.write_text("again")
    with pytest.raises(PermissionError):
        video_sources.replace_file(src, dst, attempts=3)


# ── Dropbox errors read as sentences, not the SDK's repr ──────────────────────

class FailingDropbox:
    """A Dropbox client whose listing and download both fail with `error`."""
    def __init__(self, error):
        self.error = error

    def files_list_folder(self, path):
        raise self.error

    def files_download_to_file(self, local_path, path):
        raise self.error


def dropbox_path_error(reason, kind=ListFolderError):
    lookup = DropboxLookupError.malformed_path("bad") if reason == "malformed_path" else DropboxLookupError(reason)
    return ApiError("8f2a1c0e9b7d4e6fa1b2c3d4e5f60718", kind.path(lookup), None, None)


def test_a_missing_dropbox_folder_says_so():
    source = DropboxSource("/DOEX0096_Palau", dbx=FailingDropbox(dropbox_path_error("not_found")))
    with pytest.raises(FileNotFoundError) as exc:
        source.list_videos("PLW_dscm_5/Video")
    message = str(exc.value)
    assert message.startswith("No video folder found in Dropbox at /DOEX0096_Palau/PLW_dscm_5/Video.")
    assert "Mission ID" in message and "ApiError" not in message


def test_other_dropbox_folder_errors_are_readable():
    with pytest.raises(NotADirectoryError, match="is a file, not a folder"):
        DropboxSource("/D", dbx=FailingDropbox(dropbox_path_error("not_folder"))).list_videos("M1/Video")
    with pytest.raises(ValueError, match="isn't a valid Dropbox path"):
        DropboxSource("/D", dbx=FailingDropbox(dropbox_path_error("malformed_path"))).list_videos("M1/Video")
    with pytest.raises(RuntimeError) as exc:
        DropboxSource("/D", dbx=FailingDropbox(dropbox_path_error("restricted_content"))).list_videos("M1/Video")
    assert str(exc.value) == "Dropbox couldn't open /D/M1/Video (restricted_content)."


def test_a_video_gone_from_dropbox_names_the_video():
    source = DropboxSource("/D", dbx=FailingDropbox(dropbox_path_error("not_found", DownloadError)))
    with pytest.raises(FileNotFoundError) as exc:
        with source.local_copy(Video("c004.mp4", "M1/Video/c004.mp4")):
            pass
    assert str(exc.value) == "c004.mp4 is no longer in Dropbox at /D/M1/Video/c004.mp4 (moved or deleted?)"
