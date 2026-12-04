"""TatorSource against a fake Tator API (no network, no tator package needed)."""
import sys
import types
from types import SimpleNamespace as NS

import pytest

from video_sources import TatorSource, Video, make_source, source_config


def _video(id_, name, section=None):
    return NS(id=id_, name=name, num_frames=300, section=section,
              media_files=NS(archival=[NS(path=f"/archival/{id_}")], streaming=None))


class FakeTatorApi:
    def __init__(self, media, sections=(), page_limit=None):
        self.media, self.sections, self.calls = media, list(sections), []
        self.page_limit = page_limit

    def get_section_list(self, project):
        return self.sections

    def get_media_list(self, project, section=None, after=None, start=0, stop=None):
        self.calls.append({"section": section, "after": after})
        rows = sorted((m for m in self.media if section is None or m.section == section), key=lambda m: m.id)
        if after is not None:
            rows = [m for m in rows if m.id > after]
        return rows[start:stop]

    def get_media(self, media_id):
        return next(m for m in self.media if m.id == media_id)


@pytest.fixture
def fake_tator(monkeypatch):
    """Stand-in for the `tator` package: download_media writes the media ID to the file."""
    def download_media(api, media, out_path, **kw):
        with open(out_path, "w") as f:
            f.write(f"video {media.id}")
        yield 100
    mod = types.ModuleType("tator")
    mod.util = NS(download_media=download_media)
    monkeypatch.setitem(sys.modules, "tator", mod)


def test_config_and_project_id():
    assert source_config({"source": {"type": "tator", "root": "42"}}) == {"type": "tator", "root": "42"}
    assert make_source({"type": "tator", "root": "42"}).project == 42
    with pytest.raises(ValueError, match="numeric project ID"):
        TatorSource("Pristine Seas sample")


def test_lists_videos_with_media_ids_and_skips_images():
    image = NS(id=9, name="still.jpg", num_frames=None, section=None,
               media_files=NS(archival=None, streaming=None, image=[NS(path="/x")]))
    api = FakeTatorApi([_video(5, "PLW_dscm_03_c002.MP4"), _video(3, "PLW_dscm_03_c001.mp4"),
                        _video(7, "clip_without_extension"), image])
    videos = TatorSource("42", api=api).list_videos("")
    assert videos == [Video("PLW_dscm_03_c001.mp4", "media/3"), Video("PLW_dscm_03_c002.MP4", "media/5"),
                      Video("clip_without_extension.mp4", "media/7")]
    assert TatorSource.media_id(videos[1]) == 5


def test_section_by_name_or_id_and_missing_section():
    api = FakeTatorApi([_video(1, "a.mp4", section=10), _video(2, "b.mp4", section=11)],
                       sections=[NS(id=10, name="Sample"), NS(id=11, name="Other")])
    src = TatorSource("42", api=api)
    assert [v.name for v in src.list_videos("Sample")] == ["a.mp4"]
    assert [v.name for v in src.list_videos("11")] == ["b.mp4"]
    with pytest.raises(FileNotFoundError, match="Other, Sample"):
        src.list_videos("Nope")


def test_pages_through_large_projects():
    api = FakeTatorApi([_video(i, f"c{i:04d}.mp4") for i in range(1, 1201)])
    videos = TatorSource("42", api=api).list_videos("")
    assert len(videos) == 1200 and len({v.rel_path for v in videos}) == 1200
    assert [c["after"] for c in api.calls] == [None, 500, 1000]


def test_local_copy_downloads_then_cleans_up(fake_tator):
    api = FakeTatorApi([_video(3, "a.mp4")])
    src = TatorSource("42", api=api)
    with src.local_copy(Video("a.mp4", "media/3")) as path:
        assert path.name == "a.mp4" and path.read_text() == "video 3"
    assert not path.exists() and not path.parent.exists()


def test_missing_token_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("TATOR_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="TATOR_TOKEN"):
        TatorSource("42").list_videos("")
