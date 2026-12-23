import shutil

import pytest

from rushhour import bundle
from rushhour.config import Config, july_config, load_config


@pytest.fixture
def cfg(tmp_path):
    return july_config(Config(tmp_path / "data", load_config().settings))


def test_download_restores_missing_files_and_keeps_existing_ones(cfg, tmp_path, monkeypatch):
    files = bundle.bundle_files(cfg)
    for file in files:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("published")
    monkeypatch.setattr(bundle, "PROJECT_ROOT", tmp_path)
    archive = bundle.pack(cfg)
    downloads = []
    monkeypatch.setattr(bundle, "fetch", lambda url, dest: downloads.append(url) or shutil.copy(archive, dest))

    bundle.ensure(cfg)
    assert not downloads    # nothing is missing

    files[0].unlink()
    files[1].write_text("mine")
    bundle.ensure(cfg)
    assert downloads == [bundle.URL]
    assert files[0].read_text() == "published" and files[1].read_text() == "mine"
