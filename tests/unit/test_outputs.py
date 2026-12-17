import json
import re
from pathlib import Path

import pytest

from img2print.config import get_settings
from img2print.core.outputs import OutputSaver


def test_disabled_writes_nothing(tmp_path: Path) -> None:
    saver = OutputSaver(enabled=False, root=tmp_path)
    assert saver.save_bytes("a.bin", b"x") is None
    assert saver.save_json("a.json", {"k": 1}) is None
    assert saver.run_dir is None
    assert list(tmp_path.iterdir()) == []


def test_enabled_writes_into_one_run_folder(tmp_path: Path) -> None:
    saver = OutputSaver(enabled=True, root=tmp_path)
    assert saver.run_dir is None  # created lazily
    p1 = saver.save_bytes("segment.png", b"png")
    p2 = saver.save_json("report.json", {"faces": 3})
    run = saver.run_dir
    assert run is not None and p1 == run / "segment.png" and p2 == run / "report.json"
    assert re.fullmatch(r"\d{8}-\d{6}_[0-9a-f]{8}", run.name)
    assert list(tmp_path.iterdir()) == [run]
    assert p1.read_bytes() == b"png" and json.loads(p2.read_text()) == {"faces": 3}
    with pytest.raises(ValueError):
        saver.save_bytes("../escape.bin", b"x")


@pytest.mark.parametrize(("request_flag", "env", "enabled"), [
    (False, "0", False),
    (True, "0", True),
    (False, "1", True),
])  # fmt: skip
def test_for_request_flag_or_global_setting(
    request_flag: bool, env: str, enabled: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMG2PRINT_SAVE_OUTPUTS", env)
    monkeypatch.setenv("IMG2PRINT_OUTPUT_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        saver = OutputSaver.for_request(request_flag)
        saver.save_bytes("x.bin", b"x")
        assert (saver.run_dir is not None) == enabled
        assert any(tmp_path.iterdir()) == enabled
    finally:
        get_settings.cache_clear()


def test_view_subfolders_but_no_escape(tmp_path: Path) -> None:
    saver = OutputSaver(True, tmp_path, "r1")
    assert saver.save_bytes("views/left/cutout.png", b"x") == tmp_path / "r1/views/left/cutout.png"
    for bad in ("../x", "views/../../x", "/etc/x", ""):
        with pytest.raises(ValueError):
            saver.save_bytes(bad, b"x")
