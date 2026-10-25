"""Command line tests: generation, inspection, wiring of train, weights and serve."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from lumen import cli
from lumen.models import backbone


def test_generate_writes_image_mask_and_metadata(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out, mask = tmp_path / "part.png", tmp_path / "mask.png"
    assert (
        cli.main(
            [
                "generate",
                "--surface",
                "pcb",
                "--defect",
                "missing_component",
                "--seed",
                "2",
                "--out",
                str(out),
                "--mask",
                str(mask),
            ]
        )
        == 0
    )
    record = json.loads(capsys.readouterr().out)
    assert record["defect"] == "missing_component" and 0 < record["severity"] <= 1
    assert Image.open(out).size == (256, 256) and Image.open(mask).getextrema() == (0, 255)


def test_generate_refuses_a_defect_the_surface_cannot_have(tmp_path: Path):
    assert (
        cli.main(["generate", "--surface", "wood", "--defect", "missing_component", "--out", str(tmp_path / "x.png")])
        == 2
    )


def test_inspect_prints_one_json_line_per_file(bundle_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    part = tmp_path / "part.png"
    cli.main(["generate", "--surface", "metal", "--defect", "scratch", "--seed", "1", "--out", str(part)])
    capsys.readouterr()
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    code = cli.main(
        [
            "inspect",
            str(part),
            str(bad),
            "--bundle",
            str(bundle_dir),
            "--overlay-dir",
            str(tmp_path / "ov"),
            "--threads",
            "1",
        ]
    )
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert code == 1 and lines[0]["verdict"] in {"good", "defect"} and lines[0]["surface"] == "metal"
    assert "error" in lines[1] and (tmp_path / "ov" / "part_overlay.png").exists()


def test_train_and_weights_commands_are_wired(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    seen = {}

    def fake_train(config, out):
        seen["config"], seen["out"] = config, out
        return {"backbone": "resnet18-random-init", "files": {"a": "b"}}

    monkeypatch.setattr("lumen.pipeline.train_and_bundle", fake_train)
    assert cli.main(["train", "--out", str(tmp_path), "--offline"]) == 0
    assert seen["out"] == tmp_path and seen["config"].allow_download is False

    def broken_fetch(cache_dir):
        raise backbone.WeightsError("offline")

    monkeypatch.setattr(backbone, "fetch_weights", broken_fetch)
    assert cli.main(["fetch-weights", "--data-dir", str(tmp_path)]) == 1
    assert "random-init fallback" in capsys.readouterr().err


def test_serve_defaults_to_port_8771():
    args = cli.build_parser().parse_args(["serve"])
    assert args.port == 8771 and args.host == "127.0.0.1"
