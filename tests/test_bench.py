"""Benchmark harness tests: gate, report rendering, README consistency, end to end, determinism, style."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lumen.bench import report
from lumen.bench.check import Rule, check, evaluate, lookup
from lumen.bench.run import BenchOptions, run
from lumen.data.dataset import Split
from lumen.inspection import Inspector, ModelBundle
from lumen.pipeline import PipelineConfig, train_and_bundle

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results.json"


def test_gate_rules_pass_fail_and_missing():
    results = {"models": {"a": {"auroc": 0.9, "flag": True}}}
    outcomes = evaluate(
        results,
        [
            Rule("models.a.auroc", ">=", 0.8),
            Rule("models.a.auroc", "<=", 0.5),
            Rule("models.b.auroc", ">=", 0.1),
            Rule("models.a.flag", ">=", 0),
        ],
    )
    assert [o.passed for o in outcomes] == [True, False, False, False]
    assert lookup(results, "models.a") is None and "missing" in outcomes[2].line()
    with pytest.raises(ValueError):
        Rule.from_dict({"path": "x", "op": "==", "value": 1})


def test_check_reads_files_and_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    (tmp_path / "r.json").write_text(json.dumps({"x": {"y": 2.0}}))
    (tmp_path / "t.json").write_text(json.dumps({"rules": [{"path": "x.y", "op": ">=", "value": 1}]}))
    assert check(tmp_path / "r.json", tmp_path / "t.json")
    assert "1/1 threshold rules passed" in capsys.readouterr().out


def test_update_readme_replaces_only_the_marked_block(tmp_path: Path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{report.BEGIN}\nold\n{report.END}\noutro\n")
    assert report.update_readme(readme, "new table\n")
    assert readme.read_text() == f"intro\n{report.BEGIN}\nnew table\n{report.END}\noutro\n"
    assert report.readme_block(readme) == "new table\n"
    plain = tmp_path / "plain.md"
    plain.write_text("no markers")
    assert not report.update_readme(plain, "x") and report.readme_block(plain) is None


@pytest.mark.skipif(not RESULTS.exists(), reason="run make bench first")
def test_readme_numbers_match_results_json():
    results = json.loads(RESULTS.read_text())
    assert report.readme_block(ROOT / "README.md") == report.summary(results)
    rendered = report.full_report(results)
    assert "Detection and localisation" in rendered and "PatchCore ablations" in rendered


def test_quick_benchmark_runs_end_to_end(tmp_path: Path):
    options = BenchOptions(
        out_dir=tmp_path, bundle_dir=tmp_path / "bundle", readme=None, quick=True, allow_download=False
    )
    results = run(options)
    assert set(results) >= {"meta", "models", "robustness", "holdout", "ablations", "onnx", "latency", "router"}
    assert set(results["models"]) == {"classical", "patchcore", "cnn"}
    assert (tmp_path / "RESULTS.md").exists() and (tmp_path / "bundle" / "manifest.json").exists()
    assert results["onnx"]["patchcore"]["verdict_agreement"] == 1.0


def test_same_seed_gives_the_same_trained_models(tiny_config: PipelineConfig, tiny_test: Split, tmp_path: Path):
    first, second = tmp_path / "a", tmp_path / "b"
    train_and_bundle(tiny_config, first)
    train_and_bundle(tiny_config, second)
    a, b = Inspector(ModelBundle.load(first)), Inspector(ModelBundle.load(second))
    for detector in ("patchcore", "classical", "cnn"):
        for image in tiny_test.images[:: max(1, len(tiny_test) // 4)]:
            ra, rb = a.inspect(image, "pcb", detector), b.inspect(image, "pcb", detector)
            assert ra.score == rb.score and np.array_equal(ra.anomaly_map, rb.anomaly_map)


def test_no_em_or_en_dashes_anywhere_in_the_repository():
    banned = (chr(0x2014), chr(0x2013))
    suffixes = {".py", ".md", ".html", ".js", ".css", ".json", ".toml", ".yml", ".yaml", ".txt", ""}
    skip = {".venv", ".git", "data", "artifacts", ".pytest_cache", ".ruff_cache", ".hypothesis", "__pycache__"}
    offenders = [
        str(path.relative_to(ROOT))
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.suffix in suffixes
        and not skip.intersection(path.relative_to(ROOT).parts)
        and any(ch in path.read_text(errors="ignore") for ch in banned)
    ]
    assert offenders == []
