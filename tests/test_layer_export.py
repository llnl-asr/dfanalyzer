"""The layers a preset hands to the tools that read the trace itself."""

import pytest
from dftracer.analyzer import cli
from dftracer.analyzer.layer_export import export_layers, layer_rows
from dftracer.analyzer.overrides import ConfigError
from dftracer.analyzer.presets import Preset, resolve_preset
from dftracer.utils.trace import TraceViewer

pytestmark = [pytest.mark.smoke, pytest.mark.full]

VALIDATION = {"measured": False, "role": "blocking", "title": "Validation", "filter": 'name == "validate"'}


def resolve(**fields):
    return resolve_preset(Preset(**fields))


def read(path, tmp_path):
    return TraceViewer(str(path), index_dir=str(tmp_path / "index")).collect().to_dicts()


def test_ai_preset_has_the_layers_of_the_diagnosis():
    rows = {row["name"]: row for row in layer_rows(resolve(extends="ai"))}
    assert {name: row["role"] for name, row in rows.items()} == {
        "training": "run",
        "step": "step",
        "compute": "compute",
        "fetch_data": "blocking",
        "checkpoint": "blocking",
        "device": "blocking",
        "data_loader": "background",
        "reader_posix": "background",
        "checkpoint_posix": "background",
    }
    # `reader` is between the two and is not exported.
    assert rows["reader_posix"]["parent"] == "data_loader"
    assert rows["training"]["parent"] is None


def test_posix_preset_splits_the_io_and_needs_no_run():
    preset = resolve(extends="posix")
    rows = {row["name"]: row for row in layer_rows(preset)}
    assert list(rows) == ["reading", "writing", "flushing", "metadata"]
    assert {row["role"] for row in rows.values()} == {"blocking"}
    # Nothing changes in what the analyzer itself measures.
    assert list(preset.measured_layers) == ["posix"]


def test_a_run_needs_useful_work_to_compare_with():
    with pytest.raises(ConfigError, match="one layer of role 'compute'; preset 'posix' has none"):
        layer_rows(resolve(extends="posix", layers={"validation": {**VALIDATION, "role": "run"}}))


def test_an_unmeasured_layer_is_only_exported():
    preset = resolve(extends="ai", layers={"validation": VALIDATION})
    assert set(preset.layers) - set(preset.measured_layers) == {"step", "validation"}
    assert "validation" in [row["name"] for row in layer_rows(preset)]


def test_written_table_has_a_row_per_layer(tmp_path):
    preset = resolve(extends="ai")
    path = export_layers(preset, str(tmp_path))
    assert path == str(tmp_path / ".dftracer" / "layers.pfw.gz")
    export_layers(preset, str(tmp_path))  # a second export replaces the first
    assert read(path, tmp_path) == layer_rows(preset)


def test_command_writes_the_table_and_analyzes_nothing(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "logs"
    monkeypatch.setattr(
        "sys.argv", ["dfanalyzer", str(tmp_path), "--preset", "ai", "--run-dir", str(run_dir), "--export-layers"]
    )
    cli.main()
    path = tmp_path / ".dftracer" / "layers.pfw.gz"
    assert str(path) in capsys.readouterr().out
    assert path.exists() and not run_dir.exists()


def test_command_says_why_a_preset_cannot_be_exported(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["dfanalyzer", str(tmp_path), "--preset", "dlio", "--export-layers"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "preset 'dlio' has no layers for the diagnosis" in capsys.readouterr().err


@pytest.mark.parametrize(
    "layers, message",
    [
        ({"validation": {**VALIDATION, "title": None}}, "layer 'validation': a layer with a role needs a title"),
        ({"new": {"measured": False}, "sub": {"where": None, "parent": "new"}}, "its parent 'new' is not measured"),
        ({"new": {"role": "blocking", "title": "New", "filter": "x"}}, "needs `where`"),
    ],
)
def test_bad_layers_are_refused(layers, message):
    with pytest.raises(ConfigError, match=message.replace("(", r"\(")):
        resolve(extends="ai", layers=layers)


def test_two_run_layers_are_refused():
    with pytest.raises(ConfigError, match=r"has 2 \(training, validation\)"):
        layer_rows(resolve(extends="ai", layers={"validation": {**VALIDATION, "role": "run"}}))
