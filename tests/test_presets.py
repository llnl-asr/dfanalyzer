"""Presets: the packaged files, extending them, and what is refused."""

import pytest
from dftracer.analyzer.overrides import ConfigError
from dftracer.analyzer.presets import IO_METRICS, Preset, preset_names, resolve_preset

pytestmark = [pytest.mark.smoke, pytest.mark.full]


def resolve(**fields):
    return resolve_preset(Preset(**fields))


def test_packaged_presets():
    assert preset_names() == ["ai", "auto", "dlio", "posix"]
    dlio, ai = resolve(extends="dlio"), resolve(extends="ai")
    assert (dlio.name, ai.name) == ("dlio", "ai")
    assert set(ai.measured_layers) - set(dlio.layers) == {"comm", "device"}
    for preset in (dlio, ai):
        assert next(iter(preset.layers)) == "app"
        assert [name for name, layer in preset.layers.items() if layer.has_sizes] == [
            "posix",
            "reader_posix",
            "checkpoint_posix",
        ]
    # A changed condition keeps the rest of the layer.
    assert ai.layers["reader"].where != dlio.layers["reader"].where
    assert ai.layers["reader"].metrics == dlio.layers["reader"].metrics
    assert ai.layers["reader"].is_async


def test_io_layer_has_the_io_metrics():
    layer = resolve(extends="posix", layers={"posix": {"metrics": {"flush": "io_cat == 9", "seek": None}}}).layers[
        "posix"
    ]
    assert layer.all_metrics == {**{k: v for k, v in IO_METRICS.items() if k != "seek"}, "flush": "io_cat == 9"}
    assert layer.all_size_metrics == ["data", "read", "write"]
    assert "flush" not in IO_METRICS


def test_layers_can_be_changed_added_and_removed():
    base = resolve(extends="dlio")
    preset = resolve(
        extends="dlio",
        layers={
            "reader": {"where": 'cat == "my_reader"'},
            "lustre": {"parent": "reader", "where": 'cat == "lustre"', "sizes": True},
            "data_loader_fork": None,
        },
    )
    assert preset.layers["reader"].where == 'cat == "my_reader"'
    assert preset.layers["reader"].parent == "data_loader"
    assert (preset.layers["lustre"].has_sizes, preset.layers["lustre"].all_metrics) == (True, {})
    assert set(base.layers) ^ set(preset.layers) == {"lustre", "data_loader_fork"}
    assert resolve(extends="dlio") == base


def test_a_file_can_extend_another_file(tmp_path):
    (tmp_path / "team.yaml").write_text("extends: posix\nlayers:\n  posix: {parent: null, is_async: true}\n")
    (tmp_path / "mine.yaml").write_text("extends: ./team.yaml\nlayers:\n  mpi: {where: 'cat == \"mpi\"'}\n")
    preset = resolve(extends=str(tmp_path / "mine.yaml"))
    assert (preset.name, list(preset.measured_layers)) == ("mine", ["posix", "mpi"])
    assert preset.layers["posix"].is_async and preset.layers["posix"].io


def test_views_and_metrics_of_a_view_type_are_replaced():
    preset = resolve(
        extends="posix", logical_views={"file_name": None}, additional_metrics={"time_range": {"a": "b/c"}}
    )
    assert list(preset.logical_views) == ["proc_name"]
    assert preset.additional_metrics == {"time_range": {"a": "b/c"}}
    assert set(resolve(extends="posix").logical_views) == {"file_name", "proc_name"}


def test_detection_is_only_used_when_asked():
    changed = Preset(extends="detect", layers={"posix": {"is_async": True}})
    preset = resolve_preset(changed, lambda: "posix")
    assert (preset.name, preset.layers["posix"].is_async) == ("posix", True)
    with pytest.raises(ConfigError, match="depends on the trace"):
        resolve_preset(changed)


@pytest.mark.parametrize(
    "text, message",
    [
        ("layers: {}", "at least one layer"),
        ("extends: dilo", "did you mean 'dlio'"),
        ("extends: ./gone.yaml", "does not exist"),
        ("extends: ./p.yaml", "extends itself"),
        (
            "extends: dlio\nlayers: {reader: {paren: x}}",
            "layers.reader.paren: unknown key 'paren'; did you mean 'parent'",
        ),
        ("extends: dlio\nlayers: {readr: null}", "cannot remove layer: unknown layer 'readr'; did you mean 'reader'"),
        ("extends: dlio\nlayers: {new: {parent: app}}", "new layer 'new' needs `where`"),
        ("extends: dlio\nlayers: {reader: {parent: rader}}", "unknown parent 'rader'"),
        ("extends: dlio\nlayers: {app: {parent: epoch}}", "layer 'app' is its own ancestor: app -> epoch"),
        ("layers: {a: {where: 'cat =='}}", "layers.a.where: cannot parse 'cat =='"),
        ("layers: {a: {where: null, metrics: {m: '(io_cat'}}}", "layers.a.metrics: cannot parse '(io_cat'"),
        ("layers: {A-b: {where: null}}", "layer name 'A-b'"),
        ("layer_defs: {a: null}", "unknown key 'layer_defs'"),
    ],
)
def test_bad_preset_file_is_refused(tmp_path, text, message):
    path = tmp_path / "p.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError) as error:
        resolve(extends=str(path))
    assert message in str(error.value)
