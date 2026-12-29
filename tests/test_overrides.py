"""How files, flags and `key=value` settings make a checked `Config`."""

import subprocess
import sys

import pytest
from dftracer.analyzer import build_analyzer, init_analyzer, init_with_hydra
from dftracer.analyzer import cluster as cluster_module
from dftracer.analyzer import config as config_module
from dftracer.analyzer import output as output_module
from dftracer.analyzer.cli import OUTPUT_FORMATS, STARTED_CLUSTERS, format_config
from dftracer.analyzer.config import (
    AnalyzerConfig,
    Config,
    InProcessClusterConfig,
    LocalClusterConfig,
    SLURMClusterConfig,
    config_document,
    load_config,
)
from dftracer.analyzer.overrides import ConfigError
from dftracer.analyzer.presets import Preset
from dftracer.analyzer.utils.yaml_utils import load_yaml
from pydantic import ValidationError

pytestmark = [pytest.mark.smoke, pytest.mark.full]


def _get(config, key):
    for part in key.split("."):
        config = config[part] if isinstance(config, dict) else getattr(config, part)
    return config


@pytest.mark.parametrize(
    "setting, expected",
    [
        ("analyzer.time_granularity=5", 5.0),
        ("analyzer.time_resolution=1e6", 1e6),
        ("analyzer.checkpoint=False", False),
        ("analyzer.checkpoint=on", True),
        ("analyzer.trace_groups=[a,1]", ["a", "1"]),
        ("cluster.max_bytes=1_000", 1000),
        ("cluster.host=null", None),
        ("cluster.host='null'", "null"),
        ("output.name=", ""),
        ("output.name=123", "123"),
        ("output.name= a b ", "a b"),
        ("output.name=' a '", " a "),
        (r"output.name=a\,b", "a,b"),
        ("trace_path=/a=b,c:d", "/a=b,c:d"),
        ("view_types=[]", []),
        ("view_types=[time_range, proc_name]", ["time_range", "proc_name"]),
        ("""view_types=['a,b', "c]"]""", ["a,b", "c]"]),
        ("metric_boundaries={time_range:{app_time:1.5}}", {"time_range": {"app_time": 1.5}}),
    ],
)
def test_value_is_converted_to_the_field_type(setting, expected):
    value = _get(load_config([setting]), setting.partition("=")[0])
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize(
    "setting, message",
    [
        ("analyzer.time_granularity=abc", "analyzer.time_granularity: expected a valid number, got 'abc'"),
        ("cluster.max_bytes=1.5", "cluster.max_bytes: expected a valid integer"),
        ("cluster.max_bytes=null", "cluster.max_bytes: expected a valid integer"),
        ("analyzer.checkpoint=maybe", "analyzer.checkpoint: expected a valid boolean"),
        ("view_types=time_range", "view_types: expected a valid list"),
        ("view_types=[a", "'view_types=[a': expected ',' or ']'"),
        ("view_types=[a,,b]", "empty item"),
        ("view_types=['a]", "missing closing '"),
        ("run_dir=null", "run_dir: expected a valid string"),
        ("log_level=loud", "'off' or 'none', got 'loud'"),
        ("facts.eval_mode=rules", "facts.eval_mode: expected 'rule' or 'metric'"),
        ("analyzer.time_granularity=0", "greater than 0"),
        ("cluster.n_workers=-1", "greater than 0"),
        ("trace_pth=/x", "unknown key 'trace_pth'; did you mean 'trace_path'"),
        ("cluster.n_wrkers=1", "cluster.n_wrkers: unknown key 'n_wrkers'; did you mean 'n_workers'"),
        ("cluster=slrm", "did you mean 'slurm'"),
        ("cluster=external", "cluster.scheduler_address: is required"),
        ("facts=1", "facts: expected"),
        ("view_types.a=1", "view_types: expected a valid list"),
        ("trace_path.a.b=1", "trace_path: expected a valid string"),
        ("debug", "expected key=value"),
        ("clusters/x=1", "expected key=value"),
        ("trace_path=${oc.env:HOME}", "let the shell expand"),
        ("hydra.job.name=x", "no longer uses Hydra"),
    ],
)
def test_bad_setting_is_refused_by_name(setting, message):
    with pytest.raises(ConfigError) as error:
        load_config([setting])
    assert message in str(error.value)


def test_choices_apply_before_fields_whatever_the_order():
    config = load_config(["cluster.n_workers=4", "preset.layers.app.where=null", "preset=dlio", "cluster=local"])
    assert config.cluster == LocalClusterConfig(n_workers=4)
    assert config.preset == Preset(extends="dlio", layers={"app": {"where": None}})


def test_last_setting_wins():
    assert load_config(["debug=true", "debug=false"]).debug is False


def test_settings_go_on_top_of_a_document():
    document = {"cluster": {"kind": "slurm", "cores": 8, "memory": "1GB"}, "preset": "ai", "debug": True}
    config = load_config(["cluster.cores=32"], document)
    assert config.cluster == SLURMClusterConfig(cores=32, memory="1GB")
    assert (config.preset, config.debug) == (Preset(extends="ai"), True)
    # Naming the same kind keeps its fields, and another kind starts from its own defaults.
    assert load_config(["cluster=slurm"], document).cluster == SLURMClusterConfig(cores=8, memory="1GB")
    assert load_config(["cluster=local"], document).cluster == LocalClusterConfig()
    assert load_config([], {"cluster": {"max_bytes": 5}}).cluster.max_bytes == 5
    assert document["cluster"]["cores"] == 8


def test_saved_config_gives_the_same_config_again(tmp_path):
    config = load_config(["cluster=slurm", "cluster.extra.a=1", "preset=ai", "output=json", "run_dir=/r"])
    path = tmp_path / "config.yaml"
    path.write_text(format_config(config))
    again = load_config(["run_dir=/r"], load_yaml(str(path)))
    assert again == config
    assert "run_dir" not in config_document(config)


@pytest.mark.parametrize(
    "old, new",
    [
        ("analyzer/preset=ai", "preset=ai"),
        ("+debug=true", "debug=true"),
        ("output.file_path=/o", "output.path=/o"),
        ("+cluster.protocol=tcp", "cluster.extra.protocol=tcp"),
        ("+cluster.n_workers=2", "cluster.n_workers=2"),
        ("~cluster.host", "cluster.host=null"),
        ("analyzer.preset.discover_layers=true", "preset.discover_layers=true"),
    ],
)
def test_old_settings_still_work(old, new):
    base = ["output=json", "cluster=local", "run_dir=/r"]
    assert load_config([*base, old]) == load_config([*base, new])


@pytest.mark.parametrize(
    "setting, use",
    [
        ("analyzer.preset.layer_defs.app=null", "preset.layers.<layer>.where"),
        ("+analyzer.preset.derived_metrics.posix.x=y", "preset.layers.<layer>.metrics"),
        ("~analyzer.preset.layer_deps.reader", "preset.layers.<layer>.parent"),
    ],
)
def test_old_preset_maps_name_the_new_setting(setting, use):
    with pytest.raises(ConfigError) as error:
        load_config([setting])
    assert use in str(error.value)


def test_hydra_run_directory_keys_still_work():
    with pytest.warns(FutureWarning, match="use run_dir="):
        config = load_config(["hydra.run.dir=/r", "hydra.runtime.output_dir=/r"])
    assert config.run_dir == "/r"
    with pytest.raises(ConfigError, match="differ"):
        load_config(["hydra.run.dir=/r", "hydra.runtime.output_dir=/s"])


def test_undeclared_cluster_arguments_reach_the_cluster_class(monkeypatch):
    extra = [f"cluster.extra.{pair}" for pair in ("protocol=tcp", "a=1", "b=[1.5,true,null,x]")]
    config = load_config(["cluster=local", *extra])
    monkeypatch.setitem(cluster_module.CLUSTER_CLASSES, "local", dict)
    kwargs = cluster_module.build_cluster(config.cluster)
    assert (kwargs["protocol"], kwargs["a"], kwargs["b"]) == ("tcp", 1, [1.5, True, None, "x"])
    assert not {"extra", "kind"} & set(kwargs)


def test_job_queue_arguments_are_plain_containers(monkeypatch):
    settings = ["cluster=slurm", 'cluster.job_extra_directives=["--account=x"]']
    monkeypatch.setitem(cluster_module.CLUSTER_CLASSES, "slurm", dict)
    monkeypatch.setattr(cluster_module.socket, "gethostname", lambda: "here")
    kwargs = cluster_module.build_cluster(load_config([*settings, "cluster.scheduler_options.host=h"]).cluster)
    assert kwargs["job_extra_directives"] == ["--account=x"]
    assert kwargs["scheduler_options"] == {"dashboard_address": None, "host": "h"}
    assert cluster_module.build_cluster(load_config(settings).cluster)["scheduler_options"]["host"] == "here"


def test_local_directory_follows_the_environment(monkeypatch):
    monkeypatch.setitem(cluster_module.CLUSTER_CLASSES, "local", dict)
    monkeypatch.setenv("USER", "me")
    monkeypatch.setenv("TMPDIR", "/t")
    monkeypatch.delenv("DFTRACER_DASK_LOCAL_DIR", raising=False)
    config = load_config(["cluster=local"]).cluster
    assert cluster_module.build_cluster(config)["local_directory"] == "/t/dftracer-me/0"
    monkeypatch.setenv("DFTRACER_DASK_LOCAL_DIR", "/d")
    assert cluster_module.build_cluster(config)["local_directory"] == "/d/dftracer-me/0"
    config.local_directory = "/mine"
    assert cluster_module.build_cluster(config)["local_directory"] == "/mine"


def test_every_choice_can_be_loaded_and_built():
    def kinds(union):
        return {m.model_fields["kind"].default for m in union.__args__[0].__args__}

    assert kinds(config_module.ClusterConfig) == set(cluster_module.CLUSTER_CLASSES)
    assert set(STARTED_CLUSTERS) == kinds(config_module.ClusterConfig) - {"auto", "external", "none"}
    assert kinds(config_module.OutputConfig) == set(OUTPUT_FORMATS)
    for kind in OUTPUT_FORMATS:
        output = output_module.build_output(load_config([f"output={kind}"]).output, "/r")
        assert type(output).__name__.lower() == f"{kind}output"
        assert output.root_only is True


def test_paths_default_to_the_run_directory(tmp_path):
    def paths(*settings):
        config = load_config(["preset=posix", f"run_dir={tmp_path}", *settings])
        output = output_module.build_output(config.output, config.run_dir)
        return build_analyzer(config).checkpoint_dir, getattr(output, "file_path", None) or output.path

    assert paths("output=json") == (f"{tmp_path}/checkpoints", f"{tmp_path}/dfanalyzer_output.json")
    assert paths("output=file") == (f"{tmp_path}/checkpoints", str(tmp_path))
    given = paths("output=file", "output.path=/o", f"analyzer.checkpoint_dir={tmp_path}/c")
    assert given == (f"{tmp_path}/c", "/o")


@pytest.mark.parametrize(
    "make",
    [
        lambda: Config(run_dir=3),
        lambda: Config(view_types="time_range"),
        lambda: Config(trace_pth="/x"),
        lambda: Config(cluster=AnalyzerConfig()),
        lambda: LocalClusterConfig(n_workers=0),
        lambda: Preset(layers={"posix": {"where": 1}}),
        lambda: setattr(Config(), "log_level", "loud"),
    ],
)
def test_config_made_in_python_is_checked(make):
    with pytest.raises(ValidationError):
        make()


def test_init_takes_a_config_object_and_leaves_it_unchanged(tmp_path):
    config = Config(
        analyzer=AnalyzerConfig(checkpoint=False),
        cluster=InProcessClusterConfig(),
        preset=Preset(extends="posix"),
        run_dir=str(tmp_path),
    )
    before = config.model_copy(deep=True)
    dfa = init_analyzer(config)
    assert config == before
    assert dfa.config.preset.name == dfa.analyzer.preset.name == "posix"
    with pytest.raises(ConfigError, match="trace_path"):
        dfa.analyze_trace()
    dfa.shutdown()


def test_old_python_names_still_work(tmp_path):
    with pytest.warns(FutureWarning, match="use init_analyzer"):
        dfa = init_with_hydra(hydra_overrides=["cluster=none", f"run_dir={tmp_path}"])
    with pytest.warns(FutureWarning, match="use config"):
        assert dfa.hydra_config is dfa.config
    dfa.shutdown()


def test_one_string_is_not_a_list_of_settings():
    with pytest.raises(TypeError, match="list of settings"):
        init_analyzer("trace_path=/x")


def test_yaml_reads_exponents_and_refuses_duplicate_keys(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("a: 1e-9\nb: 2026-01-02\nc: 3\nd: 1.5e3\n")
    assert load_yaml(str(path)) == {"a": 1e-9, "b": "2026-01-02", "c": 3, "d": 1500.0}
    path.write_text("")
    assert load_yaml(str(path)) == {}
    path.write_text("a: 1\na: 2\n")
    with pytest.raises(Exception, match="duplicate key a"):
        load_yaml(str(path))


def test_hydra_is_not_imported():
    code = (
        "import sys, dftracer.analyzer.cli; "
        "print([m for m in sys.modules if m.split('.')[0] in ('hydra', 'omegaconf', 'antlr4')])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
