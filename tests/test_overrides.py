"""`key=value` overrides against the typed config, which replaced Hydra."""

import dataclasses as dc
import subprocess
import sys

import pytest
from dftracer.analyzer import build_analyzer, init_analyzer, init_with_hydra
from dftracer.analyzer import cluster as cluster_module
from dftracer.analyzer import config as config_module
from dftracer.analyzer.config import (
    CLUSTER_APP_GROUPS,
    CONFIG_GROUPS,
    DERIVED_POSIX_METRICS,
    AnalyzerPresetConfigDLIO,
    AnalyzerPresetConfigPOSIX,
    ClusterConfig,
    Config,
    DFTracerAnalyzerConfig,
    InProcessClusterConfig,
    LocalClusterConfig,
    OutputConfig,
    SLURMClusterConfig,
    load_config,
    resolve_config,
)
from dftracer.analyzer.output import build_output
from dftracer.analyzer.overrides import ConfigError, format_config
from dftracer.analyzer.utils.yaml_utils import load_yaml
from pydantic import ValidationError

pytestmark = [pytest.mark.smoke, pytest.mark.full]


def _get(config, key):
    for part in key.split("."):
        config = config[part] if isinstance(config, dict) else getattr(config, part)
    return config


@pytest.mark.parametrize(
    "override, expected",
    [
        ("analyzer.time_granularity=5", 5.0),
        ("analyzer.time_resolution=1e6", 1e6),
        ("analyzer.checkpoint=False", False),
        ("analyzer.checkpoint=on", True),
        ("analyzer.checkpoint=null", None),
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
def test_value_is_converted_to_the_field_type(override, expected):
    value = _get(load_config([override]), override.partition("=")[0])
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize(
    "override, message",
    [
        ("analyzer.time_granularity=abc", "expected a valid number, got 'abc'"),
        ("cluster.max_bytes=1.5", "expected a valid integer"),
        ("cluster.max_bytes=null", "expected a valid integer"),
        ("analyzer.checkpoint=maybe", "expected a valid boolean"),
        ("view_types=time_range", "expected a valid list"),
        ("view_types=[a", "expected ',' or ']'"),
        ("view_types=[a,,b]", "empty item"),
        ("view_types=['a]", "missing closing '"),
        ("run_dir=null", "expected a valid string"),
        ("log_level=loud", "'error', 'off' or 'none', got 'loud'"),
        ("facts.eval_mode=rules", "expected 'rule' or 'metric'"),
        ("analyzer.time_granularity=0", "greater than 0"),
        ("cluster.n_workers=-1", "greater than 0"),
        ("trace_pth=/x", "did you mean 'trace_path'"),
        ("cluster=slrm", "did you mean 'slurm'"),
        ("clusters/x=1", "unknown config group"),
        ("analyzer.preset=ai", "use analyzer/preset=<option>"),
        ("analyzer.preset.name=x", "choose one with analyzer/preset=<option> first"),
        ("facts=1", "is a section"),
        ("+output.nope=1", "unknown key 'nope'"),
        ("debug", "expected key=value"),
        ("~debug", "~ removes a key of a dict"),
        ("~cluster", "cannot be removed"),
        ("trace_path=${oc.env:HOME}", "let the shell expand"),
        ("hydra.job.name=x", "no longer uses Hydra"),
    ],
)
def test_bad_override_is_refused_by_name(override, message):
    with pytest.raises(ConfigError) as error:
        load_config([override])
    assert message in str(error.value)
    assert override in str(error.value)


def test_groups_apply_before_fields_whatever_the_order():
    config = load_config(["cluster.n_workers=4", "analyzer/preset=dlio", "cluster=local", "analyzer=dftracer"])
    assert isinstance(config.cluster, LocalClusterConfig)
    assert config.cluster.n_workers == 4
    assert isinstance(config.analyzer.preset, AnalyzerPresetConfigDLIO)


def test_dict_keys_can_be_set_added_and_removed():
    preset = load_config(
        [
            "analyzer/preset=dlio",
            "analyzer.preset.layer_defs.app=null",
            "+analyzer.preset.derived_metrics.posix.flush='io_cat == 9'",
            "~analyzer.preset.layer_defs.reader",
        ]
    ).analyzer.preset
    assert preset is not None
    assert preset.layer_defs["app"] is None
    assert "reader" not in preset.layer_defs
    assert preset.derived_metrics["posix"]["flush"] == "io_cat == 9"
    # Layers start from the same metrics but do not share them.
    assert "flush" not in preset.derived_metrics["reader_posix"]
    assert "flush" not in DERIVED_POSIX_METRICS
    with pytest.raises(ConfigError, match=r"use \+analyzer.preset.layer_defs.new="):
        load_config(["analyzer/preset=dlio", "analyzer.preset.layer_defs.new=x"])


def test_undeclared_cluster_arguments_reach_the_cluster_class(monkeypatch):
    config = load_config(["cluster=local", "+cluster.protocol=tcp", "+cluster.a=1", "+cluster.b=[1.5,true,null,x]"])
    monkeypatch.setitem(cluster_module._CLUSTER_CLASSES, LocalClusterConfig, dict)
    kwargs = cluster_module.build_cluster(config.cluster)
    assert (kwargs["protocol"], kwargs["a"], kwargs["b"]) == ("tcp", 1, [1.5, True, None, "x"])
    assert "extra" not in kwargs


def test_job_queue_arguments_are_plain_containers(monkeypatch):
    config = load_config(
        ["cluster=slurm", 'cluster.job_extra_directives=["--account=x"]', "cluster.scheduler_options.host=h"]
    )
    monkeypatch.setitem(cluster_module._CLUSTER_CLASSES, SLURMClusterConfig, dict)
    kwargs = cluster_module.build_cluster(config.cluster)
    assert kwargs["job_extra_directives"] == ["--account=x"]
    assert kwargs["scheduler_options"] == {"dashboard_address": None, "host": "h"}


@pytest.mark.parametrize("option", CONFIG_GROUPS["output"])
def test_every_output_option_builds(option):
    config = load_config([f"output={option}"]).output
    assert build_output(config).root_only is True


def test_every_cluster_option_has_a_class():
    options = {**CONFIG_GROUPS["cluster"], **CLUSTER_APP_GROUPS["cluster"]}
    assert set(options.values()) == set(cluster_module._CLUSTER_CLASSES)


def test_every_config_class_is_an_option():
    def subclasses(cls):
        return {s for c in cls.__subclasses__() for s in {c, *subclasses(c)}}

    options = {cls for group in CONFIG_GROUPS.values() for cls in group.values()}
    declared = subclasses(ClusterConfig) | subclasses(OutputConfig)
    assert declared - options == {config_module.JobQueueClusterConfig}


def test_paths_default_to_the_run_directory():
    config = resolve_config(load_config(["run_dir=/r", "output=json"]))
    assert config.analyzer.checkpoint_dir == "/r/checkpoints"
    assert config.output.file_path == "/r/dfanalyzer_output.json"
    assert resolve_config(load_config(["run_dir=/r", "output=file"])).output.path == "/r"
    kept = resolve_config(load_config(["run_dir=/r", "output=file", "output.path=/o", "analyzer.checkpoint_dir=/c"]))
    assert (kept.output.path, kept.analyzer.checkpoint_dir) == ("/o", "/c")


def test_external_cluster_needs_an_address():
    with pytest.raises(ConfigError, match="cluster.scheduler_address"):
        resolve_config(load_config(["cluster=external"]))


def test_local_directory_follows_the_environment(monkeypatch):
    monkeypatch.setenv("USER", "me")
    monkeypatch.setenv("TMPDIR", "/t")
    monkeypatch.delenv("DFTRACER_DASK_LOCAL_DIR", raising=False)
    assert load_config().cluster.local_directory == "/t/dftracer-me/0"
    monkeypatch.setenv("DFTRACER_DASK_LOCAL_DIR", "/d")
    assert load_config().cluster.local_directory == "/d/dftracer-me/0"


def test_hydra_run_directory_keys_still_work():
    with pytest.warns(FutureWarning, match="use run_dir="):
        config = load_config(["hydra.run.dir=/r", "hydra.runtime.output_dir=/r"])
    assert config.run_dir == "/r"
    with pytest.raises(ConfigError, match="differ"):
        load_config(["hydra.run.dir=/r", "hydra.runtime.output_dir=/s"])


@pytest.mark.parametrize(
    "make",
    [
        lambda: Config(run_dir=3),
        lambda: Config(view_types="time_range"),
        lambda: Config(trace_pth="/x"),
        lambda: Config(cluster=DFTracerAnalyzerConfig()),
        lambda: LocalClusterConfig(n_workers=0),
        lambda: AnalyzerPresetConfigPOSIX(layer_defs={"posix": 1}),
        lambda: setattr(Config(), "log_level", "loud"),
    ],
)
def test_config_made_in_python_is_checked(make):
    with pytest.raises(ValidationError):
        make()


def test_config_keeps_the_class_of_its_options():
    config = Config(cluster=LocalClusterConfig(n_workers=2), analyzer=DFTracerAnalyzerConfig(assign_epochs=True))
    assert isinstance(config.cluster, LocalClusterConfig)
    assert config.cluster.n_workers == 2
    assert config.analyzer.assign_epochs is True


def test_init_takes_a_config_object_and_leaves_it_unchanged(tmp_path):
    config = Config(
        analyzer=DFTracerAnalyzerConfig(checkpoint=False, preset=AnalyzerPresetConfigPOSIX()),
        cluster=InProcessClusterConfig(),
        run_dir=str(tmp_path),
    )
    before = dc.asdict(config)
    dfa = init_analyzer(config)
    assert dc.asdict(config) == before
    assert dfa.analyzer.preset == config.analyzer.preset
    assert dfa.analyzer.preset is not dfa.config.analyzer.preset
    with pytest.raises(ConfigError, match="trace_path"):
        dfa.analyze_trace()
    dfa.shutdown()


def test_old_python_names_still_work(tmp_path):
    with pytest.warns(FutureWarning, match="use init_analyzer"):
        dfa = init_with_hydra(hydra_overrides=["cluster=none", f"run_dir={tmp_path}"])
    with pytest.warns(FutureWarning, match="use config"):
        assert dfa.hydra_config is dfa.config
    dfa.shutdown()


def test_one_string_is_not_a_list_of_overrides():
    with pytest.raises(TypeError, match="list of overrides"):
        init_analyzer("trace_path=/x")


def test_build_analyzer_refuses_an_unknown_config():
    with pytest.raises(ConfigError, match="AnalyzerConfig"):
        build_analyzer(config_module.AnalyzerConfig())


def test_printed_config_is_yaml_and_names_the_options(tmp_path):
    config = load_config(["cluster=none", "analyzer/preset=ai"])
    text = format_config(config, CONFIG_GROUPS)
    assert text.startswith("# analyzer=dftracer\n# analyzer/preset=ai\n# cluster=none\n# output=console\n")
    path = tmp_path / "config.yaml"
    path.write_text(text)
    assert load_yaml(str(path)) == dc.asdict(config)


@pytest.mark.parametrize(
    "args, message",
    [
        ([], "trace_path=<path to the traces> is required"),
        (["trace_path=/x", "cluster=nope"], "unknown cluster option 'nope'"),
    ],
)
def test_cli_reports_a_config_error_without_a_traceback(tmp_path, args, message):
    result = subprocess.run(
        [sys.executable, "-m", "dftracer.analyzer", *args], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 2
    assert message in result.stderr
    assert "Traceback" not in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_hydra_is_not_imported():
    code = (
        "import sys, dftracer.analyzer.__main__; "
        "print([m for m in sys.modules if m.split('.')[0] in ('hydra', 'omegaconf', 'antlr4')])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_yaml_reads_exponents_and_refuses_duplicate_keys(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("a: 1e-9\nb: 2026-01-02\nc: 3\nd: 1.5e3\n")
    assert load_yaml(str(path)) == {"a": 1e-9, "b": "2026-01-02", "c": 3, "d": 1500.0}
    path.write_text("")
    assert load_yaml(str(path)) == {}
    path.write_text("a: 1\na: 2\n")
    with pytest.raises(Exception, match="duplicate key a"):
        load_yaml(str(path))
