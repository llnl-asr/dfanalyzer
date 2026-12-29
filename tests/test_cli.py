"""The arguments of `dfanalyzer` and `dfanalyzer-cluster`."""

import sys

import pytest
import yaml
from dftracer.analyzer import cli
from dftracer.analyzer.config import load_config

pytestmark = [pytest.mark.smoke, pytest.mark.full]


@pytest.fixture
def run(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)

    def run(*args, main=cli.main):
        monkeypatch.setattr(sys, "argv", ["dfanalyzer", *args])
        try:
            main()
            code = 0
        except SystemExit as e:
            code = e.code
        out, err = capsys.readouterr()
        return code, out, err

    return run


def printed(result):
    code, out, err = result
    assert code == 0, err
    return load_config(["run_dir=/r"], yaml.safe_load(out))


def test_flags_and_settings_make_the_same_config(run):
    flags = run(
        *("/traces", "--preset", "dlio", "--cluster", "slurm", "--format", "json", "-o", "r.json", "--debug"),
        *("--view-types", "time_range,proc_name", "--time-granularity", "5", "--log-level", "info", "--print-config"),
    )
    settings = [
        *("trace_path=/traces", "preset=dlio", "cluster=slurm", "output=json", "output.path=r.json", "debug=true"),
        *("view_types=[time_range,proc_name]", "analyzer.time_granularity=5", "log_level=info"),
    ]
    with_set = run(*(part for s in settings for part in ("--set", s)), "--print-config")
    assert printed(flags) == printed(with_set)
    assert printed(flags).view_types == ["time_range", "proc_name"]


def test_bare_settings_are_refused_with_the_new_form(run, tmp_path):
    code, _, err = run("trace_path=/x", "analyzer/preset=ai", "+cluster.protocol=tcp", "view_types=[a,b]")
    assert code == 2
    now = "--set trace_path=/x --set preset=ai --set cluster.extra.protocol=tcp --set 'view_types=[a,b]'"
    assert f"settings need --set, as in {now}" in err


def test_folder_with_an_equals_sign_is_a_trace_path(run, tmp_path):
    (tmp_path / "bs=4k").mkdir()
    assert printed(run("bs=4k", "--print-config")).trace_path == "bs=4k"


def test_config_file_is_below_the_arguments(run, tmp_path):
    (tmp_path / "run.yaml").write_text("cluster: {kind: slurm, cores: 8, memory: 1GB}\npreset: ai\ndebug: true\n")
    config = printed(
        run("/x", "--config", "run.yaml", "--set", "cluster.cores=32", "--preset", "dlio", "--print-config")
    )
    assert (config.cluster.cores, config.cluster.memory) == (32, "1GB")
    assert (config.preset.name, config.debug, config.trace_path) == ("dlio", True, "/x")


def test_printed_config_can_be_used_as_a_config_file(run, tmp_path):
    first = run("/x", "--preset", "ai", "--cluster", "lsf", "--print-config")
    (tmp_path / "run.yaml").write_text(first[1])
    assert run("--config", "run.yaml", "--print-config") == first


@pytest.mark.parametrize(
    "args, message",
    [
        ([], "the folder of trace files is required"),
        (["/x", "/y"], "expected one trace folder, got 2"),
        (["/x", "--cluster", "nope"], "cluster: unknown kind 'nope'"),
        (["/x", "--cluster", "slurm", "--set", "cluster=local"], "cluster is given twice, as 'slurm' and 'local'"),
        (["/x", "--set", "trace_path=/y"], "trace_path is given twice"),
        (["/x", "--preset", "dilo"], "did you mean 'dlio'"),
        (["/x", "--preset", "mine.yaml"], "preset file does not exist"),
        (["/x", "--config", "none.yaml"], "cannot read --config none.yaml"),
        (["/x", "--format", "console", "-o", "a"], "-o needs --format"),
        (["/x", "-o", "a"], "-o needs --format"),
        (["/x", "--clus", "local"], "unrecognized arguments"),
    ],
)
def test_error_is_reported_without_a_run(run, tmp_path, args, message):
    code, _, err = run(*args)
    assert code == 2
    assert message in err
    assert list(tmp_path.iterdir()) == []


def test_help_lists_the_choices_and_the_defaults(run):
    code, out, _ = run("--help")
    assert code == 0
    assert "ai, auto, dlio, posix" in out
    assert "time_granularity: 1.0" in out


def test_cluster_command(run):
    config = printed(run("--set", "cluster.extra.protocol=tcp", "--print-config", main=cli.cluster_main))
    assert (config.cluster.kind, config.cluster.extra) == ("local", {"protocol": "tcp"})
    code, _, err = run("cluster=local", main=cli.cluster_main)
    assert (code, "--set cluster=local" in err) == (2, True)
    code, _, err = run("--cluster", "none", main=cli.cluster_main)
    assert code == 2
    assert "has no scheduler to serve" in err
