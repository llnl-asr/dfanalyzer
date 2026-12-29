"""Dask takes most of a second to load, so only a run that needs a cluster loads it."""

import subprocess
import sys

import pytest

pytestmark = [pytest.mark.smoke, pytest.mark.full]

HEAVY = ("dask", "distributed", "dask_jobqueue", "numpy", "pandas", "IPython")
HYDRA = ("hydra", "omegaconf", "antlr4")


def loaded_after(code: str, *args: str) -> set:
    """The top-level modules that a new process has loaded when `code` is done."""
    script = f"import sys\n{code}\nprint('LOADED', *{{m.split('.')[0] for m in sys.modules}})"
    result = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr[-3000:]
    return set(result.stdout.rpartition("LOADED")[2].split())


def test_command_line_loads_neither_dask_nor_the_frame_library():
    code = "from dftracer.analyzer import cli\ntry: cli.main()\nexcept SystemExit: pass"
    for args in (["--help"], ["/x", "--preset", "dlio", "--cluster", "slurm", "--print-config"]):
        assert not loaded_after(code, *args) & {*HEAVY, *HYDRA, "structlog"}
    loaded_after("from dftracer.analyzer import cli\nassert 'dftracer.utils' not in sys.modules")


def test_package_does_not_load_dask():
    assert not loaded_after("from dftracer.analyzer import init_analyzer") & {*HEAVY, *HYDRA}


@pytest.mark.parametrize("cluster", ["none", "auto"])
def test_run_in_this_process_does_not_load_dask(tmp_path, trace_copy, cluster):
    code = "from dftracer.analyzer.cli import main\nmain()"
    args = [trace_copy("dftracer-ai"), "--cluster", cluster, "--run-dir", str(tmp_path / "run")]
    views = ["--view-types", "time_range,proc_name", "--set", "logical_view_types=true", "--set", "facts.enabled=true"]
    assert not loaded_after(code, *args, *views) & set(HEAVY)


def test_auto_loads_dask_when_the_trace_is_over_the_budget(tmp_path, trace_copy):
    code = "from dftracer.analyzer.cli import main\nif __name__ == '__main__': main()"
    args = [trace_copy("dftracer-posix"), "--run-dir", str(tmp_path / "run"), "--set", "cluster.max_bytes=0"]
    small = ["--set", "cluster.n_workers=1", "--set", "cluster.processes=false"]
    loaded = loaded_after(code, *args, *small)
    assert "distributed" in loaded
    assert "dask_jobqueue" not in loaded
