"""Where the work runs: in this process or on a Dask cluster.

Dask is loaded only when a cluster is started or connected to, as that takes most of a second.
"""

from __future__ import annotations

import asyncio
import os
import socket
import structlog
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional, Union

from .config import CLUSTER_RESTART_TIMEOUT_SECONDS, ClusterConfig

if TYPE_CHECKING:
    from dask_jobqueue import LSFCluster, PBSCluster, SLURMCluster
    from distributed import Client, LocalCluster


logger = structlog.get_logger()


def active_client() -> Client | None:
    """The active Dask client, or None. There can only be one when `distributed` is loaded already."""
    distributed = sys.modules.get("distributed")
    if distributed is None:
        return None
    try:
        return distributed.get_client()
    except ValueError:
        return None


def is_dask_client(client: object) -> bool:
    distributed = sys.modules.get("distributed")
    return distributed is not None and isinstance(client, distributed.Client)


@dataclass
class ExternalCluster:
    restart_on_connect: Optional[bool]
    scheduler_address: str
    local_directory: Optional[str]


def connect_external(cluster: ExternalCluster) -> Client:
    """Connect to an external cluster and wait until it has at least one worker.

    Raises `TimeoutError` when no worker arrives within
    `CLUSTER_RESTART_TIMEOUT_SECONDS`. Without this check an empty cluster is
    accepted and the first submitted task waits forever.
    """
    from distributed import Client

    client = Client(cluster.scheduler_address)
    if cluster.restart_on_connect:
        client.restart(timeout=CLUSTER_RESTART_TIMEOUT_SECONDS)
    try:
        client.wait_for_workers(1, timeout=CLUSTER_RESTART_TIMEOUT_SECONDS)
    except (TimeoutError, asyncio.TimeoutError) as e:
        client.close()
        raise TimeoutError(
            f"external Dask cluster at {cluster.scheduler_address} has no worker "
            f"after {CLUSTER_RESTART_TIMEOUT_SECONDS}s"
        ) from e
    return client


@dataclass
class AutoCluster:
    """Marker for `cluster=auto` -- see `AutoClusterConfig`.

    Holds the settings a `LocalCluster` would be built with, in case the trace
    turns out to be too large to analyse in one process.
    """

    max_bytes: int = 256 * 1024 * 1024
    host: Optional[str] = None
    memory_limit: Optional[int] = None
    n_workers: Optional[int] = None
    processes: Optional[bool] = True
    silence_logs: Optional[int] = None
    local_directory: Optional[str] = None

    def build_cluster(self) -> LocalCluster:
        from distributed import LocalCluster

        kwargs = {
            "host": self.host,
            "memory_limit": self.memory_limit,
            "n_workers": self.n_workers,
            "processes": self.processes,
            "local_directory": self.local_directory,
        }
        if self.silence_logs is not None:
            kwargs["silence_logs"] = self.silence_logs
        return LocalCluster(**{k: v for k, v in kwargs.items() if v is not None})

    def close(self) -> None:
        """The cluster, if one was ever built, is owned and closed by AutoClient."""


@dataclass
class InProcessCluster:
    """Marker for "no cluster at all" -- see `InProcessClusterConfig`.

    Carries no scheduler, so `dfanalyzer-cluster` cannot serve it; it exists
    only so `none` is a cluster choice like any other.
    """

    local_directory: Optional[str] = None

    def close(self) -> None:
        """Nothing was started, so nothing needs stopping."""


# Keyword arguments `Client.submit` accepts to place and schedule a task. They
# describe *where* work runs, which is meaningless once it runs here, so
# NullClient drops them rather than passing them to the function.
_SCHEDULING_KWARGS = frozenset(
    {
        "actor",
        "actors",
        "allow_other_workers",
        "fifo_timeout",
        "key",
        "priority",
        "pure",
        "resources",
        "retries",
        "workers",
    }
)


class NullClient:
    """A `Client`-shaped object that runs work here and now.

    The analyzer talks to a Dask client in a handful of places -- submitting
    scans, gathering partials, scheduling checkpoint writes. Rather than teach
    each of those to ask "is there a cluster?", this satisfies the same calls
    synchronously, so one code path serves both modes.

    `submit` returns the function's result rather than a future. That is what
    lets the shim disappear: Dask resolves futures to values before calling a
    function, so a caller that submits a "future" here and passes it to another
    `submit` sees exactly what it would have seen from a real client. `gather`
    is then the identity.

    `is_distributed` is the one thing callers may legitimately branch on --
    reading a trace, for instance, has to scan locally instead of fanning the
    work out to workers that do not exist.
    """

    is_distributed = False

    def submit(self, fn, *args, **kwargs):
        for key in _SCHEDULING_KWARGS:
            kwargs.pop(key, None)
        return fn(*args, **kwargs)

    def gather(self, futures, **kwargs):
        """Identity: `submit` already returned values, not futures."""
        if isinstance(futures, (list, tuple)):
            return list(futures)
        return futures

    def compute(self, collections, sync=True, **kwargs):
        """Compute now, whatever `sync` says -- there is nowhere to defer to."""
        import dask

        return dask.compute(collections)[0]

    def cancel(self, *args, **kwargs) -> None:
        """Work is finished by the time anything could cancel it."""

    def nthreads(self, *args, **kwargs) -> dict:
        """This process is the one worker, keyed as in `run`."""
        return {"in-process": 1}

    def scheduler_info(self, *args, **kwargs) -> dict:
        """No scheduler, so no workers."""
        return {"workers": {}}

    def run(self, fn, *args, **kwargs) -> dict:
        """Run a worker-setup function against this process instead."""
        return {"in-process": fn(*args, **kwargs)}

    def restart(self, *args, **kwargs) -> None:
        """No workers to restart."""

    def close(self, *args, **kwargs) -> None:
        """Nothing to disconnect from."""

    def shutdown(self, *args, **kwargs) -> None:
        """Nothing to shut down."""


class AutoClient:
    """Runs in-process until the trace proves too big, then starts a cluster.

    Begins as a `NullClient` and forwards everything to it. `promote()` builds a
    `LocalCluster`, connects a real `Client`, and swaps it in -- *in place*, so
    every reference already handed out (notably `Analyzer.dask_client`) keeps
    working and starts talking to the cluster.

    The caller decides when to promote, because only it can see how much data
    the scan is producing; `max_bytes` is carried here so it has the budget to
    compare against.
    """

    can_promote = True

    # How much larger than the budget the traces may be on disk before the
    # in-process attempt is abandoned without scanning at all. Deliberately
    # loose: across the bundled fixtures the aggregated result runs between 0.3x
    # and 2.8x the bytes on disk, so this sits an order of magnitude above
    # anything observed. It guards against exhausting memory during the scan
    # itself; it is not an attempt to predict the aggregated size.
    on_disk_budget_factor = 50

    def __init__(self, cluster: AutoCluster) -> None:
        self.max_bytes = cluster.max_bytes
        self._spec = cluster
        self._impl = NullClient()
        self._cluster: Optional[LocalCluster] = None

    @property
    def is_distributed(self) -> bool:
        return self._cluster is not None

    def accepts_estimate(self, on_disk_bytes: int) -> bool:
        """Whether a scan is worth attempting here, judged before doing one.

        Callers pass whatever cheap upper bound they have. Rejecting promotes,
        so the caller can simply stop and submit its work as usual.
        """
        if on_disk_bytes <= self.max_bytes * self.on_disk_budget_factor:
            return True
        logger.info(
            "traces far larger than the in-process budget, starting a cluster unscanned",
            on_disk_bytes=on_disk_bytes,
            max_bytes=self.max_bytes,
        )
        self.promote()
        return False

    def accepts(self, nbytes: int) -> bool:
        """Whether this much aggregated data should be handled in process.

        The workload fits only when its peak (~3x the aggregated bytes: gathered
        partials + groupby intermediate + result) stays under available memory,
        i.e. the aggregated bytes are under ~1/3 of it. `max_bytes` is an extra
        hard cap. Rejecting promotes, so a caller that has already scanned can
        drop what it holds and re-submit through the cluster; the warning tells a
        manual-cluster user how much memory or how many nodes they need.
        """
        if self._fits(nbytes):
            return True
        self._reject(nbytes)
        return False

    def _fits(self, nbytes: int) -> bool:
        from dftracer.utils.runtime import memory_budget_advice

        advice = memory_budget_advice(nbytes)
        if not advice.fits:
            logger.warning(
                advice.warning,
                scanned_bytes=nbytes,
                suggested_nodes=advice.suggested_nodes,
            )
        if advice.fits and nbytes <= self.max_bytes:
            logger.info("analysing in process", scanned_bytes=nbytes, max_bytes=self.max_bytes)
            return True
        return False

    def _reject(self, nbytes: int) -> None:
        logger.info(
            "trace too large to analyse in process, starting a cluster",
            scanned_bytes=nbytes,
            max_bytes=self.max_bytes,
        )
        self.promote()

    def gather_within_budget(self, submit, on_disk_bytes, nbytes) -> list:
        """Run `submit()` and gather it in process when it fits, else on a new cluster.

        `submit` makes the futures and may run twice: in process first, then
        again after a promote. `on_disk_bytes()` is a cheap upper bound of the
        input size, and `nbytes(results)` sizes the gathered results.
        """
        if self.accepts_estimate(on_disk_bytes()):
            results = self.gather(submit())
            size = nbytes(results)
            if self._fits(size):
                return results
            # Free the rejected result before the cluster starts and the rerun
            # builds its replacement.
            results = None
            self._reject(size)
        return self.gather(submit())

    def promote(self):
        """Start a real cluster and route everything to it from here on."""
        if self._cluster is None:
            from dftracer.utils.dask import register_auto_thread_plugin
            from distributed import Client

            self._cluster = self._spec.build_cluster()
            self._impl = Client(self._cluster)
            register_auto_thread_plugin()
        return self._impl

    def close(self, *args, **kwargs) -> None:
        self._impl.close(*args, **kwargs)
        if self._cluster is not None:
            self._cluster.close()
            self._cluster = None

    def __getattr__(self, name):
        # Only consulted for names not found on the instance or class, so the
        # attributes above keep their own meaning and the rest -- submit,
        # gather, compute, cancel, nthreads, run -- follow whichever client is
        # currently in charge.
        return getattr(self._impl, name)


def gather_within_budget(client, submit, on_disk_bytes, nbytes) -> list:
    """Gather `submit()` on `client`. An `AutoClient` may run it twice; see its method."""
    if isinstance(client, AutoClient):
        return client.gather_within_budget(submit, on_disk_bytes, nbytes)
    return client.gather(submit())


if TYPE_CHECKING:
    ClientType = Union[AutoClient, NullClient, Client]
    ClusterType = Union[
        AutoCluster, ExternalCluster, InProcessCluster, LocalCluster, LSFCluster, PBSCluster, SLURMCluster
    ]


def cluster_class(kind: str) -> Callable[..., ClusterType]:
    """What a cluster config of this `kind` starts, or the marker for one that is not started here."""
    if kind == "auto":
        return AutoCluster
    if kind == "external":
        return ExternalCluster
    if kind == "none":
        return InProcessCluster
    if kind == "local":
        from distributed import LocalCluster

        return LocalCluster
    from dask_jobqueue import LSFCluster, PBSCluster, SLURMCluster

    return {"lsf": LSFCluster, "pbs": PBSCluster, "slurm": SLURMCluster}[kind]


def default_local_directory() -> str:
    """Dask worker scratch dir: DFTRACER_DASK_LOCAL_DIR, then TMPDIR, then /tmp, under a per-user subpath."""
    root = os.environ.get("DFTRACER_DASK_LOCAL_DIR", os.environ.get("TMPDIR", "/tmp"))
    return f"{root}/dftracer-{os.environ.get('USER', 'anon')}/0"


def build_cluster(config: ClusterConfig) -> ClusterType:
    """Start the cluster `config` describes, or make the marker for one that is not started here."""
    kwargs = config.model_dump(exclude={"kind", "extra"})
    if config.kind not in ("external", "none") and config.local_directory is None:
        kwargs["local_directory"] = default_local_directory()
    if "scheduler_options" in kwargs and kwargs["scheduler_options"]["host"] is None:
        kwargs["scheduler_options"]["host"] = socket.gethostname()
    kwargs.update(getattr(config, "extra", {}))
    return cluster_class(config.kind)(**kwargs)


def connect_cluster(cluster: ClusterType) -> ClientType:
    """The client that runs work on `cluster`."""
    if isinstance(cluster, AutoCluster):
        return AutoClient(cluster)
    if isinstance(cluster, InProcessCluster):
        return NullClient()
    if isinstance(cluster, ExternalCluster):
        return connect_external(cluster)
    from distributed import Client

    return Client(cluster)
