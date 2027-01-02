.. _configuration:

Configuration
=============

This reference guide documents all the configuration parameters available in
DFAnalyzer. These parameters control the behavior of analyzers, outputs, and
cluster configurations.

Setting Parameters
------------------

The common parameters have a flag, and ``--set key=value`` sets any of them:

.. code-block:: bash

   dfanalyzer path/to/traces --preset dlio --cluster slurm --format json -o result.json
   dfanalyzer path/to/traces --cluster slurm --set cluster.cores=32 --set cluster.memory=64GB

Repeat ``--set`` for each parameter. Write a list as ``[a,b]``, a dictionary as ``{key: value}`` and no
value as ``null``.

To keep parameters in a file, give it with ``--config``. Flags and ``--set`` win over the file:

.. code-block:: yaml

   # run.yaml
   preset: dlio
   cluster:
     kind: slurm
     cores: 16
     job_extra_directives: ["--account=myproject"]

.. code-block:: bash

   dfanalyzer path/to/traces --config run.yaml --set cluster.cores=32

Each run writes ``config.yaml`` to its run directory. Pass that file to ``--config`` to repeat the run.

``dfanalyzer --help`` lists the flags, and all parameters with their defaults.
``--print-config`` with your other arguments prints the resulting parameters and exits.
A wrong key or value stops the run before any work starts, with a message that names it.

In Python, pass the same ``key=value`` settings to ``init_analyzer``, or a ``Config``.
A ``Config`` is a `pydantic <https://docs.pydantic.dev>`_ model, so your editor can check it, and it is
checked when you make it and when you set a field:

.. code-block:: python

   from dftracer.analyzer import Preset, init_analyzer
   from dftracer.analyzer.config import Config, SLURMClusterConfig

   dfa = init_analyzer(["trace_path=path/to/traces", "preset=dlio", "cluster=slurm"])

   dfa = init_analyzer(
       Config(
           trace_path="path/to/traces",
           preset=Preset(extends="dlio"),
           cluster=SLURMClusterConfig(cores=32),
       )
   )

Changes from the Hydra-based versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Earlier versions used `Hydra <https://hydra.cc>`_. These are different now:

- The command line needs a flag or ``--set`` for each parameter. An argument in the old form, such as
  ``cluster=slurm`` or ``analyzer/preset=ai``, stops with a message that gives the new form.
- ``preset`` replaces ``analyzer/preset``, ``output.path`` replaces ``output.file_path`` and
  ``output.run_db_path``, and ``cluster.extra.protocol=tcp`` replaces ``+cluster.protocol=tcp``.
- Presets are defined per layer. ``analyzer.preset.layer_defs.reader=...`` is now
  ``preset.layers.reader.where=...``; see :ref:`custom-presets`. In Python, ``Preset(extends="ai")`` replaces ``AnalyzerPresetConfigAI()``.
- ``run_dir`` replaces ``hydra.run.dir`` and ``hydra.runtime.output_dir``.
- ``init_analyzer`` replaces ``init_with_hydra``, and ``config`` replaces ``hydra_config``.
  The old names still work, with a warning, and ``init_with_hydra`` still takes the old parameter names.
  They give a ``Config`` and not an OmegaConf ``DictConfig``, so read it with attributes,
  as in ``dfa.config.preset``, and not with ``["analyzer"]``, ``.get()`` or ``OmegaConf``.
- Other ``hydra.*`` keys, ``--multirun``, ``--config-dir`` and ``${...}`` interpolation are gone.
- ``config.yaml`` in the run directory replaces the ``.hydra`` directory.

Core Parameters
---------------

.. list-table::
   :widths: 25 15 20 40
   :header-rows: 1

   * - Parameter
     - Type
     - Default
     - Description
   * - ``trace_path``
     - string
     - Required
     - Path to the I/O trace data for analysis. On the command line, the argument without a flag.
   * - ``view_types``
     - list[str]
     - ``["time_range"]``
     - A list of perspectives to analyze the data from.
   * - ``run_dir``
     - string
     - ``outputs/<date>/<time>``
     - Directory for the log file, ``config.yaml``, and the checkpoints and output files that are given no path.
   * - ``debug``
     - bool
     - ``false``
     - Enable debug mode.
       Logs everything to the log file and sets ``log_level`` to ``debug``.
   * - ``log_level``
     - string
     - ``warn``
     - Level of the dftracer-utils logger on the terminal.
       Use ``info`` or ``debug`` to see the index and scan steps when something goes wrong.
       The dfanalyzer log file in the run directory always has the full detail.
   * - ``verbose``
     - bool
     - ``false``
     - Enable verbose information display.

Analyzer Configuration
----------------------

How the trace is read and aggregated. The only analyzer is **dftracer**, for DFTracer traces.

Common Analyzer Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 25 15 30 30
   :header-rows: 1

   * - Parameter
     - Type
     - Default
     - Description
   * - ``analyzer.checkpoint``
     - bool
     - ``true``
     - Enable checkpointing of analysis state.
   * - ``analyzer.checkpoint_dir``
     - string
     - ``<run_dir>/checkpoints``
     - Directory for saving checkpoints. Use a dedicated directory for each trace,
       trace group selection and preset. A filename ends in a digest of the view
       types and analysis settings. The header of each table lists the settings,
       and that of a flat view also lists its view key and view types.
   * - ``analyzer.time_approximate``
     - bool
     - ``true``
     - Use approximate time for analysis.
   * - ``analyzer.time_granularity``
     - float
     - Varies
     - Time granularity for analysis (in seconds). Defaults vary by analyzer.
   * - ``analyzer.time_resolution``
     - float
     - Varies
     - Time resolution for the analyzer (in nanoseconds). Defaults vary by analyzer.
   * - ``analyzer.view_materialize_max_bytes``
     - int
     - 268435456
     - Layers whose main view is smaller than this are computed in this process rather than on Dask, which avoids building a task graph for frames that are often only a few dozen rows. Output is identical either way, so a wrong value costs speed, never correctness. Set to ``0`` to keep everything on Dask.

DFTracer Analyzer
~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 25 15 15 45
   :header-rows: 1

   * - Parameter
     - Type
     - Default
     - Description
   * - ``analyzer.time_granularity``
     - float
     - 1
     - Time granularity for DFTracer (in seconds).
   * - ``analyzer.time_resolution``
     - float
     - 1e6
     - Time resolution for DFTracer (in nanoseconds).

Presets (``--preset``)
----------------------

Presets provide pre-configured settings for different analysis scenarios,
making it easier to analyze common workloads without manual configuration.
They define how raw trace data is structured into layers and what metrics
are derived.

When you do not set ``--preset``, DFAnalyzer picks one from the ``cat`` values in the trace.
It reads them from the trace index, so it does not scan the events.
The choice is written to the log file as ``Detected analyzer preset``.
A preset that you set always wins.

.. list-table::
   :widths: 15 45 40
   :header-rows: 1

   * - Preset
     - For
     - Picked when the trace has
   * - **ai**
     - AI training workloads instrumented with DFTracer's AI logging helpers.
       Its layers key off the ``ai_root`` root event and the ``pipeline`` category.
     - ``ai_root`` or ``pipeline``
   * - **dlio**
     - Workloads from the `DLIO benchmark <https://github.com/argonne-lcf/dlio_benchmark>`_.
       Its layers key off ``DLIOBenchmark.*`` function names.
     - ``reader``, ``data_loader``, ``checkpoint``, ``ai_framework`` or ``dlio_benchmark``
   * - **posix**
     - General POSIX I/O workloads.
     - ``POSIX`` or ``STDIO``
   * - **auto**
     - Any other trace.
       It adds an ``app`` boundary layer and one layer for each distinct ``cat``.
     - none of the above

The first row that matches wins.
Set a preset yourself like this:

.. code-block:: bash

   dfanalyzer path/to/traces --preset ai

.. _custom-presets:

Custom presets
~~~~~~~~~~~~~~

A preset is a YAML file. The ones above are in ``python/dftracer/analyzer/configs/presets``.
Write your own with only the differences, and give its path:

.. code-block:: yaml

   # my_preset.yaml
   extends: dlio
   layers:
     reader:                          # change a layer: the fields not given here stay
       where: 'cat == "my_reader"'
     reader_lustre:                   # add a layer
       parent: reader
       where: 'cat == "posix_reader_lustre"'
       io: true
     data_loader_fork: null           # remove a layer

.. code-block:: bash

   dfanalyzer path/to/traces --preset ./my_preset.yaml

``extends`` takes the name of a preset or a path relative to the file. Leave it out to define every
layer yourself. The first layer is the time boundary: the times of all layers are also given as
fractions of its time.

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Field of a layer
     - Meaning
   * - ``where``
     - Condition on the columns of the events, such as ``cat`` and ``func_name``. ``null`` matches every event.
   * - ``parent``
     - Layer that this one is part of. Its times are also given as fractions of the parent's.
   * - ``is_async``
     - ``true`` for work next to the ``compute`` layer. The time that compute does not cover is then given too.
   * - ``io``
     - ``true`` for sizes and the standard I/O metrics, such as ``read``, ``write`` and ``metadata``.
   * - ``sizes``
     - ``true`` for sizes without those metrics.
   * - ``metrics``
     - Further metrics: a name and the condition of the events that count. ``null`` removes one.
   * - ``size_metrics``
     - Names in ``metrics`` that have a size too.

   * - ``measured``
     - ``false`` for a layer that only the diagnosis needs. It gets no metrics and needs no ``where``.
   * - ``role``, ``title``, ``filter``, ``suggestion``
     - For the diagnosis. See :ref:`export-layers`.

Next to ``layers``, a preset can have ``discover_layers``, ``logical_views`` and ``additional_metrics``.
``Preset`` in ``dftracer.analyzer.presets`` describes them.

For one change you need no file. This changes a layer of the preset that is picked from the trace:

.. code-block:: bash

   dfanalyzer path/to/traces --set 'preset.layers.reader.where=cat == "my_reader"'

.. _export-layers:

Layers for the diagnosis
~~~~~~~~~~~~~~~~~~~~~~~~

DFDiagnoser ranks what costs a run its time, straight from the trace. It has a short list of layers for
AI training, and one for file I/O in any other program. To diagnose with the layers of a preset instead,
write them next to the traces first:

.. code-block:: bash

   dfanalyzer path/to/traces --export-layers
   dfdiagnoser-bottlenecks path/to/traces

The first command analyzes nothing. It writes ``path/to/traces/.dftracer/layers.pfw.gz``, with one row for
each layer that has a ``role``. The packaged presets ``ai`` and
``posix`` have them. These fields describe such a layer:

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Field of a layer
     - Meaning
   * - ``role``
     - ``run`` for the part of the run to judge, ``step`` for one step of it, ``compute`` for the useful work,
       ``blocking`` for what stops the application, and ``background`` for work that only matters while the
       layer above it is blocking. A preset needs one ``run`` and one ``compute`` layer, or neither, as in ``posix``:
       then the part of the run that does I/O is judged.
   * - ``title``
     - What to call a problem in this layer.
   * - ``filter``
     - The events of the layer, as a dftracer-utils filter on the trace. It uses the names in the trace,
       such as ``name`` and ``cat == "POSIX"``. When you change ``where`` in a preset that extends another,
       check whether ``filter`` has to change too.
   * - ``suggestion``
     - What to try when the layer costs time. Optional.

For example, this preset also reports the time that training stops to load validation samples:

.. code-block:: yaml

   # my_app.yaml
   extends: ai
   layers:
     validation:
       measured: false
       role: blocking
       title: Validation loads its own data
       filter: 'name == "item" and cat == "data" and args.level == 4'

.. code-block:: bash

   dfanalyzer path/to/traces --preset ./my_app.yaml --export-layers

Output Configuration
--------------------

Control how analysis results are presented and stored. You can select an output
format using ``--format <kind>``.

Common Output Parameters
~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :widths: 25 15 15 45
   :header-rows: 1

   * - Parameter
     - Type
     - Default
     - Description
   * - ``output.compact``
     - bool
     - ``false``
     - Use compact output format.
   * - ``output.name``
     - string
     - ""
     - Custom name for the output.
   * - ``output.root_only``
     - bool
     - ``true``
     - Only show output on the root process.

Console Output (``--format console``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Prints the analysis summary directly to the console. This is the **default** output.

JSON Output (``--format json``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Saves a JSON summary report to disk. This output includes raw stats, per-view
summary metrics, per-layer metrics, and additional metrics statistics.

.. list-table::
   :widths: 25 15 30 30
   :header-rows: 1

   * - Parameter
     - Type
     - Default
     - Description
   * - ``output.path`` (``-o``)
     - string
     - null
     - JSON output file path. If null, writes to ``<run_dir>/dfanalyzer_output.json``.

CSV Output (``--format csv``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Saves the analysis results to a set of CSV files in the output directory.

SQLite Output (``--format sqlite``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Saves the analysis results to a SQLite database file.

.. list-table::
   :widths: 25 15 30 30
   :header-rows: 1

   * - Parameter
     - Type
     - Default
     - Description
   * - ``output.path`` (``-o``)
     - string
     - null
     - Path to the SQLite database file. If null, a new file is created.

Cluster Configuration
---------------------

Configure how DFAnalyzer executes: on a Dask cluster, or in the calling process.
Select a cluster type with ``--cluster <kind>``.

Automatic (``--cluster auto``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The **default**. Analyses the trace in the calling process when it is small
enough, and starts a local cluster when it is not.

The trace is scanned here first and the aggregated result measured against
``cluster.max_bytes``. Under the budget, that scan is used as-is and no cluster
is ever built, which avoids roughly 2.2 seconds of setup and teardown. Over it,
the scan is discarded, a ``LocalCluster`` is started, and the read is redone
across its workers. Results are identical either way.

The budget is compared against the *aggregated* frames (columns and index), not the size of the
traces on disk. The C++ indexer aggregates before Python sees anything, and how
far it collapses the trace depends on time buckets, processes and categories
rather than bytes — across the bundled fixtures the ratio between the two varies
about twentyfold, so no threshold on file size predicts it.

.. list-table::
   :widths: 25 15 15 45
   :header-rows: 1

   * - Parameter
     - Type
     - Default
     - Description
   * - ``cluster.max_bytes``
     - int
     - 268435456
     - Bytes of the aggregated frames that may be analysed in process. Above this, a local cluster is started.
   * - ``cluster.n_workers``
     - int
     - null
     - Workers to start *if* a cluster turns out to be needed.
   * - ``cluster.memory_limit``
     - int
     - null
     - Memory limit per worker, if a cluster is started.

.. note::

   The budget bounds what is *processed* in this process, not what is read into
   it. An oversized trace is aggregated here once before being handed to the
   cluster, because checking part-way through the scan would mean scanning each
   file group separately — several times slower, since each group is a full
   scan of the index. Traces whose files are more than fifty times the budget
   skip the attempt entirely. If you already know a trace is large, naming
   ``--cluster local`` or a job-queue cluster avoids the wasted scan.

Local Cluster (``--cluster local``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Always runs a Dask cluster on the local machine, whatever the trace size.

.. list-table::
   :widths: 25 15 15 45
   :header-rows: 1

   * - Parameter
     - Type
     - Default
     - Description
   * - ``cluster.n_workers``
     - int
     - null
     - Number of Dask workers. Defaults to the number of CPU cores.
   * - ``cluster.memory_limit``
     - int
     - null
     - Memory limit per worker (e.g., "8GB").

In-Process (``--cluster none``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Runs the analysis in the calling process, with no scheduler and no workers,
unconditionally — unlike ``--cluster auto``, it never falls back to a cluster.

Layers small enough to materialise are already computed in this process rather than on
Dask (see ``analyzer.view_materialize_max_bytes``), so for a small trace the
cluster is mostly orchestration. On the ``dftracer-ai`` fixture, cluster setup
and teardown alone account for roughly 2.2 seconds of a 14.4 second run.

.. code-block:: bash

   dfanalyzer /path/to/traces --cluster none

Results are identical to a clustered run — the same code path is used, with
this process acting as the single worker. Prefer this for small traces,
interactive exploration, and hosted deployments where spawning worker
processes is undesirable.

.. warning::

   Not suitable for traces too large to aggregate in a single process. The
   whole trace is read here rather than staying spread across workers, so
   memory is bounded by one machine. Use ``--cluster local`` or a
   job-queue cluster at scale.

Note that this mode consolidates memory rather than reducing it: a local
cluster keeps its workers in separate processes, so their memory does not
count against the driver's.

Takes no parameters beyond ``cluster.local_directory``.

Slurm Cluster (``--cluster slurm``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For environments using the Slurm workload manager.

.. list-table::
   :widths: 25 15 15 45
   :header-rows: 1

   * - Parameter
     - Type
     - Default
     - Description
   * - ``cluster.processes``
     - int
     - 1
     - Number of Slurm jobs (nodes) to request.
   * - ``cluster.cores``
     - int
     - 16
     - Cores per job.
   * - ``cluster.memory``
     - string
     - null
     - Memory per job (e.g., "24GB").
   * - ``cluster.job_extra_directives``
     - list[str]
     - []
     - Additional directives for the Slurm job script (e.g., ``["--account=<name>", "--partition=<name>"]``).

LSF Cluster (``--cluster lsf``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For environments using the LSF workload manager.

PBS Cluster (``--cluster pbs``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
