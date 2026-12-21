"""Run descriptions, storage tiers and config features."""
import json
import math

import pytest

from cladia.features import CONFIG_COLUMNS, FEATURE_COLUMNS, config_features, demand_over_supply
from cladia.runconfig import load_run, mount_fstype, storage_tier

HYDRA = """\
workload:
  framework: pytorch
  dataset:
    format: npz
    num_files_train: 168
    num_samples_per_file: 1
    record_length_bytes: 1000
  train:
    computation_time: 0.3
    epochs: 5
  reader:
    read_threads: 4
    batch_size: 7
    transfer_size: 262144
  checkpoint:
    checkpoint_folder: /tmp/ckpt
    epochs_between_checkpoints: 2
"""


def write_run(tmp_path, **fields):
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra" / "config.yaml").write_text(HYDRA)
    (tmp_path / "run.json").write_text(json.dumps(dict(dlio_config=".hydra/config.yaml", **fields)))
    return load_run(tmp_path)


def test_dlio_config_fills_unset_fields(tmp_path):
    run = write_run(tmp_path, batch_size=16, checkpoint={"tier": "shared"})
    assert run["preset"] == "dlio"
    assert run["workers"] == 4 and run["read_threads"] == 4 and run["epochs"] == 5
    assert run["batch_size"] == 16                       # run.json wins over DLIO's config
    assert run["dataset.format"] == "npz" and run["checkpoint.every_epochs"] == 2


def test_config_features(tmp_path):
    run = write_run(tmp_path)
    f = config_features(run, nodes=2, ranks=8)
    assert list(f) == CONFIG_COLUMNS
    assert f["config_dataset_format_npz"] == 1 and f["config_dataset_format_jpeg"] == 0
    assert f["config_num_nodes"] == 2 and f["config_num_processes"] == 8
    assert f["config_dataset_bytes_per_node"] == 168 * 1000 / 2
    assert f["config_ckpt_location_tier"] == "local"    # /tmp/ prefix
    assert math.isnan(f["config_prefetch"]) and math.isnan(f["config_ckpt_every_steps"])
    assert f["config_framework"] == "pytorch"


def test_run_json_counts_win_over_trace_counts(tmp_path):
    f = config_features(write_run(tmp_path, nodes=4, ranks=16), nodes=2, ranks=8)
    assert f["config_num_nodes"] == 4 and f["config_num_processes"] == 16


def test_no_format_gives_nan_formats():
    f = config_features({"workers": 2})
    assert all(math.isnan(f[c]) for c in CONFIG_COLUMNS if c.startswith("config_dataset_format_"))
    assert f["config_reader_read_threads"] == 2          # loader workers when no read_threads is given
    assert f["config_ckpt_location_tier"] is None


def test_storage_tier():
    assert storage_tier(fstype="lustre") == "shared" and storage_tier(fstype="nfs4") == "shared"
    assert storage_tier(fstype="tmpfs") == "local" and storage_tier(fstype="xfs") == "local"
    assert storage_tier("/dev/shm/ckpt") == "local"
    assert storage_tier("/scratch/ckpt") is None
    rules = dict(fstypes={}, prefixes=dict(shared=["/scratch/"], local=[]))
    assert storage_tier("/scratch/ckpt", rules=rules) == "shared"
    with pytest.raises(ValueError):
        config_features({"checkpoint.tier": "lustre"})


def test_mount_fstype(tmp_path):
    mounts = tmp_path / "mounts"
    mounts.write_text("rootfs / ext4 rw 0 0\nfs0 /scratch lustre rw 0 0\nfs1 /scratch/x nfs rw 0 0\n")
    assert mount_fstype("/scratch/a/b", mounts) == "lustre"
    assert mount_fstype("/scratch/x/y", mounts) == "nfs"
    assert mount_fstype("/home", mounts) == "ext4"


def test_demand_over_supply():
    f = dict(config_batch_size=4, config_dataset_record_length_bytes=1000, config_num_processes=8,
             config_num_nodes=2, im_compute_per_step_s_med=0.5, ls_posix_read_bw_mean=16000.0)
    assert demand_over_supply(f) == pytest.approx(4 * 1000 * 4 / 0.5 / 16000)
    assert math.isnan(demand_over_supply(dict(f, ls_posix_read_bw_mean=float("nan"))))
    assert math.isnan(demand_over_supply(dict(f, im_compute_per_step_s_med=0.0)))


def test_feature_columns():
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)) == 85
