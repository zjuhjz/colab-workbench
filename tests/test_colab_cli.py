"""Unit tests for Colab CLI output parsers and command builders."""

import pytest

from backend.colab_cli import (
    build_new_cmd,
    build_ssh_command_args,
    build_status_cmd,
    build_stop_cmd,
    build_url_cmd,
    parse_nvidia_smi_csv,
    parse_sessions_output,
    parse_url_output,
    parse_usage_output,
)


def test_parse_usage_output_standard():
    sample = (
        "Current balance: 1962.43 compute units\n"
        "Usage rate: 1.96/hr\n"
        "Active assignments: 2\n"
    )
    info = parse_usage_output(sample)
    assert info.balance == pytest.approx(1962.43)
    assert info.usage_rate_hourly == pytest.approx(1.96)
    assert info.active_assignments == 2
    assert "1962.43" in info.raw_output


def test_parse_usage_output_zero():
    sample = (
        "Current balance: 0.00 compute units\n"
        "Usage rate: 0.00/hr\n"
        "Active assignments: 0\n"
    )
    info = parse_usage_output(sample)
    assert info.balance == 0.0
    assert info.usage_rate_hourly == 0.0
    assert info.active_assignments == 0


def test_parse_sessions_output_empty():
    assert parse_sessions_output("[colab] No active sessions found on server.\n") == []
    assert parse_sessions_output("[colab] No active sessions.\n") == []


def test_parse_sessions_output_named_and_orphan():
    sample = (
        "[llm-a1b2] m-s-abc123def | Hardware: T4 | Shape: STANDARD | Variant: GPU\n"
        "[?] m-s-orphan999 | Hardware: A100 | Shape: HIGHMEM | Variant: GPU\n"
        "[cpu-box] m-s-cpu001 | Hardware: CPU | Shape: STANDARD | Variant: DEFAULT\n"
    )
    sessions = parse_sessions_output(sample)
    assert len(sessions) == 3

    assert sessions[0].name == "llm-a1b2"
    assert sessions[0].endpoint == "m-s-abc123def"
    assert sessions[0].hardware == "T4"
    assert sessions[0].shape == "STANDARD"
    assert sessions[0].variant == "GPU"
    assert sessions[0].is_orphan is False
    assert sessions[0].target_id == "llm-a1b2"

    assert sessions[1].name == "?"
    assert sessions[1].endpoint == "m-s-orphan999"
    assert sessions[1].hardware == "A100"
    assert sessions[1].shape == "HIGHMEM"
    assert sessions[1].is_orphan is True
    assert sessions[1].target_id == "m-s-orphan999"

    assert sessions[2].hardware == "CPU"


def test_parse_status_output_with_last_execution():
    sample = (
        "[llm-a1b2] m-s-abc123def | Hardware: L4 | Shape: HIGHMEM | Variant: GPU | Status: IDLE\n"
        "  Last Execution: deploy.py | Cell: 2 at 2026-12-09 21:00:00\n"
        "[train-1] m-s-xyz789 | Hardware: A100 | Shape: HIGHMEM | Variant: GPU | Status: BUSY (run.py)\n"
    )
    sessions = parse_sessions_output(sample)
    assert len(sessions) == 2
    assert sessions[0].status == "IDLE"
    assert sessions[0].last_execution == "deploy.py | Cell: 2 at 2026-12-09 21:00:00"
    assert sessions[1].status == "BUSY (run.py)"
    assert sessions[1].last_execution is None


def test_parse_url_output():
    raw = (
        "https://colab.research.google.com/notebooks/empty.ipynb"
        "?dbu=%2Ftun%2Fm%2Fm-s-123#datalabBackendUrl=https://colab.research.google.com/tun/m/m-s-123\n"
    )
    assert parse_url_output(raw) == raw.strip()
    assert parse_url_output("no url here") is None


def test_parse_nvidia_smi_csv():
    csv_out = "Tesla T4, 15360, 1240, 14120, 18, 46, 535.104.05\n"
    res = parse_nvidia_smi_csv("llm-1", csv_out)
    assert res.has_gpu is True
    assert len(res.devices) == 1
    gpu = res.devices[0]
    assert gpu.name == "Tesla T4"
    assert gpu.memory_total_mb == 15360
    assert gpu.memory_used_mb == 1240
    assert gpu.memory_free_mb == 14120
    assert gpu.utilization_gpu_pct == 18
    assert gpu.temperature_c == 46
    assert gpu.driver_version == "535.104.05"

    no_gpu = parse_nvidia_smi_csv("cpu-1", "NO_GPU_FOUND\n")
    assert no_gpu.has_gpu is False
    assert no_gpu.devices == []


def test_build_new_cmd_variants_and_validation():
    assert build_new_cmd("s1", "cpu", None, False, colab_bin="/usr/bin/colab") == [
        "/usr/bin/colab",
        "new",
        "-s",
        "s1",
    ]
    assert build_new_cmd("s1", "cpu", None, True, colab_bin="colab") == [
        "colab",
        "new",
        "-s",
        "s1",
        "--high-mem",
    ]
    assert build_new_cmd("s2", "gpu", "t4", True, colab_bin="colab") == [
        "colab",
        "new",
        "-s",
        "s2",
        "--gpu",
        "T4",
        "--high-mem",
    ]
    # L4 and TPUs are single-shape: --high-mem omitted cleanly
    assert build_new_cmd("s3", "gpu", "L4", True, colab_bin="colab") == [
        "colab",
        "new",
        "-s",
        "s3",
        "--gpu",
        "L4",
    ]
    assert build_new_cmd("s4", "tpu", "V6E1", True, colab_bin="colab") == [
        "colab",
        "new",
        "-s",
        "s4",
        "--tpu",
        "v6e1",
    ]

    with pytest.raises(ValueError, match="Unsupported GPU"):
        build_new_cmd("bad", "gpu", "RTX4090", False, colab_bin="colab")

    with pytest.raises(ValueError, match="Unsupported TPU"):
        build_new_cmd("bad", "tpu", "v2", False, colab_bin="colab")


def test_build_stop_status_url_ssh_cmds():
    assert build_stop_cmd("llm-1", colab_bin="colab") == ["colab", "stop", "-s", "llm-1"]
    assert build_stop_cmd(all_sessions=True, colab_bin="colab") == ["colab", "stop", "--all"]
    assert build_status_cmd("llm-1", colab_bin="colab") == ["colab", "status", "-s", "llm-1"]
    assert build_url_cmd("llm-1", colab_bin="colab") == ["colab", "url", "-s", "llm-1"]
    assert build_ssh_command_args(
        "llm-1",
        ["bash", "-s"],
        force=True,
        identity="~/.ssh/id_ed25519",
        colab_bin="colab",
    ) == ["colab", "ssh", "-s", "llm-1", "--force", "--identity", "~/.ssh/id_ed25519", "--", "bash", "-s"]
