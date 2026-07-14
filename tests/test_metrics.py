# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Unit tests for per-VM resource metrics collection in host-agent.py."""

import json
import os
import pytest
import importlib.util
import sys
import time
from unittest.mock import patch, MagicMock, mock_open
from conftest import make_ddb_table

# Import host-agent with mocked dependencies
_mock_ddb = MagicMock()
_mock_ssm = MagicMock()

with patch("boto3.resource", return_value=_mock_ddb), \
     patch("boto3.client", return_value=_mock_ssm):
    _mock_ddb.Table.side_effect = lambda name: make_ddb_table()
    os.environ.setdefault("BALLOON_ENABLED", "true")
    spec = importlib.util.spec_from_file_location("agent_metrics", "deploy/userdata/host-agent.py")
    agent = importlib.util.module_from_spec(spec)
    sys.modules["agent_metrics"] = agent
    spec.loader.exec_module(agent)


class TestCollectCpu:
    """Test _collect_cpu delta-based CPU calculation."""

    def setup_method(self):
        agent._prev_cpu.clear()

    @pytest.mark.unit
    def test_first_poll_returns_none(self):
        """First poll stores baseline but returns None (no delta yet)."""
        proc_stat = "1234 (firecracker) S 1 1234 1234 0 -1 0 0 0 0 0 500 200 0 0 20 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"
        with patch("subprocess.run") as mock_run, \
             patch("builtins.open", mock_open(read_data=proc_stat)):
            mock_run.return_value = MagicMock(stdout="1234\n", returncode=0)
            result = agent._collect_cpu("t1", "/tmp/fc.sock")
        assert result is None
        assert "t1" in agent._prev_cpu

    @pytest.mark.unit
    def test_second_poll_computes_percentage(self):
        """Second poll computes CPU % from delta."""
        # Set up previous state: 1 second ago, 0 ticks
        agent._prev_cpu["t1"] = (time.time() - 1.0, 0)
        # Current: 50 ticks (utime=30, stime=20) at fields[13] and fields[14]
        fields = ["0"] * 52
        fields[13] = "30"
        fields[14] = "20"
        proc_stat = " ".join(fields)
        with patch("subprocess.run") as mock_run, \
             patch("builtins.open", mock_open(read_data=proc_stat)):
            mock_run.return_value = MagicMock(stdout="1234\n", returncode=0)
            result = agent._collect_cpu("t1", "/tmp/fc.sock")
        # 50 ticks / CLK_TCK / ~1s * 100 ≈ 50%
        expected = (50 / agent.CLK_TCK) * 100
        assert result is not None
        assert abs(result - expected) < 2.0  # Allow small timing variance

    @pytest.mark.unit
    def test_pid_not_found_returns_none(self):
        """If pgrep finds no PID, returns None."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="", returncode=1)
            result = agent._collect_cpu("t1", "/tmp/fc.sock")
        assert result is None

    @pytest.mark.unit
    def test_caps_at_100(self):
        """CPU should not exceed 100%."""
        # Simulate huge tick delta
        agent._prev_cpu["t1"] = (time.time() - 0.01, 0)  # very short interval
        fields = ["0"] * 52
        fields[13] = "99999"
        fields[14] = "99999"
        proc_stat = " ".join(fields)
        with patch("subprocess.run") as mock_run, \
             patch("builtins.open", mock_open(read_data=proc_stat)):
            mock_run.return_value = MagicMock(stdout="1234\n", returncode=0)
            result = agent._collect_cpu("t1", "/tmp/fc.sock")
        assert result == 100.0


class TestCollectMem:
    """Test _collect_mem balloon-based memory reporting."""

    @pytest.mark.unit
    def test_returns_memory_stats(self):
        """Should parse balloon stats into used/total/available."""
        stats = {
            "actual_mib": 512,
            "stats": {
                "available_memory": 2048 * 1024 * 1024,
                "free_memory": 1024 * 1024 * 1024,
                "total_memory": 4096 * 1024 * 1024,
            },
        }
        with patch.object(agent, "_get_balloon_stats", return_value=stats):
            result = agent._collect_mem("/tmp/fc.sock", 4096)
        assert result == {
            "used_mb": 4096 - 2048,
            "total_mb": 4096,
            "available_mb": 2048,
            "balloon_mib": 512,
        }

    @pytest.mark.unit
    def test_no_stats_returns_none(self):
        """If balloon stats unavailable, returns None."""
        with patch.object(agent, "_get_balloon_stats", return_value=None):
            result = agent._collect_mem("/tmp/fc.sock", 4096)
        assert result is None

    @pytest.mark.unit
    def test_fallback_to_vm_mem_mb(self):
        """If total_memory not in stats, falls back to vm_mem_mb."""
        stats = {
            "actual_mib": 0,
            "stats": {
                "available_memory": 1024 * 1024 * 1024,
                "free_memory": 512 * 1024 * 1024,
                "total_memory": 0,
            },
        }
        with patch.object(agent, "_get_balloon_stats", return_value=stats):
            result = agent._collect_mem("/tmp/fc.sock", 8192)
        assert result["total_mb"] == 8192
        assert result["used_mb"] == 8192 - 1024


class TestCollectNet:
    """Test _collect_net TAP device stats reading."""

    def setup_method(self):
        agent._prev_net.clear()

    @pytest.mark.unit
    def test_reads_sysfs_counters(self):
        """Should read TAP device statistics from sysfs."""
        file_data = {"rx_bytes": "1000", "tx_bytes": "2000",
                     "rx_packets": "10", "tx_packets": "20"}

        def fake_open(path, *args, **kwargs):
            for key, val in file_data.items():
                if key in path:
                    return MagicMock(__enter__=lambda s: s,
                                     __exit__=lambda *a: None,
                                     read=lambda v=val: v)
            raise FileNotFoundError(path)

        with patch("builtins.open", side_effect=fake_open):
            result = agent._collect_net("t1", 1)
        assert result["rx_bytes"] == 1000
        assert result["tx_bytes"] == 2000
        assert result["rx_packets"] == 10
        assert result["tx_packets"] == 20

    @pytest.mark.unit
    def test_computes_rate_from_delta(self):
        """Second poll computes rate in KB/s."""
        agent._prev_net["t1"] = (time.time() - 1.0, 0, 0)
        file_data = {"rx_bytes": "10240", "tx_bytes": "20480",
                     "rx_packets": "10", "tx_packets": "20"}

        def fake_open(path, *args, **kwargs):
            for key, val in file_data.items():
                if key in path:
                    return MagicMock(__enter__=lambda s: s,
                                     __exit__=lambda *a: None,
                                     read=lambda v=val: v)
            raise FileNotFoundError(path)

        with patch("builtins.open", side_effect=fake_open):
            result = agent._collect_net("t1", 1)
        assert result["rx_rate_kbps"] == 10.0  # 10240 / 1s / 1024
        assert result["tx_rate_kbps"] == 20.0  # 20480 / 1s / 1024

    @pytest.mark.unit
    def test_missing_tap_returns_none(self):
        """If TAP device files don't exist, returns None."""
        with patch("builtins.open", side_effect=FileNotFoundError):
            result = agent._collect_net("t1", 99)
        assert result is None


class TestCollectDisk:
    """Test _collect_disk subprocess du call."""

    @pytest.mark.unit
    def test_returns_used_bytes(self):
        """Should parse du output."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="104857600\t/data/vms/t1\n", returncode=0)
            result = agent._collect_disk("t1")
        assert result == {"used_bytes": 104857600}

    @pytest.mark.unit
    def test_failure_returns_none(self):
        """If du fails, returns None."""
        with patch("subprocess.run", side_effect=Exception("timeout")):
            result = agent._collect_disk("t1")
        assert result is None


class TestWriteDdbWithMetrics:
    """Test that _write_ddb includes metrics in DynamoDB writes."""

    @pytest.mark.unit
    def test_metrics_written_to_dynamodb(self):
        """Metrics should be included in the ConditionalCheckFailed fallback update."""
        table = make_ddb_table()
        agent.TENANTS_TABLE = "openclaw-tenants"

        # Make the conditional update fail (not in 'creating' status)
        table.update_item.side_effect = [
            table.meta.client.exceptions.ConditionalCheckFailedException("already running"),
            None,  # second call succeeds
        ]

        metrics = {"cpu_pct": 45.2, "mem": {"used_mb": 2048, "total_mb": 4096, "available_mb": 2048, "balloon_mib": 0}}
        results = {
            "t1": {
                "vm_health": "up", "app_health": "up", "guest_ip": "172.16.1.2",
                "metrics": metrics,
            }
        }

        with patch.object(agent, "_get_ddb") as mock_get_ddb, \
             patch.object(agent, "_read_gateway_token", return_value="tok123"):
            mock_get_ddb.return_value.Table.return_value = table
            agent._write_ddb(results)

        # The fallback update (second call) should include metrics
        second_call = table.update_item.call_args_list[1]
        expr = second_call[1]["UpdateExpression"]
        vals = second_call[1]["ExpressionAttributeValues"]
        assert "metrics = :m" in expr
        assert ":m" in vals
        parsed = json.loads(vals[":m"])
        assert parsed["cpu_pct"] == 45.2


class TestGetMetricsApi:
    """Test GET /tenants/{id}/metrics API endpoint."""

    @pytest.mark.unit
    def test_returns_parsed_metrics(self):
        """Should return metrics from DDB item."""
        # Re-import api handler module
        from importlib import import_module
        if "api_handler" in sys.modules:
            api = sys.modules["api_handler"]
        else:
            _mock_ddb2 = MagicMock()
            with patch("boto3.resource", return_value=_mock_ddb2), \
                 patch("boto3.client", return_value=MagicMock()):
                _mock_ddb2.Table.side_effect = lambda name: make_ddb_table()
                spec2 = importlib.util.spec_from_file_location("api_handler", "deploy/lambda/api/handler.py")
                api = importlib.util.module_from_spec(spec2)
                sys.modules["api_handler"] = api
                spec2.loader.exec_module(api)

        metrics_data = {"cpu_pct": 55.0, "mem": {"used_mb": 2048}}
        table = make_ddb_table()
        table.get_item.return_value = {
            "Item": {
                "id": "t1",
                "metrics": json.dumps(metrics_data),
                "metrics_updated_at": "2026-05-05T12:00:00Z",
            }
        }
        api.tenants_table = table
        resp = api.get_metrics("t1")
        body = json.loads(resp["body"])
        assert resp["statusCode"] == 200
        assert body["metrics"]["cpu_pct"] == 55.0
        assert body["metrics"]["updated_at"] == "2026-05-05T12:00:00Z"

    @pytest.mark.unit
    def test_tenant_not_found(self):
        """Should return 404 if tenant doesn't exist."""
        if "api_handler" in sys.modules:
            api = sys.modules["api_handler"]
        else:
            return  # skip if module not loaded

        table = make_ddb_table()
        table.get_item.return_value = {}
        api.tenants_table = table
        resp = api.get_metrics("nonexistent")
        assert resp["statusCode"] == 404
