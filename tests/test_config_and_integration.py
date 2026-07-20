from __future__ import annotations

import csv
import os
import socket
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from adapters.base import CliCapabilities
from adapters.sglang_benchmark import SGLangBenchmarkAdapter
from adapters.vllm_benchmark import VLLMBenchmarkAdapter
from adapters.vllm_server import VLLMServerAdapter
from benchmark.result_writer import CSV_FIELDS
from orchestrator import Orchestrator
from utils.config import ConfigError, load_config, select_models
from utils.naming import ArtifactPaths, make_run_id
from utils.status import atomic_write_json, read_json


ROOT = Path(__file__).resolve().parents[1]


class ConfigAndIntegrationTests(unittest.TestCase):
    def test_default_matrix_has_48_unique_cases(self) -> None:
        config = load_config(ROOT / "config.sh")
        cases = config.cases()
        self.assertEqual(len(cases), 48)
        self.assertEqual(len({case.key for case in cases}), 48)
        self.assertTrue(all(case.request_rate == "inf" for case in cases))
        self.assertFalse(config.latency_early_stop.enabled)
        self.assertEqual(config.latency_early_stop.operator, "and")
        self.assertEqual(
            config.latency_early_stop.metrics,
            ("ttft", "tpot", "itl"),
        )

    def test_root_config_exposes_latency_early_stop_options(self) -> None:
        source = (ROOT / "config.sh").read_text(encoding="utf-8")
        for name in (
            "EARLY_STOP_ENABLED",
            "EARLY_STOP_OPERATOR",
            "EARLY_STOP_METRICS",
            "EARLY_STOP_MEAN_TTFT_MS",
            "EARLY_STOP_MEAN_TPOT_MS",
            "EARLY_STOP_MEAN_ITL_MS",
        ):
            with self.subTest(name=name):
                self.assertIn(f'{name}="', source)

    def test_latency_early_stop_config_changes_compatibility_hash(self) -> None:
        config = load_config(ROOT / "tests" / "config.early_stop.mock.sh")
        model = config.models[0]

        self.assertTrue(config.latency_early_stop.enabled)
        self.assertEqual(config.latency_early_stop.mean_ttft_ms, 5000)
        self.assertEqual(config.latency_early_stop.mean_tpot_ms, 50)
        self.assertEqual(config.latency_early_stop.mean_itl_ms, 20)
        disabled = replace(
            config,
            latency_early_stop=replace(
                config.latency_early_stop,
                enabled=False,
            ),
        )
        self.assertNotEqual(
            config.compatibility_hash(model),
            disabled.compatibility_hash(model),
        )

    def test_latency_early_stop_config_supports_or_and_metric_subset(self) -> None:
        overrides = {
            "NC_TEST_EARLY_STOP_OPERATOR": "OR",
            "NC_TEST_EARLY_STOP_METRICS": "ttft tpot",
        }
        with patch.dict(os.environ, overrides, clear=False):
            config = load_config(
                ROOT / "tests" / "config.early_stop.mock.sh"
            )

        self.assertEqual(config.latency_early_stop.operator, "or")
        self.assertEqual(config.latency_early_stop.metrics, ("ttft", "tpot"))

    def test_latency_early_stop_config_supports_custom_thresholds(self) -> None:
        overrides = {
            "NC_TEST_EARLY_STOP_MEAN_TTFT_MS": "1250.5",
            "NC_TEST_EARLY_STOP_MEAN_TPOT_MS": "75",
            "NC_TEST_EARLY_STOP_MEAN_ITL_MS": "30.25",
        }
        with patch.dict(os.environ, overrides, clear=False):
            config = load_config(
                ROOT / "tests" / "config.early_stop.mock.sh"
            )

        self.assertEqual(config.latency_early_stop.mean_ttft_ms, 1250.5)
        self.assertEqual(config.latency_early_stop.mean_tpot_ms, 75)
        self.assertEqual(config.latency_early_stop.mean_itl_ms, 30.25)

    def test_latency_early_stop_allows_blank_unselected_thresholds(self) -> None:
        overrides = {
            "NC_TEST_EARLY_STOP_METRICS": "ttft",
            "NC_TEST_EARLY_STOP_MEAN_TPOT_MS": "__EMPTY__",
            "NC_TEST_EARLY_STOP_MEAN_ITL_MS": "__EMPTY__",
        }
        with patch.dict(os.environ, overrides, clear=False):
            config = load_config(
                ROOT / "tests" / "config.early_stop.mock.sh"
            )

        self.assertEqual(config.latency_early_stop.metrics, ("ttft",))
        self.assertIsNone(config.latency_early_stop.mean_tpot_ms)
        self.assertIsNone(config.latency_early_stop.mean_itl_ms)

    def test_latency_early_stop_config_rejects_invalid_thresholds(self) -> None:
        fixture = ROOT / "tests" / "config.early_stop.mock.sh"
        invalid_values = ("__EMPTY__", "0", "-1", "nan", "inf")
        for value in invalid_values:
            with self.subTest(value=value):
                overrides = {
                    "NC_TEST_EARLY_STOP_METRICS": "ttft",
                    "NC_TEST_EARLY_STOP_MEAN_TTFT_MS": value,
                }
                with patch.dict(os.environ, overrides, clear=False):
                    with self.assertRaises(ConfigError):
                        load_config(fixture)

    def test_latency_early_stop_config_rejects_invalid_selection(self) -> None:
        fixture = ROOT / "tests" / "config.early_stop.mock.sh"
        invalid_values = (
            {"NC_TEST_EARLY_STOP_OPERATOR": "xor"},
            {"NC_TEST_EARLY_STOP_METRICS": " "},
            {"NC_TEST_EARLY_STOP_METRICS": "ttft,unknown"},
            {"NC_TEST_EARLY_STOP_METRICS": "ttft,ttft"},
        )
        for overrides in invalid_values:
            with self.subTest(overrides=overrides):
                with patch.dict(os.environ, overrides, clear=False):
                    with self.assertRaises(ConfigError):
                        load_config(fixture)

    def test_benchmark_uses_local_model_path_and_separate_served_name(self) -> None:
        config = load_config(ROOT / "config.sh")
        model = config.models[0]
        adapter = SGLangBenchmarkAdapter(config, model, config.port)
        built = adapter.build_command(config.cases()[0], ROOT / "results", "test")

        self.assertEqual(
            config.sglang_benchmark_command[1:3],
            ("-m", "sglang.benchmark.serving"),
        )
        model_index = built.command.index("--model")
        served_name_index = built.command.index("--served-model-name")
        tokenizer_index = built.command.index("--tokenizer")
        self.assertEqual(built.command[model_index + 1], model.model_path)
        self.assertEqual(
            built.command[served_name_index + 1], model.served_model_name
        )
        self.assertEqual(built.command[tokenizer_index + 1], model.tokenizer_path)

        # Older benchmark CLIs have no --served-model-name.  Capability probing
        # must omit it while retaining the local path passed to --model.
        legacy_options = frozenset(
            part
            for part in built.command
            if part.startswith("--") and part != "--served-model-name"
        )
        adapter.capabilities = CliCapabilities(
            config.sglang_benchmark_command,
            True,
            legacy_options,
            "legacy help",
        )
        legacy = adapter.build_command(config.cases()[0], ROOT / "results", "test")
        self.assertNotIn("--served-model-name", legacy.command)
        legacy_model_index = legacy.command.index("--model")
        self.assertEqual(legacy.command[legacy_model_index + 1], model.model_path)

    def test_same_model_path_supports_multiple_parallel_cases(self) -> None:
        config = load_config(ROOT / "tests" / "config.multi_case.mock.sh")
        tp4, tp8 = config.models

        self.assertEqual(tp4.key, "shared-tp4")
        self.assertEqual(tp8.key, "shared-tp8")
        self.assertEqual(tp4.model_path, tp8.model_path)
        self.assertEqual(tp4.tokenizer_path, tp8.tokenizer_path)
        self.assertEqual(tp4.served_model_name, tp8.served_model_name)
        self.assertEqual((tp4.tp, tp8.tp), (4, 8))
        self.assertEqual(
            (tp4.parallel_mode, tp8.parallel_mode),
            ("DP1_PP1_TP4_EP1", "DP1_PP1_TP8_EP1"),
        )
        self.assertEqual(select_models(config, "shared-tp4"), (tp4,))
        self.assertEqual(select_models(config, "shared-tp8"), (tp8,))
        self.assertNotEqual(
            config.compatibility_hash(tp4), config.compatibility_hash(tp8)
        )

        timestamp = "2026-01-01-00-00-00"
        tp4_paths = ArtifactPaths(
            config.artifact_root,
            tp4.display_name,
            make_run_id(tp4.display_name, timestamp),
            timestamp,
        )
        tp8_paths = ArtifactPaths(
            config.artifact_root,
            tp8.display_name,
            make_run_id(tp8.display_name, timestamp),
            timestamp,
        )
        self.assertNotEqual(tp4_paths.result_dir, tp8_paths.result_dir)
        self.assertNotEqual(tp4_paths.manifest_path, tp8_paths.manifest_path)

    def test_rocm_environment_is_synchronized_and_cuda_state_is_removed(self) -> None:
        config = load_config(ROOT / "config.sh")
        rocm = replace(
            config,
            gpu_backend="rocm",
            gpu_visible_devices="2,3",
            pytorch_alloc_conf="expandable_segments:True",
        )
        inherited = {
            "CUDA_VISIBLE_DEVICES": "7",
            "PYTORCH_CUDA_ALLOC_CONF": "old",
        }
        with patch.dict(os.environ, inherited, clear=False):
            environment = rocm.runtime_environment()
        self.assertNotIn("CUDA_VISIBLE_DEVICES", environment)
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", environment)
        self.assertEqual(environment["HIP_VISIBLE_DEVICES"], "2,3")
        self.assertEqual(environment["ROCR_VISIBLE_DEVICES"], "2,3")
        self.assertEqual(environment["GPU_DEVICE_ORDINAL"], "2,3")
        self.assertEqual(
            environment["PYTORCH_ALLOC_CONF"], "expandable_segments:True"
        )
        self.assertEqual(
            environment["PYTORCH_HIP_ALLOC_CONF"], "expandable_segments:True"
        )

    def test_vllm_commands_keep_the_same_benchmark_matrix(self) -> None:
        config = load_config(ROOT / "tests" / "config.vllm.mock.sh")
        model = config.models[0]
        server = VLLMServerAdapter(config, model, config.port).build_command()
        benchmark = VLLMBenchmarkAdapter(config, model, config.port).build_command(
            config.cases()[0], ROOT / "results", "test-vllm"
        ).command

        self.assertEqual(config.framework, "vllm")
        self.assertEqual(config.benchmark_backend, "vllm")
        self.assertIn(model.model_path, server)
        self.assertEqual(
            server[server.index("--tensor-parallel-size") + 1], str(model.tp)
        )
        self.assertEqual(benchmark[benchmark.index("--dataset-name") + 1], "random")
        self.assertEqual(
            benchmark[benchmark.index("--random-range-ratio") + 1], "0.0"
        )
        self.assertEqual(
            benchmark[benchmark.index("--random-input-len") + 1], "128"
        )
        self.assertEqual(
            benchmark[benchmark.index("--random-output-len") + 1], "32"
        )

    def test_mock_full_lifecycle_and_resume_skip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            environment = {
                "NC_TEST_ARTIFACT_ROOT": directory,
                "NC_TEST_PYTHON": sys.executable,
            }
            with patch.dict(os.environ, environment, clear=False):
                config = load_config(ROOT / "tests" / "config.mock.sh")
                self.assertEqual(
                    config.runtime_environment()["NC_FAKE_ENV"], "configured"
                )
                self.assertEqual(
                    config.runtime_environment()["HF_TOKEN"],
                    "do-not-print-this-token",
                )
                orchestrator = Orchestrator(config)
                result = orchestrator.run_model(config.models[0])
                self.assertEqual(result.final_status, "completed", result.error)
                self.assertEqual(result.completed_cases, 1)
                manifest_path = (
                    Path(directory) / "manifests" / f"{result.run_id}.json"
                )
                legacy_manifest = read_json(manifest_path)
                legacy_manifest["compatibility"].pop(
                    "latency_early_stop", None
                )
                atomic_write_json(manifest_path, legacy_manifest)
                manifest, model, paths = orchestrator._load_resume(result.run_id)
                resumed = orchestrator.run_model(
                    model, resume_manifest=manifest, resume_paths=paths
                )

            self.assertEqual(resumed.final_status, "completed")
            with result.csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(tuple(rows[0]), CSV_FIELDS)
            self.assertEqual(len(rows), 2, "resume 不应重复写入 CSV")
            manifest_payload = read_json(paths.manifest_path)
            status_payload = read_json(paths.status_path)
            pid_payload = read_json(paths.pid_path)
            self.assertEqual(manifest_payload["final_status"], "completed")
            self.assertEqual(status_payload["stage"], "completed")
            self.assertEqual(pid_payload["status"], "stopped")
            self.assertEqual(manifest_payload["resume_count"], 1)
            configured_env = manifest_payload["environment"][
                "configured_environment"
            ]
            self.assertEqual(configured_env["NC_FAKE_ENV"], "configured")
            self.assertTrue(configured_env["HF_TOKEN"]["redacted"])
            self.assertNotIn(
                "do-not-print-this-token",
                paths.manifest_path.read_text(encoding="utf-8"),
            )
            with socket.socket() as sock:
                sock.settimeout(1)
                self.assertNotEqual(sock.connect_ex(("127.0.0.1", manifest_payload["actual_port"])), 0)

    def test_latency_early_stop_skips_current_round_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            environment = {
                "NC_TEST_ARTIFACT_ROOT": directory,
                "NC_TEST_PYTHON": sys.executable,
            }
            with patch.dict(os.environ, environment, clear=False):
                config = load_config(
                    ROOT / "tests" / "config.early_stop.mock.sh"
                )
                orchestrator = Orchestrator(config)
                result = orchestrator.run_model(config.models[0])

                self.assertEqual(result.final_status, "completed", result.error)
                self.assertEqual(result.completed_cases, 2)
                self.assertEqual(result.failed_cases, 0)
                self.assertEqual(result.skipped_cases, 4)

                manifest, model, paths = orchestrator._load_resume(result.run_id)
                status_payload = read_json(paths.status_path)
                self.assertEqual(status_payload["total_cases"], 6)
                self.assertEqual(status_payload["completed_cases"], 2)
                self.assertEqual(status_payload["skipped_cases"], 4)
                self.assertEqual(len(manifest["early_stop_events"]), 2)
                self.assertEqual(
                    len(manifest["early_stop_skipped_cases"]), 4
                )
                self.assertEqual(
                    {event["round"]["input"] for event in manifest["early_stop_events"]},
                    {128, 256},
                )

                benchmark_logs_before = tuple(paths.benchmark_log_dir.glob("*.log"))
                # Simulate a hard stop after the successful CSV fsync but before
                # the early-stop event was persisted. Resume must reconstruct
                # the decision from the completed mean metrics.
                manifest["early_stop_events"] = []
                manifest["early_stop_skipped_cases"] = []
                manifest["skipped_cases"] = 0
                manifest["final_status"] = "cancelled"
                atomic_write_json(paths.manifest_path, manifest)
                manifest, model, paths = orchestrator._load_resume(result.run_id)
                resumed = orchestrator.run_model(
                    model,
                    resume_manifest=manifest,
                    resume_paths=paths,
                )
                benchmark_logs_after = tuple(paths.benchmark_log_dir.glob("*.log"))

            self.assertEqual(resumed.final_status, "completed")
            self.assertEqual(resumed.completed_cases, 2)
            self.assertEqual(resumed.skipped_cases, 4)
            self.assertEqual(benchmark_logs_after, benchmark_logs_before)
            rebuilt_manifest = read_json(paths.manifest_path)
            self.assertEqual(len(rebuilt_manifest["early_stop_events"]), 2)
            self.assertTrue(
                all(
                    event["reconstructed_on_resume"]
                    for event in rebuilt_manifest["early_stop_events"]
                )
            )
            with result.csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(len(rows), 3)

    def test_vllm_mock_full_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            environment = {
                "NC_TEST_ARTIFACT_ROOT": directory,
                "NC_TEST_PYTHON": sys.executable,
            }
            with patch.dict(os.environ, environment, clear=False):
                config = load_config(ROOT / "tests" / "config.vllm.mock.sh")
                orchestrator = Orchestrator(config)
                result = orchestrator.run_model(config.models[0])

            self.assertEqual(result.final_status, "completed", result.error)
            self.assertEqual(result.completed_cases, 1)
            manifest_path = (
                Path(directory) / "manifests" / f"{result.run_id}.json"
            )
            manifest = read_json(manifest_path)
            self.assertEqual(manifest["framework"], "vllm")
            self.assertEqual(manifest["final_status"], "completed")


if __name__ == "__main__":
    unittest.main()
