from __future__ import annotations

import copy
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
from adapters.sglang_server import SGLangServerAdapter
from adapters.vllm_benchmark import VLLMBenchmarkAdapter
from adapters.vllm_server import VLLMServerAdapter
from benchmark.result_writer import CSV_FIELDS
from orchestrator import Orchestrator, _runtime_compatibility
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

    def test_config_driven_parameter_variants_build_distinct_commands(self) -> None:
        config = load_config(
            ROOT / "tests" / "config.parameter_cases.mock.sh"
        )
        baseline = select_models(
            config, "Qwen3.5-27B-experiment-baseline"
        )[0]
        tuned = select_models(
            config, "Qwen3.5-27B-experiment-tuned"
        )[0]

        self.assertEqual(baseline.model_path, tuned.model_path)
        self.assertEqual(baseline.tokenizer_path, tuned.tokenizer_path)
        self.assertEqual(baseline.served_model_name, tuned.served_model_name)
        self.assertEqual(
            (baseline.tp, baseline.pp, baseline.dp, baseline.ep),
            (tuned.tp, tuned.pp, tuned.dp, tuned.ep),
        )
        self.assertEqual(
            baseline.extra_args,
            ("--mamba-scheduler-strategy", "extra_buffer"),
        )
        self.assertIn("--quantization", tuned.extra_args)
        self.assertNotIn("--enable-symm-mem", tuned.extra_args)

        baseline_command = SGLangServerAdapter(
            config, baseline, config.port
        ).build_command()
        tuned_command = SGLangServerAdapter(
            config, tuned, config.port
        ).build_command()
        self.assertEqual(baseline_command.count("--dtype"), 1)
        self.assertEqual(
            baseline_command[baseline_command.index("--dtype") + 1],
            "float16",
        )
        self.assertEqual(tuned_command.count("--dtype"), 1)
        self.assertEqual(
            tuned_command[tuned_command.index("--dtype") + 1],
            "bfloat16",
        )
        self.assertEqual(tuned_command.count("--quantization"), 1)
        self.assertNotEqual(
            config.compatibility_hash(baseline),
            config.compatibility_hash(tuned),
        )

    def test_variant_aliases_override_global_server_options_once(self) -> None:
        config = load_config(
            ROOT / "tests" / "config.parameter_cases.mock.sh"
        )
        model = replace(
            select_models(config, "Qwen3.5-27B-experiment-tuned")[0],
            extra_args=(
                "--dtype=bfloat16",
                "--gpu-memory-utilization=0.6",
                "--max-model-len",
                "2048",
                "--cuda-graph-max-bs-decode",
                "16",
            ),
        )
        configured = replace(
            config,
            dtype="float16",
            gpu_memory_fraction=0.5,
            max_model_len=4096,
            cuda_graph_max_bs=24,
        )

        command = SGLangServerAdapter(
            configured, model, configured.port
        ).build_command()
        self.assertEqual(
            [part for part in command if part.startswith("--dtype")],
            ["--dtype=bfloat16"],
        )
        self.assertNotIn("--mem-fraction-static", command)
        self.assertEqual(command.count("--gpu-memory-utilization=0.6"), 1)
        self.assertNotIn("--context-length", command)
        self.assertEqual(command.count("--max-model-len"), 1)
        self.assertNotIn("--cuda-graph-max-bs", command)
        self.assertEqual(command.count("--cuda-graph-max-bs-decode"), 1)

        changed_fallbacks = replace(
            configured,
            dtype="float32",
            gpu_memory_fraction=0.9,
            max_model_len=8192,
            cuda_graph_max_bs=64,
        )
        self.assertEqual(
            configured.compatibility_hash(model),
            changed_fallbacks.compatibility_hash(model),
        )

    def test_vllm_variant_preserves_json_and_trusts_remote_code(self) -> None:
        config = load_config(
            ROOT / "tests" / "config.parameter_cases.vllm.mock.sh"
        )
        model = select_models(config, "Qwen3.5-27B-vllm-speculative")[0]
        expected_json = '{"method":"ngram","num_speculative_tokens":4}'
        self.assertEqual(
            model.extra_args,
            (
                "--dtype=auto",
                "--trust-remote-code",
                "--speculative-config",
                expected_json,
            ),
        )

        server = VLLMServerAdapter(config, model, config.port).build_command()
        benchmark = VLLMBenchmarkAdapter(
            config, model, config.port
        ).build_command(config.cases()[0], Path("raw"), "result").command
        self.assertEqual(
            [part for part in server if part.startswith("--dtype")],
            ["--dtype=auto"],
        )
        self.assertEqual(server.count("--trust-remote-code"), 1)
        self.assertEqual(benchmark.count("--trust-remote-code"), 1)
        self.assertIn(expected_json, server)

        global_trust = replace(config, trust_remote_code=True)
        self.assertEqual(
            config.compatibility_hash(model),
            global_trust.compatibility_hash(model),
        )

    def test_compatibility_hash_tracks_effective_experiment_semantics(self) -> None:
        config = load_config(ROOT / "tests" / "config.mock.sh")
        model = config.models[0]
        original = config.compatibility_hash(model)
        changed_configs = (
            replace(config, runtime_id="image@sha256:changed"),
            replace(config, warmup_requests=config.warmup_requests + 1),
            replace(config, dtype="float16"),
            replace(config, quantization="awq"),
            replace(config, trust_remote_code=True),
            replace(config, chat_template="template.jinja"),
            replace(config, enable_symm_mem=True),
            replace(config, disable_radix_cache=True),
            replace(config, cuda_graph_max_bs=16),
            replace(
                config,
                enable_speculative=True,
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
            ),
            replace(
                config,
                sglang_server_command=("different-sglang", "serve"),
            ),
            replace(
                config,
                sglang_benchmark_command=("different-sglang-benchmark",),
            ),
        )
        for changed in changed_configs:
            with self.subTest(changed=changed):
                self.assertNotEqual(
                    original,
                    changed.compatibility_hash(model),
                )

        ignored_changes = (
            replace(config, speculative_num_steps=99),
            replace(config, vllm_server_command=("inactive-vllm", "serve")),
            replace(config, vllm_benchmark_command=("inactive-vllm", "bench")),
            replace(config, server_host="localhost"),
            replace(config, client_host="localhost"),
            replace(config, port=config.port + 1),
            replace(config, request_timeout_s=config.request_timeout_s + 1),
            replace(config, stream_output=not config.stream_output),
            replace(config, fail_fast=not config.fail_fast),
            replace(config, resume=not config.resume),
        )
        for changed in ignored_changes:
            with self.subTest(ignored=changed):
                self.assertEqual(
                    original,
                    changed.compatibility_hash(model),
                )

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

    def test_runtime_compatibility_ignores_dynamic_gpu_status_lines(self) -> None:
        stable = {
            "python_version": "3.12.1",
            "framework_version": "1.2.3",
            "pytorch_version": "2.7.0",
            "gpu_backend": "rocm",
            "accelerator_version": "HIP 6.3",
            "gpu_driver_version": "",
        }
        first = _runtime_compatibility(
            {**stable, "gpu_models": ["GPU 0: 30C, 10% busy"]}
        )
        second = _runtime_compatibility(
            {**stable, "gpu_models": ["GPU 0: 75C, 99% busy"]}
        )
        self.assertEqual(first, second)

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
                incompatible_manifest = copy.deepcopy(legacy_manifest)
                incompatible_manifest["compatibility"]["runtime"][
                    "framework_version"
                ] = "different-runtime-version"
                atomic_write_json(manifest_path, incompatible_manifest)
                with self.assertRaisesRegex(
                    ConfigError, "runtime.framework_version"
                ):
                    orchestrator._load_resume(result.run_id)

                old_schema_manifest = copy.deepcopy(legacy_manifest)
                old_schema_manifest["compatibility"].pop(
                    "schema_version", None
                )
                atomic_write_json(manifest_path, old_schema_manifest)
                with self.assertRaisesRegex(ConfigError, "旧版 compatibility schema"):
                    orchestrator._load_resume(result.run_id)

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
            with result.csv_path.open(encoding="utf-8", newline="") as handle:
                result_row = list(csv.DictReader(handle))[0]
            self.assertEqual(tuple(rows[0]), CSV_FIELDS)
            self.assertEqual(len(rows), 2, "resume 不应重复写入 CSV")
            self.assertEqual(result_row["total_input_tokens"], "160")
            self.assertEqual(result_row["total_output_tokens"], "50")
            self.assertEqual(result_row["input_throughput_tok_s"], "128.0")
            self.assertEqual(result_row["gpu_count"], "1")
            self.assertEqual(
                result_row["per_gpu_total_throughput_tok_s"], "168.0"
            )
            self.assertEqual(
                result_row["per_gpu_output_throughput_tok_s"], "40.0"
            )
            self.assertEqual(
                result_row["per_gpu_input_throughput_tok_s"], "128.0"
            )
            self.assertEqual(result_row["per_gpu_qps"], "1.6")
            self.assertEqual(result_row["server_extra_args"], "")
            manifest_payload = read_json(paths.manifest_path)
            status_payload = read_json(paths.status_path)
            pid_payload = read_json(paths.pid_path)
            self.assertEqual(manifest_payload["final_status"], "completed")
            self.assertEqual(status_payload["stage"], "completed")
            self.assertEqual(pid_payload["status"], "stopped")
            self.assertEqual(manifest_payload["resume_count"], 1)
            self.assertEqual(manifest_payload["gpu_count"], 1)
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
