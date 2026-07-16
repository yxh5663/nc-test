from __future__ import annotations

import csv
import hashlib
import json
import os
import shlex
import socket
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from wan_benchmark.config import (
    WanConfigError,
    load_wan_config,
    select_deployments,
)
from wan_benchmark.artifacts import WanArtifactPaths
from wan_benchmark.orchestrator import WanOrchestrator
from wan_benchmark.server import WanServerAdapter


ROOT = Path(__file__).resolve().parents[1]
CONFIG_FIXTURE = ROOT / "tests" / "config.wan.mock.sh"
FAKE_WAN = ROOT / "tests" / "fakes" / "fake_wan.py"
DEFAULT_WAN_CONFIG = ROOT / "wan2.2-i2v-a14b-sgl" / "config.sh"
TEMP_ROOT = ROOT / ".tmp-tests"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class WanFixture:
    def __init__(self) -> None:
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=TEMP_ROOT)
        self.root = Path(self.temporary.name).resolve()
        self.model = self.root / "model"
        self.dataset = self.root / "images"
        self.artifacts = self.root / "artifacts"
        self.capture = self.root / "captured.jsonl"
        self.model.mkdir()
        self.dataset.mkdir()
        (self.dataset / "first_prompt.jpg").write_bytes(b"image-one")
        (self.dataset / "second_prompt.png").write_bytes(b"image-two")
        command = shlex.join(
            [
                Path(sys.executable).as_posix(),
                FAKE_WAN.as_posix(),
                "serve",
            ]
        )
        self.environment = {
            "WAN_TEST_MODEL_PATH": self.model.as_posix(),
            "WAN_TEST_DATASET_PATH": self.dataset.as_posix(),
            "WAN_TEST_ARTIFACT_ROOT": self.artifacts.as_posix(),
            "WAN_TEST_CAPTURE_PATH": self.capture.as_posix(),
            "WAN_TEST_PORT": str(_free_port()),
            "WAN_TEST_COMMAND": command,
        }

    def close(self) -> None:
        self.temporary.cleanup()


class WanConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = WanFixture()
        self.environment = patch.dict(os.environ, self.fixture.environment)
        self.environment.start()

    def tearDown(self) -> None:
        self.environment.stop()
        self.fixture.close()

    def test_loads_typed_matrix_and_gpu_environments(self) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        deployment = config.deployments[0]
        benchmark_case = config.cases()[0]

        self.assertEqual(deployment.key, "wan-mock")
        self.assertEqual(deployment.model_path, self.fixture.model.as_posix())
        self.assertEqual(benchmark_case.workload.size, "1280x720")
        self.assertEqual(benchmark_case.workload.num_inference_steps, 35)
        self.assertEqual(benchmark_case.max_concurrency, 2)
        self.assertEqual(config.configured_environment()["CUDA_VISIBLE_DEVICES"], "0")

        rocm = replace(config, gpu_backend="rocm")
        rocm_environment = rocm.configured_environment()
        self.assertEqual(rocm_environment["HIP_VISIBLE_DEVICES"], "0")
        self.assertEqual(rocm_environment["ROCR_VISIBLE_DEVICES"], "0")
        self.assertEqual(rocm_environment["GPU_DEVICE_ORDINAL"], "0")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", rocm_environment)

    def test_default_wan_configuration_matches_current_16_gpu_workload(self) -> None:
        config = load_wan_config(DEFAULT_WAN_CONFIG)
        deployment = config.deployments[0]
        workload = config.workloads[0]
        self.assertEqual(
            (deployment.num_gpus, deployment.sp_degree, deployment.ulysses_degree),
            (16, 8, 8),
        )
        self.assertTrue(deployment.cfg_parallel)
        self.assertTrue(deployment.fsdp_inference)
        self.assertEqual(
            (
                workload.size,
                workload.num_frames,
                workload.num_inference_steps,
                workload.fps,
                workload.seed,
            ),
            ("1280x720", 81, 35, 16, 42),
        )
        paths = WanArtifactPaths(
            config.artifact_root,
            deployment.key,
            "default-command",
            "2026-07-15-00-00-00",
        )
        command = WanServerAdapter(config, deployment, config.port, paths).build_command()
        self.assertEqual(command[command.index("--num-gpus") + 1], "16")
        self.assertEqual(command[command.index("--sp-degree") + 1], "8")
        self.assertEqual(command[command.index("--enable-cfg-parallel") + 1], "true")
        self.assertIn("--performance-mode", command)
        self.assertIn("--text-encoder-cpu-offload", command)

    def test_server_command_uses_explicit_cfg_value_and_run_output_paths(self) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        deployment = config.deployments[0]
        paths = WanArtifactPaths(
            config.artifact_root,
            deployment.key,
            "wan-test-run",
            "2026-07-15-00-00-00",
        )
        command = WanServerAdapter(config, deployment, config.port, paths).build_command()
        self.assertEqual(
            command[command.index("--enable-cfg-parallel") + 1], "false"
        )
        self.assertEqual(
            command[command.index("--output-path") + 1], str(paths.output_dir)
        )
        self.assertEqual(
            command[command.index("--input-save-path") + 1], str(paths.upload_dir)
        )

    def test_dry_run_does_not_create_artifact_root(self) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        self.assertFalse(config.artifact_root.exists())
        WanOrchestrator(config).dry_run(config.deployments)
        self.assertFalse(config.artifact_root.exists())

    def test_auto_find_port_avoids_an_occupied_configured_port(self) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen(1)
            configured_port = int(occupied.getsockname()[1])
            config = replace(config, port=configured_port, auto_find_port=True)
            selected_port = WanOrchestrator(config)._select_port()
        self.assertNotEqual(selected_port, configured_port)

    def test_same_model_can_have_multiple_deployment_cases(self) -> None:
        extended = self.fixture.root / "config.multi.sh"
        extended.write_text(
            CONFIG_FIXTURE.read_text(encoding="utf-8")
            + """
GPU_VISIBLE_DEVICES="0,1"
WAN_CASES+=("wan-mock-cfg2")
WAN_CASE_MODEL_DIRS["wan-mock-cfg2"]="shared-wan-model"
WAN_CASE_MODEL_PATHS["wan-mock-cfg2"]="${WAN_TEST_MODEL_PATH}"
WAN_CASE_DISPLAY_NAMES["wan-mock-cfg2"]="WAN Mock"
WAN_CASE_NUM_GPUS["wan-mock-cfg2"]="2"
WAN_CASE_SP_DEGREES["wan-mock-cfg2"]="1"
WAN_CASE_ULYSSES_DEGREES["wan-mock-cfg2"]="1"
WAN_CASE_RING_DEGREES["wan-mock-cfg2"]="1"
WAN_CASE_CFG_PARALLEL["wan-mock-cfg2"]="true"
WAN_CASE_FSDP_INFERENCE["wan-mock-cfg2"]="true"
WAN_CASE_SERVER_EXTRA_ARGS["wan-mock-cfg2"]="--performance-mode manual"
""",
            encoding="utf-8",
        )
        config = load_wan_config(extended)
        first, second = config.deployments
        self.assertEqual(first.model_path, second.model_path)
        self.assertEqual((first.num_gpus, second.num_gpus), (1, 2))
        self.assertEqual(select_deployments(config, second.key), (second,))
        first_paths = WanArtifactPaths(
            config.artifact_root, first.key, "first-run", "2026-07-15-00-00-00"
        )
        second_paths = WanArtifactPaths(
            config.artifact_root, second.key, "second-run", "2026-07-15-00-00-00"
        )
        self.assertNotEqual(first_paths.result_dir, second_paths.result_dir)
        self.assertNotEqual(
            config.compatibility_hash(first), config.compatibility_hash(second)
        )
        changed_timeout = replace(config, request_timeout_s=config.request_timeout_s + 1)
        self.assertNotEqual(
            config.compatibility_hash(first),
            changed_timeout.compatibility_hash(first),
        )

    def test_duplicate_deployment_key_is_rejected(self) -> None:
        duplicate = self.fixture.root / "config.duplicate.sh"
        duplicate.write_text(
            CONFIG_FIXTURE.read_text(encoding="utf-8")
            + '\nWAN_CASES+=("wan-mock")\n',
            encoding="utf-8",
        )
        with self.assertRaises(WanConfigError):
            load_wan_config(duplicate)

    def test_invalid_parallelism_and_insufficient_visible_devices_are_rejected(self) -> None:
        invalid_parallel = self.fixture.root / "config.invalid-parallel.sh"
        invalid_parallel.write_text(
            CONFIG_FIXTURE.read_text(encoding="utf-8")
            + """
WAN_CASE_SP_DEGREES["wan-mock"]="2"
WAN_CASE_ULYSSES_DEGREES["wan-mock"]="1"
""",
            encoding="utf-8",
        )
        with self.assertRaises(WanConfigError):
            load_wan_config(invalid_parallel)

        insufficient = self.fixture.root / "config.insufficient.sh"
        insufficient.write_text(
            CONFIG_FIXTURE.read_text(encoding="utf-8")
            + """
WAN_CASE_NUM_GPUS["wan-mock"]="2"
WAN_CASE_SP_DEGREES["wan-mock"]="2"
WAN_CASE_ULYSSES_DEGREES["wan-mock"]="2"
""",
            encoding="utf-8",
        )
        with self.assertRaises(WanConfigError):
            load_wan_config(insufficient)


class WanLifecycleIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = WanFixture()
        self.environment = patch.dict(os.environ, self.fixture.environment)
        self.environment.start()

    def tearDown(self) -> None:
        self.environment.stop()
        self.fixture.close()

    @patch("wan_benchmark.orchestrator.validate_wan_runtime", return_value=[])
    def test_full_i2v_lifecycle_sends_exact_parameters_and_resumes(
        self, _validate: object
    ) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        deployment = config.deployments[0]
        orchestrator = WanOrchestrator(config)
        result = orchestrator.run_deployment(deployment)

        self.assertEqual(result.final_status, "completed")
        self.assertEqual(result.completed_cases, 1)
        self.assertEqual(result.failed_cases, 0)
        self.assertTrue(result.csv_path.is_file())

        captured = [
            json.loads(line)
            for line in self.fixture.capture.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(captured), 3)  # one warmup plus two measured requests
        self.assertEqual(captured[0]["payload"]["num_inference_steps"], 1)
        for record in captured[1:]:
            payload = record["payload"]
            self.assertEqual(payload["size"], "1280x720")
            self.assertEqual(payload["num_frames"], 81)
            self.assertEqual(payload["num_inference_steps"], 35)
            self.assertEqual(payload["fps"], 16)
            self.assertEqual(payload["seed"], 42)
            self.assertTrue(Path(payload["input_reference"]).is_file())

        with result.csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["completed_requests"], "2")
        self.assertEqual(rows[0]["failed_requests"], "0")
        self.assertEqual(rows[0]["num_inference_steps"], "35")

        manifest_files = tuple((self.fixture.artifacts / "manifests").glob("*.json"))
        self.assertEqual(len(manifest_files), 1)
        manifest = json.loads(manifest_files[0].read_text(encoding="utf-8"))
        self.assertEqual(manifest["final_status"], "completed")
        self.assertEqual(
            manifest["dataset_inputs"][0]["sha256"],
            hashlib.sha256(b"image-one").hexdigest(),
        )
        status = json.loads(Path(manifest["status_path"]).read_text(encoding="utf-8"))
        self.assertEqual(status["stage"], "completed")
        pid_record = json.loads(
            (self.fixture.artifacts / "runtime" / "pids" / f"{manifest['run_id']}.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(pid_record["status"], "stopped")

        resume_manifest, resume_deployment, resume_paths = orchestrator._load_resume(
            manifest["run_id"]
        )
        resumed = orchestrator.run_deployment(
            resume_deployment,
            resume_manifest=resume_manifest,
            resume_paths=resume_paths,
        )
        self.assertEqual(resumed.final_status, "completed")
        captured_after_resume = self.fixture.capture.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(captured_after_resume), 3)

    @patch("wan_benchmark.orchestrator.validate_wan_runtime", return_value=[])
    def test_missing_output_is_failure_and_not_written_to_csv(
        self, _validate: object
    ) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        config = replace(
            config,
            warmup_requests=0,
            extra_env_vars=config.extra_env_vars
            + (("FAKE_WAN_MISSING_OUTPUT", "true"),),
        )
        result = WanOrchestrator(config).run_deployment(config.deployments[0])

        self.assertEqual(result.final_status, "failed")
        self.assertEqual(result.completed_cases, 0)
        self.assertEqual(result.failed_cases, 1)
        self.assertFalse(result.csv_path.exists())
        failure_files = tuple(
            (self.fixture.artifacts / "results" / config.deployments[0].key).glob(
                "*_failures.jsonl"
            )
        )
        self.assertEqual(len(failure_files), 1)
        self.assertIn("output", failure_files[0].read_text(encoding="utf-8").lower())

    @patch("wan_benchmark.orchestrator.validate_wan_runtime", return_value=[])
    def test_health_before_ready_marker_does_not_start_benchmark(
        self, _validate: object
    ) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        config = replace(
            config,
            warmup_requests=0,
            extra_env_vars=config.extra_env_vars
            + (("FAKE_WAN_READY_DELAY", "0.35"),),
        )
        started = time.monotonic()
        result = WanOrchestrator(config).run_deployment(config.deployments[0])
        elapsed = time.monotonic() - started
        self.assertEqual(result.final_status, "completed")
        self.assertGreaterEqual(elapsed, 0.30)

    @patch("wan_benchmark.orchestrator.validate_wan_runtime", return_value=[])
    def test_service_exit_before_readiness_is_recorded_and_cleaned_up(
        self, _validate: object
    ) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        config = replace(
            config,
            warmup_requests=0,
            extra_env_vars=config.extra_env_vars
            + (("FAKE_WAN_EXIT_BEFORE_READY", "true"),),
        )
        result = WanOrchestrator(config).run_deployment(config.deployments[0])
        self.assertEqual(result.final_status, "failed")
        self.assertFalse(result.csv_path.exists())
        pid_files = tuple((self.fixture.artifacts / "runtime" / "pids").glob("*.json"))
        self.assertEqual(len(pid_files), 1)
        self.assertEqual(
            json.loads(pid_files[0].read_text(encoding="utf-8"))["status"],
            "stopped",
        )

    @patch("wan_benchmark.orchestrator.validate_wan_runtime", return_value=[])
    def test_single_request_failure_and_poll_timeout_do_not_write_csv(
        self, _validate: object
    ) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        failure_config = replace(
            config,
            warmup_requests=0,
            extra_env_vars=config.extra_env_vars + (("FAKE_WAN_FAIL_INDEX", "1"),),
        )
        failed = WanOrchestrator(failure_config).run_deployment(
            failure_config.deployments[0]
        )
        self.assertEqual(failed.final_status, "failed")
        self.assertFalse(failed.csv_path.exists())

        os.environ["WAN_TEST_PORT"] = str(_free_port())
        timeout_config = load_wan_config(CONFIG_FIXTURE)
        timeout_config = replace(
            timeout_config,
            warmup_requests=0,
            request_timeout_s=0.2,
            extra_env_vars=timeout_config.extra_env_vars
            + (("FAKE_WAN_NEVER_COMPLETE", "true"),),
        )
        timed_out = WanOrchestrator(timeout_config).run_deployment(
            timeout_config.deployments[0]
        )
        self.assertEqual(timed_out.final_status, "failed")
        self.assertFalse(timed_out.csv_path.exists())

    @patch("wan_benchmark.orchestrator.validate_wan_runtime", return_value=[])
    def test_user_cancellation_stops_requests_and_service_process_group(
        self, _validate: object
    ) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        config = replace(
            config,
            warmup_requests=0,
            request_timeout_s=10,
            extra_env_vars=config.extra_env_vars
            + (("FAKE_WAN_NEVER_COMPLETE", "true"),),
        )
        orchestrator = WanOrchestrator(config)
        outcome: list[object] = []

        def run() -> None:
            outcome.append(orchestrator.run_deployment(config.deployments[0]))

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not self.fixture.capture.exists():
            time.sleep(0.02)
        self.assertTrue(self.fixture.capture.exists())
        orchestrator.cancel_event.set()
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(outcome), 1)
        self.assertEqual(outcome[0].final_status, "cancelled")
        pid_files = tuple((self.fixture.artifacts / "runtime" / "pids").glob("*.json"))
        self.assertEqual(len(pid_files), 1)
        self.assertEqual(
            json.loads(pid_files[0].read_text(encoding="utf-8"))["status"],
            "stopped",
        )

    @patch("wan_benchmark.orchestrator.validate_wan_runtime", return_value=[])
    def test_semaphore_queue_time_does_not_consume_request_timeout(
        self, _validate: object
    ) -> None:
        config = load_wan_config(CONFIG_FIXTURE)
        config = replace(
            config,
            warmup_requests=0,
            max_concurrencies=(1,),
            poll_interval_s=0.08,
            request_timeout_s=0.25,
            extra_env_vars=config.extra_env_vars
            + (("FAKE_WAN_PROCESSING_POLLS", "2"),),
        )
        result = WanOrchestrator(config).run_deployment(config.deployments[0])
        self.assertEqual(result.final_status, "completed")
        self.assertEqual(result.completed_cases, 1)
        self.assertTrue(result.csv_path.is_file())

    @patch("wan_benchmark.orchestrator.validate_wan_runtime", return_value=[])
    def test_cli_capability_failure_writes_manifest_status_and_failure_record(
        self, _validate: object
    ) -> None:
        invalid_cli = self.fixture.root / "config.invalid-cli.sh"
        invalid_cli.write_text(
            CONFIG_FIXTURE.read_text(encoding="utf-8")
            + '\nWAN_CASE_SERVER_EXTRA_ARGS["wan-mock"]="--unsupported-wan-flag 1"\n',
            encoding="utf-8",
        )
        config = load_wan_config(invalid_cli)
        result = WanOrchestrator(config).run_deployment(config.deployments[0])
        self.assertEqual(result.final_status, "failed")
        manifests = tuple((self.fixture.artifacts / "manifests").glob("*.json"))
        statuses = tuple((self.fixture.artifacts / "runtime" / "status").glob("*.json"))
        failures = tuple(
            (self.fixture.artifacts / "results" / config.deployments[0].key).glob(
                "*_failures.jsonl"
            )
        )
        self.assertEqual((len(manifests), len(statuses), len(failures)), (1, 1, 1))
        manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
        status = json.loads(statuses[0].read_text(encoding="utf-8"))
        self.assertEqual(manifest["final_status"], "failed")
        self.assertTrue(manifest["cli_capability_errors"])
        self.assertEqual(status["stage"], "failed")
        self.assertIn(
            "unsupported-wan-flag",
            failures[0].read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
