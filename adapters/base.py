"""Common adapter contracts and CLI capability probing."""

from __future__ import annotations

import re
import shlex
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


class AdapterError(RuntimeError):
    """Base error for framework and benchmark adapters."""


class CapabilityError(AdapterError):
    """Raised when the installed CLI cannot represent requested configuration."""


class ServerAdapter(ABC):
    """Minimal contract a future inference-server adapter must implement."""

    @abstractmethod
    def probe_capabilities(self) -> "CliCapabilities":
        raise NotImplementedError

    @abstractmethod
    def build_command(self) -> list[str]:
        raise NotImplementedError


class BenchmarkAdapter(ABC):
    """Minimal contract a future benchmark adapter must implement."""

    @abstractmethod
    def probe_capabilities(self) -> "CliCapabilities":
        raise NotImplementedError

    @abstractmethod
    def build_command(
        self, case: object, raw_dir: Path, result_stem: str
    ) -> "BenchmarkCommand":
        raise NotImplementedError


@dataclass(frozen=True)
class BenchmarkCommand:
    command: tuple[str, ...]
    expected_structured_path: Path | None


@dataclass(frozen=True)
class CliCapabilities:
    command: tuple[str, ...]
    available: bool
    options: frozenset[str]
    help_text: str
    error: str = ""

    @classmethod
    def probe(
        cls,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
        timeout_s: float = 30,
    ) -> "CliCapabilities":
        probe_command = tuple(command) + ("--help",)
        try:
            completed = subprocess.run(
                list(probe_command),
                cwd=str(cwd) if cwd else None,
                env=dict(env) if env is not None else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                check=False,
                timeout=timeout_s,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return cls(tuple(command), False, frozenset(), "", str(exc))
        text = completed.stdout or ""
        options = frozenset(re.findall(r"(?<!\w)--[A-Za-z0-9][A-Za-z0-9_-]*", text))
        if completed.returncode != 0:
            return cls(
                tuple(command),
                False,
                options,
                text,
                f"--help 返回 {completed.returncode}",
            )
        return cls(tuple(command), True, options, text)

    def resolve(self, candidates: Iterable[str]) -> str | None:
        candidate_list = tuple(candidates)
        if not candidate_list:
            return None
        if not self.available:
            return candidate_list[0]
        return next((item for item in candidate_list if item in self.options), None)


def command_text(command: Sequence[str]) -> str:
    return shlex.join(str(part) for part in command)


def option_names(arguments: Sequence[str]) -> frozenset[str]:
    return frozenset(
        item.split("=", 1)[0] for item in arguments if item.startswith("--")
    )


def validate_extra_arguments(
    arguments: Sequence[str], capabilities: CliCapabilities | None
) -> None:
    if capabilities is None or not capabilities.available:
        return
    unsupported = sorted(
        option for option in option_names(arguments) if option not in capabilities.options
    )
    if unsupported:
        raise CapabilityError(
            "当前框架 CLI 不支持所选 MODEL_*_EXTRA_ARGS 中的参数: "
            + ", ".join(unsupported)
        )
