"""Configuration and safe environment loading for Universal SEM Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv


def load_dotenv_safe(env_path: Path | None = None) -> None:
    """Load .env from workspace root if present without altering existing env vars."""
    if env_path is not None and env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
        return
    default_env = Path.cwd() / ".env"
    if default_env.exists():
        load_dotenv(dotenv_path=default_env, override=False)


@dataclass(frozen=True)
class EnvSecrets:
    """Runtime credentials loaded from environment (never repr-printed)."""

    semtwin_url: str = ""
    semtwin_key: str = field(default="", repr=False)
    semtwin_key_3_2: str = field(default="", repr=False)
    anthropic_api_key: str = field(default="", repr=False)
    anthropic_workspace_id: str = field(default="", repr=False)
    minimax_api_key: str = field(default="", repr=False)
    invite_code_3_2: str = field(default="", repr=False)
    invite_code_3_3: str = field(default="", repr=False)

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> "EnvSecrets":
        load_dotenv_safe(env_path)
        return cls(
            semtwin_url=os.environ.get("SEMTWIN_URL", "").strip(),
            semtwin_key=os.environ.get("SEMTWIN_KEY", "").strip(),
            semtwin_key_3_2=os.environ.get("SEMTWIN_KEY_3_2", "").strip(),
            anthropic_api_key=(
                os.environ.get("ANT_KEY", "").strip()
                or os.environ.get("ANTHROPIC_API_KEY", "").strip()
            ),
            anthropic_workspace_id=os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip(),
            minimax_api_key=os.environ.get("MINIMAX_API_KEY", "").strip(),
            invite_code_3_2=os.environ.get("invite_code_3_2", "").strip(),
            invite_code_3_3=os.environ.get("invite_code_3_3", "").strip(),
        )

    def key_for_track(self, track: str = "3.3") -> str:
        return self.semtwin_key_3_2 if track == "3.2" else self.semtwin_key


@dataclass
class AgentConfig:
    """Configuration for UniversalSEMAgent execution and budgets."""

    llm_backend: Literal["rule", "mlx", "kodiak", "minimax", "claude"] = "rule"
    mlx_model: str = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
    kodiak_vlm_url: str = field(
        default_factory=lambda: os.environ.get("KODIAK_VLM_URL", "http://127.0.0.1:8000/v1")
    )
    kodiak_vlm_model: str = field(
        default_factory=lambda: os.environ.get("KODIAK_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
    )
    minimax_vlm_url: str = field(
        default_factory=lambda: os.environ.get("MINIMAX_VLM_URL", "https://api.minimax.io/v1/coding_plan/vlm")
    )
    claude_model: str = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    )
    max_llm_calls: int = 5
    always_verify_vlm: bool = False
    budget_safety_fraction: float = 0.85
    max_actions_default: int = 180
    max_time_default_s: float = 600.0
    save_telemetry_dir: Path = Path("runs")
    random_seed: int = 42
    use_dinov2: bool = True
    enforce_scored_budget: bool = False
    verbose: bool = False
