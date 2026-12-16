"""Vision-LLM backend factory."""

from __future__ import annotations

from sem_agent.config import AgentConfig, EnvSecrets
from sem_agent.llm.base import VisionLLM
from sem_agent.llm.claude_backend import ClaudeVisionLLM
from sem_agent.llm.minimax_backend import MiniMaxCodingPlanVisionLLM
from sem_agent.llm.mlx_backend import MLXVisionLLM
from sem_agent.llm.openai_compat_backend import OpenAICompatVisionLLM
from sem_agent.llm.rule_backend import RuleVisionLLM


def create_vision_llm(config: AgentConfig, secrets: EnvSecrets | None = None) -> VisionLLM:
    """Create the requested VisionLLM backend."""
    backend = config.llm_backend
    budget_free = max(config.max_llm_calls, 10)
    if backend == "rule":
        return RuleVisionLLM(max_calls=config.max_llm_calls)
    if backend == "mlx":
        return MLXVisionLLM(model_name=config.mlx_model, max_calls=budget_free)
    if backend == "kodiak":
        return OpenAICompatVisionLLM(
            base_url=config.kodiak_vlm_url,
            model_name=config.kodiak_vlm_model,
            max_calls=budget_free,
        )
    if backend == "minimax":
        sec = secrets or EnvSecrets.from_env()
        return MiniMaxCodingPlanVisionLLM(
            api_key=sec.minimax_api_key,
            vlm_url=config.minimax_vlm_url,
            max_calls=budget_free,
        )
    if backend == "claude":
        sec = secrets or EnvSecrets.from_env()
        return ClaudeVisionLLM(
            api_key=sec.anthropic_api_key,
            model_name=config.claude_model,
            max_calls=config.max_llm_calls,
            workspace_id=sec.anthropic_workspace_id,
        )
    raise ValueError(f"Unknown llm_backend: {backend}")
