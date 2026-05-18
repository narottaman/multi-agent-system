"""src/utils/__init__.py — Public exports for the utils package."""

from src.utils.hotpotqa_loader import HotpotQALoader
from src.utils.logging_utils import get_logger, init_wandb, log_agent_turn, log_routing_decision
from src.utils.model_loader import (
    HFModelLoader,
    VLLMClient,
    VLLMServerConfig,
    start_and_wait,
    start_vllm_server,
    wait_for_server,
)
from src.utils.prompt_templates import (
    build_routing_prompt,
    build_specialist_prompt,
    build_synthesis_prompt,
    format_context,
    format_specialist_answers,
)

__all__ = [
    "get_logger",
    "init_wandb",
    "log_agent_turn",
    "log_routing_decision",
    "VLLMClient",
    "VLLMServerConfig",
    "start_vllm_server",
    "wait_for_server",
    "start_and_wait",
    "HFModelLoader",
    "HotpotQALoader",
    "build_routing_prompt",
    "build_synthesis_prompt",
    "build_specialist_prompt",
    "format_specialist_answers",
    "format_context",
]
