"""
src/utils/logging_utils.py

Shared logging setup for all agents and scripts.
Uses Python's logging module + Rich for pretty console output.
Also provides W&B run initialisation helper.

Every agent imports get_logger(__name__) so log lines include
the module name, making multi-agent traces easy to read.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional

import wandb
from rich.console import Console
from rich.logging import RichHandler

console = Console()


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """
    Return a named logger with Rich console handler.

    Args:
        name: typically __name__ of the calling module
        level: DEBUG | INFO | WARNING | ERROR

    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers on re-import
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler = RichHandler(
        console=console,
        show_time=True,
        show_path=True,
        markup=True,
        rich_tracebacks=True,
    )
    handler.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(
        "%(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # Also write to file if LOG_DIR env var is set
    log_dir = os.environ.get("LOG_DIR", "")
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / f"{name.replace('.', '_')}.log")
        fh.setLevel(logging.DEBUG)  # file always gets DEBUG
        fh.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
            )
        )
        logger.addHandler(fh)

    return logger


def init_wandb(
    project: str,
    run_name: str,
    config: dict,
    entity: Optional[str] = None,
    tags: Optional[list] = None,
) -> wandb.sdk.wandb_run.Run:
    """
    Initialise a W&B run.

    Args:
        project: W&B project name (from agents_config.yaml)
        run_name: descriptive run identifier
        config: dict of hyperparams / settings to log
        entity: W&B username or team
        tags: list of string tags

    Returns:
        W&B run object (use run.log(...) for metrics).
    """
    run = wandb.init(
        project=project,
        name=run_name,
        entity=entity,
        config=config,
        tags=tags or [],
        resume="allow",
    )
    return run


def log_agent_turn(
    logger: logging.Logger,
    agent_name: str,
    question: str,
    response: str,
    step: int = 0,
) -> None:
    """
    Log a single agent reasoning turn in a structured way.
    Useful for building routing traces.

    Args:
        logger: the agent's logger
        agent_name: human-readable agent identifier
        question: input to the agent
        response: agent's output
        step: turn index within the pipeline
    """
    logger.info(
        f"[bold cyan]Step {step} | {agent_name}[/bold cyan]\n"
        f"  INPUT : {question[:120]}{'...' if len(question) > 120 else ''}\n"
        f"  OUTPUT: {response[:200]}{'...' if len(response) > 200 else ''}"
    )


def log_routing_decision(
    logger: logging.Logger,
    question: str,
    specialists: list,
    confidence: float,
    reasoning: str,
) -> None:
    """Log the orchestrator's routing decision."""
    logger.info(
        f"[bold green]ROUTING[/bold green] → {specialists} "
        f"(conf={confidence:.2f}) | {reasoning}"
    )
    logger.debug(f"Full question: {question}")
