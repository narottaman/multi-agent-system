"""
src/utils/model_loader.py

Utility for loading models via vLLM (served as OpenAI-compatible
API endpoints) or directly via HuggingFace transformers.

Architecture:
- Orchestrator and each specialist run as separate vLLM servers.
- This module provides:
    1. VLLMClient — thin HTTP wrapper that calls a running vLLM server
    2. start_vllm_server() — subprocess launcher for a vLLM server
    3. wait_for_server() — polls until server is healthy
    4. HFModelLoader — direct HF loading for training / inference
       without a server (used by trainer.py)

Why vLLM servers instead of in-process?
- Each specialist can be independently swapped or updated.
- vLLM's continuous batching handles concurrent specialist calls.
- Mirrors production multi-service architectures — strong portfolio signal.
"""

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


# ============================================================
# Data class for vLLM server configuration
# ============================================================

@dataclass
class VLLMServerConfig:
    model_path: str
    port: int
    gpu_id: int
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 4096
    max_num_seqs: int = 16
    dtype: str = "float16"
    trust_remote_code: bool = True


# ============================================================
# vLLM HTTP Client
# ============================================================

class VLLMClient:
    """
    Thin HTTP client for a running vLLM OpenAI-compatible server.

    Usage:
        client = VLLMClient(host="localhost", port=8100, model_path="...")
        response = client.chat(messages=[{"role": "user", "content": "Hello"}])
        text = response["choices"][0]["message"]["content"]
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8100,
        model_path: str = "",
        timeout: int = 120,
    ) -> None:
        self.base_url = f"http://{host}:{port}"
        self.model_path = model_path
        self.timeout = timeout
        self.session = requests.Session()

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 512,
        repetition_penalty: float = 1.0,
        stop: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Send a chat completion request.

        Args:
            messages: OpenAI-format messages list
            temperature: sampling temperature
            top_p: nucleus sampling
            max_tokens: max tokens to generate
            repetition_penalty: penalise repeated tokens
            stop: list of stop strings

        Returns:
            Full JSON response dict from vLLM.

        Raises:
            requests.HTTPError on non-200 response.
            requests.Timeout if server does not respond within self.timeout.
        """
        payload: Dict[str, Any] = {
            "model": self.model_path,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "repetition_penalty": repetition_penalty,
        }
        if stop:
            payload["stop"] = stop

        resp = self.session.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def extract_text(self, response: Dict[str, Any]) -> str:
        """Extract the assistant's text from a chat completion response."""
        try:
            return response["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as e:
            logger.error(f"Failed to extract text from response: {e}\n{response}")
            return ""

    def is_healthy(self) -> bool:
        """Check if the vLLM server is alive."""
        try:
            resp = self.session.get(f"{self.base_url}/health", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    def get_models(self) -> List[str]:
        """List models loaded on the server."""
        resp = self.session.get(f"{self.base_url}/v1/models", timeout=10)
        resp.raise_for_status()
        return [m["id"] for m in resp.json().get("data", [])]


# ============================================================
# Server lifecycle management
# ============================================================

def start_vllm_server(config: VLLMServerConfig) -> subprocess.Popen:
    """
    Launch a vLLM server as a background subprocess.

    Args:
        config: VLLMServerConfig dataclass

    Returns:
        Popen object. Caller is responsible for terminating.
    """
    hf_cache = os.environ.get("HF_HOME", "/scratch/ngangada/hf_cache")
    env = {**os.environ, "HF_HOME": hf_cache, "CUDA_VISIBLE_DEVICES": str(config.gpu_id)}

    cmd = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", config.model_path,
        "--port", str(config.port),
        "--tensor-parallel-size", str(config.tensor_parallel_size),
        "--gpu-memory-utilization", str(config.gpu_memory_utilization),
        "--max-model-len", str(config.max_model_len),
        "--max-num-seqs", str(config.max_num_seqs),
        "--dtype", config.dtype,
        "--disable-log-requests",
    ]
    if config.trust_remote_code:
        cmd.append("--trust-remote-code")

    log_path = Path(os.environ.get("LOG_DIR", "logs")) / f"vllm_port{config.port}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting vLLM server on port {config.port} | model: {config.model_path}")
    with open(log_path, "w") as log_file:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    return proc


def wait_for_server(
    host: str,
    port: int,
    timeout: int = 300,
    poll_interval: float = 5.0,
) -> bool:
    """
    Poll the vLLM health endpoint until it responds or timeout expires.

    Args:
        host: server host
        port: server port
        timeout: max seconds to wait
        poll_interval: seconds between polls

    Returns:
        True if server is healthy, False on timeout.
    """
    url = f"http://{host}:{port}/health"
    deadline = time.time() + timeout
    logger.info(f"Waiting for vLLM server at {url} (timeout={timeout}s)...")
    while time.time() < deadline:
        try:
            resp = requests.get(url, timeout=3)
            if resp.status_code == 200:
                logger.info(f"[bold green]vLLM server on port {port} is ready.[/bold green]")
                return True
        except Exception:
            pass
        time.sleep(poll_interval)
    logger.error(f"vLLM server on port {port} did not start within {timeout}s.")
    return False


def start_and_wait(config: VLLMServerConfig, timeout: int = 300) -> subprocess.Popen:
    """
    Convenience: start server and block until healthy.

    Returns:
        Popen object for the server process.

    Raises:
        RuntimeError if server does not start within timeout.
    """
    proc = start_vllm_server(config)
    ok = wait_for_server("localhost", config.port, timeout=timeout)
    if not ok:
        proc.terminate()
        raise RuntimeError(
            f"vLLM server on port {config.port} failed to start. "
            f"Check logs/vllm_port{config.port}.log"
        )
    return proc


# ============================================================
# Direct HuggingFace model loader (for training only)
# ============================================================

class HFModelLoader:
    """
    Load a model + tokenizer directly with HuggingFace transformers.
    Used by trainer.py for LoRA SFT — not for inference.
    """

    def __init__(self, model_path: str, hf_cache: Optional[str] = None) -> None:
        self.model_path = model_path
        self.hf_cache = hf_cache or os.environ.get(
            "HF_HOME", "/scratch/ngangada/hf_cache"
        )
        os.environ["HF_HOME"] = self.hf_cache
        os.environ["TRANSFORMERS_CACHE"] = self.hf_cache

    def load_tokenizer(self):
        """Load tokenizer only (fast, used for data preprocessing)."""
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            cache_dir=self.hf_cache,
        )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return tok

    def load_model_for_training(self, torch_dtype="float16", device_map="auto"):
        """
        Load a base model in fp16 for LoRA SFT training.

        Returns:
            (model, tokenizer) tuple.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if torch_dtype == "float16" else torch.bfloat16

        logger.info(f"Loading model for training: {self.model_path}")
        tokenizer = self.load_tokenizer()
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
            cache_dir=self.hf_cache,
            attn_implementation="eager",   # use flash_attention_2 if available
        )
        model.config.use_cache = False     # required for gradient checkpointing
        return model, tokenizer
