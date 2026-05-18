"""
tests/agents/test_code_agent.py

Unit tests for CodeAgent — code extraction, sandbox safety checks, execution.

No real subprocess execution for dangerous code paths — mocked or controlled
inputs only. Tests cover:
- role property
- _extract_code: fenced and unfenced blocks
- _check_imports: whitelist enforcement
- _execute_code: success and timeout paths (mocked subprocess)
- process(): RESPONSE with execution output
"""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.code_agent import CodeAgent
from src.communication.message import AgentRole, MessageType, make_task_message


class TestCodeAgentRole(unittest.TestCase):
    def test_role_is_code_specialist(self):
        agent = CodeAgent(base_url="http://localhost:8103", model_id="Qwen/Qwen3-4B")
        self.assertEqual(agent.role, AgentRole.CODE_SPECIALIST)


class TestCodeAgentExtractCode(unittest.TestCase):
    def setUp(self):
        self.agent = CodeAgent(base_url="http://localhost:8103", model_id="Qwen/Qwen3-4B")

    def test_extracts_python_fenced_block(self):
        raw = "Here is the code:\n```python\nprint('hello')\n```\nOutput: hello"
        code = self.agent._extract_code(raw)
        self.assertIn("print('hello')", code)

    def test_extracts_generic_fenced_block(self):
        raw = "```\nx = 1 + 1\nprint(x)\n```"
        code = self.agent._extract_code(raw)
        self.assertIn("x = 1 + 1", code)

    def test_returns_empty_string_when_no_code(self):
        raw = "The answer is 42. No code needed."
        code = self.agent._extract_code(raw)
        self.assertEqual(code, "")

    def test_strips_fence_markers(self):
        raw = "```python\nresult = 2 ** 10\n```"
        code = self.agent._extract_code(raw)
        self.assertNotIn("```", code)


class TestCodeAgentCheckImports(unittest.TestCase):
    def setUp(self):
        self.agent = CodeAgent(base_url="http://localhost:8103", model_id="Qwen/Qwen3-4B")

    def test_safe_imports_allowed(self):
        code = "import math\nprint(math.pi)"
        ok, msg = self.agent._check_imports(code)
        self.assertTrue(ok)
        self.assertIsNone(msg)

    def test_os_import_blocked(self):
        code = "import os\nos.system('rm -rf /')"
        ok, msg = self.agent._check_imports(code)
        self.assertFalse(ok)
        self.assertIsNotNone(msg)

    def test_subprocess_import_blocked(self):
        code = "import subprocess\nsubprocess.run(['ls'])"
        ok, msg = self.agent._check_imports(code)
        self.assertFalse(ok)

    def test_requests_import_blocked(self):
        code = "import requests\nrequests.get('http://evil.com')"
        ok, msg = self.agent._check_imports(code)
        self.assertFalse(ok)

    def test_no_imports_allowed(self):
        code = "x = 2 + 2\nprint(x)"
        ok, msg = self.agent._check_imports(code)
        self.assertTrue(ok)


class TestCodeAgentExecuteCode(unittest.TestCase):
    def setUp(self):
        self.agent = CodeAgent(base_url="http://localhost:8103", model_id="Qwen/Qwen3-4B")

    def test_executes_simple_code(self):
        code = "print(2 + 2)"
        stdout, stderr, success = self.agent._execute_code(code)
        self.assertTrue(success)
        self.assertIn("4", stdout)

    def test_captures_stderr_on_error(self):
        code = "raise ValueError('oops')"
        stdout, stderr, success = self.agent._execute_code(code)
        self.assertFalse(success)
        self.assertIn("ValueError", stderr)

    @patch("subprocess.run")
    def test_timeout_handled(self, mock_run):
        import subprocess
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="python", timeout=10)
        stdout, stderr, success = self.agent._execute_code("import time; time.sleep(999)")
        self.assertFalse(success)
        self.assertIn("timeout", stderr.lower())


class TestCodeAgentProcess(unittest.TestCase):
    def setUp(self):
        self.agent = CodeAgent(base_url="http://localhost:8103", model_id="Qwen/Qwen3-4B")

    @patch.object(CodeAgent, "generate", new_callable=AsyncMock)
    def test_process_returns_response_with_output(self, mock_generate):
        mock_generate.return_value = (
            "Here is the solution:\n"
            "```python\nprint(sum(range(1, 101)))\n```\n"
            "Output: 5050\n"
            "Answer: 5050"
        )
        task = make_task_message(
            question="Sum numbers 1 to 100",
            specialist=AgentRole.CODE_SPECIALIST,
            question_id="q020",
        )
        response = asyncio.get_event_loop().run_until_complete(self.agent.process(task))
        self.assertEqual(response.message_type, MessageType.RESPONSE)
        self.assertIn("5050", response.content)

    @patch.object(CodeAgent, "generate", new_callable=AsyncMock, side_effect=Exception("vllm down"))
    def test_process_returns_error_on_llm_failure(self, _):
        task = make_task_message(
            question="Write sorting algorithm",
            specialist=AgentRole.CODE_SPECIALIST,
            question_id="q021",
        )
        response = asyncio.get_event_loop().run_until_complete(self.agent.process(task))
        self.assertEqual(response.message_type, MessageType.ERROR)

    @patch.object(CodeAgent, "generate", new_callable=AsyncMock)
    def test_blocked_import_returns_error_content(self, mock_generate):
        mock_generate.return_value = (
            "```python\nimport os\nos.listdir('/')\n```\nAnswer: files"
        )
        task = make_task_message(
            question="List files",
            specialist=AgentRole.CODE_SPECIALIST,
            question_id="q022",
        )
        response = asyncio.get_event_loop().run_until_complete(self.agent.process(task))
        # Should still return a RESPONSE but note the blocked import
        self.assertIn(response.message_type, [MessageType.RESPONSE, MessageType.ERROR])


if __name__ == "__main__":
    unittest.main()
