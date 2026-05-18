"""
tests/utils/test_model_loader.py

Unit tests for model_loader.py.

These tests mock HTTP calls so no actual vLLM server is needed.
Tests cover:
- VLLMServerConfig dataclass defaults
- VLLMClient.chat() request/response parsing
- VLLMClient.extract_text() helper
- VLLMClient.is_healthy() success and failure paths
- wait_for_server timeout behaviour
"""

import unittest
from unittest.mock import MagicMock, patch

from src.utils.model_loader import VLLMClient, VLLMServerConfig


class TestVLLMServerConfig(unittest.TestCase):
    def test_default_fields(self):
        cfg = VLLMServerConfig(model_id="Qwen/Qwen3-4B", port=8101, gpu_id=1)
        self.assertEqual(cfg.port, 8101)
        self.assertEqual(cfg.gpu_id, 1)
        self.assertIsInstance(cfg.max_model_len, int)
        self.assertIsInstance(cfg.gpu_memory_utilization, float)

    def test_base_url_format(self):
        cfg = VLLMServerConfig(model_id="Qwen/Qwen3-4B", port=8101, gpu_id=1)
        self.assertIn("8101", cfg.base_url)
        self.assertTrue(cfg.base_url.startswith("http"))


class TestVLLMClientExtractText(unittest.TestCase):
    def setUp(self):
        self.client = VLLMClient(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")

    def test_extract_text_from_valid_response(self):
        mock_response = {
            "choices": [{"message": {"content": "The answer is 42."}}]
        }
        text = self.client.extract_text(mock_response)
        self.assertEqual(text, "The answer is 42.")

    def test_extract_text_empty_choices(self):
        text = self.client.extract_text({"choices": []})
        self.assertEqual(text, "")

    def test_extract_text_missing_key(self):
        text = self.client.extract_text({})
        self.assertEqual(text, "")


class TestVLLMClientIsHealthy(unittest.TestCase):
    def setUp(self):
        self.client = VLLMClient(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")

    @patch("requests.get")
    def test_is_healthy_true_on_200(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_get.return_value = mock_resp
        self.assertTrue(self.client.is_healthy())

    @patch("requests.get")
    def test_is_healthy_false_on_500(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_get.return_value = mock_resp
        self.assertFalse(self.client.is_healthy())

    @patch("requests.get", side_effect=Exception("connection refused"))
    def test_is_healthy_false_on_exception(self, _):
        self.assertFalse(self.client.is_healthy())


class TestVLLMClientChat(unittest.TestCase):
    def setUp(self):
        self.client = VLLMClient(base_url="http://localhost:8101", model_id="Qwen/Qwen3-4B")

    @patch("requests.post")
    def test_chat_returns_parsed_json(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Hello!"}}]
        }
        mock_post.return_value = mock_resp

        messages = [{"role": "user", "content": "Hi"}]
        result = self.client.chat(messages)
        self.assertIn("choices", result)
        self.assertEqual(result["choices"][0]["message"]["content"], "Hello!")

    @patch("requests.post")
    def test_chat_raises_on_non_200(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 503
        mock_resp.text = "Service Unavailable"
        mock_post.return_value = mock_resp

        with self.assertRaises(Exception):
            self.client.chat([{"role": "user", "content": "Hi"}])


class TestWaitForServer(unittest.TestCase):
    @patch("src.utils.model_loader.VLLMClient.is_healthy", return_value=True)
    def test_wait_for_server_succeeds_immediately(self, _):
        from src.utils.model_loader import wait_for_server
        # Should return without raising
        wait_for_server("http://localhost:8101", timeout=5, poll_interval=0.1)

    @patch("src.utils.model_loader.VLLMClient.is_healthy", return_value=False)
    def test_wait_for_server_raises_on_timeout(self, _):
        from src.utils.model_loader import wait_for_server
        with self.assertRaises(TimeoutError):
            wait_for_server("http://localhost:8101", timeout=0.2, poll_interval=0.05)


if __name__ == "__main__":
    unittest.main()
