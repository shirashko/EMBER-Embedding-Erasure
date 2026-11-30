"""gemini.make_client(): the Developer API unless EMBER_GEMINI_VERTEXAI asks for Vertex AI."""
import os
import unittest
from unittest import mock

from ember.evals import gemini


class MakeClientModeTest(unittest.TestCase):
    def _vertexai(self, env):
        clean = {k: v for k, v in os.environ.items()
                 if k not in gemini.API_KEY_VARS and k != "EMBER_GEMINI_VERTEXAI"}
        with mock.patch.dict(os.environ, {**clean, "GOOGLE_API_KEY": "test-key", **env}, clear=True), \
             mock.patch.object(gemini.genai, "Client") as client:
            gemini.make_client()
        return client.call_args.kwargs

    def test_developer_api_by_default(self):
        self.assertEqual(self._vertexai({}), {"vertexai": False, "api_key": "test-key"})
        self.assertFalse(self._vertexai({"EMBER_GEMINI_VERTEXAI": "0"})["vertexai"])

    def test_vertex_when_asked(self):
        for value in ("1", "true", "YES"):
            self.assertTrue(self._vertexai({"EMBER_GEMINI_VERTEXAI": value})["vertexai"])


if __name__ == "__main__":
    unittest.main()
