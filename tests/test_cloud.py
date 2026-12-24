import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

spec = importlib.util.spec_from_file_location(
    "docops_cloud", Path(__file__).resolve().parents[1] / "api" / "main.py"
)
cloud = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cloud)


class CloudTests(unittest.TestCase):
    def test_health_and_auth_guard(self):
        client = TestClient(cloud.app)
        self.assertEqual(client.get("/api/health").json()["status"], "ok")
        self.assertEqual(
            client.post("/api/chat/stream", json={"question": "hello"}).status_code, 401
        )

    def test_cosine(self):
        self.assertAlmostEqual(cloud.cosine([1, 0], [1, 0]), 1)
        self.assertEqual(cloud.cosine([0, 0], [1, 0]), 0)

    @patch.object(cloud, "gemini")
    def test_batch_embeddings(self, gemini):
        gemini.return_value = {"embeddings": [{"values": [1, 2]}, {"values": [3, 4]}]}
        self.assertEqual(cloud.embed_documents(["a", "b"]), [[1, 2], [3, 4]])
        self.assertEqual(gemini.call_args.args[1], "batchEmbedContents")

    def test_service_config(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "vercel.json").read_text())
        self.assertEqual(config["services"]["backend"]["entrypoint"], "main:app")
        self.assertTrue(
            (root / config["services"]["backend"]["root"] / "requirements.txt").exists()
        )
