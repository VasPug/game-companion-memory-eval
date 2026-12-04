import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import experiment as exp


class GenerationBudget(unittest.TestCase):
    def test_long_reasoning_can_finish_every_stage_and_save_notes(self):
        requests = []

        def respond(request, **kwargs):
            body = json.loads(request.data)
            requests.append(body)
            fields = body["response_format"]["json_schema"]["schema"]["properties"]
            if "save" in fields:
                answer = {"drop": [], "save": [{"slot": 1, "text": "Gate open", "turn": 1}]}
            elif "slots" in fields:
                answer = {"slots": [1]}
            else:
                answer = {"choice": "A", "turns": [1]}
            # Simulate a provider needing 4,000 reasoning tokens before returning JSON.
            limited = any(body.get(k, 4096) < 4096 for k in
                          ("max_tokens", "max_completion_tokens", "max_output_tokens"))
            raw = {"id": str(len(requests)), "model": body["model"], "provider": "DeepInfra",
                   "usage": {"prompt_tokens": 100, "completion_tokens": 4096, "cost": 0.01,
                             "completion_tokens_details": {"reasoning_tokens": 4000}},
                   "choices": [{"finish_reason": "length" if limited else "stop",
                                "message": {"role": "assistant", "content": "" if limited else json.dumps(answer)}}]}
            return io.BytesIO(json.dumps(raw).encode())

        with tempfile.TemporaryDirectory() as directory, patch.object(exp.urllib.request, "urlopen", respond):
            root = Path(directory)
            for model in exp.PROVIDERS:
                with self.subTest(model=model):
                    out = root / exp.safe_name(model)
                    out.mkdir()
                    call = exp.adapter("test-key")
                    exp.baseline(out / "baseline.jsonl", model, {"q": ("dialogue", "A", {})}, call)
                    self.assertTrue(all(row["correct"] for row in exp.lines(out / "baseline.jsonl")))
                    episode = ([{"end_turn": 1}], ["1 | GM | Gate open"], {0: ("q", "Which gate?", "A")})
                    with patch.object(exp.mem, "call", lambda _, *args: call(model, *args)):
                        exp.mem.trajectory(out, exp.safe_name(model), "episode", 0, episode)
                    rows = exp.lines(out / f"{exp.safe_name(model)}_episode_0.jsonl")
                    self.assertEqual([r["api_status"] for r in rows], ["stop", "stop", "stop"])
                    self.assertIn("Gate open", requests[-1]["messages"][1]["content"])
                    self.assertEqual(rows[-1]["prediction"]["choice"], "A")

    def test_provider_cutoff_keeps_diagnostic_text_without_applying_partial_json(self):
        message = {"role": "assistant", "content": '{"save": [', "reasoning": "unfinished"}
        raw = {"id": "cutoff", "model": "google/gemma-3-4b-it", "provider": "DeepInfra",
               "usage": {"completion_tokens": 65536, "cost": 0.01},
               "choices": [{"finish_reason": "length", "message": message}]}
        with patch.object(exp.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(raw).encode())):
            row = exp.adapter("test-key")("google/gemma-3-4b-it", "write", "dialogue", exp.mem.PATCH, 800)
        self.assertIsNone(row["prediction"])
        self.assertEqual(row["api_status"], "length")
        self.assertEqual(row.get("response_message"), message)


if __name__ == "__main__":
    unittest.main()
