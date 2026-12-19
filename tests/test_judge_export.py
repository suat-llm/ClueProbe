import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class JudgeExportTests(unittest.TestCase):
    def test_join_and_export_feed_behavior_entry_point(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = read_jsonl(ROOT / "tests/fixtures/inference_jobs.jsonl")
            source = next(row for row in jobs if row["exp"] == "INDUCE")
            common = {
                **source,
                "model_tag": "synthetic-model",
                "inference_status": "ok",
                "raw_answer": "PRIVATE_REASONING_SENTINEL",
                "final_answer": "FINAL_ANSWER_SENTINEL",
            }
            predictions = [common, {**common, "prompt_id": "P1"}]
            references = [{**source, "label": "A", "reference": "REFERENCE_SENTINEL"}]
            write_jsonl(root / "predictions.jsonl", predictions)
            write_jsonl(root / "references.jsonl", references)
            join = [
                sys.executable, str(ROOT / "tools/join_references.py"),
                "--predictions", str(root / "predictions.jsonl"),
                "--references", str(root / "references.jsonl"),
            ]

            def run(command):
                completed = subprocess.run(command, capture_output=True, text=True, check=False)
                self.assertEqual(completed.returncode, 0, completed.stderr)

            default_output = root / "joined.jsonl"
            run(join + ["--output", str(default_output)])
            joined = read_jsonl(default_output)
            self.assertEqual(joined[0]["model_answer"], common["final_answer"])
            self.assertIsInstance(joined[0]["reference"], dict)
            self.assertNotIn("raw_answer", joined[0])

            judge_input = root / "judge-input.jsonl"
            run(join + ["--format", "judge-v11", "--output", str(judge_input)])
            exported = read_jsonl(judge_input)
            self.assertEqual(len({row["id"] for row in exported}), 2)
            for row in exported:
                self.assertEqual(row["raw_answer"], common["final_answer"])
                self.assertEqual(row["reference_answer"], "REFERENCE_SENTINEL")

            prompts = root / "behavior.jsonl"
            run([
                sys.executable, str(ROOT / "scripts/eval.py"), "--phase", "production",
                "--stage", "behavior", "--input", str(judge_input), "--output", str(prompts),
            ])
            self.assertEqual([row["id"] for row in read_jsonl(prompts)], [row["id"] for row in exported])
            text = prompts.read_text(encoding="utf-8")
            self.assertIn("FINAL_ANSWER_SENTINEL", text)
            self.assertNotIn("PRIVATE_REASONING_SENTINEL", text)
            self.assertNotIn("REFERENCE_SENTINEL", text)
