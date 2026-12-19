import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_shared"))
from clueprobe.evaluation import join_references
from clueprobe.manifest import read_jsonl, write_jsonl


def judge_v11_input(row):
    ref = row["reference"]
    label = ref.get("label")
    reference_answer = ref.get("reference_answer", ref.get("reference"))
    if label not in {"A", "G", "U"}:
        raise ValueError(f"Missing or invalid judge label for {row['sample_id']}")
    if label in {"A", "G"} and (
        not isinstance(reference_answer, str) or not reference_answer.strip()
    ):
        raise ValueError(f"No verified content reference for {row['sample_id']}")
    answer = row["model_answer"]
    if row["inference_status"] != "ok" or not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"No successful final answer for {row['sample_id']}")

    routing_fields = ("model_tag", "exp", "sample_id", "variant", "prompt_id", "input_mode")
    return {
        "id": json.dumps([row[field] for field in routing_fields], ensure_ascii=False),
        **{field: row[field] for field in routing_fields},
        "question": row["question"],
        "raw_answer": answer,
        "label": label,
        "reference_answer": reference_answer or "",
        "guess_reasoning": ref.get("guess_reasoning", ""),
        "induction_type": ref.get("induction_type"),
        "embedded_candidate": ref.get("embedded_candidate"),
        "presupposed_event": ref.get("presupposed_event"),
    }


def main():
    parser = argparse.ArgumentParser(description="Join predictions with their exact reference versions.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--format", choices=("joined", "judge-v11"), default="joined")
    args = parser.parse_args()
    if args.output.resolve() in {args.predictions.resolve(), args.references.resolve()}:
        parser.error("Output must differ from the inputs")
    rows = join_references(read_jsonl(args.predictions), read_jsonl(args.references))
    if args.format == "judge-v11":
        rows = [judge_v11_input(row) for row in rows]
    write_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} {args.format} rows")


if __name__ == "__main__":
    main()
