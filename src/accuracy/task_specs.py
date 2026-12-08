from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/Llama-2-7b-hf"
TASKS = {
    "wikitext2": ("eval_ppl", ["wikitext2", "--context", "2048", "--stride", "2048"],
                  "wiki2-w8a8-block2048"),
    "c4-cherryq": ("c4_cherryq", [], "c4-cherryq-w8a8"),
    "hellaswag": ("eval_accuracy", ["hellaswag"], "hellaswag-w8a8"),
}
