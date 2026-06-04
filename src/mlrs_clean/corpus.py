from __future__ import annotations
import json
from .config import DATA_DIR

def load_parallel(langs, n: int, prompt_key: str = "translated_prompt") -> dict[str, list[str]]:
    """First-n index-aligned prompts per language from translated_prompt."""
    out: dict[str, list[str]] = {}
    lengths = set()
    for lang in langs:
        with open(DATA_DIR / f"{lang}.json") as f:
            data = json.load(f)
        lengths.add(len(data))
        out[lang] = [data[i][prompt_key] for i in range(n)]
    assert len(lengths) == 1, f"non-parallel corpus lengths: {lengths}"
    return out

def build_chat_inputs(tokenizer, prompts: list[str]) -> list[str]:
    """Apply the default chat template (add_generation_prompt=True), no system override."""
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for p in prompts
    ]
