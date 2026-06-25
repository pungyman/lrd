from __future__ import annotations
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from config import DATA_DIR, Config


def _resolve_parallel_file(lang: str, cfg: Config) -> Path:
    local_path = DATA_DIR / f"{lang}.json"
    if local_path.exists():
        return local_path

    from extract import _configure_hf_http

    _configure_hf_http()
    return Path(
        hf_hub_download(
            repo_id=cfg.data_repo,
            filename=f"{lang}.json",
            repo_type="dataset",
            revision=cfg.data_revision,
        )
    )


def load_parallel(
    langs,
    n: int,
    prompt_key: str = "translated_prompt",
    cfg: Config | None = None,
) -> dict[str, list[str]]:
    """First-n index-aligned prompts per language from translated_prompt."""
    cfg = cfg or Config()
    out: dict[str, list[str]] = {}
    lengths = set()
    for lang in langs:
        with open(_resolve_parallel_file(lang, cfg)) as f:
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
