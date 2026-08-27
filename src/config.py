import os
from pathlib import Path
from types import SimpleNamespace
import yaml
from dotenv import load_dotenv

load_dotenv()  # populate os.environ from .env (no-op on HF Spaces)

_ROOT = Path(__file__).resolve().parent.parent
with open(_ROOT / "config.yaml") as f:
    _raw = yaml.safe_load(f)

# Allow HF Space to override data dir via env var
_raw["storage"]["data_dir"] = os.environ.get(
    "MEMGPT_DATA_DIR", _raw["storage"]["data_dir"]
)

# Resolve storage paths to absolute paths and ensure the dir exists
_data_dir = Path(_raw["storage"]["data_dir"]).resolve()
_data_dir.mkdir(parents=True, exist_ok=True)
for key in (
    "sessions_db",
    "recall_db",
    "archival_db",
    "archival_index",
    "embeddings_cache",
):
    _raw["storage"][key] = str(_data_dir / _raw["storage"][key])

# Validate API key exists (fail fast, not at first LLM call)
_provider = _raw["model"]["provider"]
_required_key = {
    "gemini": "GOOGLE_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}.get(_provider)

if _required_key and not os.environ.get(_required_key):
    raise RuntimeError(
        f"{_required_key} not set (required for provider '{_provider}'). "
        "Copy .env.example to .env and fill it in."
    )


# Simple attribute-access wrapper: settings.model.name, settings.storage.data_dir, etc.
def _wrap(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _wrap(v) for k, v in d.items()})
    return d


settings = _wrap(_raw)
