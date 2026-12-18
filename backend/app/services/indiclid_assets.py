"""Lightweight paths and checks for the locally installed IndicLID assets."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = PROJECT_ROOT / "data" / "models" / "indiclid"

FTN_PATH = MODEL_ROOT / "indiclid-ftn" / "model_baseline_roman.bin"
FTR_PATH = MODEL_ROOT / "indiclid-ftr" / "model_baseline_roman.bin"
BERT_PATH = MODEL_ROOT / "indiclid-bert" / "basline_nn_simple.pt"
TOKENIZER_PATH = MODEL_ROOT / "tokenizer"

REQUIRED_MODEL_PATHS = (
    FTN_PATH,
    FTR_PATH,
    BERT_PATH,
    TOKENIZER_PATH / "tokenizer.json",
    TOKENIZER_PATH / "tokenizer_config.json",
)


def missing_model_paths() -> list[str]:
    """Return required IndicLID asset paths that are missing or empty."""
    return [
        str(path.relative_to(PROJECT_ROOT))
        for path in REQUIRED_MODEL_PATHS
        if not path.is_file() or path.stat().st_size == 0
    ]
