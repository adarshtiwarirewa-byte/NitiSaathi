"""Download the pinned IndicLID assets used by NitiSaathi.

The three classifier archives are published by AI4Bharat. The tokenizer-only
snapshot is pinned to the Hugging Face commit that contains the tokenizer
files, avoiding a download of the much larger pretrained BERT weights.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "data" / "models" / "indiclid"
DOWNLOAD_CACHE = MODEL_ROOT / "downloads"

RELEASE_BASE = "https://github.com/AI4Bharat/IndicLID/releases/download/v1.0"
MODEL_ARCHIVES = (
    (
        "indiclid-ftn.zip",
        "indiclid-ftn/model_baseline_roman.bin",
        MODEL_ROOT / "indiclid-ftn" / "model_baseline_roman.bin",
        100_000_000,
    ),
    (
        "indiclid-ftr.zip",
        "indiclid-ftr/model_baseline_roman.bin",
        MODEL_ROOT / "indiclid-ftr" / "model_baseline_roman.bin",
        100_000_000,
    ),
    (
        "indiclid-bert.zip",
        "indiclid-bert/basline_nn_simple.pt",
        MODEL_ROOT / "indiclid-bert" / "basline_nn_simple.pt",
        500_000_000,
    ),
)

TOKENIZER_REPO = "ai4bharat/IndicBERTv2-MLM-only"
TOKENIZER_REVISION = "9f78b63c989dcd48a5607993da812ed269ef42ae"
TOKENIZER_JSON_SHA256 = "6af22a5c4bc890322c365fcb77dd77c06cbb9b088ffa50db1892d5220313c495"
TOKENIZER_FILES = (
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def _valid_asset(path: Path, minimum_bytes: int) -> bool:
    return path.is_file() and path.stat().st_size >= minimum_bytes


def _valid_tokenizer_json(path: Path) -> bool:
    if not _valid_asset(path, 1_000_000):
        return False
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest == TOKENIZER_JSON_SHA256


def _download_archive(url: str, filename: str) -> tuple[Path, bool]:
    """Return an existing cached archive or download one to a temporary file."""
    cached = DOWNLOAD_CACHE / filename
    if cached.is_file():
        return cached, False

    DOWNLOAD_CACHE.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        prefix=f"{filename}.", suffix=".part", dir=DOWNLOAD_CACHE, delete=False
    )
    temporary = Path(handle.name)
    handle.close()
    try:
        print(f"Downloading {filename} from the official AI4Bharat release…")

        def report_progress(block_count: int, block_size: int, total_size: int) -> None:
            if total_size <= 0:
                return
            percent = min(100, int(block_count * block_size * 100 / total_size))
            print(f"\r{filename}: {percent}%", end="", flush=True)

        urllib.request.urlretrieve(url, temporary, reporthook=report_progress)
        print()
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return temporary, True


def _install_archive_asset(
    archive_name: str,
    member_name: str,
    target: Path,
    minimum_bytes: int,
) -> None:
    if _valid_asset(target, minimum_bytes):
        print(f"Already installed: {target.relative_to(PROJECT_ROOT)}")
        return

    archive, is_temporary = _download_archive(
        f"{RELEASE_BASE}/{archive_name}", archive_name
    )
    temporary_target = target.with_name(target.name + ".part")
    try:
        with zipfile.ZipFile(archive) as bundle:
            damaged_member = bundle.testzip()
            if damaged_member:
                raise RuntimeError(
                    f"Archive validation failed at {damaged_member!r}: {archive}"
                )
            try:
                info = bundle.getinfo(member_name)
            except KeyError as exc:
                raise RuntimeError(
                    f"Expected file {member_name!r} is missing from {archive_name}."
                ) from exc
            if info.file_size < minimum_bytes:
                raise RuntimeError(
                    f"The model file in {archive_name} is unexpectedly small."
                )

            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, temporary_target.open("wb") as destination:
                shutil.copyfileobj(source, destination)

        if not _valid_asset(temporary_target, minimum_bytes):
            raise RuntimeError(f"Downloaded model file failed size validation: {target}")
        temporary_target.replace(target)
        print(f"Installed: {target.relative_to(PROJECT_ROOT)}")
    finally:
        temporary_target.unlink(missing_ok=True)
        if is_temporary:
            archive.unlink(missing_ok=True)


def _install_tokenizer() -> None:
    tokenizer_dir = MODEL_ROOT / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    for filename in TOKENIZER_FILES:
        target = tokenizer_dir / filename
        if filename == "tokenizer.json" and _valid_tokenizer_json(target):
            print(f"Already installed: {target.relative_to(PROJECT_ROOT)}")
            continue
        if filename != "tokenizer.json" and _valid_asset(target, 10):
            continue

        cached_file = hf_hub_download(
            repo_id=TOKENIZER_REPO,
            filename=filename,
            revision=TOKENIZER_REVISION,
        )
        temporary_target = target.with_name(target.name + ".part")
        try:
            shutil.copyfile(cached_file, temporary_target)
            if temporary_target.stat().st_size == 0:
                raise RuntimeError(f"Downloaded tokenizer file is empty: {filename}")
            if filename == "tokenizer.json" and not _valid_tokenizer_json(temporary_target):
                raise RuntimeError("The pinned tokenizer checksum does not match.")
            temporary_target.replace(target)
        finally:
            temporary_target.unlink(missing_ok=True)
        print(f"Installed: {target.relative_to(PROJECT_ROOT)}")


def main() -> None:
    for archive_name, member_name, target, minimum_bytes in MODEL_ARCHIVES:
        _install_archive_asset(
            archive_name,
            member_name,
            target,
            minimum_bytes,
        )
    _install_tokenizer()

    missing = [
        target
        for _, _, target, minimum_bytes in MODEL_ARCHIVES
        if not _valid_asset(target, minimum_bytes)
    ]
    missing.extend(
        MODEL_ROOT / "tokenizer" / filename
        for filename in TOKENIZER_FILES
        if not (MODEL_ROOT / "tokenizer" / filename).is_file()
    )
    tokenizer_json = MODEL_ROOT / "tokenizer" / "tokenizer.json"
    if tokenizer_json.is_file() and not _valid_tokenizer_json(tokenizer_json):
        missing.append(MODEL_ROOT / "tokenizer" / "tokenizer.json")
    if missing:
        raise RuntimeError(
            "IndicLID setup is incomplete: "
            + ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        )

    print("IndicLID model assets are ready for local PDF processing.")


if __name__ == "__main__":
    main()
