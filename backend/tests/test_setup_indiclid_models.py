import hashlib
import zipfile

from scripts import setup_indiclid_models as setup


def test_installer_extracts_only_the_expected_archive_member(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(setup, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(setup, "DOWNLOAD_CACHE", tmp_path / "downloads")
    setup.DOWNLOAD_CACHE.mkdir()
    archive_name = "test-model.zip"
    member_name = "model/model.bin"
    cached_archive = setup.DOWNLOAD_CACHE / archive_name
    with zipfile.ZipFile(cached_archive, "w") as archive:
        archive.writestr(member_name, b"model weights")
        archive.writestr("unrelated.txt", b"ignore this file")

    target = tmp_path / "data" / "models" / "model.bin"
    setup._install_archive_asset(
        archive_name,
        member_name,
        target,
        minimum_bytes=5,
    )

    assert target.read_bytes() == b"model weights"
    assert cached_archive.exists()


def test_tokenizer_checksum_check_rejects_a_different_file(monkeypatch, tmp_path):
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(b"x" * 1_000_001)
    monkeypatch.setattr(setup, "TOKENIZER_JSON_SHA256", "wrong-checksum")

    assert setup._valid_tokenizer_json(tokenizer) is False


def test_tokenizer_checksum_check_accepts_the_expected_digest(monkeypatch, tmp_path):
    tokenizer = tmp_path / "tokenizer.json"
    contents = b"expected tokenizer contents" * 50_000
    tokenizer.write_bytes(contents)
    expected = hashlib.sha256(contents).hexdigest()
    monkeypatch.setattr(setup, "TOKENIZER_JSON_SHA256", expected)

    assert setup._valid_tokenizer_json(tokenizer) is True
