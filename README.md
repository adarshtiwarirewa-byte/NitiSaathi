# NitiSaathi

NitiSaathi helps people understand government policy using either an uploaded PDF or grounded web research. It retrieves supporting passages, returns a structured explanation in one of nine Indian languages, and links claims to source pages or websites. Scanned PDF pages can use local Tesseract OCR; answers can be read aloud with Sarvam text-to-speech.

## Screenshots

<div align="center">
  <img src="docs/images/nitisaathi-overview.png" alt="NitiSaathi landing page and policy workspace" width="49%" />
  <img src="docs/images/nitisaathi-workspace.png" alt="NitiSaathi policy document and question workspace" width="49%" />
</div>

## Requirements

- Python 3.12. The GitHub Actions workflow uses this version.
- Node.js 22 and npm.
- Several GB of free disk space for local language models and runtime caches.
- A Sarvam API key for PDF answers and text-to-speech.
- A Gemini API key from a billing-enabled Google AI Studio project for Google Search-grounded web research.
- Tesseract OCR only when testing scanned PDFs.

The IndicLID weights are large and intentionally excluded from Git. Run the included installer once after cloning; it downloads the official [AI4Bharat IndicLID v1.0 release](https://github.com/AI4Bharat/IndicLID#download-indiclid-model) and the tokenizer files from a pinned [AI4Bharat IndicBERTv2 tokenizer revision](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only/tree/9f78b63c989dcd48a5607993da812ed269ef42ae). The script checks the archive contents and installs the exact files expected by the backend.

## Set up on Windows

Run these commands from PowerShell:

```powershell
git clone https://github.com/adarshtiwarirewa-byte/NitiSaathi.git
cd NitiSaathi
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python scripts/setup_indiclid_models.py
```

On Linux or macOS, create the environment with `python3.12 -m venv .venv`, activate it with `source .venv/bin/activate`, then run `python -m pip install --upgrade pip`, `pip install -r requirements.txt`, `cp .env.example .env`, and `python scripts/setup_indiclid_models.py` from the repository root.

Open `.env` and add your own keys. `SARVAM_API_KEY` enables the default PDF answer provider and speech. `GEMINI_API_KEY` enables web research. The health endpoint reports which features are configured without returning any key values.

For a deployed frontend, set `FRONTEND_URL` in the backend environment to its origin. Multiple origins can be comma-separated; local Vite origins remain allowed automatically.

For PDF pages that are scans, install the Tesseract OCR engine and then run:

```powershell
.\scripts\install_ocr_language_data.ps1
```

The OCR language data is stored locally under the Git-ignored `data/ocr/tessdata/` directory. Digital PDFs with selectable text do not normally need Tesseract.

## Run locally

Start the backend in one terminal from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --reload
```

Start the frontend in a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open the Vite URL, usually `http://localhost:5173`. The API runs at `http://127.0.0.1:8000`; its health endpoint is `http://127.0.0.1:8000/health`.

The frontend starts in web-research mode. Selecting or uploading a PDF switches to document-grounded answers. Uploaded PDFs, extracted text, chunks, and the Chroma vector index stay on the local machine under `data/`. Use **Remove saved PDF** in the policy library to remove a document and its indexed passages.

## API keys, provider selection, and cost

The default document answer provider is Sarvam. Gemini is used for web research and Google Search grounding. Search grounding may be unavailable to Free-tier Google API projects; use a billing-enabled project and review Google's [pricing](https://ai.google.dev/gemini-api/docs/pricing) and [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) before sending requests.

`LLM_FALLBACK_ENABLED` defaults to `false`, so a Sarvam failure does not silently send a PDF question to Gemini. Set it to `true` only when Gemini fallback is configured and its API usage is acceptable. You can select Gemini as the primary PDF answer provider with `LLM_PROVIDER=gemini`.

Keep `.env` private. `.env.example` contains placeholders only. Never commit API keys.

## Health and troubleshooting

`GET /health` means the FastAPI process is responding. Its `capabilities` object separately reports whether IndicLID model files and provider keys are configured. It does not contact paid providers or predict quota availability.

- **PDF upload says the language detector cannot start:** run `python scripts/setup_indiclid_models.py` and check that all files completed.
- **Scanned pages are unreadable:** install Tesseract and its language packs using `scripts/install_ocr_language_data.ps1`; check scan quality and orientation.
- **Web research returns a quota or billing error:** check that `GEMINI_API_KEY` belongs to the billing-enabled project selected in AI Studio and review current quotas.
- **PDF answer fails:** check `SARVAM_API_KEY`, the selected `LLM_PROVIDER`, and whether you explicitly enabled Gemini fallback.
- **Frontend cannot connect:** start the backend and confirm port 8000 is available. Set `VITE_API_URL` in the frontend environment only when the API is not using the local default.

## Tests and checks

Backend unit tests use mocks and temporary storage. Tests marked `integration` are excluded by default, and IndicLID inference tests skip when model assets are absent.

```powershell
python -m pytest -q
cd frontend
npm run lint
npm run build
```

GitHub Actions runs the backend unit suite, frontend lint, and production build on `main`, `feature/*`, and `fix/*` pushes, and on pull requests targeting `main`.

## Branch workflow

Keep `main` as the stable default branch. The current `feature/web-research-mode` branch has been reconciled with `main`; open its pull request into `main` after the checks pass. Create each future `feature/<name>` or `fix/<name>` branch from the latest `main`; see [CONTRIBUTING.md](CONTRIBUTING.md) for the integration history and commands.

## Project boundaries

- This is a local demo. The API has no user authentication or per-user quotas; do not expose it publicly without adding those controls.
- Generated explanations can be wrong even when their structure and citations validate. Review the linked sources and verify current rules with the issuing authority.
- OCR depends on scan quality and the correct language pack. Citations identify pages; they do not highlight exact image coordinates.
- No project-specific answer-quality score is published yet. See the [manual evaluation checklist](docs/manual-evaluation.md) before making accuracy claims.

## Project layout

- `frontend/`: React and Vite interface
- `backend/app/api/`: document, speech, and web-research HTTP endpoints
- `backend/app/services/`: OCR, language detection, retrieval, provider adapters, and speech
- `backend/tests/`: backend unit tests
- `scripts/`: model setup, OCR setup, and diagnostic scripts
- `docs/`: setup, design, and evaluation notes
