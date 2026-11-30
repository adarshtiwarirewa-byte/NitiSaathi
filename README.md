# NitiSaathi

NitiSaathi turns government policy PDFs and grounded web research into structured, source-linked explanations in nine Indian languages. It can extract text from scanned PDFs with local Tesseract OCR and read answers aloud with Sarvam TTS.

## Screenshots

<div align="center">
  <img src="docs/images/nitisaathi-overview.png" alt="NitiSaathi landing page and policy workspace" width="49%" />
  <img src="docs/images/nitisaathi-workspace.png" alt="NitiSaathi policy document and question workspace" width="49%" />
</div>

## Run locally

Requirements: Python, Node.js, the backend dependencies in `requirements.txt`, and the local IndicLID model files under `data/models/indiclid/`.

1. Create `.env` from `.env.example` and configure the keys for the features you want to use:
   - `SARVAM_API_KEY` is used by default to generate answers and by text-to-speech.
   - `GEMINI_API_KEY` is used for web research and Google Search grounding. The default answer provider is Sarvam; Gemini can also be selected for answer generation with `LLM_PROVIDER=gemini`.
2. In one terminal, from the project root, start the API:

   ```powershell
   .venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
   ```

3. In another terminal, start the frontend:

   ```powershell
   cd frontend
   npm run dev
   ```

4. Open the Vite URL (usually `http://localhost:5173`). The API health endpoint is `http://127.0.0.1:8000/health`.

The frontend begins in web-research mode. Add a PDF to switch to document-grounded answers. Uploads, extracted pages, and the local Chroma index are stored under `data/` and are excluded from Git. Scanned PDFs require Tesseract and the language data described in [the OCR setup guide](docs/scanned-pdf-ocr.md).

## Google API billing for web research

Web research uses Gemini 3.8 Flash with Google Search grounding. A Gemini API key by itself is not enough: Google does not provide Search grounding for this model to Free-tier API projects. To use web research, create or select a Google AI Studio project, enable billing for that project, and put a key belonging to that same project in `GEMINI_API_KEY`. Review Google's [current pricing](https://ai.google.dev/gemini-api/docs/pricing) and [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) before enabling billing; model tokens and Search grounding usage may incur charges.

Without Google billing, you can still test the PDF workflow by uploading or selecting a policy document. PDF answers use Sarvam by default and do not call Google Search; Sarvam API usage may have its own charges or credits. If web research is attempted with a Free-tier Google project, NitiSaathi displays an explanation and directs the user to PDF mode.

Never commit `.env` or share API keys. Keep `.env` local; `.env.example` contains placeholders only.

## Project layout

- `frontend/`: React and Vite application
- `backend/app/api/`: document and web-research endpoints
- `backend/app/services/`: OCR, language detection, retrieval, LLM, and speech services
- `backend/tests/`: backend unit and integration tests
- `docs/`: feature notes and design references
