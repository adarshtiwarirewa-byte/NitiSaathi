# Contributing to NitiSaathi

## Branches

- `main` is the stable, reviewable project branch and should remain the GitHub default branch.
- Create `feature/<short-name>` for a new capability and `fix/<short-name>` for a correction.
- Open pull requests from those branches into `main`. Merge after the required GitHub Actions checks pass.

Start new work from the current `main`:

```powershell
git switch main
git pull origin main
git switch -c feature/short-name
```

For a bug fix, use a name such as `fix/upload-validation` instead. Do not develop the next feature on top of an older feature branch; this keeps each pull request focused and lets it be reviewed independently.

## Current integration note

`main` is already the remote default branch. The published `feature/web-research-mode` and `main` histories diverged from their shared base, so a merge preview reports conflicts in `backend/app/main.py`, `backend/app/services/web_research_service.py`, `backend/tests/test_web_research_service.py`, `frontend/src/App.tsx`, and `frontend/src/App.css`. Preserve the main-branch CORS and deferred model-loading changes while integrating the feature branch's current UI and web-research behavior. Resolve the overlapping source and test changes, run the checks below, then open the pull request into `main`. This is a local code-history issue; the remote default branch has not been changed.

Because this feature branch is already published, prefer merging the latest `origin/main` into it when you reconcile the histories. Rebasing would rewrite published commits and require a force push.

## Before opening a pull request

From the repository root, run:

```powershell
python -m pytest -q
cd frontend
npm run lint
npm run build
```

Keep API keys in `.env`, use public sample PDFs in screenshots and tests, and do not commit local model weights, OCR packs, uploaded PDFs, processed text, or Chroma data. If a change needs model assets, use mocks for ordinary unit tests and mark any real-model checks as integration tests.

## Pull request checklist

- Explain the user-visible behavior and the reason for the change.
- Include or update tests for changed behavior.
- Update the README or relevant documentation when setup, API behavior, cost, or limitations change.
- Confirm the complete backend test suite, frontend lint, and production build pass.
- Mention any manual checks and any work that still depends on external API access.
