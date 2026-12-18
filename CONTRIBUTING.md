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

## Integration history

`main` remains the remote default branch. The published `feature/web-research-mode` history had diverged from `main`; the current feature branch now includes a merge of the latest `origin/main`. Conflicts in the CI workflow, backend startup, web-research service and tests, feature documentation, and frontend styles/components were resolved while preserving the current UI and research behavior together with main's CORS and deferred model-loading improvements. Validate and publish the reconciled branch through a pull request into `main`.

Because the feature branch was already published, merging `origin/main` preserved its history. Future feature and fix branches should start from the latest `main`, as shown above.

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
