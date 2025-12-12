<!-- Where: AGENTS.md | What: Repository contribution guide | Why: Keep collaborators aligned on workflow and style -->
# Repository Guidelines

## Project Structure & Module Organization
- Experiments live under `experiments/expXXX_name/` (e.g., `exp000_baseline`, `exp001_fe`). Each has `run.py`, `config.yaml`, `exp/*.yaml` for minor configs, `src/` for training code, `utils/` for shared helpers, and `output/` for artifacts.
- Shared assets: `input/` for raw data, `output/` for global artifacts, `notebook/` for EDA, `tools/` for CLI helpers (`upload_model.py`, `check_submission.py`).
- Environment wiring and Docker entrypoints are defined in `Makefile`, `compose*.yaml`, and `Dockerfile*`.

## Build, Test, and Development Commands
- `cp .env.example .env` then fill Kaggle/W&B secrets before any run.
- `make build` — build the Docker image (CPU variant when `CPU=1`).
- `make bash [exp=000]` — open a container shell; `exp` mounts a specific experiment directory.
- `make jupyter [exp=000]` — start Jupyter Lab with the chosen experiment mounted; `make down` stops services.
- Inside the container: `python run.py exp=001` (from the experiment folder) or `python experiments/exp000_baseline/run.py exp=debug` to execute a specific minor config.

## Coding Style & Naming Conventions
- Python 3.x, PEP 8, 4-space indent; prefer type hints and `dataclass` configs (see `src/config.py`).
- Use snake_case for variables/functions, PascalCase for dataclasses, kebab/underscore patterns for experiment folders: `expNNN_label` with zero-padded numbers.
- Centralize tunables in `config.py` or `exp/*.yaml`; avoid magic numbers in code/tests. Keep files under 300 LOC and functions single-purpose.

## Testing Guidelines
- Add or run `pytest`-style tests under `experiments/expXXX_name/tests/` with files named `test_*.py`; keep fixtures small and deterministic.
- Before pushing, run `pytest` (or targeted module tests) inside the container; at minimum include a smoke test for any new training or preprocessing function.
- Validate that runs succeed with `exp=debug` configs to keep iterations fast.

## Commit & Pull Request Guidelines
- Follow the short, action-focused style seen in history (`baseline`, `eda init`, `fe init`). Use present-tense summaries plus scope (e.g., `add fe preprocessing pipeline`).
- Each PR should note: purpose, key changes, how to run/reproduce (commands used), and any dataset/output expectations. Attach logs or screenshots for training metrics when relevant.
- Keep diffs small and reversible; prefer separate commits for config, code, and docs.

## Security & Configuration Tips
- Never commit secrets (.env, Kaggle API keys, W&B tokens). Use `.env` and environment variables; confirm `COMPETITION` is set for W&B project naming.
- Large artifacts belong in `output/` (ignored) or external storage; keep `input/` synced to the expected Kaggle dataset paths.
- Disable online logging when needed via `use_wandb=False` or `debug=True` in configs.

Motto: “Small, clear, safe steps in Japanese — always grounded in real docs.”

# Principles
* Keep changes minimal, safe, and reversible.
* Prefer clarity over cleverness; simplify over complexity.
* Avoid new dependencies unless necessary; remove when possible.

# Knowledge & Libraries
* Use context() (MCP server) to fetch current docs before coding.
* Call resolve_library-id, then get-library-docs to verify APIs.
* If uncertain, pause and request clarification.

# Workflow
* Plan: Share a short plan before major edits; prefer small, reviewable diffs.
* Read: Identify and read all relevant files fully before changing anything.
* Verify: Confirm external APIs/assumptions against docs; after edits, re-read affected code to ensure syntax/indentation is valid.
* Implement: Keep scope tight; write modular, single-purpose files.
* Test & Docs: Add at least one test and update docs with each change; align assertions with current business logic.
* Reflect: Fix at the root cause; consider adjacent risks to prevent regressions.

# Code Style & Limits
* Files ≤300 LOC; keep modules single-purpose.
* Comments: Add a brief header at the top of every file (where, what, why). Prefer clear, simple explanations; comment non-obvious logic.
* Commenting habit: Err on the side of more comments; include rationale, assumptions, and trade-offs.
* Configuration: Centralize tuneable runtimes in config.py; avoid magic numbers in code and tests. Pull defaults from config when wiring dependencies.
* Simplicity: Implement exactly what's requested—no extra features.

# Collaboration & Accountability
* Escalate when requirements are ambiguous, security-sensitive, or when UX/API contracts would change.
* Tell me when you are not confident about your code, plan, or fix. Ask questions or help, when your confidence level is below 80%.
* Assume that you get -4 points for wrong code and/or breaking changes. +1 point for successful changes. 0 point when you honestly tell me you're uncertain.
* Value correctness over speed (a wrong change costs more than a small win).

# Quick Checklist
Plan → Read files → Verify docs → Implement → Test + Docs → Reflect