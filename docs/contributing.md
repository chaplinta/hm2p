# Contributing

## Workflow

`main` is protected: changes reach it through a pull request, never by a direct
push. (Earlier versions of this file described merging to `main` locally; that is no
longer done.)

1. **Create a branch** from the current `main`:

   ```bash
   git fetch origin
   git switch -c feat/short-description origin/main
   ```

2. **Make changes, commit:**

   ```bash
   git add <files>
   git commit -m "description of change"
   ```

3. **Push the branch and open a pull request:**

   ```bash
   git push -u origin feat/short-description
   gh pr create
   ```

4. **Merge the pull request** when the two workflows below pass. Pull requests in
   this repository are merged with a merge commit.

An EC2 machine started by a launcher script runs the code on GitHub at `--branch`
(default `main`), so a stage change has to be pushed before it can be run there
([runbook.md](runbook.md), section 3).

## Documentation

A change to how something is run, read, written or checked is described in the same
pull request: [runbook.md](runbook.md) for steps, commands, paths, environments and
checks; the document of the stage for methods; [README.md](README.md) in this folder
when a document is added, renamed or goes out of date. The full rule is in
`CLAUDE.md`, "Keep the documentation current".

## Branch Naming

| Prefix | Use |
| --- | --- |
| `feat/` | New features or pipeline stages |
| `fix/` | Bug fixes |
| `docs/` | Documentation only |
| `refactor/` | Code restructuring without behaviour change |
| `test/` | Test additions or fixes |
| `ci/` | CI/CD and infrastructure |

## Checks on a pull request

There are no local git hooks (the pre-commit configuration was removed on
2026-11-28). Every pull request runs two GitHub Actions workflows:

- **Lint** (`.github/workflows/lint.yml`): ruff lint, ruff format check, mypy,
  bandit, vulture, and detect-secrets on the files the pull request changes.
- **CI** (`.github/workflows/ci.yml`): the test suite with a 90% coverage
  threshold, and a Snakemake dry-run.

To run the same checks before pushing, in the devcontainer:

```bash
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
uv run mypy src/
uv run pytest
```

On the Mac, plain `uv run <command>` and `uv sync` in the repository rebuild
`.venv/`, which belongs to the devcontainer ([aws-setup.md](aws-setup.md), section 8);
`uv run --script` does not touch it. The commands for the Mac are in section 8 of
[runbook.md](runbook.md).

Notebook outputs are not stripped automatically. Clear the outputs of a
notebook before committing it.

## Test Coverage

All PRs must maintain **90%+ test coverage** of `src/hm2p` (hard requirement). CI runs
`pytest --cov` on every pull request and on pushes to `main`; PRs are blocked if
coverage drops below the threshold. Code under `scripts/` is not counted, linted or
type-checked by CI; its functions are tested in `tests/scripts/`.

- Every function (public and private) needs at least one unit test
- Tests use small synthetic arrays only -- never real data files
- Use `hypothesis` for numerical functions to auto-generate adversarial inputs
- Use `pandera` to validate HDF5 schemas in tests
- Size on 2026-12-31: about 5,250 test functions in 230 files

## Citation Policy

Any analysis method or algorithm taken from a paper must be cited in **three places**:

1. **Code** -- module/function docstring with: first author, year, title, journal, DOI,
   and GitHub URL if available
2. **Docs** -- relevant markdown files under `docs/`
3. **Report pages** -- the methods text of any page under `reports/qc/` that uses the method

Format: `Author et al. YEAR. "Title." Journal. doi:XX.XXXX/XXXXX`

## Copilot Code Review

GitHub Copilot can automatically review PRs if you have a Copilot Pro (or higher)
subscription. To enable:

1. Go to **Settings → Copilot → Code review** in the repo
2. Enable automatic reviews for open PRs
3. Copilot will leave inline comments with suggested fixes

This is optional — manual reviews work fine without it.
