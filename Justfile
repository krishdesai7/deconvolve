# List available recipes.
default:
    @printf '\033[1mAvailable recipes:\033[0m\n'
    @printf '  \033[1m\033[36mImmutable / read-only:\033[0m\n'
    @printf '  %-26s %s\n' '    ci'              '# Run the full CI validation suite.'
    @printf '  %-26s %s\n' '      validate'     '# Run all local, read-only validation.'
    @printf '  %-26s %s\n' '        format *args' '# Check formatting without modifying files.'
    @printf '  %-26s %s\n' '        lint'        '# Run Ruff lint checks.'
    @printf '  %-26s %s\n' '        typecheck'  '# Run Pyrefly and ty type checks.'
    @printf '  %-26s %s\n' '        complexity'   '# Run complexity checks.'
    @printf '  %-26s %s\n' '        workflows'    '# Check the GitHub Actions workflows for security problems.'
    @printf '  %-26s %s\n' '        test *args'  '# Run tests, optionally forwarding arguments to pytest.'
    @printf '  %-26s %s\n' '      audit'        '# Audit locked dependencies for known vulnerabilities.'
    @printf '  %-26s %s\n' '    test-fast *args' '# Run tests, minus the slow ones.'
    @printf '  %-26s %s\n' '    structure'       '# Report structure and duplication (informational).'
    @printf '  \033[1m\033[33mMutable / writes:\033[0m\n'
    @printf '  %-26s %s\n' '    lint-fix'        '# Apply safe lint fixes, then format.'
    @printf '  %-26s %s\n' '    lint-fix-unsafe' '# Apply unsafe lint fixes, then format.'
    @printf '  %-26s %s\n' '    infer'           '# Infer annotations and imports, then apply safe fixes.'
    @printf '  %-26s %s\n' '    upgrade'         '# Upgrade all locked dependencies and synchronize the environment.'

# --- Read-only checks ---

# Check formatting without modifying files.
format *args:
    uv run --locked ruff format --check {{ args }}

# Run Ruff lint checks.
lint:
    uv run --locked ruff check

# Run Pyrefly and ty type checks.
typecheck:
    uv run --locked pyrefly check --min-severity info --remove-unused-ignores=all
    uv run --locked ty check

# Run complexity checks.
complexity:
    uv run --locked complexipy --suggest-refactors

# Check the GitHub Actions workflows for security problems.
workflows:
    uv run --locked zizmor --offline .github/workflows

# Reports go to .cache/pyscn/. Findings are for reference, so this is not part
# of `validate` or `ci`.
# One run per format: pyscn's -o takes a single format, and CI needs fixed names.
# Report module structure, coupling and duplicated code.
structure:
    mkdir -p .cache/pyscn
    uv run --locked pyscn analyze --html --no-open -o .cache/pyscn/report.html src benchmarks scripts
    uv run --locked pyscn analyze --json --no-open -o .cache/pyscn/report.json src benchmarks scripts > /dev/null
    uv run --locked pyscn analyze --text --no-open -o .cache/pyscn/report.txt src benchmarks scripts > /dev/null

# Run tests, optionally forwarding arguments to pytest.
test *args:
    uv run --locked pytest {{ args }}

# Run every test that is not marked slow -- a quick mid-work check.
test-fast *args:
    uv run --locked pytest -m 'not slow' {{ args }}

# Audit locked dependencies for known vulnerabilities.
audit:
    uv audit --locked

# Run all local, read-only validation.
validate:
    uv sync --locked
    uv lock --check --script src/deconvolve/baselines/_omnifold_worker.py
    just format
    just lint
    just typecheck
    just complexity
    just workflows
    just test

# Run the full CI validation suite.
ci:
    just validate
    just audit

# --- Documentation ---

# Build the documentation site into site/.
doc-build:
    uv run --no-project python scripts/gen_api_docs.py
    uv run --group docs zensical build --strict

# The API pages are generated once at startup; restart after adding or
# removing a module. Output goes to doc.log; stop with `just doc-stop`.
# Serve the documentation locally with live-reload, in the background.
doc-serve:
    uv run --no-project python scripts/gen_api_docs.py
    nohup uv run --group docs zensical serve > doc.log 2>&1 < /dev/null &
    @echo "zensical serving in the background; logs in doc.log (stop with: just doc-stop)"

# Stop the background documentation server started by `doc-serve`.
doc-stop:
    -pkill -f 'zensical serve'

# --- Mutable operations (writes) ---

# Apply safe lint fixes, then format.
lint-fix:
    uv sync
    uv run ruff check --fix
    uv run ruff format

# Apply unsafe lint fixes, then format.
lint-fix-unsafe:
    uv sync
    uv run ruff check --fix --unsafe-fixes
    uv run ruff format

# Infer annotations and imports, then apply safe fixes.
infer:
    uv sync
    uv run pyrefly infer --containers
    uv run ty check --fix
    just lint-fix

# Upgrade all locked dependencies and synchronise the environment.
upgrade:
    uv sync -U
