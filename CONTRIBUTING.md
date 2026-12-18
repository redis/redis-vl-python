# Contributing

## Introduction

First off, thank you for considering contributions to RedisVL! We value community contributions and appreciate your interest in helping make this project better.

## Types of Contributions We Need

You may already know what you want to contribute -- a fix for a bug you encountered, or a new feature your team wants to use.

If you don't know what to contribute, keep an open mind! Here are some valuable ways to contribute:

- **Bug fixes**: Help us identify and resolve issues
- **Feature development**: Add new functionality that benefits the community
- **Documentation improvements**: Enhance clarity, add examples, or fix typos
- **Bug triaging**: Help categorize and prioritize issues
- **Writing tutorials**: Create guides that help others use RedisVL
- **Testing**: Write tests or help improve test coverage

## Getting Started

Here's how to get started with your code contribution:

1. **Fork the repository**: Create your own fork of this repo
2. **Set up your development environment**: Follow the setup instructions below
3. **Make your changes**: Apply the changes in your forked codebase
4. **Test your changes**: Ensure your changes work and don't break existing functionality
5. **Submit a pull request**: If you like the change and think the project could use it, send us a pull request

## Development Environment Setup

### Prerequisites

- **Python**: RedisVL supports Python 3.11 through 3.15
- **Docker**: Required for running Redis and integration tests
- **UV**: Modern Python package manager for fast dependency management

### Installing UV

RedisVL uses [UV](https://docs.astral.sh/uv/) for fast, modern Python dependency management. Choose your preferred installation method:

#### Standalone Installer (Recommended)

**macOS and Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows:**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

#### Alternative Installation Methods

**Homebrew (macOS):**
```bash
brew install uv
```

**pipx:**
```bash
pipx install uv
```

**pip:**
```bash
pip install uv
```

For more installation options, see the [official UV installation guide](https://docs.astral.sh/uv/getting-started/installation/).

### Project Setup

Once UV is installed, set up the project dependencies:

```bash
# Install all dependencies including development and optional extras
uv sync --all-extras
```

This will create a virtual environment and install all necessary dependencies for development.

### Changing Dependencies

`uv.lock` is checked in, and CI verifies it matches `pyproject.toml`. If you add, remove, or re-bound a dependency, re-lock and commit the result:

```bash
uv lock
```

## Using the Makefile

We provide a comprehensive Makefile to streamline common development tasks. Here are the available commands:

| Command | Description |
|---------|-------------|
| `make install` | Installs all dependencies using UV |
| `make redis-start` | Starts Redis in a Docker container on port 6379 |
| `make redis-stop` | Stops the Redis Docker container |
| `make format` | Runs code formatting and import sorting |
| `make check-types` | Runs mypy type checking |
| `make lint` | Runs formatting, import sorting, and type checking |
| `make test` | Runs tests, excluding those that require API keys and/or remote network calls |
| `make test-all` | Runs all tests, including those that require API keys and/or remote network calls |
| `make test-notebooks` | Runs all notebook tests |
| `make check` | Runs all linting targets and a subset of tests |
| `make docs-build` | Builds the documentation |
| `make docs-serve` | Serves the documentation locally |
| `make clean` | Removes all generated files (cache, coverage, build artifacts, etc.) |

**Quick Start Example:**
```bash
# Set up the project
make install

# Start Redis
make redis-start

# Run linting and tests
make check

# Stop Redis when done
make redis-stop
```

## Code Quality and Testing

### Linting and Formatting

We maintain high code quality standards. Before submitting your changes, ensure they pass our quality checks:

```bash
# Format code and sort imports
make format

# Check types
make check-types

# Or run all linting checks at once
make lint
```

You can also run these commands directly with UV:
```bash
uv run isort ./redisvl ./tests/ --profile black
uv run black ./redisvl ./tests/
uv run mypy redisvl
```

### Running Tests

#### TestContainers

RedisVL uses [Testcontainers Python](https://testcontainers-python.readthedocs.io/) for integration tests. Testcontainers provisions throwaway, on-demand containers for development and testing.

**Requirements:**
- Local Docker installation such as:
  - [Docker Desktop](https://www.docker.com/products/docker-desktop/)
  - [Docker Engine on Linux](https://docs.docker.com/engine/install/)

#### Test Commands

```bash
# Run tests without external API calls
make test

# Run all tests including those requiring API keys
make test-all

# Run tests on a specific file
uv run pytest tests/unit/test_fields.py -v

# Run the Redis Cluster tests, which are skipped by default
uv run pytest --run-cluster-tests -m requires_cluster

# Run tests with coverage (writes an HTML report to htmlcov/)
make test ARGS="--cov --cov-report=html"
```

**Note:** Tests requiring external APIs need appropriate API keys set as environment variables.

#### Coverage in CI

CI measures coverage in segments and uploads each to Codecov under its own flag: `core` (every leg of the pull-request test matrix, which skips the tests that need API keys), `service` (the full suite including those tests, run by `make test-all` on Python 3.11) and `cluster` (the Redis Cluster tests, on the nightly schedule and manual runs only). Only the nightly run and manual (`workflow_dispatch`) runs measure every segment; on a run that skips `service` or `cluster`, Codecov carries that flag forward from the nearest ancestor commit with a report for it. Fork pull requests skip the service job. Because `service` covers nearly the whole suite, the headline number on a fork pull request can hide a drop; read the `core` row in the Codecov comment for the change itself. Dependabot pull requests get no Codecov token, so they aren't reported to Codecov. Either way, the `Coverage` job's summary on each workflow run shows the totals per segment. Coverage is reported, not enforced.

Where such an API is a *shared, stateful* service -- one managed instance reached by
every xdist worker and every concurrent CI run -- tests must namespace everything
they write and must never issue a whole-service flush, which would delete data
belonging to other workers and other pull requests' CI runs. See the module
docstring in `tests/integration/test_langcache_semantic_cache_integration.py` for a
worked example.

**Note:** Tests marked `requires_cluster` only run when you pass `--run-cluster-tests`. The cluster itself is provisioned for you by the `redis_cluster_container` fixture in `tests/conftest.py`, so Docker needs to be running. The nodes announce themselves as `host.docker.internal`, so the host running the tests must resolve that name too: add `127.0.0.1 host.docker.internal` to `/etc/hosts` if it doesn't already. CI runs these tests nightly, in the `cluster-tests` job of `.github/workflows/test.yml`, not on pull requests.

## Documentation

Documentation is served from the `docs/` directory and built using Sphinx.

Each build also writes `llms.txt`, `llms-full.txt` and a Markdown copy of every page for coding agents. A page's `llms.txt` entry uses its description: front matter `myst: html_meta: "description lang=en"` in a Markdown page, `metadata.myst.html_meta` in a notebook, or `.. meta:: :description:` in an `.rst` page. Give each new page a one-line description, or the entry falls back to a truncated first paragraph.

### Building and Serving Docs

```bash
# Build the documentation
make docs-build

# Serve documentation locally at http://localhost:8000
make docs-serve
```

Or using UV directly:
```bash
# Build docs
uv run sphinx-build -b html docs docs/_build/html

# Serve docs
uv run python -m http.server 8000 --directory docs/_build/html
```

## Redis Setup

To develop and test RedisVL applications, you need Redis with Redis Search enabled. You have several options:

### Option 1: Redis with Docker (Recommended for Development)

```bash
# Start Redis
make redis-start

# This runs:
# docker run -d --name redis -p 6379:6379 redis:8.4

# Stop when finished
make redis-stop
```

### Option 2: Redis Cloud

For production-like testing, use [Redis Cloud](https://redis.io/cloud/) which provides managed Redis instances with Redis Search capabilities.

## Reporting Issues

### Security Vulnerabilities

**⚠️ IMPORTANT**: If you find a security vulnerability, do NOT open a public issue. Email [Redis OSS](mailto:oss@redis.com) instead.

**Questions to determine if it's a security issue:**
- Can I access something that's not mine, or something I shouldn't have access to?
- Can I disable something for other people?

If you answer *yes* to either question, it's likely a security issue.

### Bug Reports

When filing a bug report, please include:

1. **Python version**: What version of Python are you using?
2. **Package versions**: What versions of `redis` and `redisvl` are you using?
3. **Steps to reproduce**: What did you do?
4. **Expected behavior**: What did you expect to see?
5. **Actual behavior**: What did you see instead?
6. **Environment**: Operating system, Docker version (if applicable)
7. **Code sample**: Minimal code that reproduces the issue

## Suggesting Features

Before suggesting a new feature:

1. **Check existing issues**: Search our [issue list](https://github.com/redis/redis-vl-python/issues) to see if someone has already proposed it
2. **Consider the scope**: Ensure the feature aligns with RedisVL's goals
3. **Provide details**: If you don't see anything similar, open a new issue that describes:
   - The feature you would like
   - How it should work
   - Why it would be beneficial
   - Any implementation ideas you have

## Pull Request Process

1. **Fork and create a branch**: Create a descriptive branch name (e.g., `fix-search-bug` or `add-vector-similarity`)
2. **Make your changes**: Follow our coding standards and include tests
3. **Test thoroughly**: Test against the real services your change talks to, as described below, and make sure nothing else breaks
4. **Update documentation**: Add or update documentation as needed
5. **Submit your PR**: Include a clear description of what your changes do

### Review Process

- The core team reviews Pull Requests regularly
- We provide feedback as soon as possible
- After feedback, we expect a response within two weeks
- PRs may be closed if they show no activity after this period

### Test against the real services

A test of code that talks to an outside service shows that the code works only when it runs against that service. A mocked client shows only that the code calls the client the way the test expects. So we expect every PR to be tested against the real services it touches before it's opened.

- **Redis.** Code that sends commands to Redis or reads its replies is tested against Redis 8, on each storage type (hash, JSON) its result depends on. You don't need an account or a server of your own: with Docker running, `make test` starts a throwaway Redis container through Testcontainers and runs the integration tests against it. A mocked Redis client is fine for pure logic around a call, such as argument building, but it doesn't replace an integration test of the call itself.
- **Redis Cluster.** Pull-request CI skips the `requires_cluster` tests, so a change to cluster behaviour must be run locally with `--run-cluster-tests`, which needs Docker and a `127.0.0.1 host.docker.internal` entry in `/etc/hosts` (see the cluster note under "Running Tests" above). Add a hermetic unit test as well, so CI catches a later regression.
- **Provider APIs.** Vectorizers and rerankers have their own rule, below, because their APIs need accounts.

### Changes to vectorizers and rerankers

Vectorizers and rerankers call third-party APIs, and CI can't make those calls for a PR opened from a fork. A mocked test shows that the code calls the SDK the way the test expects, not that the provider accepts the call. The only test that shows a provider change works is one run against the real provider, so we ask its author to run it.

If your PR changes a provider's module under `redisvl/utils/vectorize/` or `redisvl/utils/rerank/`, you need access to that provider's API, and you must run its live tests before you open the PR. Docker must be running too, because every test session starts the Testcontainers Redis. For most providers the `-k` filter takes the name in the test ids, which is the base class name: `Cohere`, `OpenAI` (which also selects Azure OpenAI), `AzureOpenAI`, `VoyageAI`, `Bedrock`, `VertexAI`, `GoogleGenAI`, `Mistral` or `HFText`. The deprecated classes under `redisvl/utils/vectorize/text/`, such as `VoyageAITextVectorizer`, select nothing; use their base class's name.

```bash
uv run pytest --run-api-tests tests/integration/test_vectorizers.py tests/integration/test_rerankers.py -k Cohere
```

Two providers have their tests elsewhere:

- **Ollama:** `REDISVL_TEST_OLLAMA=1 uv run pytest tests/integration/test_ollama_vectorizer_integration.py`, with Ollama running and the model pulled. No CI job runs these tests, so only you or a maintainer working locally can.
- **HF cross-encoder:** `uv run pytest tests/integration/test_cross_encoder_reranker.py tests/integration/test_rerankers.py -k cross_encoder`.

The run counts only if it selected the provider's tests and none of them skipped. A summary that shows only deselected tests, "no tests ran", or any skips (Azure OpenAI's tests skip without its three environment variables) isn't a pass.

Put the result in the **Provider Verification** section of the PR template: the command you ran, its final summary line, the provider SDK version (`uv pip show <package>`) and the model you used. Leave out API keys, endpoints, project or account IDs, and any environment variables you set on the command line; the PR is public. A change to shared code, such as `base.py`, reaches every provider. Run the ones you can reach and list the rest in that section. A maintainer reads the change and then runs them with `test-fork-pr.yml`, as "CI for fork and Dependabot PRs" below describes, before merge.

A PR that changes a provider and has no Provider Verification section, or one that shows only mocked tests, is closed without review. Mocked unit tests are welcome alongside the live run, but they don't replace it. If you've found a provider bug that you can't test yourself, open an issue with the reproduction instead, and a maintainer with access will take it from there.

### CI for fork and Dependabot PRs

GitHub withholds repository secrets from PRs opened from forks and from runs that Dependabot triggers, so the **Service Tests** and **Notebook Validation** jobs are skipped on those PRs, and a skipped job shows as passing. Before merging one, a maintainer should read the change and then run the service tests with secrets:

```bash
gh workflow run test-fork-pr.yml -f pr_number=<PR number>
```

The result appears on the PR as the **Fork PR - Service Tests** check. Notebook Validation has no manual equivalent; it runs on `main` after merge and nightly.

### AI Assistance

Every PR declares whether AI tools were used, in the **AI Assistance** section of the PR template. Tick one of the two boxes:

- **No AI assistance was used.** You wrote the code, tests, docs and description yourself. Single-line editor autocomplete doesn't count as assistance.
- **This PR is AI-assisted.** An AI tool wrote or rewrote any part of it. Name the tool and model and say what it did. Ticking the box also states that you have reviewed and understood everything in the PR and take responsibility for it.

AI-assisted PRs are welcome. The declaration decides one thing: an AI-assisted PR must carry a Reviewer Brief, described below, and a PR written without AI doesn't need one. A PR with neither box ticked, or an AI-assisted PR with no brief, isn't assigned a reviewer until that's fixed. Please declare accurately; a PR that is plainly agent-written and declared otherwise will be asked for a brief anyway.

### Reviewer Brief

Maintainer PRs, and every AI-assisted PR, carry a **Reviewer Brief**: a short section at the end of the PR description that helps the reviewer get started. Contributors who declare no AI assistance are welcome to add one but don't have to.

#### Writing one

Ask your coding agent to run the pre-PR review described in [AGENTS.md](AGENTS.md). The procedure is in `.agents/skills/pre-pr-review/`, and any agent can follow it. You can also follow it by hand. The review looks at the change from six angles (correctness, security, design, tests, docs and Redis behaviour), checks each finding against the code, fixes what holds up, and then writes the brief under the `## Reviewer Brief` heading of the PR template. Run it again after any substantive push.

Whether or not you use an agent, read the issue and its comments before you start, and rebase on `main` before you ask for review.

A brief tells the reviewer:

- where to start reading, and why;
- where the change could still fail, with file and line;
- what wasn't verified, for example a backend the tests replace with a stand-in, or a provider a shared-code change couldn't reach;
- any evidence CI doesn't show, such as a regression test confirmed to fail without the fix;
- which commit was reviewed, by which agent and model.

It deliberately leaves out what the review fixed. You see the change as it is now, so problems that no longer exist would only cost you time.

#### Reading one

The brief is the author's account of their own review. It isn't an approval and it isn't proof. Use it to decide where to look first, not as a reason to look less. A quick way to review a PR that has one:

1. Read the summary Bugbot adds to the PR description for what the change does and how risky it is.
2. Check that the commit in the brief's footer matches the PR's head commit, or that a "Since the last brief" line covers the later commits. If it doesn't, ask the author to re-run the review.
3. Start reading where the brief says, then look at each spot under "Where it could fail".
4. Decide whether anything under "Not verified" matters for this change, and read the Notes section, if there is one, for trade-offs the author made on purpose.
5. Check that every open Bugbot or reviewer thread has a reply giving its outcome.

If the brief, Bugbot and what you see in the diff agree, approve. Where they disagree is where to review in depth.

### PR Labels

This project uses an automated release process powered by [Auto](https://intuit.github.io/auto/). PRs must be labeled to indicate the type of change:

| Label | Description |
|-------|-------------|
| `auto:major` | Breaking changes (bumps major version) |
| `auto:minor` | New features/enhancements (bumps minor version) |
| `auto:patch` | Bug fixes (bumps patch version) |
| `auto:performance` | Performance improvements (bumps patch version) |
| `auto:documentation` | Documentation-only changes (no version bump) |
| `auto:tests` | Test additions/improvements (no version bump) |
| `auto:dependencies` | Dependency updates (no version bump) |
| `auto:internal` | Internal changes (no version bump) |
| `auto:ci` | CI/CD workflow changes (no version bump) |

If you are unsure about which label to use, ask in the PR and a maintainer will help you. 

### PR Checklist

Before submitting your PR, ensure:

- [ ] Code follows our style guidelines (`make lint` passes)
- [ ] `make test` passes locally with Docker running, so the integration tests ran against Redis
- [ ] For a cluster change, the `--run-cluster-tests` run passes locally
- [ ] Documentation is updated if needed
- [ ] Commit messages are clear and descriptive
- [ ] PR description explains what changes were made and why
- [ ] The branch is rebased on the current `main`
- [ ] For a vectorizer or reranker change, the Provider Verification section shows the live tests you ran
- [ ] One box is ticked in the AI Assistance section
- [ ] For maintainer or AI-assisted PRs, the Reviewer Brief covers the PR's head commit
- [ ] Appropriate `auto:*` label is applied to indicate the change type

## Getting Help

If you need help or have questions:

- **Issues**: Open an issue for bugs or feature requests
- **Discussions**: Use GitHub Discussions for general questions
- **Documentation**: Check our [documentation](https://www.redisvl.com/) for guides and examples

Thank you for contributing to RedisVL! 🚀
