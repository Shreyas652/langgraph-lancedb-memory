# Contributing to langgraph-lancedb-memory

Thanks for your interest. Small, well-scoped tasks are labelled
[good first issue](https://github.com/Shreyas652/langgraph-lancedb-memory/labels/good%20first%20issue);
bigger ones are labelled
[help wanted](https://github.com/Shreyas652/langgraph-lancedb-memory/labels/help%20wanted).
Comment on an issue before you start, so two people don't work on the same thing.
For questions and ideas, use [Discussions](https://github.com/Shreyas652/langgraph-lancedb-memory/discussions).

## Set up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.11 or 3.12, then:

```sh
uv sync --locked
```

## Checks to run before a pull request

These are the same checks CI runs. None of them needs an API key:

```sh
uv run --offline pytest -q
uv run --offline python -m evals.verify_answer_evidence
uv run --offline python -m evals.verify_official_gpt4o
uv run --offline ruff check .
uv run --offline ruff format --check .
```

## Pull requests

- Keep one change per pull request and link its issue (`Fixes #12`).
- Add or update tests for any behaviour change.
- Every search must keep its `user_id` filter. A change that could return
  another user's memory needs a test that shows it doesn't.
- Evaluation numbers in the README come from files in `evals/`. Don't edit them
  by hand: rerun the evaluation and commit its output.
