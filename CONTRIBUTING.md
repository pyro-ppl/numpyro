# Pull request policy

We receive many pull requests from people who scan the code for possible "bugs" to fix, without using NumPyro or taking an interest in its quality and maintenance. Each one still needs a careful review, and that takes time away from the problems our users report. We want to agree that a change is needed before anyone writes the code.

**If you are not a recurrent contributor, we accept your pull request only if it addresses an issue that a maintainer has assigned to you.** This applies to changes of any size. Maintainers will close other pull requests without a review.

To get a change accepted:

1. Find an [open issue](https://github.com/pyro-ppl/numpyro/issues), or [open a new one](https://github.com/pyro-ppl/numpyro/issues/new/choose) that describes the problem and how it affects your use of NumPyro.
2. Comment on the issue to say that you want to work on it, and how you plan to solve it.
3. Wait for a maintainer to assign the issue to you. Opening the issue yourself or commenting on it does not count as an assignment.
4. Open the pull request and link the issue in the description, for example `Fixes #123`.

The NumPyro maintainers decide who is a recurrent contributor; there is no fixed number of merged pull requests. If you are not sure whether you are one, follow the steps above.

Anyone can open an issue, and a clear bug report is a valuable contribution on its own. For questions about using NumPyro, please use the [forum](https://forum.pyro.ai/).

# Development

Please follow our established coding style including variable names, module imports, and function definitions.
The NumPyro codebase follows the [PEP8 style guide](https://www.python.org/dev/peps/pep-0008/)
(which you can check with `uv run make lint`) and follows
[`isort`](https://github.com/timothycrosley/isort) import order (which you can enforce with `uv run make format`).

# Setup

To set up a local development environment, install NumPyro from source with
[`uv`](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/pyro-ppl/numpyro.git
cd numpyro
uv sync --extra cpu --group dev --group test
```

The first command is sufficient for linting and unit tests. To also install
the documentation and examples dependencies needed for
`uv run make doctest`, run:

```sh
uv sync --extra cpu --group dev --group test --group docs --group examples
```

For CUDA support, replace `--extra cpu` with `--extra cuda12` or
`--extra cuda13`, as appropriate for your CUDA version.

If you prefer `pip`, the same dependency groups install with pip 25.1 or newer
(run the commands below without the `uv run` prefix):

```sh
pip install -e '.[cpu]' --group dev --group test
# add --group docs --group examples for the documentation and examples dependencies
```

For running `uv run make doctest`, [install pandoc](https://pandoc.org/installing.html).

# Testing

Before submitting a pull request, please autoformat the code and ensure that unit tests pass locally:
```sh
uv run make lint
uv run make format
uv run make test
uv run make doctest
```

To run all tests locally in parallel, use the `pytest-xdist` package:
```sh
uv run --with pytest-xdist pytest -vs -n auto
```

To run a single test from the command line:
```sh
uv run pytest -vs {path_to_test}::{test_name}
JAX_PLATFORM_NAME=gpu JAX_ENABLE_X64=1 uv run pytest -vs {path_to_test}::{test_name}
```

## Pre-Commit Hooks

For local development we recommend using [pre-commit](https://pre-commit.com/) hooks to automatically format your code before committing.

To install pre-commit hooks and use the local development tools for subsequent commits, run
```sh
uv run pre-commit install
source .venv/bin/activate
```

After each commit, pre-commit will run and verify that your code is formatted correctly. The pre-commit hooks can be skipped by adding the `--no-verify` flag to your `git commit` command.


# Profiling

TensorBoard can be used to profile NumPyro following the instructions following [JAX documentation](https://jax.readthedocs.io/en/latest/profiling.html).

# Submitting

For relevant design questions to consider, see past [design documents](https://github.com/pyro-ppl/pyro/wiki/Design-Docs).

Please read the [pull request policy](#pull-request-policy) first. Recurrent contributors should also open an issue for discussion before submitting a larger change.

The PR title must follow the format `<type>(<scope>, ...): <title>`, for example `fix(gh-123, distributions): correct the mean`. See [Pull request titles](#pull-request-titles) for the types and scopes.

In your PR, please include:
- Changes made
- Links to related issues/PRs, with a closing keyword for the issue you are assigned to (for example `Fixes #123`)
- Tests
- Dependencies

If you add new files, please run `uv run make license` to automatically add copyright headers.

For speculative changes meant for early-stage review, put `[WIP]` at the start of the PR's title, for example `[WIP] feat: add a sampler`.
(One of the maintainers will add the `WIP` tag.)

## Pull request titles

PR titles must follow `<type>: <title>` or `<type>(<scope>, ...): <title>`:

```text
fix: resolve incorrect sampling behavior
fix(gh-12312, distributions): resolve shape mismatch in log_prob
[WIP] feat(infer, contrib.hsgp): support a new kernel
```

| Type | Use for | Labels added |
|---|---|---|
| `fix` | Bug fixes | `bug` |
| `feat` | New features | `enhancement` |
| `doc` or `docs` | Documentation | `documentation` |
| `perf` | Performance | `performance` |
| `refactor` | Restructuring without a behavior change | `refactor` |
| `test` | Tests only | `test` |
| `ci` | CI workflows | `ci` |
| `chore` | Dependencies, releases and other maintenance | `maintenance` |

- The type is lowercase, and a space follows the colon.
- For work in progress, put `[WIP]` and a space in front of the type.
- Scopes are optional and comma-separated. Each is an issue reference, written exactly as `gh-12312`, or a module such as `infer`, `util` or `contrib.hsgp`.
- The scopes `distributions`, `infer` and `contrib` (and their submodules) also add the `distributions`, `inference` and `contrib` labels. Other scopes add no label.
- An invalid title fails the PR Title Check and gets the `needs title fix` label. Editing the title to a valid one fixes both. The tests run either way.
- Labels from an earlier valid title are not removed; remove them by hand if the type changes.
- `regression` (worked in an earlier release) is always added by hand.

To add a type or an area label, edit the maps in `.github/scripts/pr-title.js`, run `node .github/scripts/pr-title.js` to check them, and update the table above.
