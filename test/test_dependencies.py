# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import re
import tomllib


def test_scipy_in_runtime_dependencies():
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pyproject_path.open("rb") as f:
        pyproject = tomllib.load(f)

    deps = pyproject["project"]["dependencies"]
    dep_names = {
        re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0].lower() for dep in deps
    }
    assert "scipy" in dep_names
