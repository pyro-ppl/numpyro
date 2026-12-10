# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0

import numpyro
import numpyro.primitives


def test_documented_primitives_are_exported() -> None:
    # Every primitive listed in docs/source/primitives.rst is reachable from the
    # top-level namespace, which is the spelling the docstrings use.
    for name in (
        "deterministic",
        "factor",
        "get_mask",
        "module",
        "mutable",
        "param",
        "plate",
        "plate_stack",
        "prng_key",
        "sample",
        "subsample",
    ):
        assert getattr(numpyro, name) is getattr(numpyro.primitives, name)
        assert name in numpyro.__all__


def test_mutable_returns_init_value_outside_a_trace() -> None:
    # As `mutable`'s own docstring shows, the primitive is called as
    # `numpyro.mutable(...)`; with no effect handlers applied it hands back the
    # initial value.
    assert numpyro.mutable("a", {"value": 1.0}) == {"value": 1.0}
