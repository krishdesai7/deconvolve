"""`static_jaxtyping`, importable without its package installed.

Pyrefly checks the dimensions in a jaxtyping annotation only inside a
definition that declares them:

    @static_jaxtyping("n d")
    def row_sums(a: Float[Array, "n d"]) -> Float[Array, " n"]: ...

The decorator does nothing at run time. It ships with Pyrefly's stubs, which
are a development dependency, so an installed `deconvolve` gets the stand-in
below instead. Runtime shape checking is `jaxtyping.jaxtyped`'s job, and the
two stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ("static_jaxtyping",)

if TYPE_CHECKING:
    from shape_extensions import static_jaxtyping
else:

    def static_jaxtyping(_dims: str, /):
        """Return the decorated definition unchanged."""
        return lambda definition: definition
