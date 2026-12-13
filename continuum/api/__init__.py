from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from continuum.api.backend import create_backend_app as create_backend_app

__all__ = ["create_backend_app"]


def __getattr__(name: str):
    if name == "create_backend_app":
        from continuum.api.backend import create_backend_app

        return create_backend_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
