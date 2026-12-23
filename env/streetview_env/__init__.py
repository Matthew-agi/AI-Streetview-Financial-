"""Streetview historical equity research environment."""

# Loading financial data or scoring a local report does not require Verifiers.
__all__ = ["StreetviewEnv", "StreetviewHarness", "StreetviewTaskset"]


def __getattr__(name):
    if name in __all__:
        from importlib import import_module

        return getattr(import_module(".prime", __name__), name)
    raise AttributeError(name)
