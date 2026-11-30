"""maptoposter: generate minimalist map posters for any city in the world.

Imports no submodule. __version__ comes from the installed package metadata,
read on first access only, so importing the package costs nothing.
"""


def __getattr__(name: str) -> str:
    if name == "__version__":
        import importlib.metadata

        return importlib.metadata.version("maptoposter")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
