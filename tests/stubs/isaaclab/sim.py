from . import Anything


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return Anything
