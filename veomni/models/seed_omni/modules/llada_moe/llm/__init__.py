from .configuration import LladaMoeLlmConfig


def __getattr__(name: str):
    if name == "LladaMoeLlm":
        from .modeling import LladaMoeLlm

        return LladaMoeLlm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["LladaMoeLlm", "LladaMoeLlmConfig"]
