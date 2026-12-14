from .configuration import LladaVLlmConfig


def __getattr__(name: str):
    if name == "LladaVLlm":
        from .modeling import LladaVLlm

        return LladaVLlm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["LladaVLlm", "LladaVLlmConfig"]
