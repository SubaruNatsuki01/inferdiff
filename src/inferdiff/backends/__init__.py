from inferdiff.backends.base import Backend, row_hash, truncate


def parse_backend(spec: str) -> Backend:
    """"hf:PATH[,dtype=..,device=..,attn=..]", "vllm:MODEL[,key=value..]" or "file:DIR"."""
    kind, sep, rest = spec.partition(":")
    if not sep or not rest:
        raise ValueError(f"backend spec {spec!r} must look like hf:MODEL, vllm:MODEL or file:DIR")
    target, *opts = rest.split(",")
    kw = {}
    for o in opts:
        key, eq, val = o.partition("=")
        if not eq:
            raise ValueError(f"backend option {o!r} must be key=value")
        kw[key] = val
    if kind == "hf":
        from inferdiff.backends.hf import HfBackend

        return HfBackend(target, **kw)
    if kind == "vllm":
        from inferdiff.backends.vllm import VllmBackend

        return VllmBackend(target, **kw)
    if kind == "file":
        from inferdiff.backends.file import FileBackend

        return FileBackend(target, **kw)
    raise ValueError(f"unknown backend {kind!r} (hf, vllm, file)")


__all__ = ["Backend", "parse_backend", "row_hash", "truncate"]
