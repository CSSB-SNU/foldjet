import collections


def backend_line(model, tag):
    from foldjet_engine.modules.primitives import BackendModule

    c = collections.Counter(
        getattr(m, "backend_name", getattr(m, "backend", "?"))
        for m in model.modules()
        if isinstance(m, BackendModule)
    )
    print(
        "BACKENDS",
        tag,
        dict(c),
        "| triton-backend modules:",
        c.get("triton", 0),
        "(BUG if >0)",
        flush=True,
    )
