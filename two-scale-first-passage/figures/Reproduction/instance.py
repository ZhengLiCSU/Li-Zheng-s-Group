"""Create and release an independent local Origin automation server."""

from contextlib import contextmanager
import gc


@contextmanager
def project():
    import originpro as op

    if not op.oext:
        raise RuntimeError("Run in an external Python interpreter.")
    from originpro.config import po

    op.set_show(False)
    try:
        po.SetCanClose(True)
        print("Origin version", op.lt_float("@V"), flush=True)
        op.new(asksave=False)
        yield op
    finally:
        gc.collect()
        op.lt_exec("doc -s;")
        op.exit()
