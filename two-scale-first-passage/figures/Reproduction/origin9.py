from plot_origin import Project, project, figure, Path, dump, sys, np
import gc, json

c = figure(9)
assert len(c.panels) == 3
s = c.d
vals = -s.delta.mean(axis=0)
M = vals[np.arange(64)[None, :] * 10 + np.arange(11)[:, None]]
np.testing.assert_allclose(M[10, :-1], M[0, 1:])
assert tuple(np.unravel_index(M.argmax(), M.shape)) == (5, 39)
c.meta += [
    "D: use the 3D matrix in the graph named Reduction. 64 LF intervals; 11 relative positions per interval, counting the shared endpoints. The vertical axis gives the mean across 522 histories of LF minus LF + NN absolute component error. For the publication page use the vector projection script alongside the Origin graph."
]
out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True, parents=True)
dump(out / "sources.json", c.describe())
with project() as op:
    p = Project(op, c, out)

    def export_basic(p=p):
        p.g[0].activate()
        for typ, width in [("pdf", 0), ("png", 1180)]:
            fp = out / ("abc." + typ)
            p.g.save_fig(str(fp), type=typ, width=width, replace=True)
            assert fp.stat().st_size > 500
        return {"abc": True}

    p.export = export_basic
    p.run()
    del p
    gc.collect()
    assert op.open(str(out / "figure_origin.opju"), asksave=False)
    page = op.find_graph(0)
    ms = op.new_sheet("m", lname="Panel D | mean reduction in absolute component error")
    ms.from_np(np.array(M, dtype="d", order="C"))
    ms.xymap = (1, 64, 0, 1)
    saved = ms.lt_range(False)
    r = op.new_sheet("m", lname="LF + NN minus LF | 522 histories and 641 times")
    r.from_np(np.array(s.delta, dtype="d", order="C"))
    r.xymap = (0.0, 10.0, 1, 522)
    raw = r.lt_range(False)
    page3 = op.new_graph(template="glcmap", lname="Reduction")
    l = page3[0]
    cm = l.add_mplot(ms, z=0, type=103)
    l.rescale()
    cm.colormap = "Rainbow.pal"
    cm.zlevels = dict(minors=19, levels=np.linspace(-0.1, 0.9, 11).tolist())
    l.lt_exec(
        "layer.matmaxptsenabled=0;layer.maxpts=0;layer.camera.azimuth=325;layer.camera.inclination=25;layer.camera.roll=0;doc -uw;"
    )
    for axis, label, title in zip(
        "xyz",
        ["xb", "yl", "zf"],
        ["LF interval", "Fraction of interval", "Mean error reduction"],
    ):
        l.set_int(axis + ".label.font", int(op.lt_float("font(Euclid)")))
        l.lt_exec(f'{label}.text$="{title}";{label}.font=font(Euclid);{label}.fsize=18;')
    page3.set_int("aa", 1)
    cm.set_int("aa", 17)
    page[0].activate()
    assert op.save(str(out / "Fig09.opju"))
    op.open(str(out / "Fig09.opju"), readonly=True, asksave=False)
    np.testing.assert_allclose(op.find_sheet("m", saved).to_np2d(), M)
    np.testing.assert_allclose(op.find_sheet("m", raw).to_np2d(), s.delta)
    print("3D matrix and all absolute error changes rechecked.")
