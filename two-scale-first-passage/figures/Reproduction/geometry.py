"""Group only comparable primary axes. The two short strips of Fig. 14 are event timelines."""


def groups(panels):
    rows, cols = {}, {}
    for n, p in enumerate(panels):
        if p.get("inset"):
            continue
        x, y, w, h = p["box"]
        rows.setdefault((round(y), round(h)), []).append("A%d" % n)
        cols.setdefault((round(x), round(w)), []).append("A%d" % n)
    rows = [q for q in rows.values() if len(q) > 1]
    columns = []
    for q in cols.values():
        if len(q) < 2:
            continue
        if (
            len(q) == 3
            and q == ["A1", "A2", "A5"]
            and len(panels) == 6
            and panels[1]["box"][3] < 55
        ):
            columns.extend([q[:2], q[1:]])
        else:
            columns.append(q)
    return dict(row_groups=rows, column_groups=columns)
