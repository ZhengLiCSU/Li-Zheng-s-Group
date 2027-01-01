from pathlib import Path
from zipfile import ZipFile
import pymupdf as p
from PIL import Image, ImageChops
import numpy as np
import sys, hashlib, json, re
from scipy.ndimage import gaussian_filter
from fontTools.ttLib import TTFont
from io import BytesIO


def fix(d):
    page = d[0]
    ft = page.get_fonts()
    data = page.read_contents()
    if any(z[3] == "Helvetica" for z in ft):
        assert data.count(b"/F1 ") == 1
        assert b"BT /F1 12 Tf 14.4 TL ET" in data
        assert len(page.get_contents()) == 1
        d.update_stream(page.get_contents()[0], data.replace(b"BT /F1 12 Tf 14.4 TL ET", b""))
        ty, res = d.xref_get_key(page.xref, "Resources/Font")
        assert ty == "xref"
        d.xref_set_key(int(res.split()[0]), "F1", "null")
        return
    reg = {}
    for key, ext, tp, name, f, enc in ft:
        if tp == "Type3":
            encdata = d.xref_object(int(d.xref_get_key(key, "Encoding")[1].split()[0]))
            names = re.findall(r"/s(\d+)", encdata)
            assert len(names) > 0
            start = int(d.xref_get_key(key, "FirstChar")[1])
            assert len(names) == int(d.xref_get_key(key, "LastChar")[1]) + 1 - start
            cmap = (
                """/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
"""
                + str(len(names))
                + " beginbfchar\n"
                + "".join(f"<{j + start:02X}> <{int(s):04X}>\n" for j, s in enumerate(names))
                + """endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end
"""
            )
            cm = d.get_new_xref()
            d.update_object(cm, "<< >>")
            d.update_stream(cm, cmap.encode("ascii"))
            d.xref_set_key(key, "ToUnicode", f"{cm} 0 R")
            continue
        if ext != "n/a":
            continue
        assert (
            name in ("Euclid", "Euclid-Italic")
            and tp == "TrueType"
            and enc == "WinAnsiEncoding"
        )
        if name not in reg:
            blob = Path(
                r"C:/Windows/Fonts",
                {"Euclid": "euclid.ttf", "Euclid-Italic": "euclidi.ttf"}[name],
            ).read_bytes()
            font = TTFont(BytesIO(blob))
            assert font["OS/2"].fsType == 0
            assert font["name"].getDebugName(6) == name
            em = font["head"].unitsPerEm
            widths = []
            cmap = font.getBestCmap()
            for i in range(256):
                cp = ord(bytes([i]).decode("cp1252", errors="replace"))
                nm = cmap.get(cp, ".notdef")
                widths.append(round(font["hmtx"][nm][0] * 1000 / em))
            # Origin uses a separate Tj and absolute intercharacter shift per glyph.
            assert all(
                cp in cmap
                for cp in set(
                    cc[0]
                    for q in page.get_texttrace()
                    if q["font"] == name
                    for cc in q["chars"]
                    if cc[0] != 65533
                )
            )
            idx = d.get_new_xref()
            d.update_object(idx, "<< /Length1 %s >>" % len(blob))
            d.update_stream(idx, blob, compress=True)
            reg[name] = (idx, widths, font, em)
        idx, widths, font, em = reg[name]
        desc = int(d.xref_get_key(key, "FontDescriptor")[1].split()[0])
        d.xref_set_key(key, "FirstChar", "0")
        d.xref_set_key(key, "LastChar", "255")
        d.xref_set_key(key, "Widths", "[ " + " ".join(map(str, widths)) + " ]")
        d.xref_set_key(desc, "FontFile2", f"{idx} 0 R")
        d.xref_set_key(desc, "Flags", "98" if "Italic" in name else "34")
        d.xref_set_key(desc, "Ascent", str(round(1000 * font["hhea"].ascent / em)))
        d.xref_set_key(desc, "Descent", str(round(1000 * font["hhea"].descent / em)))
        d.xref_set_key(desc, "ItalicAngle", str(font["post"].italicAngle))


from pathlib import Path
import pymupdf as f


def blue(d):
    k = d[0].get_contents()[0]
    s = d.xref_stream(k)
    assert s.count(b"0 0 1 SC\n") == 3
    d.update_stream(k, s.replace(b"0 0 1 SC\n", b"0 0 1 SC\n4 w\n"))
    assert (
        len(
            [
                x
                for x in d[0].get_drawings()
                if x["color"] == (0, 0, 1) and abs(x["width"] - 0.96) < 0.001
            ]
        )
        == 74
    )
