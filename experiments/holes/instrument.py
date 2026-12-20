"""Generate a local, second build of the pinned upstream file with one early exit."""

import hashlib
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
raw = (root / "upstream/InpaintSurface.cpp").read_bytes()
if (
    hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    != "82ba1440b72f2178b8db36482aaaad3dfe29906f"
):
    raise ValueError("Unexpected Villa source")
s = raw.decode()
start = s.index("int inpaintSurfaceHoles(")
brace = s.index("{", start)
s = (
    s[:start]
    + """int screenedHoles(cv::Mat_<cv::Vec3f>& points, double unit, int max_iters,
                   double limit, int* proof)
"""
    + s[brace:]
)
hook = "const int rr0 ="
assert s.count(hook) == 1
s = s.replace(
    hook,
    """const int count = scrolljoin::forcedRuns(points, labels, comp, r0, r1, c0, c1, limit);
        proof[comp] = count;
        if (count) continue;
        """
    + hook,
)
Path(sys.argv[1]).write_text('#include "stretch.hpp"\n' + s)
