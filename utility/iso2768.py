"""
ISO 2768 general tolerances, for features with no tolerance of their own. Part 1
covers sizes, broken edges, and angles (classes f, m, c, v), and part 2 covers
form, perpendicularity, symmetry, and circular run-out (classes H, K, L). Inputs
and outputs are SI.

    L = u.mm_(25)
    linear("m", L)          -> 0.2e-3          # ±
    edge("m", u.mm_(2))     -> 0.2e-3          # ±
    angle("m", L)           -> 0.00872664626   # ±0°30'
    flatness("K", L)        -> 0.1e-3          # zone width
    runout("K")             -> 0.2e-3          # zone width
    look(L, "mK", "f", "H")                    # prints each class's tolerances

A class is either part's letter, or a title block's pair (`"mK"` or
`"ISO 2768-mK"`), and each function takes its own part's letter. Lengths step
"over the lower bound, up to and including the upper", and sizes and edges start
at 0.5 mm. Angles go by their shorter side, perpendicularity and symmetry by the
shorter feature (the longer is the datum). Parallelism and circularity follow
from the size tolerance, so aren't covered. Part 2 was withdrawn for ISO 22081
(2021), but is still on plenty of drawings.
"""

from bisect import bisect_left
import math
import re

import spec as u



### PART 1 TABLES ###############################################################

# Linear sizes, as upper step bounds [mm] (from 0.5) and ± deviations [mm].
SIZE = (3, 6, 30, 120, 400, 1000, 2000, 4000)
LINEAR = {
    "f": (0.05, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, None),
    "m": (0.1, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2),
    "c": (0.2, 0.3, 0.5, 0.8, 1.2, 2, 3, 4),
    "v": (None, 0.5, 1, 1.5, 2.5, 4, 6, 8),
}
# Broken edges (external radii, chamfer heights), from 0.5 mm.
EDGE = (3, 6, math.inf)
BROKEN = {
    "f": (0.2, 0.5, 1),
    "m": (0.2, 0.5, 1),
    "c": (0.4, 1, 2),
    "v": (0.4, 1, 2),
}
# Angles, as ± deviations [arcmin] by the shorter side [mm].
SIDE = (10, 50, 120, 400, math.inf)
ANGULAR = {
    "f": (60, 30, 20, 10, 5),
    "m": (60, 30, 20, 10, 5),
    "c": (90, 60, 30, 15, 10),
    "v": (180, 120, 60, 30, 20),
}



### PART 2 TABLES ###############################################################

# Straightness and flatness, as steps [mm] and tolerances [mm].
FORM = (10, 30, 100, 300, 1000, 3000)
FLATNESS = {
    "H": (0.02, 0.05, 0.1, 0.2, 0.3, 0.4),
    "K": (0.05, 0.1, 0.2, 0.4, 0.6, 0.8),
    "L": (0.1, 0.2, 0.4, 0.8, 1.2, 1.6),
}
# Perpendicularity and symmetry, by the shorter feature.
SHORT = (100, 300, 1000, 3000)
PERPENDICULARITY = {
    "H": (0.2, 0.3, 0.4, 0.5),
    "K": (0.4, 0.6, 0.8, 1),
    "L": (0.6, 1, 1.5, 2),
}
SYMMETRY = {
    "H": (0.5, 0.5, 0.5, 0.5),
    "K": (0.6, 0.6, 0.8, 1),
    "L": (0.6, 1, 1.5, 2),
}
# Circular run-out, at any length.
RUNOUT = {"H": 0.1, "K": 0.2, "L": 0.5}



### PRIVATE #####################################################################

def _step(L, steps, low=0):
    # Index of `L`'s [mm] size step, from `low` (included, unless it's 0).
    if not (low <= abs(L) <= steps[-1]):
        raise ValueError(f"{L:g} mm is outside {low:g}-{steps[-1]:g} mm")
    return bisect_left(steps, abs(L))

def _mm(L):
    return round(L*1e3, 9) # m -> mm, clean at the step bounds

def _parse(class_):
    # (part 1, part 2) letters of `class_`, "" where it has none.
    m = re.fullmatch(r"(?:ISO\s*2768\s*-\s*)?([fmcv]?)([HKL]?)",
                     class_.strip())
    if not m or not any(m.groups()):
        raise ValueError(f"can't read tolerance class {class_!r}")
    return m.groups()

def _letter(class_, part):
    letter = _parse(class_)[part - 1]
    if not letter:
        names = "f, m, c, v" if part == 1 else "H, K, L"
        raise ValueError(f"{class_!r} has no part {part} class ({names})")
    return letter

def _value(table, steps, class_, part, L, low=0):
    # `table`'s value for `class_` at `L` [mm].
    letter = _letter(class_, part)
    x = table[letter][_step(L, steps, low)]
    if x is None:
        raise ValueError(f"class {letter} doesn't exist at {L:g} mm")
    return x



### PUBLIC ######################################################################

def linear(class_, L):
    """ Returns the ± deviation of linear size `L` (a length, diameter, radius,
    step, or distance), other than a broken edge. """
    return round(_value(LINEAR, SIZE, class_, 1, _mm(L), 0.5)*1e-3, 12)

def edge(class_, L):
    """ Returns the ± deviation of a broken edge's external radius or chamfer
    height `L`. """
    return round(_value(BROKEN, EDGE, class_, 1, _mm(L), 0.5)*1e-3, 12)

def angle(class_, L):
    """ Returns the ± deviation of an angle whose shorter side is `L`. """
    arcmin = _value(ANGULAR, SIDE, class_, 1, _mm(L))
    return round(math.radians(arcmin/60), 12)

def flatness(class_, L):
    """ Returns the straightness tolerance of a line `L` long, or the flatness of
    a surface whose longer side (or diameter) is `L`. """
    return round(_value(FLATNESS, FORM, class_, 2, _mm(L))*1e-3, 12)

straightness = flatness

def perpendicularity(class_, L):
    """ Returns the perpendicularity tolerance at shorter side `L`. """
    return round(_value(PERPENDICULARITY, SHORT, class_, 2, _mm(L))*1e-3, 12)

def symmetry(class_, L):
    """ Returns the symmetry tolerance at shorter feature length `L`. """
    return round(_value(SYMMETRY, SHORT, class_, 2, _mm(L))*1e-3, 12)

def runout(class_):
    """ Returns the circular run-out tolerance at any length (radial, axial, or
    of any surface of revolution). """
    return round(RUNOUT[_letter(class_, 2)]*1e-3, 12)


def look(L, *classes):
    """ Prints each class's tolerances, with `L` as the size, edge, shorter side,
    or feature length each column needs. """
    def cell(f, part, class_, fmt):
        if not _parse(class_)[part - 1]:
            return ""
        try:
            return fmt(f(class_, L))
        except ValueError: # outside the table, or no value there
            return "-"
    pm = lambda x: f"±{x*1e3:g}"
    zone = lambda x: f"{x*1e3:g}"
    def dm(a):
        m = round(math.degrees(a)*60)
        return f"±{m//60}°" + (f"{m % 60}'" if m % 60 else "")
    rows = [[class_,
             cell(linear, 1, class_, pm),
             cell(edge, 1, class_, pm),
             cell(angle, 1, class_, dm),
             cell(flatness, 2, class_, zone),
             cell(perpendicularity, 2, class_, zone),
             cell(symmetry, 2, class_, zone),
             cell(lambda c, _: runout(c), 2, class_, zone)]
            for class_ in classes]
    print(f"@ {_mm(L):g} mm, outputs in mm and °:")
    print(u.table(rows, ["class", "size", "edge", "angle", "flat", "perp",
                         "symm", "run-out"]))
