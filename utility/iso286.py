"""
ISO 286 limits and fits up to 500 mm, with standard tolerance grades IT1..IT14
and the fundamental deviations of shaft letters c..u and hole letters C..U.
Inputs and outputs are SI.

    D = u.mm_(6)
    tolerance(7, D)         -> 12e-6               # IT7
    deviation("H7", D)      -> (0.0, 12e-6)        # (lower, upper)
    clearance("H7/s6", D)   -> (-27e-6, -7e-6)     # (min, max)
    look(D, "H7", "s6", "H7/s6")                   # prints each one's limits

Sizes step "over the lower bound, up to and including the upper". IT01, IT0, and
the letters a, b, j, and v..zc (and their holes) aren't covered.
"""

from bisect import bisect_left
import re

import spec as u


__all__ = ("tolerance", "deviation", "clearance")



### TABLES ######################################################################

# Main size steps [mm] (upper bounds), for IT and the unsubdivided letters.
MAIN = (3, 6, 10, 18, 30, 50, 80, 120, 180, 250, 315, 400, 500)
# Fine steps, where c, r, s, t, u subdivide.
FINE = (3, 6, 10, 14, 18, 24, 30, 40, 50, 65, 80, 100, 120, 140, 160, 180,
        200, 225, 250, 280, 315, 355, 400, 450, 500)

# Standard tolerance grades [µm], per MAIN step.
IT = {
    1: (0.8, 1, 1, 1.2, 1.5, 1.5, 2, 2.5, 3.5, 4.5, 6, 7, 8),
    2: (1.2, 1.5, 1.5, 2, 2.5, 2.5, 3, 4, 5, 7, 8, 9, 10),
    3: (2, 2.5, 2.5, 3, 4, 4, 5, 6, 8, 10, 12, 13, 15),
    4: (3, 4, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20),
    5: (4, 5, 6, 8, 9, 11, 13, 15, 18, 20, 23, 25, 27),
    6: (6, 8, 9, 11, 13, 16, 19, 22, 25, 29, 32, 36, 40),
    7: (10, 12, 15, 18, 21, 25, 30, 35, 40, 46, 52, 57, 63),
    8: (14, 18, 22, 27, 33, 39, 46, 54, 63, 72, 81, 89, 97),
    9: (25, 30, 36, 43, 52, 62, 74, 87, 100, 115, 130, 140, 155),
    10: (40, 48, 58, 70, 84, 100, 120, 140, 160, 185, 210, 230, 250),
    11: (60, 75, 90, 110, 130, 160, 190, 220, 250, 290, 320, 360, 400),
    12: (100, 120, 150, 180, 210, 250, 300, 350, 400, 460, 520, 570, 630),
    13: (140, 180, 220, 270, 330, 390, 460, 540, 630, 720, 810, 890, 970),
    14: (250, 300, 360, 430, 520, 620, 740, 870, 1000, 1150, 1300, 1400,
         1550),
}

# Shaft upper deviations es [µm] (c..h), per MAIN step unless FINE.
ES = {
    "d": (-20, -30, -40, -50, -65, -80, -100, -120, -145, -170, -190, -210,
          -230),
    "e": (-14, -20, -25, -32, -40, -50, -60, -72, -85, -100, -110, -125,
          -135),
    "f": (-6, -10, -13, -16, -20, -25, -30, -36, -43, -50, -56, -62, -68),
    "g": (-2, -4, -5, -6, -7, -9, -10, -12, -14, -15, -17, -18, -20),
    "h": (0,)*13,
}
ES_FINE = {
    "c": (-60, -70, -80, -95, -95, -110, -110, -120, -130, -140, -150, -170,
          -180, -200, -210, -230, -240, -260, -280, -300, -330, -360, -400,
          -440, -480),
}
# Shaft lower deviations ei [µm] (k..u). k is for grades 4..7 (else 0).
EI = {
    "k": (0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5),
    "m": (2, 4, 6, 7, 8, 9, 11, 13, 15, 17, 20, 21, 23),
    "n": (4, 8, 10, 12, 15, 17, 20, 23, 27, 31, 34, 37, 40),
    "p": (6, 12, 15, 18, 22, 26, 32, 37, 43, 50, 56, 62, 68),
}
EI_FINE = {
    "r": (10, 15, 19, 23, 23, 28, 28, 34, 34, 41, 43, 51, 54, 63, 65, 68, 77,
          80, 84, 94, 98, 108, 114, 126, 132),
    "s": (14, 19, 23, 28, 28, 35, 35, 43, 43, 53, 59, 71, 79, 92, 100, 108,
          122, 130, 140, 158, 170, 190, 208, 232, 252),
    "t": (None,)*6 + (41, 48, 54, 66, 75, 91, 104, 122, 134, 146, 166, 180,
          196, 218, 240, 268, 294, 330, 360),
    "u": (18, 23, 28, 33, 33, 41, 48, 60, 70, 87, 102, 124, 144, 170, 190,
          210, 236, 258, 284, 315, 350, 390, 435, 490, 540),
}



### PRIVATE #####################################################################

def _step(D, steps):
    # Index of `D`'s [mm] size step.
    if not 0 < D <= steps[-1]:
        raise ValueError(f"{D:g} mm is outside 0-{steps[-1]} mm")
    return bisect_left(steps, D)

def _mm(D):
    return round(D*1e3, 9) # m -> mm, clean at the step bounds

def _it(grade, D):
    # Standard tolerance [µm] of IT`grade` at `D` [mm].
    if grade not in IT:
        raise ValueError(f"IT{grade} isn't covered (IT1-IT14)")
    return IT[grade][_step(D, MAIN)]

def _shaft(letter, grade, D):
    # (es, ei) [µm] of a shaft class at `D` [mm].
    T = _it(grade, D)
    if letter == "js":
        # ISO 286 rounds odd IT7..IT11 down to even.
        T2 = T - 1 if 7 <= grade <= 11 and T % 2 else T
        return T2/2, -T2/2
    if letter in ES or letter in ES_FINE:
        es = (ES[letter][_step(D, MAIN)] if letter in ES
              else ES_FINE[letter][_step(D, FINE)])
        return es, es - T
    if letter in EI or letter in EI_FINE:
        ei = (EI[letter][_step(D, MAIN)] if letter in EI
              else EI_FINE[letter][_step(D, FINE)])
        if ei is None:
            raise ValueError(f"{letter}{grade} doesn't exist at {D} mm")
        if letter == "k" and not 4 <= grade <= 7:
            ei = 0
        return ei + T, ei
    raise ValueError(f"shaft letter {letter!r} isn't covered")

def _hole(letter, grade, D):
    # (ES, EI) [µm] of a hole class at `D` [mm], from the shaft letter's.
    T = _it(grade, D)
    low = letter.lower()
    if low == "js":
        es, ei = _shaft("js", grade, D)
        return es, ei
    if low in ES or low in ES_FINE: # for A..H, EI = -es
        EI_ = -_shaft(low, grade, D)[0]
        return EI_ + T, EI_
    # For K..U, ES = -ei (general rule), + delta (special rule) for K, M, N up
    # to IT8 and P..U up to IT7. Delta is 0 up to 3 mm.
    if low == "k":
        ei = EI["k"][_step(D, MAIN)] if grade <= 8 else 0
    else:
        ei = _shaft(low, 7, D)[1] # ei doesn't depend on the grade here
    special = grade <= 8 if low in "kmn" else grade <= 7
    delta = _it(grade, D) - _it(grade - 1, D) if special and D > 3 else 0
    ES_ = -ei + delta
    if low == "n" and grade > 8 and D > 3:
        ES_ = 0
    return ES_, ES_ - T

def _parse(class_):
    m = re.fullmatch(r"([A-Za-z]{1,2})(\d{1,2})", class_.strip())
    if not m:
        raise ValueError(f"can't read tolerance class {class_!r}")
    return m.group(1), int(m.group(2))

def _deviations(class_, D):
    # (lower, upper) [µm] of `class_` at `D` [mm].
    letter, grade = _parse(class_)
    hi, lo = (_hole if letter[0].isupper() else _shaft)(letter, grade, D)
    return lo, hi



### PUBLIC ######################################################################

def tolerance(grade, D):
    """ Returns the IT`grade` standard tolerance at size `D`. """
    return round(_it(grade, _mm(D))*1e-6, 12)

def deviation(class_, D):
    """ Returns the (lower, upper) deviations of `class_`, which is a hole in
    upper case (like "H7" or "JS7") or a shaft in lower case (like "s6"). """
    lo, hi = _deviations(class_, _mm(D))
    return round(lo*1e-6, 12), round(hi*1e-6, 12)

def clearance(fit, D):
    """ Returns the (min, max) diametral clearance of `fit` (e.g. "H7/s6").
    Negative is interference. """
    if "/" not in fit:
        raise ValueError(f"expected a hole/shaft fit, got {fit!r}")
    hole, shaft = (c.strip() for c in fit.split("/"))
    if not (_parse(hole)[0].isupper() and _parse(shaft)[0].islower()):
        raise ValueError(f"expected a HOLE/shaft fit (e.g. \"H7/s6\"), "
                         f"got {fit!r}")
    H, S = deviation(hole, D), deviation(shaft, D)
    return round(H[0] - S[1], 12), round(H[1] - S[0], 12)


def look(D, *classes):
    """ Prints the limits [µm] of each hole class, shaft class, or fit. """
    def um(lo, hi):
        slo = "0" if lo == 0 else f"{lo*1e6:+g}"
        shi = "0" if hi == 0 else f"{hi*1e6:+g}"
        return f"{slo}/{shi}"
    rows = []
    for class_ in classes:
        s_hole = s_shaft = s_clearance = " "*7
        kind = ""
        if "/" in class_:
            hole, shaft = (c.strip() for c in class_.split("/"))
            lo, hi = clearance(class_, D)
            s_clearance = um(lo, hi)
            kind = ("clearance" if lo >= 0 else "interference" if hi <= 0
                    else "transition")
            kind = f"({kind})"
        else:
            hole = shaft = class_
        letter, _ = _parse(hole)
        if letter[0].isupper():
            s_hole = um(*deviation(hole, D))
        letter, _ = _parse(shaft)
        if not letter[0].isupper():
            s_shaft = um(*deviation(shaft, D))
        rows.append([class_, s_hole, s_shaft, s_clearance, kind])
    print(f"@ {_mm(D):g} mm, outputs in µm:")
    print(u.table(rows, ["class", "hole", "shaft", "fit", ""]))
