"""
ISO 1101 geometrical tolerances as signed `Tol` inputs, for worst-case stack-ups
in one plane. Each characteristic takes the zone width `t` and unpacks into the
inputs of an `Axis` (a cylinder's axis) or a `Face` (a plane face), each in its
part's frame. Extra keywords go to the `Tol`.

    mm = u.mm_
    Axis(z0=.., z1=.., **runout(mm(0.02)))           # e0, e1 ±t/2
    Axis(z0=.., z1=.., **perpendicularity(mm(0.1)))  # lean ±t
    Face(span=.., **parallelism(mm(0.1)), **flatness(mm(0.01)))
    through([(z, centre, half_width), ...])          # (slack, b_lo, b_hi)

Each part's frame stands in for its datum system, with z along its datum axis.
All lateral offsets are signed ±y in the one worst plane, where they line up. An
untoleranced feature takes `t` from `iso2768`, e.g.
`perpendicularity(iso2768.perpendicularity("K", mm(5)))`. An orientation zone
also bounds form, so adding a flatness counts that form twice (safe side).
ISO 2692 material modifiers aren't covered. `through` and `slacks` check a part
guided in windows, like two bores. They aren't ISO 1101 zones.
"""

import itertools
import math

import spec as u
from system import *


__all__ = (
    "Axis",
    "Face",
    "perpendicularity",
    "parallelism",
    "runout",
    "flatness",
    "slacks",
    "through",
)


ZERO = u.exact(0.0)



### FEATURES ####################################################################

class Axis(System):
    """ A cylinder's axis, as offsets `e0`, `e1` at the ends `z0`, `z1` of its
    toleranced length, plus a `lean` about the middle. """
    z0: u.mm
    z1: u.mm
    e0: u.um = ZERO
    e1: u.um = ZERO
    lean: u.um = ZERO

    slope = calc(u.deg,
        lambda s: (s.e1 - s.e0 + s.lean)/(s.z1 - s.z0))

    def at(self, z):
        """ Returns the offset at height `z`, extended past the ends. """
        f = (z - self.z0)/(self.z1 - self.z0)
        return self.e0 + (self.e1 - self.e0)*f + self.lean*(f - 0.5)


class Face(System):
    """ A plane face, with its `lean` across `span` and its `form` (>= 0). """
    span: u.mm
    lean: u.um = ZERO
    form: u.um = ZERO

    slope = calc(u.deg, lambda s: s.lean/s.span)



### ZONES #######################################################################

def _zone(half, options):
    return u.tol(0.0, half, **options)

def perpendicularity(t, **options):
    """ Returns a `lean` of ±`t`, for an axis in a Ø `t` cylinder or a face
    between two planes `t` apart, square to the datum. """
    return dict(lean=_zone(t, options))

def parallelism(t, **options):
    """ Returns a `lean` of ±`t`, for an axis in a Ø `t` cylinder or a face
    between two planes `t` apart, parallel to the datum. """
    return dict(lean=_zone(t, options))

def runout(t, **options):
    """ Returns `e0`, `e1` each ±`t`/2, for circular or total run-out. """
    return dict(e0=_zone(t/2, options), e1=_zone(t/2, options))

def flatness(t, **options):
    """ Returns a `form` in `[0, t/2]`, the bump and dip off the mean plane. """
    return dict(form=u.tol(t/4, t/4, **options))



### WINDOWS #####################################################################

def slacks(windows):
    """
    Returns, for each three windows `(z, centre, half_width)` in height order,
    how much all three could shrink and still pass one line `y = a + b*z`, with
    misalignment toward +y. Negative jams.
    - Each is linear in the windows, unlike their minimum, so `corners` finds
      each one's worst case.
    - A line passes every window if it passes each three.
    - Misalignment goes one way only. Mirror-image builds are equally likely when
      every zone is symmetric, so the worst case over the zones is still the true
      one, and unlike an absolute value it has a slope at the nominal, which
      `corners` needs. Statistically the chance of jamming is about twice this
      side's.
    """
    windows = sorted(windows)
    out = []
    for (zi, mi, wi), (zj, mj, wj), (zk, mk, wk) in \
            itertools.combinations(windows, 3):
        f = (zk - zj)/(zk - zi) if zk > zi else 0.5 # i's weight at j
        out.append((wj + f*wi + (1 - f)*wk)/2 - (mj - f*mi - (1 - f)*mk)/2)
    return tuple(out)


def through(windows):
    """
    Returns `(slack, b_lo, b_hi)` for lines `y = a + b*z` through every window
    `(z, centre, half_width)`. `slack` is the least of `slacks`, and `b_lo..b_hi`
    is the range of slopes that pass (nan if none do).
    """
    windows = sorted(windows)
    slack = min(slacks(windows), default=math.inf)
    # The slopes are at the vertices of the feasible (a, b) region.
    lines = [(1.0, z, m + w) for z, m, w in windows] \
          + [(-1.0, -z, w - m) for z, m, w in windows] # p*a + q*b <= r
    eps = 1e-12
    found = []
    for (p1, q1, r1), (p2, q2, r2) in itertools.combinations(lines, 2):
        det = p1*q2 - p2*q1
        if abs(det) < 1e-15:
            continue
        a = (r1*q2 - r2*q1)/det
        b = (p1*r2 - p2*r1)/det
        if all(p*a + q*b <= r + eps for p, q, r in lines):
            found.append(b)
    if not found:
        return slack, math.nan, math.nan
    return slack, min(found), max(found)
