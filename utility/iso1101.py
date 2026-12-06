"""
ISO 1101 geometrical tolerances as signed inputs, for stack-ups in one plane.

ISO 1101 gives no values: it defines the zone, of width t, that a toleranced
feature must lie in for each characteristic, relative to its datums. Here each
part's frame stands in for its datum system (z along its datum axis), and every
lateral deviation is taken in one plane (the worst plane, where they all line
up, as an arithmetic worst case assumes), signed +-y. A zone becomes Tol
spreads on one of two toleranced features:

    Axis    a derived feature, a cylinder's axis: its lateral offsets e0, e1 at
            heights z0, z1 of its part's frame (the ends of the toleranced
            length), and a lean (e1 - e0, about the middle) for a zone that
            tilts it without moving it.
    Face    an integral feature, a plane face: its lean (its tilt, as a rise
            across `span`) and its form (how far it bumps up, or dips down,
            from its mean plane).

Each characteristic takes t from the tolerance frame (SI, like the rest of the
framework), and unpacks into those features' inputs. Extra keywords go to the
Tol (k, dist):

    mm = u.mm_
    Axis(z0=.., z1=.., **runout(mm(0.02)))           e0, e1 each within +-t/2
    Axis(z0=.., z1=.., **perpendicularity(mm(0.1)))  lean within +-t
    Face(span=.., **parallelism(mm(0.1)), **flatness(mm(0.01)))
                                                     lean +-t, form 0 to t/2

For a feature with no frame, ISO 2768-2's general tolerance gives t, e.g.
perpendicularity(iso2768.perpendicularity("K", mm(5))). An orientation zone
bounds its feature's form too, so a flatness added to it counts that form
twice (on the safe side). Material modifiers (ISO 2692's Ⓜ, Ⓛ) aren't covered.

`through` finds the lines through a set of windows (a part guided in two
bores), and `slacks` their play: assembly helpers, not ISO 1101 zones.
Mirror-image builds are equally likely when every zone is symmetric, so the
play follows misalignment one way only: its worst case over the zones is the
true one, and unlike an absolute value it has a slope at the nominal, which
`corners` needs. (Statistically each side fails about as often, so the chance
of jamming is about twice one side's.)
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


class Axis(System):
    """ A cylinder's axis (a derived feature) in its part's frame: offsets at
    z0 and z1, the ends of its toleranced length, plus a lean about the
    middle. """
    z0: u.mm
    z1: u.mm
    e0: u.um = ZERO
    e1: u.um = ZERO
    lean: u.um = ZERO

    slope = calc(u.deg,
        lambda s: (s.e1 - s.e0 + s.lean)/(s.z1 - s.z0))

    def at(self, z):
        """ Offset at height `z`, extended past the ends. """
        f = (z - self.z0)/(self.z1 - self.z0)
        return self.e0 + (self.e1 - self.e0)*f + self.lean*(f - 0.5)


class Face(System):
    """ A plane face (an integral feature): its rise across `span`, and its
    form (>= 0). """
    span: u.mm
    lean: u.um = ZERO
    form: u.um = ZERO

    slope = calc(u.deg, lambda s: s.lean/s.span)


def _zone(half, options):
    return u.tol(0.0, half, **options)

def perpendicularity(t, **options):
    """ An axis in a Ø t cylinder, or a face between two planes t apart,
    square to the datum: lean +-t. """
    return dict(lean=_zone(t, options))

def parallelism(t, **options):
    """ A face between two planes t apart (or an axis in a Ø t cylinder),
    parallel to the datum: lean +-t. """
    return dict(lean=_zone(t, options))

def runout(t, **options):
    """ Circular run-out t at every section, or total run-out t, about the
    datum axis: the axis within t/2 of it, e0, e1 each +-t/2. """
    return dict(e0=_zone(t/2, options), e1=_zone(t/2, options))

def flatness(t, **options):
    """ A face between two parallel planes t apart: form 0 to t/2, its bump
    and its dip from its mean plane (a magnitude: every face has both). """
    return dict(form=u.tol(t/4, t/4, **options))


def slacks(windows):
    """
    How much every window (z, centre, half-width) could shrink and still pass
    a line y = a + b*z, for each three of them (the outer two against the
    middle one, in height order), with misalignment toward +y: negative jams.
    Each is linear in the windows, unlike their minimum, so `corners` finds
    each one's worst case; a line passes them all if it passes each three.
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
    Lines y = a + b*z through every window (z, centre, half-width), as
    (slack, b_lo, b_hi): the least of `slacks`, and the range of slopes that
    pass (nan if none do).
    """
    windows = sorted(windows)
    slack = min(slacks(windows), default=math.inf)
    # Slopes: the vertices of the feasible (a, b) region.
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
