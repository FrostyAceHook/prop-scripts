"""
Shapes as Systems, with their areas and perimeters, and a `Fit` of a shaft in a
hole.

    mm = u.mm_
    bore = Circle(D=mm(31, iso286="H7", centred=True))
    bore.extents("A")
    wall = Annulus(ID=mm(20), OD=mm(30))
    wall.tweak(th=mm(6))  # keeps the ID
"""

from math import pi, sqrt, tan

import spec as u
from system import System, calc, computed, derived


__all__ = (
    "chamfer_leg",
    "Circle",
    "Annulus",
    "Rectangle",
    "Hexagon",
    "Fit",
)




### CHAMFERS ####################################################################

def chamfer_leg(c, angle):
    """ Returns the axial leg [m] of a chamfer, given its radial leg `c` [m] and
    the `angle` [rad] between the chamfer and the end face (the radial plane, so
    90° minus the angle from the axis). E.g. a chamfer 0.5 mm radially at 70° to
    the end face has an axial leg of 1.37 mm. """
    return c*tan(angle)




### SHAPES ######################################################################

class Circle(System):
    """ A circle of diameter `D`. """
    D: u.mm
    r = derived(u.mm, "D", lambda D: D/2, lambda r: 2*r)
    A = derived(u.mm2, "D", lambda D: pi/4*D**2, lambda A: sqrt(4*A/pi))
    p = derived(u.mm, "D", lambda D: pi*D, lambda p: p/pi) # Perimeter.


class Annulus(System):
    """ The ring between an inner and an outer circle. Give two of `ID`, `OD`,
    and `th`, as keywords. """

    def __new__(cls, *args, **given):
        if cls is not Annulus:
            return super().__new__(cls)
        if args:
            raise TypeError("give keywords only: two of ID=, OD= and th=")
        form = _ANNULUS_FORMS.get(frozenset(given))
        if form is None:
            raise TypeError("give exactly two of ID=, OD= and th=, got "
                            f"{', '.join(given) or 'none'}")
        if any(v is None for v in given.values()):
            raise TypeError("dimensions can't be None")
        return super().__new__(form)

    def __post_init__(self):
        if not (self.ID > 0 and self.th > 0):
            raise ValueError(f"need 0 < ID < OD, got ID {self.ID:g} m, "
                             f"OD {self.OD:g} m")

    Ir = calc(u.mm, lambda s: s.ID/2) # Inner radius.
    Or = calc(u.mm, lambda s: s.OD/2) # Outer radius.
    A = calc(u.mm2, lambda s: pi/4*(s.OD**2 - s.ID**2))
    Ip = calc(u.mm, lambda s: pi*s.ID) # Inner perimeter.
    Op = calc(u.mm, lambda s: pi*s.OD) # Outer perimeter.

    inner = calc(Circle, lambda s: Circle(D=s.ID))
    outer = calc(Circle, lambda s: Circle(D=s.OD))


class AnnulusIDOD(Annulus, kw_only=True):
    """ An annulus stored as `ID` and `OD`. Setting `th` keeps `ID`. """
    ID: u.mm
    OD: u.mm
    th = calc(u.mm, lambda s: (s.OD - s.ID)/2,
              lambda s, th: dict(OD=s.ID + 2*th))

class AnnulusIDth(Annulus, kw_only=True):
    """ An annulus stored as `ID` and `th`. Setting `OD` keeps `ID`. """
    ID: u.mm
    th: u.mm
    OD = calc(u.mm, lambda s: s.ID + 2*s.th,
              lambda s, OD: dict(th=(OD - s.ID)/2))

class AnnulusODth(Annulus, kw_only=True):
    """ An annulus stored as `OD` and `th`. Setting `ID` keeps `OD`. """
    OD: u.mm
    th: u.mm
    ID = calc(u.mm, lambda s: s.OD - 2*s.th,
              lambda s, ID: dict(th=(s.OD - ID)/2))

_ANNULUS_FORMS = {frozenset(("ID", "OD")): AnnulusIDOD,
                  frozenset(("ID", "th")): AnnulusIDth,
                  frozenset(("OD", "th")): AnnulusODth}


class Rectangle(System):
    """ A rectangle `b` wide and `h` high. """
    b: u.mm
    h: u.mm

    def __post_init__(self):
        if not (self.b > 0 and self.h > 0):
            raise ValueError("need b > 0 and h > 0")

    A = calc(u.mm2, lambda s: s.b*s.h)
    p = calc(u.mm, lambda s: 2*(s.b + s.h)) # Perimeter.


class Hexagon(System):
    """ A regular hexagon `s` across its flats. """
    s: u.mm

    def __post_init__(self):
        if not self.s > 0:
            raise ValueError("need s > 0")

    e = calc(u.mm, lambda s: s.s*2/sqrt(3)) # Across corners.
    a = calc(u.mm, lambda s: s.s/sqrt(3)) # Side.
    A = calc(u.mm2, lambda s: sqrt(3)/2*s.s**2)
    p = calc(u.mm, lambda s: 6*s.a) # Perimeter.




### FITS ########################################################################

class Fit(System):
    """ A shaft in a hole. """
    hole: Circle
    shaft: Circle

    clearance = calc(u.um, # Diametral. <0 is interference.
        lambda s: s.hole.D - s.shaft.D)
    interference = calc(u.um, # Diametral. <0 is clearance.
        lambda s: -s.clearance)
    play = calc(u.um, # Radial (how far the shaft can move off centre).
        lambda s: s.clearance/2)

    @classmethod
    def of(cls, D, fit, centred=True):
        """ Returns the fit on nominal diameter `D` [m] of `fit` (a "HOLE/shaft"
        pair, e.g. "H7/g6"). A class's circle is centred in its band, unless
        not `centred`. """
        hole, sep, shaft = (x.strip() for x in fit.partition("/"))
        if not (sep and hole[:1].isupper() and shaft[:1].islower()):
            raise ValueError(f"expected a HOLE/shaft fit (e.g. \"H7/s6\"), "
                             f"got {fit!r}")
        circle = lambda c: Circle(D=u.m_(D, iso286=c, centred=centred))
        return cls(hole=circle(hole), shaft=circle(shaft))
