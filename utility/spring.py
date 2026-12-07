"""
Helical compression springs, as `Spring`, made of a `Wire` (`SPRING_WIRE` has
some).

    mm = u.mm_
    spring = Spring(wire=SPRING_WIRE["302 stainless"], d=mm(0.8), D=mm(6),
                    n=8.0, L_free=mm(20), L_long=mm(16), L_short=mm(12))
    spring = spring.tweak(k=u.N_mm_(2))     # sets n
    spring.verify().report()

A wire's tensile strength falls with its diameter as `S_ut = A/d^m` (Shigley).
`A` is in `MPa_mm_m`, a unit made here rather than in `spec`. With `d` in mm, `A`
is the strength of 1 mm wire, so it's stored in Pa as that strength.
"""

from math import pi
from typing import Annotated

import spec as u
from system import System, calc, corner


__all__ = (
    "MPa_mm_m",
    "MPa_mm_m_",
    "Wire",
    "SPRING_WIRE",
    "Spring",
)




### WIRE ########################################################################

# Shigley's A [MPa mm^m]. Stored as the tensile strength of 1 mm wire [Pa], so
# its scale to SI is MPa's, whatever m is.
MPa_mm_m = Annotated[float, u.Unit("MPa·mm^m", 1e6)]
MPa_mm_m_ = u.Converter(MPa_mm_m)


class Wire(System):
    """ A spring wire's properties. """
    name: str
    A: MPa_mm_m # Tensile strength of 1 mm wire (S_ut = A/d^m, d in mm).
    m: u.none # The exponent in S_ut.
    G: u.GPa # Shear modulus.
    allow: u.percent # Allowable static shear over S_ut, before set removal.

    def S_ut(self, d):
        """ Returns the tensile strength [Pa] of wire of diameter `d` [m]. """
        return self.A*(d/1e-3)**-self.m


def _wire(name, A, m, G, allow):
    # A Wire from table values in their units, each exact (so none is listed as
    # unassessed). Tweak the wire with a tol if you want.
    return Wire(name=name, A=MPa_mm_m_(A, tol=0), m=u.none_(m, tol=0),
                G=u.GPa_(G, tol=0), allow=u.percent_(allow, tol=0))

SPRING_WIRE = {
    "hard drawn": _wire("ASTM A227 hard drawn", 1783, 0.190, 79.3, 45),
    "music wire": _wire("ASTM A228 music wire", 2211, 0.145, 81.0, 45),
    "302 stainless": _wire("ASTM A313 302 stainless", 1867, 0.146, 69.0, 35),
    "chrome silicon": _wire("ASTM A401 chrome silicon", 1974, 0.108, 77.2, 50),
}




### SPRING ######################################################################

class Spring(System):
    """ A round-wire helical compression spring, with closed and ground ends,
    working between installed lengths `L_long` and `L_short`. """
    wire: Wire
    d: u.mm # Wire diameter.
    D: u.mm # Mean coil diameter.
    n: u.none # Active coils.
    L_free: u.mm
    L_long: u.mm # Installed length at the extended end of travel.
    L_short: u.mm # Installed length at the compressed end of travel.

    # Proportions that a spring maker can wind, and that stay stable.
    index_range = (4, 12) # D/d.
    n_min = 3 # Active coils.
    overrun_min = 0.15 # Travel left to solid, over the working deflection.
    solid_SF_min = 1.2 # Allowable stress over the stress at solid.
    slenderness_max = 5.26 # L_free/D, for no buckling with flat, parallel ends.

    def __post_init__(self):
        if not isinstance(self.wire, Wire):
            raise TypeError("wire must be a Wire")
        if not (0 < self.d < self.D and self.n > 0):
            raise ValueError("need 0 < d < D and n > 0")

    S_ut = calc(u.MPa, lambda s: s.wire.S_ut(s.d)) # Wire tensile strength.
    tau_allow = calc(u.MPa, # Allowable static shear stress.
        lambda s: s.wire.allow * s.S_ut)

    k = calc(u.N_mm, # Rate. Sets n.
        lambda s: s.wire.G * s.d**4 / (8 * s.D**3 * s.n),
        lambda s, k: dict(n=s.wire.G * s.d**4 / (8 * s.D**3 * k)))
    index = calc(u.none,
        lambda s: s.D / s.d)
    OD = calc(u.mm, lambda s: s.D + s.d)
    ID = calc(u.mm, lambda s: s.D - s.d)
    L_solid = calc(u.mm, # Closed and ground ends add 2 inactive coils.
        lambda s: (s.n + 2) * s.d)
    slenderness = calc(u.none,
        lambda s: s.L_free / s.D)

    def F(self, L):
        """ Returns the force [N] at installed length `L` [m], or 0 past free.
        """
        return max(0.0, self.k * (self.L_free - L))

    def tau(self, F):
        """ Returns the shear stress [Pa] at force `F` [N], with Wahl's curvature
        factor. """
        C = self.index
        wahl = (4*C - 1)/(4*C - 4) + 0.615/C
        return wahl * 8 * F * self.D / (pi * self.d**3)

    travel = calc(u.mm, # Sets L_short.
        lambda s: s.L_long - s.L_short,
        lambda s, x: dict(L_short=s.L_long - x))
    F_long = calc(u.N, # Sets both lengths, and keeps the travel.
        lambda s: s.F(s.L_long),
        lambda s, F: dict(L_long=s.L_free - F/s.k,
                          L_short=s.L_free - F/s.k - s.travel))
    F_short = calc(u.N, # Sets both lengths, and keeps the travel.
        lambda s: s.F(s.L_short),
        lambda s, F: dict(L_short=s.L_free - F/s.k,
                          L_long=s.L_free - F/s.k + s.travel))
    overrun = calc(u.percent, # Travel left to solid, over the deflection.
        lambda s: (s.L_short - s.L_solid) / (s.L_free - s.L_short))
    tau_short = calc(u.MPa,
        lambda s: s.tau(s.F_short))
    solid_SF = calc(u.none, # Allowable stress over the stress at solid.
        lambda s: s.tau_allow / s.tau(s.F(s.L_solid)))

    def requirements(self):
        return super().requirements() | {
            "index": self.index_range,
            "n": (self.n_min, None),
            corner("overrun", "min"): (self.overrun_min, None),
            corner("solid_SF", "min"): (self.solid_SF_min, None),
            "slenderness": (None, self.slenderness_max),
        }
