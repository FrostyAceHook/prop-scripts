"""
Structural checks as Systems. `ThickWall` is a thick-walled (Lamé) cylinder under
internal and external pressure. `PressFit` is an insert pressed into a bore.

    mm = u.mm_
    tube = ThickWall(wall=Annulus(ID=mm(20), OD=mm(30)), mat=AL6061_T6,
                     Pi=u.bar_(100), ends="closed")
    tube.SF, tube.Pi_yield, tube.verify().report()

    seat = PressFit(hole=Circle(D=mm(6.5, iso286="H6", centred=True)),
                    shaft=Circle(D=mm(6.5, iso286="n6", centred=True)),
                    L=mm(3.3), outer_OD=mm(12), outer_mat=AL6061_T6,
                    inner_mat=AL6061_T6, mu=0.2, F_load=u.N_(30))

Pressures are absolute. The stresses come from each pressure less `u.ATM`.
"""

import itertools
import math
from math import pi, sqrt

import spec as u
from system import System, alias, calc, computed, corner
from geometry import Annulus, Circle, Fit


__all__ = (
    "Material",
    "AL6061_T6",
    "ThickWall",
    "PressFit",
)




### MATERIALS ###################################################################

class Material(System):
    """ An isotropic metal's properties, at room temperature. """
    name: str
    E: u.GPa # Young's modulus.
    nu: u.none # Poisson's ratio.
    Ys: u.MPa # Yield strength (0.2% proof).
    Us: u.MPa # Ultimate tensile strength.

    def __post_init__(self):
        if not (self.E > 0 and 0 <= self.nu < 0.5 and 0 < self.Ys <= self.Us):
            raise ValueError("need E > 0, 0 <= nu < 0.5 and 0 < Ys <= Us")


def _material(name, E, nu, Ys, Us):
    # A Material from E [GPa], Ys and Us [MPa], each exact (so none is listed
    # as unassessed). Tweak the material with a tol if you want.
    return Material(name=name, E=u.GPa_(E, tol=0), nu=u.none_(nu, tol=0),
                    Ys=u.MPa_(Ys, tol=0), Us=u.MPa_(Us, tol=0))

AL_6061      = _material(E=68.9, nu=0.33, Ys=276,  Us=310,
                         name="Al 6061-T6")
BRASS_C36000 = _material(E=100,  nu=0.31, Ys=170,  Us=380,
                         name="Brass C36000 H02")
STEEL_4140   = _material(E=200,  nu=0.29, Ys=740,  Us=930,
                         name="Steel 4140 condition U")
STEEL_100Cr6 = _material(E=210,  nu=0.30, Ys=2000, Us=2010,
                         name="Steel 100Cr6 hardened")



### STRESSES ####################################################################

def _lame(a, b):
    # (a² + b²)/(a² - b²), the Lamé hoop factor of a wall from b out to a. It's
    # 1 for a = inf (a large hub), and -1 for b = 0 (a solid insert).
    if math.isinf(a):
        return 1.0
    return (a*a + b*b)/(a*a - b*b)


def _von_mises(*s):
    # Von Mises stress of principal stresses `s` (two or three).
    a, b, c = (*s, 0.0)[:3]
    return sqrt(((a - b)**2 + (b - c)**2 + (c - a)**2)/2)




### THICK WALL ##################################################################

class ThickWall(System):
    """
    A thick-walled (Lamé) cylinder under internal and external pressure. The
    stresses are at the bore, where they all peak. `Pi` is the working pressure
    (MEOP) that the proof and burst factors scale. `ends` sets the axial stress.

        "open"    none
        "closed"  from the pressure on capped ends
        "plane"   held axially (plane strain)
    """
    mat: Material
    wall: Annulus
    Pi: u.bar # Internal pressure.
    Po: u.bar = u.ATM # External pressure.
    ends: str = "closed"

    def __post_init__(self):
        if self.ends not in ("closed", "open", "plane"):
            raise ValueError(f"ends must be 'closed', 'open' or 'plane', not "
                             f"{self.ends!r}")

    def stresses(self, r, Pi=None):
        """ Returns the (hoop, radial, axial) stress [Pa] at radius `r` [m], with
        internal pressure `Pi` (default its own). """
        p_i = (self.Pi if Pi is None else Pi) - u.ATM
        p_o = self.Po - u.ATM
        ri, ro = self.wall.Ir, self.wall.Or
        k = ro**2 - ri**2
        A = (p_i*ri**2 - p_o*ro**2)/k
        B = (p_i - p_o)*ri**2*ro**2/k
        axial = {"closed": A, "open": 0.0, "plane": 2*self.mat.nu*A}[self.ends]
        return A + B/r**2, A - B/r**2, axial

    def _vm(self, r, Pi=None):
        return _von_mises(*self.stresses(r, Pi))

    dP = calc(u.bar, lambda s: s.Pi - s.Po)
    hoop = calc(u.MPa, lambda s: s.stresses(s.wall.Ir)[0])
    radial = calc(u.MPa, lambda s: s.stresses(s.wall.Ir)[1])
    axial = calc(u.MPa, lambda s: s.stresses(s.wall.Ir)[2])
    vm = calc(u.MPa, lambda s: s._vm(s.wall.Ir)) # Von Mises.
    tresca = calc(u.MPa, # Stress intensity (twice the largest shear).
        lambda s: max(abs(a - b) for a, b in itertools.combinations(
            s.stresses(s.wall.Ir), 2)))
    SF = calc(u.none, # On yield, by von Mises.
        lambda s: s.mat.Ys/s.vm if s.vm else math.inf)

    @computed(u.bar)
    def Pi_yield(s): # Internal pressure that first yields the bore.
        # The stresses are linear in Pi, so von Mises² is quadratic in it. Fit
        # it through three points, and solve for Ys².
        f = lambda P: s._vm(s.wall.Ir, P)**2
        Po = s.Po
        c, up, down = f(Po), f(Po + 1e6), f(Po - 1e6)
        a = (up + down - 2*c)/2e12
        b = (up - down)/2e6
        c -= s.mat.Ys**2
        disc = b*b - 4*a*c
        if disc < 0: # von Mises is above Ys at every Pi.
            raise ValueError("the bore yields at any internal pressure")
        return Po + (-b + sqrt(disc))/(2*a)

    Pi_burst = calc(u.bar, # Faupel's burst pressure, for closed ends.
        lambda s: s.Po + 2/sqrt(3)*s.mat.Ys*(2 - s.mat.Ys/s.mat.Us)
                  * math.log(s.wall.Or/s.wall.Ir))

    proof_SF = calc(u.none, # Pressure difference to yield, over the working.
        lambda s: (s.Pi_yield - s.Po)/s.dP if s.dP > 0 else math.inf)
    burst_SF = calc(u.none, # Pressure difference to burst, over the working.
        lambda s: (s.Pi_burst - s.Po)/s.dP if s.dP > 0 else math.inf)

    @computed(u.um)
    def dID(s): # Bore growth (diametral), as a seal in the bore feels it.
        h, rd, a = s.stresses(s.wall.Ir)
        return 2*s.wall.Ir*(h - s.mat.nu*(rd + a))/s.mat.E

    @computed(u.um)
    def dOD(s): # Outside diameter growth.
        h, rd, a = s.stresses(s.wall.Or)
        return 2*s.wall.Or*(h - s.mat.nu*(rd + a))/s.mat.E


    proof_SF_min = 1.5 # No yield at proof.
    burst_SF_min = 2.5 # No burst below this.

    def requirements(self):
        return super().requirements() | {
            corner("proof_SF", "min"): (self.proof_SF_min, None),
            corner("burst_SF", "min"): (self.burst_SF_min, None),
        }




### PRESS FIT ###################################################################

class PressFit(System):
    """
    An inner part (`shaft`, hollow to `inner_ID`, 0 for solid) pressed into an
    outer part's bore (`hole`, out to `outer_OD`, inf for a large part), over a
    length `L`. Lamé, in plane stress, with the stresses at the interface, where
    they peak. `F_load` is the axial load that the grip must hold.
    """
    hole: Circle # The outer part's ID.
    shaft: Circle # The inner part's OD.
    L: u.mm # Engaged length.
    outer_mat: Material
    inner_mat: Material
    mu: u.none # Friction coefficient at the interface.
    outer_OD: u.mm = u.exact(math.inf)
    inner_ID: u.mm = u.exact(0.0)
    F_load: u.N = u.exact(0.0)

    def __post_init__(self):
        if not (0 <= self.inner_ID < self.shaft.D < self.outer_OD):
            raise ValueError("need 0 <= inner_ID < the interface < outer_OD")

    fit = calc(Fit, lambda s: Fit(hole=s.hole, shaft=s.shaft))
    interference = alias(u.um, "fit.interference") # Diametral. < 0 is clear.
    D = calc(u.mm, # The interface.
        lambda s: (s.hole.D + s.shaft.D)/2)

    @computed(u.MPa)
    def p(s): # Contact pressure.
        o, i = s.outer_mat, s.inner_mat
        outer = (_lame(s.outer_OD, s.D) + o.nu)/o.E
        inner = (-_lame(s.inner_ID, s.D) - i.nu)/i.E
        return max(0.0, s.interference)/(s.D*(outer + inner))

    hoop_outer = calc(u.MPa, lambda s: s.p*_lame(s.outer_OD, s.D))
    hoop_inner = calc(u.MPa, lambda s: s.p*_lame(s.inner_ID, s.D))
    vm_outer = calc(u.MPa, lambda s: _von_mises(s.hoop_outer, -s.p))
    vm_inner = calc(u.MPa, lambda s: _von_mises(s.hoop_inner, -s.p))
    SF_outer = calc(u.none, # On yield, by von Mises.
        lambda s: s.outer_mat.Ys/s.vm_outer if s.vm_outer else math.inf)
    SF_inner = calc(u.none,
        lambda s: s.inner_mat.Ys/s.vm_inner if s.vm_inner else math.inf)

    F_hold = calc(u.N, # Axial grip, and about the force to press it in.
        lambda s: s.mu*s.p*pi*s.D*s.L)
    T_hold = calc(u.Nm, # Torque grip.
        lambda s: s.F_hold*s.D/2)
    hold_SF = calc(u.none,
        lambda s: s.F_hold/s.F_load if s.F_load > 0 else math.inf)


    yield_SF_min = 1.0 # Neither part yields at the tightest fit.
    hold_SF_min = 2.0 # Grip over F_load, at the loosest fit.

    def requirements(self):
        reqs = super().requirements() | {
            corner("SF_outer", "min"): (self.yield_SF_min, None),
            corner("SF_inner", "min"): (self.yield_SF_min, None),
        }
        if self.F_load > 0:
            reqs |= {corner("hold_SF", "min"): (self.hold_SF_min, None)}
        return reqs
