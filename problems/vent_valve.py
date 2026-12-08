"""
Normally-open spring-return pneumatically-closed vent valve, on the N2O tank's
ullage. A loose hardened steel ball sits on a 90° cone seat in brass, over the
seat bore (the inlet). A shaft, running in the same bore, pushes it closed; the
shaft passes through the N2O-side shaft seal into a dry chamber with the opening
spring and the pneumatic piston.

  tank -> choking bore -> seat bore -> ball/seat -> cavity -> outlet lines
  (atmosphere)

  opens  : spring, tank pressure on the ball
  closes : pneumatic pressure on the piston
  resists: o-ring friction, ice (not modelled)

Pressures are absolute; forces use their difference to atmosphere. Closed, tank
pressure acts inside the seat line and the cavity is at atmosphere. Open, the
flow chokes in the choking bore and (sonic, but not limiting) again in the outlet
lines, so the cavity sits at P_tank*A_choke/A_outlets; that acts on the shaft,
and the seat bore's jet pushes the ball onto it. Travel (kinematics) isn't
modelled.
"""

from math import pi, sqrt

import matplotlib.pyplot as plt
import numpy as np

# Hack-in the utility module.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utility"))

import spec as u
from spec import show, style_ax, table
from oring import *
from system import *
from system import alias
from oring import Oring
from geometry import Circle, Annulus, Fit
from structures import AL_6061, BRASS_C36000, ThickWall
from spring import SPRING_WIRE, Spring
from balance import Balance


SQRT2 = sqrt(2)


# N2O vapour as an ideal gas: ratio of specific heats, the critical pressure
# ratio of choked flow, and a choked jet's thrust per throat area per upstream
# pressure.
GAMMA = 1.27
CHOKE = (2/(GAMMA + 1))**(GAMMA/(GAMMA - 1))
THRUST = (1 + GAMMA)*CHOKE

def _G_N2O(r):
    """ Mass flux function of pressure ratio r (downstream/upstream). """
    r = max(r, CHOKE)
    return sqrt(2*GAMMA/(GAMMA - 1)*(r**(2/GAMMA) - r**((GAMMA + 1)/GAMMA)))

def cavity_ratio(area_ratio):
    """ P_cavity/P_tank between an upstream restriction and choked downstream
    ones, `area_ratio` = upstream over downstream area: the same mass flow,
    G(r) = r G(CHOKE) / area_ratio. """
    if area_ratio <= CHOKE:
        return area_ratio # upstream choked too
    f = lambda r: _G_N2O(r) - r*_G_N2O(CHOKE)/area_ratio
    lo, hi = CHOKE, 1.0
    for _ in range(60):
        mid = (lo + hi)/2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi)/2


# Material properties.
BRASS_E  = float(BRASS_C36000.E)
BRASS_nu = float(BRASS_C36000.nu)
BRASS_Ys = float(BRASS_C36000.Ys)
ALY_E  = float(AL_6061.E)
ALY_nu = float(AL_6061.nu)
ALY_Ys = float(AL_6061.Ys)


# The insert's press fit, from an axisymmetric FE of the drawn insert (Ø6.5,
# 90° cone 5.0 -> 2.0 bore, Ø4.0 recess inside a vertical-sided land, fit band
# 2.05 mm from the top face to the OD chamfer, pocket floor under it), linear in
# the diametral interference. Lamé with the 2.0 bore over 1.5 mm gives 168 N/µm
# and none of these stresses: it under-states the grip (and the press force) by
# ~1.7x and the brass stresses by ~1.8x. The edge-of-contact pressure spike at
# the OD chamfer is capped at the brass's plastic limit.
FIT_GRIP = 408e6 # [N/m] (431e6 with the contact-end spikes uncapped)
FIT_VM_SEAT = 12.3e12 # [Pa/m]
FIT_VM_BORE = 19.4e12 # [Pa/m] cone/bore junction
FIT_VM_POCKET = 9.9e12 # [Pa/m]


class VentValve(System):
    # --- conditions (absolute) ---
    P_tank: u.bar # Tank (ullage) pressure: empty to full.
    P_pneumo: u.bar # Pneumatic supply.
    gap: u.mm # Largest radial extrusion gap the fits must hold, at each seal.

    # --- geometry ---
    ball: Circle
    choke: Circle # Under the insert, from the tank; the removal punch's bore.
    outlet: Circle # Each outlet line, from the cavity to atmosphere.
    outlets: int # How many.
    shaft: Circle # Pushes the ball; through the shaft seal.
    shaft_bore: Circle # The housing bore the shaft runs in at its seal.
    piston: Circle # Pneumatic piston bore.
    piston_shaft: Circle # The piston's own OD, at its seal.
    spring: Spring # Opening, around the shaft; long when open.

    # --- seat insert: brass, pressed into the body from above ---
    pocket: Circle # The body's bore it's pressed into.
    insert: Annulus # Its press-fit diameter and bore.
    insert_L: u.mm # Press-fit length (to the OD chamfer).
    land: Annulus # The vertical-sided land under it that seals the pocket.
    coin_width: u.mm # Seat band the ball coins into the cone, across it.
    mu_press: u.none # Friction between brass + Al.
    F_insert_used: u.N # Insertion force that's going to be used.

    # --- seals ---
    # Each slot is a Groove (sized by hand) or an AutoGroove (sized for its
    # diameter whenever that changes). The seals add shaft.D or piston.D, the
    # pressure each sees, the gap its fit leaves, and the valve's one friction
    # level: both seals share the lube, the FKM batch and the temperature, so
    # their friction scatters together.
    gr_shaft: Groove | AutoGroove
    gr_piston: Groove | AutoGroove
    friction_level: u.none = OringFriction.SPREAD

    stroke = alias(u.mm, "spring.travel")
    friction_factor = 1.3 # On all seal friction in the force balances.

    # --- seat and flow path ---
    seat = calc(Circle, # Contact line on a 90° cone. Sets ball.D.
        lambda s: Circle(D=s.ball.D/SQRT2),
        lambda s, seat: {"ball.D": seat.D*SQRT2})
    curtain_A = calc(u.mm2, # Past the lifted ball, as a frustum.
        lambda s: pi*(s.seat.D + s.stroke/2) * s.stroke/SQRT2)
    curtain_ratio = calc(u.none,
        lambda s: s.curtain_A / s.choke.A)
    outlets_A = calc(u.mm2,
        lambda s: s.outlets * s.outlet.A)
    outlet_ratio = calc(u.none,
        lambda s: s.outlets_A / s.choke.A)
    spring_inner_gap = calc(u.mm, # Spring ID over the shaft, radially.
        lambda s: (s.spring.ID - s.shaft.D)/2)
    spring_outer_gap = calc(u.mm, # Spring OD inside the piston bore, radially.
        lambda s: (s.piston.D - s.spring.OD)/2)

    # --- pressure forces (+ve opens) ---
    dP_tank = calc(u.bar,
        lambda s: s.P_tank - u.ATM)
    dP_pneumo = calc(u.bar,
        lambda s: s.P_pneumo - u.ATM)
    @computed(u.bar)
    def P_cavity(s): # Open: the outlets choked, the choke bore choked too
                     # (P_tank*A_choke/A_outlets) or, as the outlets shrink
                     # past it, subsonic, up to P_tank as they close.
        return max(u.ATM, s.P_tank*cavity_ratio(s.choke.A/s.outlets_A))
    @computed(u.N)
    def F_jet(s): # Open: the seat bore's jet, all turned by the ball. Choked
                  # thrust, or 2 dP A when nearly unchoked (-> 0 with dP).
        dP = s.P_tank - s.P_cavity
        return max(0.0, min(2*dP, THRUST*s.P_tank - s.P_cavity)) \
                * s.choke.A
    F_tank_closed = calc(u.N, # Inside the seat line.
        lambda s: s.dP_tank * s.seat.A)
    F_tank_open = calc(u.N, # Cavity over the shaft, and the jet.
        lambda s: (s.P_cavity - u.ATM)*s.shaft.A + s.F_jet)
    F_tank_seating = calc(u.N, # Closing onto the seat: tank inside the seat
                               # line, the cavity still pressurised outside it.
        lambda s: s.dP_tank*s.seat.A
                + (s.P_cavity - u.ATM)*(s.shaft.A - s.seat.A))
    F_pneumo = calc(u.N, # Closes.
        lambda s: s.dP_pneumo * s.piston.A)
    F_spring_open = alias(u.N, "spring.F_long")
    F_spring_closed = alias(u.N, "spring.F_short")

    # --- seat insert assembly and coining ---
    interference = calc(u.um, # Diametral.
        lambda s: s.insert.OD - s.pocket.D)
    @computed(u.MPa)
    def fit_pressure(s): # Lamé, a brass tube on the 2.0 bore in a thick 6061
                         # body: for reference only (see FIT_GRIP).
        d, di = s.insert.OD, s.insert.ID
        C = ((1 + ALY_nu)/ALY_E
             + ((d**2 + di**2)/(d**2 - di**2) - BRASS_nu)/BRASS_E)
        return max(0.0, s.interference)/(d*C)
    F_fit = calc(u.N, # Friction pressing it in; also what holds it. From the
                      # FE grip of the drawn insert.
        lambda s: s.mu_press*FIT_GRIP*max(0.0, s.interference))
    F_fit_old = calc(u.N,
        lambda s: s.mu_press*s.fit_pressure * s.insert.Op*s.insert_L)
    vm_seat = calc(u.MPa, # Brass at the seat line, from the press fit (FE).
        lambda s: FIT_VM_SEAT*max(0.0, s.interference))
    vm_bore = calc(u.MPa, # Brass at the cone/bore junction (FE): not a
                          # functional surface, so it may yield locally.
        lambda s: FIT_VM_BORE*max(0.0, s.interference))
    vm_pocket = calc(u.MPa, # 6061 in the pocket wall (FE).
        lambda s: FIT_VM_POCKET*max(0.0, s.interference))
    land_flow = calc(u.MPa, # Face pressure that flattens a vertical-sided
                            # land: plane strain (it's a ring), 2/√3 x yield.
        lambda s: 2/sqrt(3)*BRASS_Ys)
    F_land = calc(u.N, # Bottomed, to flow the land flat. (The 6061 floor,
                       # under so narrow a land, holds ~2.6-3x its yield.)
        lambda s: s.land_flow*s.land.A)
    F_land_old = calc(u.N,
        lambda s: BRASS_Ys*s.land.A)
    land_enlargement = calc(u.none, # Land area after pressing at
                                    # F_insert_used, over before.
        lambda s: max(1.0, (s.F_insert_used - s.F_fit)/s.land_flow/s.land.A))
    F_insert = calc(u.N, # Press force to assemble it.
        lambda s: s.F_fit + s.F_land)
    F_insert_old = calc(u.N,
        lambda s: s.F_fit_old + s.F_land_old)
    F_tank_on_insert = calc(u.N, # Lifting it, if the land leaks: tank
                                 # pressure under its whole bottom face.
        lambda s: s.dP_tank * s.insert.A)
    retention = calc(u.N, # Grip beyond that.
        lambda s: s.F_fit - s.F_tank_on_insert)
    F_coin = calc(u.N, # Ball's axial load to coin the seat band: fully
                       # plastic (~3x yield) across it, normal to the cone.
        lambda s: 3*BRASS_Ys*s.coin_width * s.seat.p/SQRT2)
    P_coin = calc(u.bar, # Supply to coin the seat band.
        lambda s: s.P_supply(s.F_coin, spring=False))
    P_insert = calc(u.bar, # Supply to press the insert home and flow its land.
        lambda s: s.P_supply(s.F_insert, spring=False))

    def P_supply(self, F, spring=True):
        """ Supply that puts axial load `F` on the ball, tank empty: against
        the closed spring and breakaway friction (which grows with it).
        Friction here is as expected, not factored. """
        P = u.ATM
        for _ in range(8):
            P = u.ATM + (F + (self.F_spring_closed if spring else 0)
                       + self.or_shaft.friction("breakaway", 0.0)
                       + self.or_piston.friction("breakaway", P - u.ATM)
                       )/self.piston.A
        return P
    seat_pressure = calc(u.MPa, # Mean normal pressure on the coined band at
                                # the holding seat load. Coined at 3x yield.
        lambda s: max(0.0, s.holding.margin)*SQRT2 / (s.seat.p*s.coin_width))
    seat_load_ratio = calc(u.none, # Holding seat load over the coining load:
                                   # below 1, the band only reloads elastically.
        lambda s: max(0.0, s.holding.margin) / s.F_coin)

    # --- seals ---
    gap_shaft = calc(u.mm, # Largest radial gap: shaft pushed to one side.
        lambda s: max(0.0, Fit(hole=s.shaft_bore, shaft=s.shaft).clearance))
    gap_piston = calc(u.mm,
        lambda s: max(0.0, Fit(hole=s.piston, shaft=s.piston_shaft).clearance))
    or_shaft = calc(RodSeal, # Shaft through the housing: cavity to dry side.
        lambda s: s.gr_shaft.tweak(friction_level=s.friction_level).seal(
            RodSeal, "Shaft (N2O side)", s.shaft.D, DP=s.P_cavity - u.ATM,
            gap=s.gap_shaft),
        lambda s, seal: dict(gr_shaft=Groove.of(seal).tweak(
            friction_level=OringFriction.NOM)))
    or_piston = calc(PistonSeal,
        lambda s: s.gr_piston.tweak(friction_level=s.friction_level).seal(
            PistonSeal, "Piston", s.piston.D, DP=s.dP_pneumo,
            gap=s.gap_piston),
        lambda s, seal: dict(gr_piston=Groove.of(seal).tweak(
            friction_level=OringFriction.NOM)))

    def seals(self):
        return (self.or_shaft, self.or_piston)

    def F_fric(self, kind, shaft_DP, pneumo=True):
        """ Net `kind` friction, factored, with `shaft_DP` across the shaft
        seal and the pneumatics on (`pneumo`) or vented. """
        return self.friction_factor*(
            self.or_shaft.friction(kind, shaft_DP)
            + self.or_piston.friction(kind, self.dP_pneumo if pneumo else 0.0))


    # --- force balances (+ve margin = works) ---
    # Ice is broken at breakaway. The gas isn't counted on to hold it open, so
    # nor is the shaft-seal friction it causes: cavity pressure loads the shaft
    # seal (~0.1 of P*b*πD) far less than it pushes the shaft open (P*A).
    holding = calc(Balance, lambda s: Balance.of( # Margin: seat load.
        holding=(s.F_pneumo, s.F_tank_closed + s.F_spring_closed)))
    opening = calc(Balance, lambda s: Balance.of( # Pneumatics vented.
        start=(s.F_spring_closed + s.F_tank_closed,
            s.F_fric("breakaway", 0.0, pneumo=False)),
        moving=(s.F_spring_open,
            s.F_fric("running", 0.0, pneumo=False))))
    closing = calc(Balance, lambda s: Balance.of( # Against the tank.
        start=(s.F_pneumo,
            s.F_spring_open + s.F_tank_open
            + s.F_fric("breakaway", s.P_cavity - u.ATM)),
        moving=(s.F_pneumo,
            s.F_spring_closed + s.F_tank_seating
            + s.F_fric("running", s.P_cavity - u.ATM))))


    # --- requirements ---
    balances = ("holding", "opening", "closing")
    seat_load_min = u.N_(40) # Held closed, worst case: the seat's preload.
    opening_min = u.N_(80) # Margins beyond ice and friction, worst case.
    closing_min = u.N_(30) # With the outlets clear.
    closing_blocked_min = u.N_(0) # Anywhere down to iced outlets.
    flow_ratio_min = 2.0 # Curtain and outlets over the throat, so the throat
                         # stays the choke.
    spring_gap_min = u.mm_(0.25) # Spring to the shaft and the piston bore.
    seat_ratio_max = 0.8 # Service seat load over the coining load.

    def requirements(self):
        return super().requirements() | {
            corner("holding.margin"): (self.seat_load_min, None),
            corner("opening.margin"): (self.opening_min, None),
            corner("closing.margin"): (self.closing_blocked_min, None),
            corner(closing_clear): (self.closing_min, None),
            corner("curtain_ratio"): (self.flow_ratio_min, None),
            "outlet_ratio": (self.flow_ratio_min, None),
            "spring_inner_gap": (self.spring_gap_min, None),
            "spring_outer_gap": (self.spring_gap_min, None),
            corner("seat_load_ratio", "max"): (None, self.seat_ratio_max),
            corner("retention"): (0.0, None),
            corner("vm_seat", "max"): (None, BRASS_Ys),
            corner("vm_pocket", "max"): (None, ALY_Ys),
        }

@metric(u.N, "closing.margin (outlets clear)")
def closing_clear(s):
    """ Closing margin with the outlets at their largest (clear of ice). """
    D = s.outlet.D
    return s.tweak({"outlet.D": D.limits[1] if hasattr(D, "limits") else D}
                   ).closing.margin



def venting(vv, V=u.L_(11), m0=u.kg_(8), T0=u.degC_(5), Cd=0.65,
            t_end=u.minute_(30)):
    """
    Tank blowdown through the open valve: vapour choking in the seat bore,
    isothermal (optimistic: the boiling liquid really cools, so pressure
    falls). Needs CoolProp.
    """
    from CoolProp.CoolProp import PropsSI
    from scipy.integrate import solve_ivp

    N2O = np.vectorize(lambda *args: PropsSI(*args, "N2O"))
    A = vv.choke.A

    def mdot(P, rho):
        ratio = u.ATM / P
        if ratio >= 1.0:
            return 0.0
        if ratio <= CHOKE:
            term = GAMMA * (2/(GAMMA + 1))**((GAMMA + 1)/(GAMMA - 1))
        else:
            term = 2*GAMMA/(GAMMA - 1) * (ratio**(2/GAMMA)
                                          - ratio**((GAMMA + 1)/GAMMA))
        return Cd * A * sqrt(P * rho * term)

    def ode(t, y):
        m = max(10e-3, y[0])
        P = N2O("P", "T", T0, "D", m/V)
        rho = min(m/V, N2O("D", "T", T0, "Q", 1)) # vapour leaves
        return [-mdot(P, rho)]

    soln = solve_ivp(ode, t_span=(0, t_end), y0=[m0], max_step=10.0)
    P = N2O("P", "T", T0, "D", soln.y[0]/V)
    _, axes = plt.subplots(2, 1, figsize=(8, 7), tight_layout=True,
                           sharex=True)
    for ax in axes:
        style_ax(ax)
    axes[0].set_title(f"Venting ({u.L_.from_si(V):g} L tank, "
                      f"{m0:g} kg N2O, {u.degC_.from_si(T0):g}°C)")
    axes[0].plot(soln.t, soln.y[0])
    axes[0].set_ylabel("Mass [kg]")
    axes[1].plot(soln.t, u.bar_.from_si(P))
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Pressure [bar]")
    return soln, axes


def thick_walls(vv):
    inlet = ThickWall(
        mat=AL_6061,
        wall=Annulus(OD=u.mm_(25.4/4, tol=(-0.05, 0)), ID=u.mm_(3, tol=0.1)),
        Pi=corner("P_tank", "max")(vv),
    )
    print("inlet ", end="")
    inlet.extents("SF", printed=True)
    piston = ThickWall(
        mat=AL_6061,
        wall=Annulus(ID=vv.piston.D, th=u.mm_(2.5, tol=0.1)),
        Pi=corner("P_insert", "max")(vv),
    )
    print("piston housing (during assembly) ", end="")
    piston.extents("SF", printed=True)





def opts_oring():
    return dict(material="FKM", hardness=u.shoreA_(75, tol=5), lubricated=True)

def conditions():
    return dict(P_tank=u.bar_(75, env=(0.01, 75)),
                P_pneumo=u.bar_(10, env=(10, 11)),
                gap=u.mm_(0.05))

def build(resizing=False):
    mm = u.mm_
    if resizing:
        orings = dict(
            gr_shaft=AutoGroove(sizes=FINER_METRIC,
                    **opts_oring()),
            gr_piston=AutoGroove(sizes=FINER_METRIC,
                    **opts_oring()),
        )
    else:
        orings = dict(
            gr_shaft=Groove(oring=finer("mor7x1.5"),
                    root=mm(9.67, tol=0.05), Lz=mm(2.2, tol=0.1),
                    **opts_oring()),
            gr_piston=Groove(oring=finer("mor28x1.5"),
                    root=mm(28.48, tol=0.05), Lz=mm(2.0, tol=0.1),
                    **opts_oring()),
        )
    vv = VentValve(**conditions(),
        ball=Circle(D=mm(5, tol=0.0025)),
        choke=Circle(D=mm(3, tol=(0.0, 0.2))),
        outlet=Circle(D=mm(3, env=(0.1, 3.0))), outlets=2, # ice maybe blocking.
        shaft=Circle(D=mm(7.3, iso286="f7")),
        shaft_bore=Circle(D=mm(7.3, iso286="H8")),
        piston=Circle(D=mm(31.0, iso286="H8")),
        piston_shaft=Circle(D=mm(31.0, iso286="f7")),
        spring=Spring(wire=SPRING_WIRE["hard drawn"], d=mm(2.5, tol=0.0203),
                      D=mm(13, tol=0.6096), n=5.14, L_free=mm(24.2, tol=1.1435),
                      L_long=mm(20.3, tol=0.2), L_short=mm(19.3, tol=0.2)),
        pocket=Circle(D=mm(6.5, iso286="H6", centred=True)),
        insert=Annulus(OD=mm(6.5, iso286="n6", centred=True),
                       ID=mm(2.0, tol=0.05)),
        insert_L=mm(2.5, tol=0.1),
        land=Annulus(ID=mm(4.0, tol=0.05),
                     th=mm(0.25, tol=0.05)),
        coin_width=mm(0.15, tol=0),
        mu_press=u.none_(0.25, tol=0.075, k=2),
        F_insert_used=float("nan"), # set after.
        **orings,
    )
    vv = vv.solve("coin_width", "P_coin", u.bar_(18))
    vv = vv.tweak(dict(F_insert_used=corner("F_insert", "max")(vv)))
    return vv





def tol_spring():
    class Installation(System):
        land_shaft: u.mm
        shaft_piston: u.mm
        land_shoulder: u.mm

        net = calc(u.mm, lambda s:
            s.land_shaft + s.shaft_piston - s.land_shoulder)

    class Opened(System):
        land_groove: u.mm
        land_shoulder: u.mm
        shoulder_top: u.mm
        top_piston: u.mm

        net = calc(u.mm, lambda s:
            s.land_shoulder + s.shoulder_top - s.top_piston
            - s.land_groove
        )

    class Closed(System):
        land_groove: u.mm
        land_crush: u.mm
        crush_coin: u.mm
        coin_ball: u.mm
        ball_dimple: u.mm
        dimple_shaft: u.mm
        shaft_piston: u.mm

        net = calc(u.mm, lambda s:
            s.land_crush + s.crush_coin + s.coin_ball + s.ball_dimple
                + s.dimple_shaft + s.shaft_piston
            - s.land_groove
        )

    mm = u.mm_
    installation = Installation(
        land_shaft=mm(3.9, tol=(0, 0.05)),
        shaft_piston=mm(26.829, tol=(0, 0.05)),
        land_shoulder=mm(30.629, tol=(-0.05, 0)),
    )
    opened = Opened(
        land_groove=mm(13.6, tol=0.05),
        land_shoulder=mm(24.629, tol=0.05),
        shoulder_top=mm(14.271, tol=0.05),
        top_piston=mm(5, tol=0.05),
    )
    min_crush = corner("net", "min", limits=True)(installation)
    max_crush = corner("net", "max", limits=True)(installation)
    closed = Closed(
        land_groove=mm(13.6, tol=0.05),
        land_crush=mm(min_crush, tol=(0, max_crush - min_crush)),
        crush_coin=mm(3.9, tol=(0, 0.05)),
        coin_ball=mm(3.536, tol=0.05),
        ball_dimple=mm(-5, tol=0),
        dimple_shaft=mm(3.656, tol=0.05),
        shaft_piston=mm(26.829, tol=(0, 0.05)),
    )

    mn = lambda s: show(corner("net", "min", limits=True)(s), u.mm)
    mx = lambda s: show(corner("net", "max", limits=True)(s), u.mm)
    print(f"installation min: {mn(installation)}")
    print(f"installation max: {mx(installation)}")
    print(f"closed min: {mn(closed)}")
    print(f"closed max: {mx(closed)}")
    print(f"opened min: {mn(opened)}")
    print(f"opened max: {mx(opened)}")




def main():
    vv = build(resizing=False)
    vv.report()
    for seal in vv.seals():
        seal.outline(succinct=True)
    vv.verify().report()
    print("\n--- thick walls ---")
    thick_walls(vv)
    print("\n--- balances (nominal) ---")
    for name in vv.balances:
        print(f"{name}: {vv.display(name + '.cases')}")
    print("\n--- service ---")
    for name in ("F_pneumo", "P_cavity", "seat_pressure"):
        vv.extents(name, printed=True)
    print("\n--- seat insert ---")
    for name in ("interference", "F_fit", "F_fit_old", "F_tank_on_insert",
                 "vm_seat", "vm_bore", "vm_pocket"):
        vv.extents(name, printed=True)
    print("\n--- seat landing ---")
    for name in ("F_land", "F_land_old", "F_insert", "F_insert_old",
                 "F_insert_used", "land_enlargement"):
        vv.extents(name, printed=True)
    print("\n--- coining with the piston, tank empty, no spring ---")
    for name in ("F_coin", "P_coin", "P_insert"):
        vv.extents(name, printed=True)
    print("\n--- insertion stress ---")
    A = corner("A", "min")\
        (Annulus(ID=u.mm_(5, tol=0.05), OD=u.mm_(6.372, tol=0.05)))
    F = corner("F_insert", "max")(vv)
    print("contact:", show(A, u.mm2))
    print("force:", show(F, u.N))
    print("stress:", show(F/A, u.MPa))
    print("\n--- removal stress ---")
    A = corner("A", "min")\
        (Annulus(ID=vv.insert.ID, OD=vv.choke.D))
    F = corner("F_fit", "max")(vv)
    print("contact:", show(A, u.mm2))
    print("force:", show(F, u.N))
    print("stress:", show(F/A, u.MPa))



if __name__ == "__main__":
    main()
    plt.show()
