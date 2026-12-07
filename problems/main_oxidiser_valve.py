"""
Normally-open pneumatically-closed main oxidiser valve, between the N2O tank
and the injector: a sleeve sliding over a static egg-shaped plug.

  closed: the sleeve's mouth is over the egg, sealed by the egg's O-ring.
  open  : the sleeve has slid downstream; flow passes around the egg and
          through the sleeve's bore.

  opens  : tank pressure on the sleeve
  closes : pneumatic pressure on the sleeve's piston (downstream face)
  resists: o-ring friction

Seals: the seat (on the egg, into the sleeve's mouth), the upstream and
downstream rod seals (in the housing, on the sleeve's ODs), and the piston seal.
Between the upstream seal and the piston is a vented chamber.

Closed, tank pressure pushes the sleeve open over the annulus between the
upstream and seat seals. Open, flow pressure also pushes back on the sleeve's
downstream end (taken as tank pressure: conservative), leaving the annulus
between the two rod seals. Pressures are absolute, and forces use their
difference to atmosphere (the vented chamber, and the bore when closed). It
only closes with the tank empty. Travel (kinematics) isn't modelled.
"""

import matplotlib.pyplot as plt
import numpy as np

# Hack-in the utility module.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utility"))

import spec as u
from oring import *
from system import *
from geometry import Circle
from balance import Balance


class MainOxidiserValve(System):
    # --- conditions (absolute) ---
    P_tank: u.bar # While opening (it only closes with the tank empty).
    P_pneumo: u.bar # Pneumatic supply.
    gap: u.mm # Largest radial extrusion gap at each seal.

    # --- geometry ---
    bore: Circle # Sleeve bore: the flow path.
    seat: Circle # Sleeve mouth, where the egg's seal slides in.
    sleeve_us: Circle # Sleeve OD through the upstream seal.
    sleeve_ds: Circle # Sleeve OD through the downstream seal.
    piston: Circle # Pneumatic piston bore.

    # --- seals ---
    # Each slot is a Groove (sized by hand) or an AutoGroove (sized for its
    # diameter whenever that changes). The seals add their sliding diameter,
    # the pressure each sees, and the extrusion gap.
    gr_seat: Groove | AutoGroove # On the egg.
    gr_us: Groove | AutoGroove # In the housing.
    gr_ds: Groove | AutoGroove # In the housing.
    gr_piston: Groove | AutoGroove # On the sleeve's piston.

    or_seat = calc(PistonSeal, # Tank to the (closed) bore.
        lambda s: s.gr_seat.seal(PistonSeal, "Seat (egg)", s.seat.D,
                                 DP=s.Pg_tank, gap=s.gap),
        lambda s, seal: dict(gr_seat=Groove.of(seal)))
    or_us = calc(RodSeal, # Tank to the vented chamber.
        lambda s: s.gr_us.seal(RodSeal, "Upstream", s.sleeve_us.D,
                               DP=s.Pg_tank, gap=s.gap),
        lambda s, seal: dict(gr_us=Groove.of(seal)))
    or_ds = calc(RodSeal, # Pneumatics to the bore (at tank pressure open).
        lambda s: s.gr_ds.seal(RodSeal, "Downstream", s.sleeve_ds.D,
                               DP=max(s.Pg_tank, s.Pg_pneumo), gap=s.gap),
        lambda s, seal: dict(gr_ds=Groove.of(seal)))
    or_piston = calc(PistonSeal, # Pneumatics to the vented chamber.
        lambda s: s.gr_piston.seal(PistonSeal, "Piston", s.piston.D,
                                   DP=s.Pg_pneumo, gap=s.gap),
        lambda s, seal: dict(gr_piston=Groove.of(seal)))

    def seals(self):
        return (self.or_seat, self.or_us, self.or_ds, self.or_piston)

    def F_fric(self, kind, seat=None, us=0.0, ds=0.0, piston=0.0):
        """ Net `kind` friction with these pressure differences across the
        seals (`seat` None: the seat seal isn't engaged). """
        F = (self.or_us.friction(kind, us) + self.or_ds.friction(kind, ds)
             + self.or_piston.friction(kind, piston))
        return F if seat is None else F + self.or_seat.friction(kind, seat)
    F_fric_breakaway = calc(u.N,
        lambda s: s.F_fric("breakaway", seat=s.Pg_tank, us=s.Pg_tank, ds=0.0,
                           piston=s.Pg_pneumo))

    # --- walls ---
    # (Rounded to the pm, so round dimensions meet round limits.)
    wall_us = calc(u.mm, # Sleeve wall at the seat. Sets seat.D.
        lambda s: round((s.sleeve_us.D - s.seat.D)/2, 12),
        lambda s, w: {"seat.D": s.sleeve_us.D - 2*w})
    wall_ds = calc(u.mm, # Sleeve wall at the downstream seal.
        lambda s: round((s.sleeve_ds.D - s.bore.D)/2, 12))
    counterbore = calc(u.mm, # Seat outside the bore, radially.
        lambda s: round((s.seat.D - s.bore.D)/2, 12))
    piston_land = calc(u.mm, # Piston's groove root outside the upstream OD.
        lambda s: (s.or_piston.gland_root - s.sleeve_us.D)/2)

    # --- gauge pressures ---
    Pg_tank = calc(u.bar, lambda s: s.P_tank - u.ATM)
    Pg_pneumo = calc(u.bar, lambda s: s.P_pneumo - u.ATM)

    # --- areas ---
    A_closed = calc(u.mm2, # Tank pushes open, closed.
        lambda s: s.sleeve_us.A - s.seat.A)
    A_open = calc(u.mm2, # Tank pushes open, open (bore at tank pressure).
        lambda s: s.sleeve_us.A - s.sleeve_ds.A)
    A_pneumo = calc(u.mm2,
        lambda s: s.piston.A - s.sleeve_ds.A)

    # --- forces (+ve opens) ---
    F_tank_closed = calc(u.N,
        lambda s: s.Pg_tank * s.A_closed)
    F_tank_open = calc(u.N,
        lambda s: s.Pg_tank * s.A_open)
    F_pneumo = calc(u.N, # Closes.
        lambda s: s.Pg_pneumo * s.A_pneumo)

    # --- force balances (+ve margin = works) ---
    holding = calc(Balance, lambda s: Balance.of( # Closed, filling.
        holding=(s.F_pneumo, s.F_tank_closed)))
    opening = calc(Balance, lambda s: Balance.of( # Pneumatics vented.
        # Breakaway closed, the seat sealing.
        start=(s.F_tank_closed,
            s.F_fric("breakaway", seat=s.Pg_tank, us=s.Pg_tank)),
        # Past the seat, the bore at tank pressure.
        moving=(s.F_tank_open,
            s.F_fric("running", us=s.Pg_tank, ds=s.Pg_tank))))
    closing = calc(Balance, lambda s: Balance.of( # Tank empty.
        start=(s.F_pneumo,
            s.F_fric("breakaway", ds=s.Pg_pneumo, piston=s.Pg_pneumo)),
        # Onto the seat.
        moving=(s.F_pneumo,
            s.F_fric("running", seat=0.0, ds=s.Pg_pneumo,
                       piston=s.Pg_pneumo))))


    # --- requirements ---
    balances = ("holding", "opening", "closing")
    land_min = u.mm_(1.0) # Piston's groove root outside the upstream OD.

    def requirements(self):
        return super().requirements() | {
            corner("holding.margin"): (0.0, None),
            corner("opening.margin"): (0.0, None),
            corner("closing.margin"): (0.0, None),
            "counterbore": (0.0, None),
            "piston_land": (self.land_min, None),
        }



def opts_oring():
    return dict(material="FKM", hardness=u.shoreA_(75, tol=5), lubricated=True)

def conditions():
    return dict(P_tank=u.bar_(55, env=(40, 75)),
                P_pneumo=u.bar_(20, env=(18,22)),
                gap=u.mm_(0.04))

def build():
    mm = u.mm_
    return MainOxidiserValve(**conditions(),
        bore=Circle(D=mm(20.72, iso286="H8")),
        seat=Circle(D=mm(20.72, iso286="H8")),
        sleeve_us=Circle(D=mm(28.625, iso286="f7")),
        sleeve_ds=Circle(D=mm(23.8, iso286="f7")),
        piston=Circle(D=mm(50.11, iso286="H8")),
        gr_seat=Groove(oring=finer("BS017"), **opts_oring(),
                root=mm(18.0, iso286="H9"), Lz=mm(2.65, tol=0.1)),
        gr_us=Groove(oring=finer("BS024"), **opts_oring(),
                root=mm(31.425, iso286="H9"), Lz=mm(2.0, tol=0.1)),
        gr_ds=Groove(oring=finer("BS021"), **opts_oring(),
                root=mm(26.65, iso286="H9"), Lz=mm(2.0, tol=0.1)),
        gr_piston=Groove(oring=finer("BS132"), **opts_oring(),
                root=mm(45.75, iso286="H9"), Lz=mm(2.65, tol=0.1)),
    )




def oring_radial_excesses():
    class Check(System):
        oring_CS: u.mm
        gland_ID: u.mm
        gland_OD: u.mm
        gland_th = calc(u.mm, lambda s: (s.gland_OD - s.gland_ID)/2)
        excess = calc(u.mm, lambda s: s.oring_CS - s.gland_th)
    mm = u.mm_

    print("mol ", end="")
    Check(
        oring_CS=finer("MOR28x2").CS,
        gland_ID=mm(28.575, iso286="f7"),
        gland_OD=mm(31.5, tol=0.025),
    ).extents("excess", printed=True, limits=True)

    print("seat ", end="")
    Check(
        oring_CS=finer("BS017").CS,
        gland_ID=mm(18, tol=0.025),
        gland_OD=mm(20.72, iso286="H8"),
    ).extents("excess", printed=True, limits=True)

    print("sleeve ", end="")
    Check(
        oring_CS=finer("BS132").CS,
        gland_ID=mm(45.75, tol=0.025),
        gland_OD=mm(50.11, iso286="H8"),
    ).extents("excess", printed=True, limits=True)

    print("upstream ", end="")
    Check(
        oring_CS=finer("BS024").CS,
        gland_ID=mm(28.625, iso286="f7"),
        gland_OD=mm(31.425, tol=0.025),
    ).extents("excess", printed=True, limits=True)

    print("downstream ", end="")
    Check(
        oring_CS=finer("BS021").CS,
        gland_ID=mm(23.8, iso286="f7"),
        gland_OD=mm(26.65, tol=0.025),
    ).extents("excess", printed=True, limits=True)




def main():
    mov = build()
    mov.report()
    for seal in mov.seals():
        seal.outline(succinct=True)
    mov.verify().report()
    for name in mov.balances:
        print(f"{name}: {mov.display(name + '.cases')}")


if __name__ == "__main__":
    main()
    plt.show()
