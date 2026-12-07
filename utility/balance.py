"""
Force balances, as `Balance`, of drive forces against oppose forces, one pair per
named case. `least_margin` is the tightest balance that a system requires, and
`balance_sigma` is its σ margin.

    class Valve(System):
        ...
        opens = calc(Balance, lambda s: Balance.of(
            start=(s.F_drive_start, s.seal.friction("breakaway")),
            driving=(s.F_driving, s.seal.friction("running", s.DP_high)),
        ))
        def requirements(self):
            return super().requirements() | {
                corner("opens.margin"): (0.0, None),
            }

    valve.opens.tightest    # "driving"
    least_margin(valve)     # the smallest margin past each requirement
    valve.optimise(balance_sigma, params, maximise=True)
"""

import math
import typing

import spec as u
from spec import show
from system import System, calc, metric, worst_sigma


__all__ = (
    "Balance",
    "least_margin",
    "balance_sigma",
)


### BALANCE #####################################################################

class _Cases(tuple):
    # ((name, drive, oppose), ...), shown as the balance it is.
    def __repr__(self):
        return " | ".join(f"{n}: {show(d, u.N, nosym=True)} > {show(o, u.N)}"
                          for n, d, o in self)

class Balance(System):
    """ Drive forces against oppose forces, one pair per named case. A positive
    margin means the drive wins. """
    cases: tuple # ((name, drive, oppose), ...) [N]

    def __post_init__(self):
        if not self.cases:
            raise ValueError("a Balance needs at least one case")
        if any(len(c) != 3 for c in self.cases):
            raise ValueError("each case is (name, drive, oppose)")
        cases = _Cases((str(n), float(d), float(o)) for n, d, o in self.cases)
        object.__setattr__(self, "cases", cases)

    @classmethod
    def of(cls, **cases):
        """ Returns a Balance of (drive, oppose) pairs, named by keyword. """
        return cls(cases=tuple((n, d, o) for n, (d, o) in cases.items()))

    margin = calc(u.N, # Of the tightest case.
        lambda s: min(d - o for _, d, o in s.cases))
    excess = calc(u.percent, # Drive over oppose, less 1, of the tightest case.
        lambda s: min((d/o - 1 if o > 0 else math.inf)
                      for _, d, o in s.cases))
    tightest = calc(None, # The name of the case with the least margin.
        lambda s: min(s.cases, key=lambda c: c[1] - c[2])[0])




### METRICS #####################################################################

@metric(u.N, "least margin")
def least_margin(s):
    """
    Returns the tightest of a system's balance requirements, as the smallest
    margin of a requirement's value past its lower bound, at its worst case. The
    requirements are those at or under each parameter declared as a Balance (an
    input, or an output made with `calc(Balance, ...)`). A system with a
    `balances` attribute gives these paths itself.
    """
    reqs = s.requirements().only(*_paths(s))
    margins = [m.measure(s) - lo for m, (lo, _) in reqs.items()
               if lo is not None]
    if not margins:
        raise ValueError(f"{type(s).__name__} requires no balance's lower "
                         "bound")
    return min(margins)


@metric(None, "balance σ margin")
def balance_sigma(s):
    """ Returns the smallest σ margin of a system's balance requirements (as
    `least_margin` finds them), at least 0 when they all pass. Only corners have
    a σ margin. """
    return worst_sigma.only(*_paths(s)).measure(s)


def _paths(s):
    # The paths of `s`'s balances (its `balances`, else those it declares).
    return getattr(s, "balances", None) or _balances(type(s))

def _balances(cls):
    # The names of `cls`'s parameters declared as a Balance.
    hints = typing.get_type_hints(cls)
    inputs = cls.inputs()
    def declared(name):
        if name in inputs:
            return hints.get(name)
        return getattr(getattr(cls, name, None), "unit", None)
    return tuple(n for n in cls.parameters()
                 if isinstance(t := declared(n), type)
                 and issubclass(t, Balance))
