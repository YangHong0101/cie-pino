"""Materials, rod sections, and piecewise-constant string properties."""

from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass(frozen=True)
class Material:
    name: str
    modulus: float
    density: float


CFRP = Material("cfrp", 128e9, 1580.0)
STEEL = Material("steel", 206e9, 7850.0)


@dataclass(frozen=True)
class Segment:
    """Uniform rod segment ending at measured depth ``bottom``."""

    material: Material
    diameter: float
    bottom: float

    @property
    def area(self):
        return np.pi * self.diameter**2 / 4.0

    @property
    def EI(self):
        return self.material.modulus * np.pi * self.diameter**4 / 64.0

    @property
    def EA(self):
        return self.material.modulus * self.area

    @property
    def rhoA(self):
        return self.material.density * self.area

    def buoyant_weight(self, fluid_density):
        return (self.material.density - fluid_density) * self.area * G


@dataclass(frozen=True)
class RodString:
    """Segments ordered from the polished rod to the pump.

    ``guides=(top, bottom, spacing, clearance)`` reduces the radial clearance at
    regularly spaced rod guides.
    """

    segments: tuple
    tubing_id: float = 0.062
    fluid_density: float = 960.0
    guides: tuple = None

    @property
    def length(self):
        return self.segments[-1].bottom

    @property
    def junctions(self):
        return np.array([seg.bottom for seg in self.segments[:-1]])

    def index(self, s, side="left"):
        """Segment index at depth ``s``; ``side`` selects the side at a junction."""
        i = np.searchsorted(self.junctions, s, side=side)
        return np.minimum(i, len(self.segments) - 1)

    def profile(self, name, s, side="left"):
        values = {
            "EI": [g.EI for g in self.segments],
            "EA": [g.EA for g in self.segments],
            "rhoA": [g.rhoA for g in self.segments],
            "area": [g.area for g in self.segments],
            "diameter": [g.diameter for g in self.segments],
            "qe": [g.buoyant_weight(self.fluid_density) for g in self.segments],
            "rc": [(self.tubing_id - g.diameter) / 2.0 for g in self.segments],
            "steel": [float(g.material.name == "steel") for g in self.segments],
        }[name]
        out = np.asarray(values)[self.index(s, side)]
        if name == "rc" and self.guides is not None:
            top, bottom, spacing, clearance = self.guides
            offset = np.abs((np.asarray(s) - top + 0.5 * spacing) % spacing - 0.5 * spacing)
            out = np.where((s >= top) & (s <= bottom) & (offset <= 0.26), clearance, out)
        return out

    def chi(self):
        """Stiffness ratio (below / above) at each junction, Eq. (2)."""
        ei = np.array([g.EI for g in self.segments])
        return ei[1:] / ei[:-1]

    def ell(self):
        """Characteristic length at each junction, Eq. (8)."""
        return np.array([(g.EI / g.buoyant_weight(self.fluid_density)) ** (1.0 / 3.0)
                         for g in self.segments[1:]])


def hybrid(depth=2150.0, junction=1720.0, d_cfrp=0.019, d_steel=0.0254, transition=None, **kw):
    """CFRP-over-steel string; ``transition=(length, diameter)`` inserts a steel step."""
    seg = [Segment(CFRP, d_cfrp, junction)]
    if transition is not None:
        seg.append(Segment(STEEL, transition[1], junction + transition[0]))
    seg.append(Segment(STEEL, d_steel, depth))
    return RodString(tuple(seg), **kw)
