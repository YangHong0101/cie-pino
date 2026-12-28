"""Evaluate the closed-form quantities of Sections 3.2 and 3.5 for the baseline design."""

import numpy as np
from _path import ROOT  # noqa: F401

from ciepino.fatigue import FatigueParameters
from ciepino.mechanics import critical_load, interface_doublet
from ciepino.rodstring import hybrid
from ciepino.trajectory import DLS


def main():
    string = hybrid()
    c, s = string.segments
    kappa, alpha, rho = 6.2 * DLS, np.deg2rad(38.0), string.fluid_density
    rc = (string.tubing_id - s.diameter) / 2.0
    qe, ell, chi = s.buoyant_weight(rho), string.ell()[0], string.chi()[0]
    fcr = critical_load(s.EI, kappa, rc, qe, alpha)
    group = (1.0 - 1.0 / chi) * kappa * ell**2 / rc
    rows = [
        ("E_c I_c (N m^2)", c.EI), ("E_s I_s (N m^2)", s.EI), ("chi", chi),
        ("F_cr, curved hole (kN)", fcr / 1e3),
        ("F_cr, straight hole (kN)", critical_load(s.EI, 0.0, rc, qe, alpha) / 1e3),
        ("ell_J (m)", ell), ("Pi_J", group), ("Xi_max at 4.69 kN", group * 4690.0 / fcr),
        ("interface doublet (N m)", interface_doublet(c.EI, s.EI, kappa)),
        ("bending stress ratio (d_s/d_c)^3", (s.diameter / c.diameter) ** 3),
        ("surface strain ratio chi d_c/d_s", chi * c.diameter / s.diameter),
        ("K_c, steel", FatigueParameters().kc_steel),
        ("three-year design life (1e6 cycles)", 4.5 * 60 * 24 * 365.25 * 3 / 1e6),
    ]
    rows.append(("chi, 16.0 mm CFRP", hybrid(d_cfrp=0.016).chi()[0]))
    step = hybrid(transition=(30.0, 0.0222)).chi()
    rows += [("chi, graded step 1", step[0]), ("chi, graded step 2", step[1])]
    for name, value in rows:
        print(f"{name:<40s}{value:12.4g}")


if __name__ == "__main__":
    main()
