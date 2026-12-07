"""What is known about the test of every paper from its text, entered by hand. This is the only place where it is stored:
the digitizer reads the frequency and the stress unit from here, the dataset reads everything at load time.
extracted_curves.json holds only the extracted curves.

An entry is one paper, named after its PDF. Its curves are one plot: they are held out, interpolated and evaluated
together.

For every entry:
- setup: the test setup of its curves, None where the paper does not state it. It is the input of the network.
  - frequency_hz: the loading frequency, which also converts a cycle axis to s
  - fibre_material
  - ply_angles_deg: the angle between the load and the fibres of every ply, in stacking order
  - volume_to_surface_mm: the volume of the gauge section divided by its lateral surface, w·t / (2·(w + t)) for the width w
    and thickness t
- stress_unit: the unit of the stress levels in the figure, "% UTS" or "MPa" (σ_max).
- uts: the UTS in MPa, None where the paper does not state it. A stress level in MPa is divided by it; a stress level in
  % UTS is divided by 100 and does not need it. The glass papers Najd2022 and Dolbachin2025 state no UTS, so the stress
  at which their step test failed stands in for it.
- curve_setups (only where the curves of a paper differ in their setup): the setup values that differ, by curve, keyed by
  its stress level as in extracted_curves.json, e.g. "343#3". They replace the values of setup for that curve.
"""
from __future__ import annotations

PAPERS: dict[str, dict] = {
    # A triaxial 0/±θ braid of T650/35-6K carbon in polyimide; θ is not stated. The specimens are 25 mm wide and 3 mm
    # thick, with an average UTS of 393 MPa. The paper itself states neither; both are from its reference [24], Montesano
    # et al. 2011, the characterization of the same material.
    "Montesano2013_CS": {"setup": {"frequency_hz": 10.0, "fibre_material": "carbon", "ply_angles_deg": None,
                                   "volume_to_surface_mm": 25.0 * 3.0 / (2 * (25.0 + 3.0))},
                         "stress_unit": "% UTS", "uts": 393.0},
    # Unidirectional, with a UTS of 1487.8 ± 53.2 MPa.
    "Huang2019_IJF": {"setup": {"frequency_hz": 5.0, "fibre_material": "carbon", "ply_angles_deg": [0.0] * 8,
                                "volume_to_surface_mm": 15.0 * 1.04 / (2 * (15.0 + 1.04))},
                      "stress_unit": "% UTS", "uts": 1487.8},
    # 16 plies of 0.128 mm, with a UTS of 147.9 ± 5.9 MPa.
    "Huang2020_EFM": {"setup": {"frequency_hz": 5.0, "fibre_material": "carbon", "ply_angles_deg": [45.0, -45.0] * 8,
                                "volume_to_surface_mm": 25.0 * 2.048 / (2 * (25.0 + 2.048))},
                      "stress_unit": "% UTS", "uts": 147.9},
    # Quasi-isotropic, with a UTS of 607 ± 22 MPa.
    "Jia2023": {"setup": {"frequency_hz": 5.0, "fibre_material": "carbon",
                          "ply_angles_deg": [0.0, 45.0, 90.0, -45.0, -45.0, 90.0, 45.0, 0.0],
                          "volume_to_surface_mm": 25.0 * 1.009 / (2 * (25.0 + 1.009))},
                "stress_unit": "% UTS", "uts": 607.0},
    # Najd2022 and Dolbachin2025 test the same 2/2 twill glass / polyester laminate of 22 plies, 5 mm thick. Every ply has
    # fibres along and across the load. Najd's specimens failed in block 13 (170 MPa), Dolbachin's in block 11 at 2063 N
    # (248 MPa). The two failure stresses are not comparable: Najd loads in tension, Dolbachin in four-point bending, and its
    # 248 MPa is the outer fibre stress F L / (b h²). Both are step-test failures after fatigue, not static strengths, so they
    # are probably below the static UTS (not verified).
    "Najd2022": {"setup": {"frequency_hz": 2.0, "fibre_material": "glass", "ply_angles_deg": [0.0, 90.0] * 22,
                           "volume_to_surface_mm": 40.0 * 5.0 / (2 * (40.0 + 5.0))},
                 "stress_unit": "MPa", "uts": 170.0},
    "Dolbachin2025": {"setup": {"frequency_hz": 5.0, "fibre_material": "glass", "ply_angles_deg": [0.0, 90.0] * 22,
                                "volume_to_surface_mm": 50.0 * 5.0 / (2 * (50.0 + 5.0))},
                      "stress_unit": "MPa", "uts": 248.0},
    # Zhang2026 tests TZ700S/7091 carbon laminates of 0.15 mm plies in two layups, [±45]6s and [-30/60]6s (Fig. 5 and the
    # captions of Fig. 6 and A.2; the text writes them without the s). 24 plies of 0.15 mm are 3.6 mm, the paper states a
    # nominal thickness of 4.0 mm, which is used. The gauge section is 16 mm wide. Fig. 5 labels the plies of the second
    # layup 30° and -60°, the mirror image of -30/60; the text and the captions are followed. Fig. A.2 tests both layups at
    # the same stress levels: the [±45]6s curves are "20" to "50", the [-30/60]6s curves the second specimen, "20#2" to
    # "50#2". Their UTS differ, 259.74 MPa for [±45]6s and 287.54 MPa for [-30/60]6s; the stress levels are in % UTS, so
    # it is not needed and only the first is given.
    "Zhang2026_MRT": {"setup": {"frequency_hz": 10.0, "fibre_material": "carbon",
                                "ply_angles_deg": [45.0, -45.0] * 6 + [-45.0, 45.0] * 6,
                                "volume_to_surface_mm": 16.0 * 4.0 / (2 * (16.0 + 4.0))},
                      "stress_unit": "% UTS", "uts": 259.74,
                      "curve_setups": {stress_level: {"ply_angles_deg": [-30.0, 60.0] * 6 + [60.0, -30.0] * 6}
                                       for stress_level in ("20#2", "30#2", "45#2", "50#2")}},
    # Han2025 tests E-glass/YPX-3300 laminates [0₂/45₂/90/-45₂/0]s, 25 mm wide and 2 mm thick, with a UTS of 505 MPa, at
    # R = 0.1. Most tests run at 5 Hz. The dashed curves of Fig. 6(a), the last specimen of their stress level, run at a
    # constant loading rate of 80 kN/s, so the frequency falls as the load grows. Only 3.44 Hz at 242 MPa is stated
    # (caption of Fig. 7); at a constant loading rate f · σ_max is constant, which gives 2.85 Hz at 292 MPa and 2.43 Hz at
    # 343 MPa. They agree with the stated range of 2.10 to 3.44 Hz (Fig. 5) and 2.45 Hz (text).
    "Han_2025": {"setup": {"frequency_hz": 5.0, "fibre_material": "glass",
                           "ply_angles_deg": [0.0, 0.0, 45.0, 45.0, 90.0, -45.0, -45.0, 0.0,
                                              0.0, -45.0, -45.0, 90.0, 45.0, 45.0, 0.0, 0.0],
                           "volume_to_surface_mm": 25.0 * 2.0 / (2 * (25.0 + 2.0))},
                 "stress_unit": "MPa", "uts": 505.0,
                 "curve_setups": {"242#2": {"frequency_hz": 3.44}, "292#3": {"frequency_hz": 3.44 * 242.0 / 292.0},
                                  "343#3": {"frequency_hz": 3.44 * 242.0 / 343.0}}},
}

# The curves that end in failure, by paper, at their stress levels in stress_unit. They have no plateau, thus are left
# out.
FAILURE_CURVES = {"Montesano2013_CS": [85.0], "Huang2019_IJF": [90.0], "Huang2020_EFM": [85.0], "Najd2022": [170.0],
                  "Zhang2026_MRT": [45.0, 50.0], "Han_2025": [404.0]}


def curve_setup(paper_name: str, stress_level: str) -> dict:
    """The setup of the curve at the stress level (e.g. "343#3") of the paper: the setup of the paper, with the values of
    its curve_setups for this curve."""
    paper = PAPERS[paper_name]
    return {**paper["setup"], **paper.get("curve_setups", {}).get(stress_level, {})}
