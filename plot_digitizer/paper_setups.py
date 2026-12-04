"""What is known about the test of every paper from its text, entered by hand. This is the only place where it is stored:
the digitizer reads the frequency and the stress unit from here, the dataset reads everything at load time.
extracted_curves.json holds only the extracted curves.

For every paper:
- setup: the test setup, None where the paper does not state it. It is the input of the network.
  - frequency_hz: the loading frequency, which also converts a cycle axis to s
  - fibre_material
  - ply_angles_deg: the angle between the load and the fibres of every ply, in stacking order
  - volume_to_surface_mm: the volume of the gauge section divided by its lateral surface, w·t / (2·(w + t)) for the width w
    and thickness t
- stress_unit: the unit of the stress levels in the figure, "% UTS" or "MPa" (σ_max).
- uts: the UTS in stress_unit, which a stress level is divided by: 100 for % UTS. The glass papers state no UTS, so the
  stress at which their step test failed stands in for it.
"""
from __future__ import annotations

PAPERS: dict[str, dict] = {
    # A triaxial 0/±θ braid of T650/35-6K carbon in polyimide; θ is not stated. The specimens are 25 mm wide and 3 mm
    # thick, with an average UTS of 393 MPa.
    "Montesano2013_CS": {"setup": {"frequency_hz": 10.0, "fibre_material": "carbon", "ply_angles_deg": None,
                                   "volume_to_surface_mm": 25.0 * 3.0 / (2 * (25.0 + 3.0))},
                         "stress_unit": "% UTS", "uts": 100.0},
    "Huang2019_IJF": {"setup": {"frequency_hz": 5.0, "fibre_material": "carbon", "ply_angles_deg": [0.0] * 8,
                                "volume_to_surface_mm": 15.0 * 1.04 / (2 * (15.0 + 1.04))},
                      "stress_unit": "% UTS", "uts": 100.0},
    # 16 plies of 0.128 mm.
    "Huang2020_EFM": {"setup": {"frequency_hz": 5.0, "fibre_material": "carbon", "ply_angles_deg": [45.0, -45.0] * 8,
                                "volume_to_surface_mm": 25.0 * 2.048 / (2 * (25.0 + 2.048))},
                      "stress_unit": "% UTS", "uts": 100.0},
    "Jia2023": {"setup": {"frequency_hz": 5.0, "fibre_material": "carbon",
                          "ply_angles_deg": [0.0, 45.0, 90.0, -45.0, -45.0, 90.0, 45.0, 0.0],
                          "volume_to_surface_mm": 25.0 * 1.009 / (2 * (25.0 + 1.009))},
                "stress_unit": "% UTS", "uts": 100.0},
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
}

# The curves that end in failure, by paper, at their stress level in stress_unit. They have no plateau, so the dataset
# leaves them out. Jia2023 and Dolbachin2025 don't show a failing curve.
FAILURE_CURVES = {"Montesano2013_CS": 85.0, "Huang2019_IJF": 90.0, "Huang2020_EFM": 85.0, "Najd2022": 170.0}
