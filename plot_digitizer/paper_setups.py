"""This file holds setup data from the papers.

For every paper, the following setup data is stored:
- frequency_hz: the loading frequency
- fibre_material
- ply_angles_deg: the angle between the load and the fibres of every ply, in stacking order
- volume_to_surface_mm: the volume of the gauge section divided by its lateral surface, w·t / (2·(w + t)) for the width w
  and thickness t
- stress_unit: the unit of the stress levels in the figure, "% UTS" or "MPa" (σ_max).
- uts: the UTS in MPa. A stress level in MPa is divided by it; a stress level in % UTS is divided by 100 and does not need
  it. The glass papers Najd2022 and Dolbachin2025 state no UTS; theirs is the middle of a range estimated by our
  supervisor.
- failure_stress_levels: the stress levels, in stress_unit, of the curves that end in failure. They have no plateau.
A value is None where the paper does not state it.
"""
from __future__ import annotations

PAPERS: dict[str, dict] = {
    # Montesano use a triaxial 0/±60 braid of T650/35-6K carbon in polyimide. The 60° and 10 layers were looked up by
    # Aravind. The specimens are 25 mm wide and 3 mm thick, with an average UTS of 393 MPa.
    "montesano2013_fig6": {"frequency_hz": 10.0, "fibre_material": "carbon",
                           "ply_angles_deg": [0.0, 60.0, -60.0] * 10,
                           "volume_to_surface_mm": 25.0 * 3.0 / (2 * (25.0 + 3.0)),
                           "stress_unit": "% UTS", "uts": 393.0, "failure_stress_levels": [85.0]},
    # Huang 2019: unidirectional, with a UTS of 1487.8 ± 53.2 MPa.
    "huang2019_fig10": {"frequency_hz": 5.0, "fibre_material": "carbon",
                        "ply_angles_deg": [0.0] * 8,
                        "volume_to_surface_mm": 15.0 * 1.04 / (2 * (15.0 + 1.04)),
                        "stress_unit": "% UTS", "uts": 1487.8, "failure_stress_levels": [90.0]},
    # Huang 2020 Fig 7: 16 plies of 0.128 mm, with a UTS of 147.9 ± 5.9 MPa.
    "huang2020_fig7": {"frequency_hz": 5.0, "fibre_material": "carbon",
                       "ply_angles_deg": [45.0, -45.0] * 8,
                       "volume_to_surface_mm": 25.0 * 2.048 / (2 * (25.0 + 2.048)),
                       "stress_unit": "% UTS", "uts": 147.9, "failure_stress_levels": [85.0]},
    # Huang 2020 Fig 8: this is a second test of the specimens of Fig. 7 at 65 to 80 % UTS, with the same setup.
    # At this point, the specimen is work-hardened, thus the initial overshoot of the temperature plateau is not observed.
    # Highly interesting as a hold out test of overfitting to the Fig 7 table entries.
    "huang2020_fig8": {"frequency_hz": 5.0, "fibre_material": "carbon",
                       "ply_angles_deg": [45.0, -45.0] * 8,
                       "volume_to_surface_mm": 25.0 * 2.048 / (2 * (25.0 + 2.048)),
                       "stress_unit": "% UTS", "uts": 147.9, "failure_stress_levels": []},
    # Jia2023 Fig. 14: quasi-isotropic, with UTS of 607 ± 22 MPa.
    "jia2023_fig14": {"frequency_hz": 5.0, "fibre_material": "carbon",
                      "ply_angles_deg": [0.0, 45.0, 90.0, -45.0, -45.0, 90.0, 45.0, 0.0],
                      "volume_to_surface_mm": 25.0 * 1.009 / (2 * (25.0 + 1.009)),
                      "stress_unit": "% UTS", "uts": 607.0, "failure_stress_levels": []},
    # Jia 2023 Fig. 15: cross-ply [(0/90)2/0/(90/0)2], with UTS of 1329 ± 25 MPa.
    "jia2023_fig15": {"frequency_hz": 5.0, "fibre_material": "carbon",
                      "ply_angles_deg": [0.0, 90.0, 0.0, 90.0, 0.0, 90.0, 0.0, 90.0, 0.0],
                      "volume_to_surface_mm": 25.0 * 1.204 / (2 * (25.0 + 1.204)),
                      "stress_unit": "% UTS", "uts": 1329.0, "failure_stress_levels": [70.0]},
    # Najd2022 and Dolbachin2025 both test the same 2/2 twill glass / polyester laminate of 22 plies, 5 mm thick. Every ply has
    # fibres along and across the load. Neither paper states a UTS. The middlepoint of Aravind's response is used.
    "najd2022_fig13": {"frequency_hz": 2.0, "fibre_material": "glass",
                       "ply_angles_deg": [0.0, 90.0] * 22,
                       "volume_to_surface_mm": 40.0 * 5.0 / (2 * (40.0 + 5.0)),
                       "stress_unit": "MPa", "uts": 250.0, "failure_stress_levels": [170.0]},
    "dolbachin2025_fig7": {"frequency_hz": 5.0, "fibre_material": "glass",
                           "ply_angles_deg": [0.0, 90.0] * 22,
                           "volume_to_surface_mm": 50.0 * 5.0 / (2 * (50.0 + 5.0)),
                           "stress_unit": "MPa", "uts": 300.0, "failure_stress_levels": []},
    # Zhang2026 tests TZ700S/7091 carbon laminates in two layups, [±45]6s and [-30/60]6s. The thickness is 4.0 mm,
    # the gauge section is 16 mm wide.
    "zhang2026_fig_a2_a": {"frequency_hz": 10.0, "fibre_material": "carbon",
                           "ply_angles_deg": [45.0, -45.0] * 6 + [-45.0, 45.0] * 6,
                           "volume_to_surface_mm": 16.0 * 4.0 / (2 * (16.0 + 4.0)),
                           "stress_unit": "% UTS", "uts": 259.74, "failure_stress_levels": [45.0, 50.0]},
    "zhang2026_fig_a2_b": {"frequency_hz": 10.0, "fibre_material": "carbon",
                           "ply_angles_deg": [-30.0, 60.0] * 6 + [60.0, -30.0] * 6,
                           "volume_to_surface_mm": 16.0 * 4.0 / (2 * (16.0 + 4.0)),
                           "stress_unit": "% UTS", "uts": 287.54, "failure_stress_levels": [45.0, 50.0]},
    # Han2025: E-glass/YPX-3300 laminates [0₂/45₂/90/-45₂/0]s, 25 mm wide and 2 mm thick, with UTS of 505 MPa, at R = 0.1.
    # Most tests run at 5 Hz, however some run at a constant loading rate f · σ_max = 80 kN/s. This means that the
    # frequency changes inverse to load. Only 3.44 Hz at 242 MPa is stated. At a constant loading rate this gives 2.85 Hz
    # at 292 MPa and 2.43 Hz at 343 MPa.
    "han2025_fig6a": {"frequency_hz": 5.0, "fibre_material": "glass",
                      "ply_angles_deg": [0.0, 0.0, 45.0, 45.0, 90.0, -45.0, -45.0, 0.0,
                                         0.0, -45.0, -45.0, 90.0, 45.0, 45.0, 0.0, 0.0],
                      "volume_to_surface_mm": 25.0 * 2.0 / (2 * (25.0 + 2.0)),
                      "stress_unit": "MPa", "uts": 505.0, "failure_stress_levels": [404.0]},
}


def curve_id(paper_name: str, curve_name: str) -> str:
    """Returns a unique ID for each curve. It is built from the stress level in the stress unit used in the
    paper, with a "#N" suffix if the number of specimen at the same stress level is larger than 1. Examples
    "jia2023_fig14@87.5" or "han2025_fig6a@343#2"."""
    return f"{paper_name}@{curve_name}"


def curve_setup(paper_name: str, stress_level: str) -> dict:
    """Loads the setup data of the curve at the stress level of the paper."""
    setup = dict(PAPERS[paper_name])
    if paper_name == "han2025_fig6a" and stress_level in ("242#2", "292#3", "343#3"):
        setup["frequency_hz"] = 3.44 * 242.0 / float(stress_level.partition("#")[0])
    return setup
