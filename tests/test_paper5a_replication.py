"""Offline pytest verification suite for deep elephant step-selection diagnostics."""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from radial_projection import project_angular_residual  # noqa: E402


def _check_pdf_vector(pdf_path: Path) -> tuple[float, int]:
    try:
        import pymupdf as pdf
        with pdf.open(pdf_path) as d:
            assert len(d) == 1
            return float(d[0].rect.width), len(d[0].get_images())
    except ImportError:
        info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
        m = re.search(r"Page size:\s+([0-9.]+)\s+x\s+([0-9.]+)\s+pts", info)
        assert m, f"Could not parse pdfinfo size for {pdf_path}"
        imgs = subprocess.check_output(["pdfimages", "-list", str(pdf_path)], text=True).strip().splitlines()
        return float(m.group(1)), max(0, len(imgs) - 2)


def test_ruaha_two_layer_drift_and_freeze_exit_flip() -> None:
    cm = json.loads((REPO / "data" / "canonical_master_metrics.json").read_text(encoding="utf-8"))
    core = {(r["term"], r["metric"]): float(r["estimate"]) for r in cm["track_a"]["core"] if r["model"] == "M4_sparse_history336h"}
    assert abs(core[("raw_radial_kernel", "expected_step_m")] - 70.54) < 0.05
    assert abs(core[("raw_angular_kernel", "expected_step_m")]) < 0.2
    fb = {r["metric"]: float(r["estimate"]) for r in cm["track_a"]["feedback"] if r["model"] == "M4_sparse_history336h"}
    assert abs(fb["radial_total_standard_minus_m0_m"] - 952.78) < 0.05
    assert abs(fb["radial_frozen_minus_m0_m"] - 307.13) < 0.05
    assert abs(fb["radial_feedback_standard_minus_frozen_m"] - 645.65) < 0.05
    assert cm["track_a"]["freeze_exit_ratio"] == 12


def test_frozen_probe_and_ring_mean_centering_math() -> None:
    fh = json.loads((REPO / "data" / "v1_vs_v2_frozen_health_audit.json").read_text(encoding="utf-8"))
    assert fh["gradient_updates"] == 0
    assert fh["v1"]["residual_health"]["saturation_frac"] == 1.0
    assert fh["v1"]["residual_health"]["max_abs_logit_diff"] == 0.0
    assert fh["v2"]["residual_health"]["saturation_frac"] == 0.0
    assert abs(fh["v2"]["residual_health"]["max_abs_logit_diff"] - 3.436008) < 1e-4
    assert fh["v2"]["residual_health"]["max_ring_mass_err"] < 1e-7

    rng = np.random.default_rng(7)
    base = rng.normal(-3.2, 0.5, size=(6, 16))
    mask = np.ones((6, 16), dtype=bool)
    mask[0, -3:] = False
    raw = rng.normal(250.0, 2.0, size=(6, 16))
    _, h_raw = project_angular_residual(base, raw, mask, ring_mean_center=False)
    lp1, h_c = project_angular_residual(base, raw, mask, ring_mean_center=True)
    lp2, _ = project_angular_residual(base, raw + 250.0, mask, ring_mean_center=True)
    assert h_raw["saturation_frac"] == 1.0
    assert h_c["max_ring_mass_err"] < 1e-12
    assert float(np.max(np.abs(lp1[mask] - lp2[mask]))) < 1e-12


def test_gorongosa_corridors_and_cross_species_tables() -> None:
    with (REPO / "data" / "table1_gorongosa_72h_corridors_hii.csv").open(encoding="utf-8") as fh:
        t1 = list(csv.DictReader(fh))
    by_key = {(r["arm"], int(r["hours"])): r for r in t1}
    assert abs(float(by_key[("A0_EVENT_GRAPH__WX0", 72)]["energy_score_m"]) - 4380.97) < 0.05
    assert abs(float(by_key[("citoMove_MLP__WX1", 72)]["false_alarm_km2"]) - 12.25) < 1e-6
    assert abs(float(by_key[("iSSF_GLM__WX1", 72)]["false_alarm_km2"]) - 11.50) < 1e-6
    assert float(by_key[("A0_EVENT_GRAPH__WX0", 72)]["false_alarm_km2"]) == 0.0

    with (REPO / "data" / "table2_cross_species_radial_swap.csv").open(encoding="utf-8") as fh:
        t2 = {(r["species"], r["arm"]): float(r["ES_reduction_pct"]) for r in csv.DictReader(fh)}
    assert abs(t2[("Cape Bushbuck", "M0")] - 76.82) < 0.05
    assert abs(t2[("Nyala", "M0")] - 59.31) < 0.05
    assert abs(t2[("Greater Kudu", "M0")] - 56.58) < 0.05


def test_astrogeo_multiplicity_and_open_manifold_scope() -> None:
    with (REPO / "data" / "table3_astrogeophysical_multiplicity.csv").open(encoding="utf-8") as fh:
        t3 = {(r["scope"], r["measure"]): r["value"] for r in csv.DictReader(fh)}
    assert int(float(t3[("All cohorts", "retained_fixes")])) == 3516967
    assert int(float(t3[("All cohorts", "estimable_tests")])) == 1928

    with (REPO / "data" / "tableS6_open_manifold_scope_boundary.csv").open(encoding="utf-8") as fh:
        t6 = {r["model_id"]: r for r in csv.DictReader(fh)}
    assert float(t6["M5_Manifold_RadialSafe"]["max_ring_mass_err"]) < 1e-15
    assert abs(float(t6["M5_Manifold_RadialSafe"]["radial_ratio120"]) - 0.859067) < 1e-6
    assert t6["M6_Manifold_RadialSafe_AngTemp"]["es120_wtl_vs_M4"] == "1W/0T/9L"


def test_citation_cff_vector_figures_and_cli_verifier() -> None:
    cff = yaml.safe_load((REPO / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0" and cff["license"] == "MIT"
    assert cff["authors"][0]["orcid"] == "https://orcid.org/0009-0005-4884-3861"

    pdfs = sorted((REPO / "figures").glob("*.pdf"))
    assert len(pdfs) == 3
    for pf in pdfs:
        w_pt, n_imgs = _check_pdf_vector(pf)
        assert abs(w_pt - 451.276) < 0.6 and n_imgs == 0

    out = subprocess.check_output([sys.executable, "-B", str(REPO / "scripts" / "verify_paper5a_claims.py")], text=True)
    assert "ALL_REPLICATION_CHECKS_PASS" in out
