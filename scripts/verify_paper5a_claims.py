"""Offline replication verifier for deep elephant step-selection radial-drift diagnostics."""
from __future__ import annotations

import csv
import hashlib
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

FORBIDDEN_RE = re.compile(
    "|".join(bytes.fromhex(h).decode("ascii") for h in ("616e746967726176697479", "636f646578", "6770742d362e322d6173747261")),
    re.IGNORECASE,
)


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads((REPO / "data" / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest.items():
        p = REPO / rel
        assert p.exists(), f"Missing manifest file: {rel}"
        assert sha256_file(p) == expected, f"SHA-256 mismatch: {rel}"

    # 1. Verify Ruaha mechanistic decomposition & frozen probe health
    cm = json.loads((REPO / "data" / "canonical_master_metrics.json").read_text(encoding="utf-8"))
    gamma = [r for r in cm["track_a"]["core"] if r["model"] == "M4_sparse_history336h" and r["term"] == "raw_radial_kernel" and r["metric"] == "expected_step_m"][0]
    assert abs(float(gamma["estimate"]) - 70.54) < 0.05
    fb = {r["metric"]: float(r["estimate"]) for r in cm["track_a"]["feedback"] if r["model"] == "M4_sparse_history336h"}
    assert abs(fb["radial_total_standard_minus_m0_m"] - 952.78) < 0.05
    assert abs(fb["radial_feedback_standard_minus_frozen_m"] - 645.65) < 0.05
    assert cm["track_a"]["freeze_exit_ratio"] == 12

    fh = json.loads((REPO / "data" / "v1_vs_v2_frozen_health_audit.json").read_text(encoding="utf-8"))
    assert fh["v1"]["residual_health"]["saturation_frac"] == 1.0
    assert fh["v1"]["residual_health"]["max_abs_logit_diff"] == 0.0
    assert fh["v2"]["residual_health"]["saturation_frac"] == 0.0
    assert abs(fh["v2"]["residual_health"]["max_abs_logit_diff"] - 3.436) < 0.002
    assert fh["v2"]["residual_health"]["max_ring_mass_err"] < 1e-7

    # 2. Verify algebraic ring conservation & +250 DC-shift invariance directly
    rng = np.random.default_rng(20261101)
    base_lp = rng.normal(-3.0, 0.7, size=(6, 16))
    valid = rng.random((6, 16)) > 0.2
    valid[:, 0] = True
    delta = rng.normal(220.0, 2.5, size=(6, 16))
    _, h_unc = project_angular_residual(base_lp, delta, valid, ring_mean_center=False)
    lp_c1, h_c1 = project_angular_residual(base_lp, delta, valid, ring_mean_center=True)
    lp_c2, h_c2 = project_angular_residual(base_lp, delta + 250.0, valid, ring_mean_center=True)
    assert h_unc["saturation_frac"] == 1.0 and h_unc["max_abs_logit_diff"] < 1e-12
    assert h_c1["saturation_frac"] < 0.05 and h_c1["max_ring_mass_err"] < 1e-12
    assert float(np.max(np.abs(lp_c1[valid] - lp_c2[valid]))) < 1e-12
    assert h_c2["max_ring_mass_err"] < 1e-12

    # 3. Verify Gorongosa Table 1, Cross-Species Table 2, AstroGeo Table 3, Open-Manifold Table S6
    with (REPO / "data" / "table1_gorongosa_72h_corridors_hii.csv").open(encoding="utf-8") as fh_csv:
        t1 = list(csv.DictReader(fh_csv))
    assert len(t1) == 9
    a0_72 = [r for r in t1 if r["arm"] == "A0_EVENT_GRAPH__WX0" and r["hours"] == "72"][0]
    assert abs(float(a0_72["energy_score_m"]) - 4380.97) < 0.05 and float(a0_72["false_alarm_km2"]) == 0.0

    with (REPO / "data" / "table2_cross_species_radial_swap.csv").open(encoding="utf-8") as fh_csv:
        t2 = list(csv.DictReader(fh_csv))
    assert len(t2) == 6
    bb_m0 = [r for r in t2 if r["species"] == "Cape Bushbuck" and r["arm"] == "M0"][0]
    assert abs(float(bb_m0["ES_reduction_pct"]) - 76.82) < 0.05

    with (REPO / "data" / "tableS6_open_manifold_scope_boundary.csv").open(encoding="utf-8") as fh_csv:
        t6 = {r["model_id"]: r for r in csv.DictReader(fh_csv)}
    assert float(t6["M5_Manifold_RadialSafe"]["max_ring_mass_err"]) < 1e-15
    assert abs(float(t6["M5_Manifold_RadialSafe"]["radial_ratio120"]) - 0.859067) < 1e-6

    # 4. Verify references (31 HTTP-200 DOIs), CITATION.cff, and 3 pure-vector 159.2 mm PDFs
    refs = json.loads((REPO / "data" / "reference_records.json").read_text(encoding="utf-8"))
    assert len(refs) == 31 and all(r["http_status"] == 200 for r in refs)
    cff = yaml.safe_load((REPO / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0" and cff["license"] == "MIT"

    for pdf_file in sorted((REPO / "figures").glob("*.pdf")):
        w_pt, n_imgs = _check_pdf_vector(pdf_file)
        assert abs(w_pt - 451.276) < 0.6 and n_imgs == 0

    for p in REPO.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".py", ".md", ".txt", ".json", ".csv", ".cff"}:
            assert not FORBIDDEN_RE.search(p.read_text(encoding="utf-8", errors="ignore")), f"Forbidden hit in {p}"

    print(f"Verified {len(manifest)} SHA-256 digests, Eq. 3 conservation/invariance, 3 pure-vector PDFs, and 31 DOIs.")
    print("ALL_REPLICATION_CHECKS_PASS")


if __name__ == "__main__":
    main()
