# Diagnosing radial drift and preserving ring probability in deep elephant step selection

![Figure 1 — Two-layer radial-drift decomposition in Ruaha elephants and frozen-checkpoint residual health](figures/Fig1_Ruaha_Radial_Drift_and_Residual_Health.png)

Replication code, standalone ring-mean-centered angular projection module, audited mechanistic tables (`Table 1–3`, `Table S1–S6`), and publication-ready pure-vector figures (`159.20 mm` ISO A4 print width, unified Times New Roman TrueType typography, zero embedded bitmaps) for:

> **Wang, C.** (2026). *Diagnosing radial drift and preserving ring probability in deep elephant step selection*. Preprint & Replication Package v1.0.0.

## Key Verified Findings
- **Two-Layer Radial Drift & Opposing Boundary-Exit Flip (Ruaha)**: Across 9 GPS-collared Ruaha elephants (`90` origins, `2,147` paired paths), substituting the sparse-history model's raw Gamma radial kernel already adds **`+70.5 m`** (`95% CI 39.6–103.1 m`) at step one before generated history exists, while closed-loop 24 h radius excess against Markov reaches **`+952.8 m`** (`561.8–1,398.0 m`), of which **`+645.7 m`** (`227.5–1,042.9 m`) stems from self-generated history tokens capturing `72.5%` of layer-two attention mass. Yet freezing history increases queried domain exits twelve-fold (`1 → 12 / 2,160` diagnostic paths).
- **Ring-Mean Centering Eliminates Silent Saturation**: On ten identical Fold 0 inner-validation origins (`0` gradient updates), an uncentered directional residual emits raw logits of `97.0331–502.1637` and hits **`100%` saturation / `0.0` maximum logit change** despite zero ring-mass error. Ring-mean centering restores active angular updates (`0.0%` saturation, `0.874` within-ring s.d., `3.436` max |Δ logit|), conserves one-step ring mass to **`3.03 × 10⁻⁸`**, and satisfies `+250` DC-shift invariance (`9.54 × 10⁻⁶` max Δ log-probability).
- **Gorongosa 72 h Corridors & Cross-Species Radial Calibration**: Spatial CNN step selectors (`A0` `4,381.0 m`, `M0` `4,412.4 m`) beat point models (`citoMove` `4,900.1 m`, `iSSF` `4,987.5 m`) across 60 origins and cut heavy-rain 90th-percentile HII false-alarm area from `11.50–12.25 km²` to **`0.00 km²`** (`20` matched outcomes, `5.0%` observed). Calibrating six target-species radial log odds on `500` non-overlapping steps with elephant habitat weights frozen cuts 24 h Fair Energy Score by **`−76.8%`** (bushbuck), **`−59.3%`** (nyala), and **`−56.6%`** (kudu) despite minimal one-step within-ring habitat shifts (`+0.007 / +0.014 / −0.006` nats).
- **Explicit Multiplicity & Open-Manifold Scope Boundaries**: Global Benjamini–Hochberg auditing across `3,516,967` fixes and `1,928` animal-block tests confirms a null lunar × night/day high-HII interaction (`p = 0.812`, `13` elephants) and synchronous date-shift collapse of post-quake bushbuck slowing (`q = 0.0336 → 0.9118`). An external ten-unit NOAA IBTrACS cyclone and GDP ocean-drifter test confirms that exact one-step ring conservation (`7.77 × 10⁻¹⁶`) still permits `14.1%` 120 h radial shrinkage (`ratio = 0.859`) on unobstructed manifolds.

## Quick Offline Verification
Run from the repository root (`Python >= 3.11`):

```bash
python scripts/verify_paper5a_claims.py
python -m pytest -v
```

## Repository Layout
- `src/radial_projection.py`: Standalone NumPy implementation of ring-mean-centered angular projection (Equation 3) and residual saturation diagnostics.
- `data/`: Sanitized canonical master metrics, Fold 0 frozen health audit, Tables `1–3`, `S3`, `S6`, `31` verified HTTP-200 DOIs (`reference_records.json`), and `SHA256SUMS.json`.
- `figures/`: Publication pure-vector PDFs (`159.20 mm`, Times New Roman, `0` bitmaps) and 300-DPI PNG previews.
- `scripts/`: Offline claim verifier (`verify_paper5a_claims.py`) and portable figure renderer (`render_figures.py`).
- `tests/`: Automated `pytest` suite covering mechanistic decomposition, Eq. 3 conservation/shift invariance, downstream tables, references, `CITATION.cff`, and vector PDFs.

## Author, Licensing & Disclosure
- **Author & Correspondence**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`), Center for Integrative Conservation & Yunnan Key Laboratory for Conservation of Tropical Rainforests and Asian Elephants, Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences; Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation; University of Chinese Academy of Sciences.
- **License**: Software code and tests are licensed under the **MIT License**. Author-created tables, figures, and documentation are licensed under **CC-BY-4.0**.
- **Funding**: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.
- **AI Disclosure**: During the preparation of this work, the author used generative AI and AI-assisted tools solely to assist with software coding and to improve manuscript readability and language clarity. After using these tools, the author reviewed, verified, and edited all code and text as needed and takes full responsibility for the content of the publication.
