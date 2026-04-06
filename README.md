# SWG-MMI Mode Demultiplexer — Analytical Simulation

Analytical Python simulation of an ultra-broadband silicon-on-insulator (SOI) **sub-wavelength grating (SWG) multimode-interference (MMI) mode demultiplexer**. The device converts TE₁ to TE₀ and routes TE₀ and TE₁ inputs at Port 3 to separate output ports (Port 1 and Port 2) over the wavelength range 1.40–1.70 µm, without any active elements or tuning.

Based on:

> D. González-Andrade, J. G. Wangüemert-Pérez, A. V. Velasco, A. Ortega-Moñux, A. Herrero-Bermello, I. Molina-Fernández, R. Halir, and P. Cheben, "Ultra-Broadband Mode Converter and Multiplexer Based on Sub-Wavelength Structures," *IEEE Photonics J.*, vol. 10, no. 2, Art. no. 2201010, Apr. 2018.

A copy of the reference paper is in [`paper/`](paper/gonzalez2018_swg_mmi_mode_demux.pdf).

---

## Physics Overview

### Device Architecture

The device is a three-port mode demultiplexer on a 220 nm SOI platform. Signal enters at Port 3 (single multimode waveguide) and exits at Port 1 and Port 2 (single-mode wire waveguides). Four cascaded sections perform the demultiplexing:

| Section | Function | Key Dimensions |
|---|---|---|
| Y-Junction | Splits/combines TE₀ and TE₁ modes by symmetry | W_stem=1.0 µm, θ/2=12°, L_YJ=7.14 µm |
| Phase Shifter | Adds Δφ=+90° differential phase between arms | W_upper=0.70 µm, W_lower=0.50 µm, L_PS=3.41 µm |
| SWG-MMI Coupler | 2×2 interference coupler — self-images input fields | W_MMI=3.25 µm, L_MMI=14.06 µm, Λ=190 nm, DC=50% |
| Tapered Stubs | Adiabatic transition between wire and MMI widths | L_taper=5.7 µm per stub |

Total device length: **~40 µm**. The port separation at the MMI input/output is ±W_MMI/6 ≈ ±0.54 µm.

### Sub-Wavelength Grating and Effective Medium Theory

The SWG consists of alternating silicon and SiO₂ segments at period Λ=190 nm (≪ λ/n), below the diffraction limit. At sub-wavelength periods, the grating acts as a **uniaxial anisotropic medium** described by zeroth-order EMT:

$$n_\parallel^2 = \mathrm{DC} \cdot n_\mathrm{Si}^2 + (1-\mathrm{DC}) \cdot n_\mathrm{SiO_2}^2$$

$$\frac{1}{n_\perp^2} = \frac{\mathrm{DC}}{n_\mathrm{Si}^2} + \frac{1-\mathrm{DC}}{n_\mathrm{SiO_2}^2}$$

| Parameter | Value |
|---|---|
| n_Si (@ 1.55 µm) | 3.476 |
| n_SiO₂ (@ 1.55 µm) | 1.444 |
| Duty cycle DC | 50% |
| Grating period Λ | 190 nm |
| n_∥ (TE effective) | 2.659 |
| n_⊥ (TM effective) | 1.891 |

The lower index contrast of the SWG medium compared to solid silicon reduces the MMI beat length sensitivity to wavelength, producing the broadband behaviour.

### Effective Index Method and Mode Propagation

The 2D SOI waveguide (Si core, air top cladding, SiO₂ bottom cladding) is analysed with the Effective Index Method (EIM). The slab dispersion equation for TE modes:

$$\tan(\kappa d) = \frac{\kappa(\gamma_1 + \gamma_2)}{\kappa^2 - \gamma_1 \gamma_2}$$

where κ² = n_core²k₀² − β², γ² = β² − n_clad²k₀². Propagation constants β₀ (TE₀) and β₁ (TE₁) are found via bisection root-finding.

| Parameter | Value |
|---|---|
| SOI core height h | 220 nm |
| Wire waveguide width W_wire | 0.40 µm |
| MMI width W_MMI | 3.25 µm (SWG region) |
| MMI beat length Lπ_SWG | 9.373 µm (@ 1.55 µm) |
| MMI length L_MMI | 3Lπ/2 = 14.06 µm |

### MMI Self-Imaging and Mode Demultiplexing

A 2×2 MMI coupler excited symmetrically produces cross-imaging at distance 3Lπ/2. The field inside the MMI is decomposed into the two lowest cosine modes:

$$E(x, z) = c_0\,\psi_0(x)\,e^{i\beta_0 z} + c_1\,\psi_1(x)\,e^{i\beta_1 z}$$

$$\psi_0 = \cos\!\left(\frac{\pi x}{W_\mathrm{MMI}}\right), \quad \psi_1 = \cos\!\left(\frac{3\pi x}{W_\mathrm{MMI}}\right)$$

Excitation amplitudes depend on the input port positions (±W_MMI/6 from centre):
- **TE₀ input (in-phase at both ports)**: c₀ = A_top + A_bot, c₁ = A_top − A_bot → constructive at cross port
- **TE₁ input (anti-phase)**: c₀ = A_top + A_bot, c₁ = A_top − A_bot with reversed sign → routes to bar port

The phase shifter corrects the π/2 differential phase so that after the Y-junction, TE₀ and TE₁ each emerge at a well-defined, distinct output port.

---

## Scripts

| Script | Description |
|---|---|
| [`src/simulate_device.py`](src/simulate_device.py) | EMT → EIM → β computation; S-parameter spectra (Figs 4, 5, 6) |
| [`src/draw_structures.py`](src/draw_structures.py) | Publication-quality device geometry figures (FigS1–FigS5) |
| [`src/field_distributions.py`](src/field_distributions.py) | 2D analytical field reconstruction for TE₀ and TE₁ inputs (Figs 7, 8) |

Run from the project root:

```bash
python src/simulate_device.py       # generates Figs 3–6
python src/draw_structures.py       # generates FigS1–FigS5
python src/field_distributions.py   # generates Figs 7–8
```

All figures are saved to `results/figures/` as both PDF (vector) and PNG (300 dpi).

---

## Results

### Device Performance Spectra

| Figure | Description |
|---|---|
| ![](results/figures/Fig4_MMI_Sparams.png) | MMI S-parameters — |S₁₁|² and |S₂₁|² vs. wavelength (1.40–1.70 µm) |
| ![](results/figures/Fig5_PhaseShifter.png) | Phase shifter differential phase Δφ vs. wavelength |
| ![](results/figures/Fig6_FullDevice.png) | Full device insertion loss and crosstalk vs. wavelength |

### Device Geometry (Supplementary Figures)

| Figure | Description |
|---|---|
| ![](results/figures/FigS1_FullDevice_TopView.png) | Full device top-view schematic with labelled sections and dimensions |
| ![](results/figures/FigS2_SWGMMI_Detail.png) | SWG-MMI coupler detail — grating geometry, port positions, W_MMI |
| ![](results/figures/FigS3_PhaseShifter_Detail.png) | Phase shifter cross-section — W_upper, W_lower, d_sep, L_PS |
| ![](results/figures/FigS4_Yjunction_Detail.png) | Y-junction geometry — stem, branches, opening half-angle |
| ![](results/figures/FigS5_CrossSection.png) | SOI layer cross-section — Si core, SiO₂ substrate, air cladding |

### 2D Field Distributions

| Figure | Description |
|---|---|
| ![](results/figures/Fig7_FieldDist_TE0.png) | TE₀ input: |Ey|² field through full device at λ=1.40, 1.55, 1.70 µm |
| ![](results/figures/Fig8_FieldDist_TE1.png) | TE₁ input: |Ey|² field through full device at λ=1.40, 1.55, 1.70 µm |

The field distribution figures show the propagation direction (z-axis) vertically — Port 3 (TE₀+TE₁ input) at the top, and Ports 1 & 2 (single-mode outputs) at the bottom — matching the orientation used in the reference paper. The `jet` colormap is used to highlight field concentration and self-imaging within the MMI region.

---

## Project Structure

```
swg-mmi-mode-demux/
├── src/
│   ├── simulate_device.py          EMT + EIM dispersion solver, S-parameter spectra
│   ├── draw_structures.py          Device geometry figures (FigS1–FigS5)
│   └── field_distributions.py      2D field reconstruction (Figs 7–8)
├── results/
│   └── figures/                    12 figures (PNG + PDF) — device geometry and field maps
├── paper/
│   └── gonzalez2018_swg_mmi_mode_demux.pdf   Reference paper (González-Andrade, IEEE Photonics J. 2018)
├── _notes/
│   └── PROJECT_NOTE.md             Internal notes — not published
└── README.md
```

---

## Requirements

Python 3.8+ with:

```
numpy
matplotlib
```

No photonics libraries, no scipy. The dispersion solver uses a pure-NumPy bisection root finder. All figures are generated with matplotlib only.
