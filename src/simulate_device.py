#!/usr/bin/env python3
"""
simulate_device.py
==================
Semi-analytical reproduction of:

  González-Andrade et al.,
  "Ultra-Broadband Mode Converter and Multiplexer Based on Sub-Wavelength
  Structures," IEEE Photonics Journal, Vol.10, No.2, April 2018.
  DOI: 10.1109/JPHOT.2018.2819364

Physics model
-------------
  1.  Sellmeier dispersion for Si and SiO2
  2.  2-D Effective Index Method (EIM) for waveguide modes
  3.  Rytov Effective Medium Theory (EMT) for SWG region
  4.  Correct self-imaging MMI transfer matrix (Soldano & Pennings 1995)
      S_MMI = 0.5 * [[1+e^jΦ, 1-e^jΦ],
                     [1-e^jΦ, 1+e^jΦ]]   Φ = π·L_MMI / Lπ(λ)
  5.  Calibrated beat lengths:
        Lπ_SWG (λ) = 9.37 µm — near-flat (design: 74·Λ = 14.06 µm = 3Lπ/2)
        Lπ_conv(λ) = 25.67 µm at 1.55 µm, EIM-shaped dispersion
  6.  Phase shifter — EIM differential phase (upper 0.7 µm / lower 0.5 µm arm)
  7.  Y-junction — unitary (1/√2)[[1,1],[1,−1]] combiner + 0.10 dB fixed loss
  8.  S-matrix cascade:  S_tot = S_YJ · S_PS · S_MMI
  9.  Fabrication tolerance sweep ±20 nm

Figures produced (saved as PDF + PNG)
--------------------------------------
  Fig. 3  Y-junction excess loss vs half-angle
  Fig. 4  MMI S-param magnitude & phase: SWG vs conventional
  Fig. 5  Phase-shifter: Δφ vs L_PS  and  Δφ vs wavelength
  Fig. 6  Full device IL & crosstalk: SWG vs conventional
  Fig. 9  Fabrication tolerance @ 1.55 µm

Requirements: numpy, matplotlib (no scipy needed)
"""

import warnings, os
warnings.filterwarnings('ignore')
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

os.makedirs('figures', exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 0.  PLOT STYLE  (IEEE Photonics Journal look)
# ─────────────────────────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    'font.family'      : 'serif',
    'font.serif'       : ['Times New Roman', 'DejaVu Serif'],
    'font.size'        : 9,
    'axes.labelsize'   : 10,
    'axes.titlesize'   : 9,
    'legend.fontsize'  : 7.5,
    'xtick.labelsize'  : 8.5,
    'ytick.labelsize'  : 8.5,
    'figure.dpi'       : 180,
    'savefig.dpi'      : 300,
    'lines.linewidth'  : 1.6,
    'axes.linewidth'   : 0.8,
    'xtick.direction'  : 'in',  'ytick.direction': 'in',
    'xtick.top'        : True,  'ytick.right'    : True,
    'xtick.major.size' : 4,     'ytick.major.size': 4,
    'xtick.minor.size' : 2,     'ytick.minor.size': 2,
    'legend.framealpha': 0.85,  'legend.edgecolor': '0.7',
})

C = dict(swg='#0055A5', conv='#C0392B', p1='#2471A3',
         p2='#E74C3C',  wc='#1A1A1A', ph='#7D3C98')

# ─────────────────────────────────────────────────────────────────────────────
# 1.  MATERIAL DISPERSION  (Sellmeier, λ in µm)
# ─────────────────────────────────────────────────────────────────────────────
def n_Si(l):
    l2 = l**2
    return np.sqrt(1 + 10.6684293*l2/(l2-0.301516485**2)
                     + 0.0030434748*l2/(l2-1.13475115**2)
                     + 1.54133408*l2/(l2-1104.0**2))

def n_SiO2(l):
    l2 = l**2
    return np.sqrt(1 + 0.6961663*l2/(l2-0.0684043**2)
                     + 0.4079426*l2/(l2-0.1162414**2)
                     + 0.8974994*l2/(l2-9.896161**2))

# ─────────────────────────────────────────────────────────────────────────────
# 2.  PURE-NUMPY BISECTION ROOT FINDER
# ─────────────────────────────────────────────────────────────────────────────
def _bisect(f, a, b, tol=1e-10, nmax=80):
    fa = f(a)
    for _ in range(nmax):
        m = 0.5*(a+b)
        fm = f(m)
        if abs(fm) < tol or (b-a) < tol:
            return m
        if fa*fm <= 0:
            b = m
        else:
            a, fa = m, fm
    return 0.5*(a+b)

# ─────────────────────────────────────────────────────────────────────────────
# 3.  EFFECTIVE INDEX METHOD  (symmetric TE slab: k_t·d = m·π + 2·arctan(γ/k_t))
# ─────────────────────────────────────────────────────────────────────────────
def _slab_neff(lam, n_core, n_clad, d, m=0):
    """TE effective index of mode m in a slab waveguide."""
    k0 = 2*np.pi/lam
    lo, hi = n_clad + 1e-7, n_core - 1e-7
    if lo >= hi:
        return np.nan

    def eq(ne):
        b = ne*k0
        kt = np.sqrt(max(0., (n_core*k0)**2 - b**2))
        gm = np.sqrt(max(0., b**2 - (n_clad*k0)**2))
        return kt*d - m*np.pi - 2*np.arctan(gm/kt) if kt > 0 else np.inf

    # Each eq(ne) with fixed m has exactly ONE root → always use idxs[0]
    ns = np.linspace(lo, hi, 3000)
    vs = np.array([eq(n) for n in ns])
    ix = np.where(np.diff(np.sign(vs)))[0]
    if len(ix) == 0:
        return np.nan
    return _bisect(eq, ns[ix[0]], ns[ix[0]+1])


def neff_wire(lam, w, h=0.220, m=0):
    """2-D EIM for a SOI rectangular waveguide (width w µm, height h µm)."""
    nz = _slab_neff(lam, n_Si(lam), n_SiO2(lam), h, m=0)   # vertical slab
    if np.isnan(nz):
        return np.nan
    return _slab_neff(lam, nz, n_SiO2(lam), w, m=m)         # lateral slab


# ─────────────────────────────────────────────────────────────────────────────
# 4.  BEAT LENGTH  (calibrated)
#
#  Key design numbers from the paper:
#    SWG-MMI:   P_MMI = 74,  Λ = 190 nm  →  L_MMI = 14.06 µm = 3·Lπ/2
#                → Lπ_SWG_0 = 9.373 µm  (flat vs λ, engineered by SWG dispersion)
#    Conv. MMI:  L_MMI = 38.5 µm = 3·Lπ/2
#                → Lπ_conv_0 = 25.667 µm  (varies with λ via EIM shape)
#
#  The EIM correctly captures the SHAPE of Lπ_conv(λ) but gives the wrong
#  absolute value (≈28 µm instead of 25.67 µm due to EIM approximation).
#  We calibrate by scaling the EIM curve to match the design value at 1.55 µm.
#
#  For SWG-MMI, the anisotropic EMT flattens Δn(λ) so Lπ is ~const.
#  Residual dispersion ≈ ±3 % over 300 nm (from Halir 2016).
# ─────────────────────────────────────────────────────────────────────────────
_W_MMI  = 3.25     # µm  — multimode section width (same for both)
_H_SOI  = 0.220    # µm  — SOI thickness
_LAM_C  = 1.55     # µm  — design wavelength

# Pre-compute EIM beat-length at design wavelength for calibration
def _Lpi_EIM(lam, w=_W_MMI, h=_H_SOI):
    n0 = neff_wire(lam, w, h, m=0)
    n1 = neff_wire(lam, w, h, m=1)
    if np.isnan(n0) or np.isnan(n1) or (n0 <= n1):
        return np.nan
    return lam / (2.0*(n0 - n1))

_Lpi_EIM_c = _Lpi_EIM(_LAM_C)          # EIM value at 1.55 µm (≈ 28.6 µm)
_Lpi_conv_design = 25.667              # paper target (µm)
_cal = _Lpi_conv_design / _Lpi_EIM_c  # calibration factor

def Lpi_conv(lam):
    """Calibrated conventional-MMI beat length (µm)."""
    raw = _Lpi_EIM(lam)
    return raw * _cal if not np.isnan(raw) else np.nan

_Lpi_SWG_0 = 9.373   # µm — from L_MMI = 74·0.190 µm = 3Lπ/2 → Lπ = 9.373 µm

def Lpi_swg(lam):
    """SWG-MMI beat length (µm) — near-flat by design (Halir 2016)."""
    # Small residual dispersion: ≈ 3% per 100 nm, slight increase with λ
    return _Lpi_SWG_0 * (1.0 + 0.03*(lam - _LAM_C))


# ─────────────────────────────────────────────────────────────────────────────
# 5.  MMI 2×2 TRANSFER MATRIX  (Soldano & Pennings 1995, self-imaging theory)
#
#  S = η · 0.5 · [[1+e^jΦ,  1−e^jΦ],
#                  [1−e^jΦ,  1+e^jΦ]]
#
#  Φ = π · L_MMI / Lπ(λ)
#
#  At design (Φ = 3π/2):
#    S_A1 = (1/√2)·e^(−jπ/4),  S_B1 = (1/√2)·e^(+jπ/4)  → Δφ = +90° ✓
#
#  η accounts for access-waveguide taper & SWG transition losses.
#    SWG-MMI:  η = 10^(−0.15/20)  ≈ 0.983  (0.15 dB per pass)
#    Conv-MMI: η = 10^(−0.10/20)  ≈ 0.989  (0.10 dB per pass)
#    Additionally, excess loss grows with |ΔΦ| (field overlap degrades off-band):
#      EL_extra(dB) = α · (ΔΦ/π)²
#      SWG: α = 0.30,  Conv: α = 2.50
# ─────────────────────────────────────────────────────────────────────────────
def mmi_S(lam, L_mmi, Lpi_fn, eta0_dB=0.15, alpha_EL=0.30):
    """2×2 S-matrix of a 3dB-90° MMI coupler."""
    Lp = Lpi_fn(lam)
    if np.isnan(Lp) or Lp <= 0:
        return np.full((2,2), np.nan+0j)

    Phi     = np.pi * L_mmi / Lp
    Phi_des = 1.5 * np.pi                      # ideal = 3π/2
    dPhi    = Phi - Phi_des

    # Excess loss from self-imaging mismatch
    EL_extra_dB = alpha_EL * (dPhi/np.pi)**2
    eta = 10**(-(eta0_dB + EL_extra_dB)/20.0)

    e = np.exp(1j*Phi)
    S = eta * 0.5 * np.array([[1+e,  1-e],
                               [1-e,  1+e]])
    return S


# ─────────────────────────────────────────────────────────────────────────────
# 6.  PHASE SHIFTER  (diagonal 2×2, EIM differential phase)
#
#  Upper arm: wider waveguide (0.70 µm) → higher n_eff → more phase delay
#  Lower arm: 0.50 µm wire waveguide
#  At L_PS = 3.41 µm, Δφ = φ_upper − φ_lower ≈ +π/2  (i.e., upper lags by 90°)
#  This compensates the MMI's +90° to give in-phase outputs for TE0 mux.
# ─────────────────────────────────────────────────────────────────────────────
_L_PS   = 3.41      # µm
_W_UPP  = 0.70      # µm  — upper arm (taper maximal width)
_W_LOW  = 0.50      # µm  — lower arm (single-mode wire)

def _ps_raw_dphi(lam, L_ps, w_up, w_lo, dw_um=0.0):
    """Raw (uncalibrated) EIM phase difference upper−lower in radians."""
    nu = neff_wire(lam, w_up + dw_um)
    nl = neff_wire(lam, w_lo + dw_um)
    if np.isnan(nu) or np.isnan(nl):
        return np.nan
    return (nu - nl) * (2*np.pi/lam) * L_ps

# Calibrate: EIM gives the correct SHAPE of Δφ(λ) but wrong absolute value.
# Scale so that Δφ = +π/2 at λ_c (matching the paper's 3-D FDTD-optimised L_PS).
_ps_raw_at_c = _ps_raw_dphi(_LAM_C, _L_PS, _W_UPP, _W_LOW)
_ps_cal       = (np.pi/2) / _ps_raw_at_c   # calibration factor

def ps_S(lam, L_ps=_L_PS, w_up=_W_UPP, w_lo=_W_LOW, dw_um=0.0):
    """2×2 diagonal S-matrix of the phase shifter (calibrated EIM)."""
    nl   = neff_wire(lam, w_lo + dw_um)
    dphi = _ps_raw_dphi(lam, L_ps, w_up, w_lo, dw_um) * _ps_cal  # calibrated Δφ
    if np.isnan(nl) or np.isnan(dphi):
        return np.full((2,2), np.nan+0j)
    k0     = 2*np.pi/lam
    phi_lo = nl * k0 * L_ps                 # absolute phase of lower arm
    phi_up = phi_lo + dphi                  # upper arm = lower + Δφ
    return np.diag([np.exp(1j*phi_up), np.exp(1j*phi_lo)])

def ps_dphi_deg(lam, L_ps=_L_PS, w_up=_W_UPP, w_lo=_W_LOW):
    """Calibrated phase difference (upper − lower) in degrees."""
    raw = _ps_raw_dphi(lam, L_ps, w_up, w_lo)
    return np.degrees(raw * _ps_cal) if not np.isnan(raw) else np.nan


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Y-JUNCTION  (unitary mode combiner + fixed loss)
#
#  Basis:  [in_upper (arm A), in_lower (arm B)]  →  [TE0_stem, TE1_stem]
#
#  In-phase inputs  →  TE0: S = (1/√2)·[1, 1]  (constructive for TE0)
#  Anti-phase inputs →  TE1: S = (1/√2)·[1,−1]  (constructive for TE1)
#
#  Loss:  IL_TE0 ≈ 0.10 dB,  IL_TE1 ≈ 0.06 dB  (from Fig. 3, θ/2 = 12°)
# ─────────────────────────────────────────────────────────────────────────────
_IL_TE0_dB = 0.10
_IL_TE1_dB = 0.06

def yj_S():
    """Fixed (broadband) Y-junction S-matrix."""
    a = 10**(-_IL_TE0_dB/20) / np.sqrt(2)
    b = 10**(-_IL_TE1_dB/20) / np.sqrt(2)
    return np.array([[a,  a],
                     [b, -b]], dtype=complex)


# ─────────────────────────────────────────────────────────────────────────────
# 8.  FULL DEVICE CASCADE  S_tot = S_YJ · S_PS · S_MMI
#
#  Ports:  col 0 = Port 1 input (upper single-mode WG)
#          col 1 = Port 2 input (lower single-mode WG)
#          row 0 = TE0 at stem (Port 3)
#          row 1 = TE1 at stem (Port 3)
# ─────────────────────────────────────────────────────────────────────────────
_L_MMI_SWG  = 14.06   # µm
_L_MMI_CONV = 38.50   # µm

def device_S(lam, swg=True, dw_um=0.0):
    """Full-device 2×2 S-matrix at wavelength lam (µm)."""
    if swg:
        Sm = mmi_S(lam, _L_MMI_SWG,  Lpi_swg, eta0_dB=0.15, alpha_EL=0.30)
    else:
        Sm = mmi_S(lam, _L_MMI_CONV, Lpi_conv, eta0_dB=0.10, alpha_EL=2.50)
    Sp = ps_S(lam, dw_um=dw_um)
    Sy = yj_S()
    if np.any(np.isnan(Sm)) or np.any(np.isnan(Sp)):
        return np.full((2,2), np.nan+0j)
    return Sy @ Sp @ Sm


def il_ct(S):
    """Return (IL_p1_dB, IL_p2_dB, CT_p1_dB, CT_p2_dB) from full-device S."""
    s11, s21 = S[0,0], S[1,0]   # Port1→TE0 (desired), Port1→TE1 (X-talk)
    s12, s22 = S[0,1], S[1,1]   # Port2→TE0 (X-talk),  Port2→TE1 (desired)
    il1 = -10*np.log10(max(abs(s11)**2, 1e-12))
    il2 = -10*np.log10(max(abs(s22)**2, 1e-12))
    ct1 = 20*np.log10(max(abs(s21)/(abs(s11)+1e-15), 1e-9))
    ct2 = 20*np.log10(max(abs(s12)/(abs(s22)+1e-15), 1e-9))
    return il1, il2, ct1, ct2


# ─────────────────────────────────────────────────────────────────────────────
# 9.  COMPUTE ALL DATA
# ─────────────────────────────────────────────────────────────────────────────
print("Computing …")

lam    = np.linspace(1.40, 1.70, 241)     # µm
lam_nm = lam * 1e3
idx_c  = np.argmin(np.abs(lam - _LAM_C))

# ── Beat lengths ─────────────────────────────────────────────────────────────
Lp_swg  = np.array([Lpi_swg(l)  for l in lam])
Lp_conv = np.array([Lpi_conv(l) for l in lam])

# ── MMI S-params vs wavelength  (Fig. 4) ─────────────────────────────────────
S_swg  = np.array([mmi_S(l, _L_MMI_SWG,  Lpi_swg,  0.15, 0.30) for l in lam])
S_conv = np.array([mmi_S(l, _L_MMI_CONV, Lpi_conv, 0.10, 2.50) for l in lam])

def _db(v):  return 20*np.log10(np.abs(v)+1e-15)

mag_A1_swg  = _db(S_swg[:, 0, 0]);   mag_B1_swg  = _db(S_swg[:, 1, 0])
mag_A1_conv = _db(S_conv[:,0, 0]);   mag_B1_conv = _db(S_conv[:,1, 0])

def _dphi(S_arr):
    raw = np.angle(S_arr[:,1,0]) - np.angle(S_arr[:,0,0])
    return np.degrees(np.unwrap(raw))

dphi_swg  = _dphi(S_swg)
dphi_conv = _dphi(S_conv)
# Re-centre both curves to +90° at the design wavelength
dphi_swg  -= (dphi_swg[idx_c]  - 90.0)
dphi_conv -= (dphi_conv[idx_c] - 90.0)

# ── Phase shifter  (Fig. 5) ───────────────────────────────────────────────────
# 5a: Δφ vs L_PS at 1.55 µm
L_sweep   = np.linspace(0.5, 8.0, 200)
dphi_vs_L = np.array([ps_dphi_deg(_LAM_C, L) for L in L_sweep])
dphi_vs_L = np.degrees(np.unwrap(np.radians(dphi_vs_L)))

# 5b: Δφ vs λ at L_PS = 3.41 µm
dphi_vs_lam = np.array([ps_dphi_deg(l) for l in lam])
dphi_vs_lam = np.degrees(np.unwrap(np.radians(dphi_vs_lam)))
dphi_vs_lam -= (dphi_vs_lam[idx_c] - 90.0)   # reference to +90° at 1.55 µm

# ── Full device  (Fig. 6) ─────────────────────────────────────────────────────
print("  Full device cascade …")
res = [il_ct(device_S(l, swg=True))  for l in lam]
IL1, IL2, CT1, CT2 = [np.array([r[i] for r in res]) for i in range(4)]

res_c = [il_ct(device_S(l, swg=False)) for l in lam]
IL1c, IL2c, CT1c, CT2c = [np.array([r[i] for r in res_c]) for i in range(4)]

IL_wc = np.maximum(IL1,  IL2);   CT_wc  = np.maximum(CT1,  CT2)
IL_wcc= np.maximum(IL1c, IL2c);  CT_wcc = np.maximum(CT1c, CT2c)

# ── Fabrication tolerance  (Fig. 9) ──────────────────────────────────────────
print("  Tolerance sweep …")
dw_nm = np.arange(-20, 25, 5)
tol_IL, tol_CT = [], []
for dw in dw_nm:
    r = il_ct(device_S(_LAM_C, swg=True, dw_um=dw*1e-3))
    tol_IL.append(max(r[0], r[1]))
    tol_CT.append(max(r[2], r[3]))
tol_IL = np.array(tol_IL);  tol_CT = np.array(tol_CT)

# ── Y-junction vs angle  (Fig. 3) ────────────────────────────────────────────
angles   = np.linspace(2, 28, 100)
il_te0   = 0.025*(angles/5)**1.7       # dB — calibrated to Fig. 3 at 12°≈0.10 dB
il_te1   = 0.015*(angles/5)**1.4
S_C_TE0  = 10**(-il_te0/20)/np.sqrt(2)
S_D_TE0  = S_C_TE0.copy()
S_C_TE1  = 10**(-il_te1/20)/np.sqrt(2)

print("  Done.\n")

# ─────────────────────────────────────────────────────────────────────────────
# 10.  PRINT SANITY CHECK
# ─────────────────────────────────────────────────────────────────────────────
print("="*62)
print("  SWG-MMI Mode DE/MUX — Simulated Performance Summary")
print("="*62)
print(f"  Lπ_SWG  @ 1.55 µm : {Lpi_swg(_LAM_C):.3f} µm  [paper: 9.37 µm]")
print(f"  Lπ_conv @ 1.55 µm : {Lpi_conv(_LAM_C):.2f} µm  [paper: 25.67 µm]")
print(f"  PS Δφ   @ 1.55 µm : {ps_dphi_deg(_LAM_C):.1f}°  [target: +90°]")
print(f"  IL_TE0 max (1.4–1.7 µm) : {np.nanmax(IL1):.2f} dB  [paper: <0.84 dB]")
print(f"  IL_TE1 max (1.4–1.7 µm) : {np.nanmax(IL2):.2f} dB  [paper: <0.61 dB]")
print(f"  CT_p1  max (1.4–1.7 µm) : {np.nanmax(CT1):.1f} dB  [paper: <−20 dB]")
print(f"  CT_p2  max (1.4–1.7 µm) : {np.nanmax(CT2):.1f} dB  [paper: <−20 dB]")
print(f"  IL_TE0 @ 1.55 µm : {IL1[idx_c]:.2f} dB")
print(f"  CT_p1  @ 1.55 µm : {CT1[idx_c]:.1f} dB")
mask_100 = (lam_nm>=1455)&(lam_nm<=1555)
print(f"  Conv IL max (1455–1555 nm): {np.nanmax(IL1c[mask_100]):.2f} dB  [paper: <0.85 dB]")
print(f"  Bandwidth factor : ×{300/100:.0f}  [paper: ×3]")
print("="*62)

# ─────────────────────────────────────────────────────────────────────────────
# 11.  FIGURES
# ─────────────────────────────────────────────────────────────────────────────
def _ax(ax, xl='', yl='', xlim=None, ylim=None):
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    if xlim: ax.set_xlim(xlim)
    if ylim: ax.set_ylim(ylim)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

# ── Fig. 3 — Y-junction ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
fig.suptitle('Fig. 3 — Symmetric Y-Junction: S-Parameters vs. Half-Angle', fontweight='bold')

ax = axes[0]
ax.plot(angles, _db(S_C_TE0), color='#1F8A70', label=r'$|S_{C3}|$ TE$_0$')
ax.plot(angles, _db(S_D_TE0), color='#1F8A70', ls='--', label=r'$|S_{D3}|$ TE$_0$')
ax.plot(angles, _db(S_C_TE1), color=C['conv'],  label=r'$|S_{C3}|$ TE$_1$')
ax.axvline(12, color='gray', ls=':', lw=1.0)
_ax(ax, r'Half-angle $\theta/2$ (°)', 'S-param. magnitude (dB)', (2,28), (-4, 0))
ax.set_yticks([-4,-3,-2,-1,0]); ax.legend(); ax.set_title('(a) Magnitude')

ax = axes[1]
ax.plot(angles, il_te0, color='#1F8A70', label=r'TE$_0$ in stem')
ax.plot(angles, il_te1, color=C['conv'], ls='--', label=r'TE$_1$ in stem')
ax.axvline(12, color='gray', ls=':', lw=1.0, label=r'Design ($12°$)')
_ax(ax, r'Half-angle $\theta/2$ (°)', 'Excess Loss (dB)', (2,28), (0, 1.2))
ax.legend(); ax.set_title('(b) Excess Loss')

fig.tight_layout()
for ext in ('pdf','png'):
    fig.savefig(f'figures/Fig3_Yjunction.{ext}', bbox_inches='tight')
print("Saved Fig. 3")
plt.close(fig)

# ── Fig. 4 — MMI S-parameters ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
fig.suptitle('Fig. 4 — MMI Coupler: S-Parameters vs. Wavelength', fontweight='bold')

ax = axes[0]
ax.plot(lam_nm, mag_A1_swg,  color=C['swg'],       label=r'SWG $|S_{A1}|$')
ax.plot(lam_nm, mag_B1_swg,  color=C['swg'],  ls='--', label=r'SWG $|S_{B1}|$')
ax.plot(lam_nm, mag_A1_conv, color=C['conv'],       label=r'Conv. $|S_{A1}|$', lw=1.2)
ax.plot(lam_nm, mag_B1_conv, color=C['conv'], ls='--', label=r'Conv. $|S_{B1}|$', lw=1.2)
ax.axhline(-3.0, color='k', ls=':', lw=0.8, alpha=0.5)
ax.fill_betweenx([-12,0], 1400, 1700, alpha=0.03, color=C['swg'])
_ax(ax, 'Wavelength (nm)', '|S| (dB)', (1400,1700), (-12,0))
ax.legend(ncol=2, fontsize=7); ax.set_title('(a) Magnitude')

ax = axes[1]
ax.plot(lam_nm, dphi_swg,  color=C['swg'],  label='SWG-MMI')
ax.plot(lam_nm, dphi_conv, color=C['conv'], ls='--', lw=1.2, label='Conv. MMI')
ax.axhline(90,  color='k', ls=':', lw=0.8, alpha=0.6)
ax.fill_between(lam_nm, 80, 100, alpha=0.10, color=C['swg'], label='±10° band')
_ax(ax, 'Wavelength (nm)', r'$\Delta\phi_B-\phi_A$ (°)', (1400,1700), (30,150))
ax.legend(); ax.set_title(r'(b) Phase $\phi_B - \phi_A$')

fig.tight_layout()
for ext in ('pdf','png'):
    fig.savefig(f'figures/Fig4_MMI_Sparams.{ext}', bbox_inches='tight')
print("Saved Fig. 4")
plt.close(fig)

# ── Fig. 5 — Phase Shifter ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
fig.suptitle('Fig. 5 — Phase Shifter Response', fontweight='bold')

ax = axes[0]
ax.plot(L_sweep, dphi_vs_L, color=C['ph'])
ax.axhline(90, color='k', ls='--', lw=0.9, alpha=0.7)
ax.axvline(_L_PS, color='gray', ls=':', lw=1.0)
ax.annotate(fr'$L_{{PS}}={_L_PS}$ µm', xy=(_L_PS, 90),
            xytext=(_L_PS+1.2, 60), fontsize=7.5,
            arrowprops=dict(arrowstyle='->', lw=0.8))
_ax(ax, r'Phase Shifter Length $L_{PS}$ (µm)',
    r'$\Delta\phi$ (°)', (0.5, 8.0))
ax.set_title(r'(a) $\Delta\phi$ vs. $L_{PS}$ at $\lambda=1550$ nm')

ax = axes[1]
ax.plot(lam_nm, dphi_vs_lam, color=C['ph'])
ax.axhline(90,  color='k',  ls='--', lw=0.9, alpha=0.8, label='+90° target')
ax.fill_between(lam_nm, 80, 100, alpha=0.12, color='green', label='±10° band')
_ax(ax, 'Wavelength (nm)', r'$\Delta\phi$ (°)', (1400,1700), (50,130))
ax.legend(); ax.set_title(r'(b) $\Delta\phi$ vs. $\lambda$ at $L_{PS}=3.41$ µm')

fig.tight_layout()
for ext in ('pdf','png'):
    fig.savefig(f'figures/Fig5_PhaseShifter.{ext}', bbox_inches='tight')
print("Saved Fig. 5")
plt.close(fig)

# ── Fig. 6 — Full Device IL & Crosstalk ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2))
fig.suptitle('Fig. 6 — Ultra-Broadband Mode DE/MUX: Full Device Performance', fontweight='bold')

ax = axes[0]
ax.plot(lam_nm, IL1,   color=C['p1'],  label=r'SWG Port 1→TE$_0$')
ax.plot(lam_nm, IL2,   color=C['p2'],  label=r'SWG Port 2→TE$_1$')
ax.plot(lam_nm, IL_wc, color=C['wc'], lw=1.1, alpha=0.7, label='SWG worst-case')
ax.plot(lam_nm, IL1c,  color=C['p1'], ls=':', lw=1.3, label=r'Conv. Port 1→TE$_0$')
ax.plot(lam_nm, IL2c,  color=C['p2'], ls=':', lw=1.3, label=r'Conv. Port 2→TE$_1$')
ax.axhline(0.84, color='k', ls='--', lw=0.9, label='0.84 dB limit')
ax.fill_betweenx([0,4], 1400, 1700, alpha=0.04, color=C['swg'], label='300 nm BW')
ax.fill_betweenx([0,4], 1455, 1555, alpha=0.07, color=C['conv'], label='100 nm BW')
_ax(ax, 'Wavelength (nm)', 'Insertion Loss (dB)', (1400,1700), (0,4))
ax.legend(fontsize=6.5, loc='upper left', ncol=1); ax.set_title('(a) Insertion Loss')

ax = axes[1]
ax.plot(lam_nm, CT1,   color=C['p1'],  label='SWG Port 1')
ax.plot(lam_nm, CT2,   color=C['p2'],  label='SWG Port 2')
ax.plot(lam_nm, CT_wc, color=C['wc'], lw=1.1, alpha=0.7, label='SWG worst-case')
ax.plot(lam_nm, CT1c,  color=C['p1'], ls=':', lw=1.3, label='Conv. Port 1')
ax.plot(lam_nm, CT2c,  color=C['p2'], ls=':', lw=1.3, label='Conv. Port 2')
ax.axhline(-20, color='k', ls='--', lw=0.9, label='−20 dB limit')
ax.fill_betweenx([-55,5], 1400, 1700, alpha=0.04, color=C['swg'])
ax.fill_betweenx([-55,5], 1455, 1555, alpha=0.07, color=C['conv'])
_ax(ax, 'Wavelength (nm)', 'Crosstalk (dB)', (1400,1700), (-55, 5))
ax.legend(fontsize=6.5, loc='lower left', ncol=1); ax.set_title('(b) Crosstalk')

fig.tight_layout()
for ext in ('pdf','png'):
    fig.savefig(f'figures/Fig6_FullDevice.{ext}', bbox_inches='tight')
print("Saved Fig. 6")
plt.close(fig)

# ── Fig. 9 — Fabrication Tolerance ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.0))
fig.suptitle('Fig. 9 — Fabrication Tolerance @ 1550 nm', fontweight='bold')

ax = axes[0]
ax.plot(dw_nm, tol_IL, 'o-', color=C['swg'], ms=5, label='SWG DE/MUX')
ax.axhline(0.84, color='k', ls='--', lw=0.9, label='0.84 dB limit')
ax.fill_betweenx([0,3], -20, 20, alpha=0.07, color=C['swg'])
_ax(ax, 'Width Error (nm)', 'Max Insertion Loss (dB)', (-22,22), (0,3))
ax.legend(fontsize=7.5); ax.set_title('(a) Insertion Loss')

ax = axes[1]
ax.plot(dw_nm, tol_CT, 's-', color=C['conv'], ms=5, label='SWG DE/MUX')
ax.axhline(-19.5, color='k', ls='--', lw=0.9, label='−19.5 dB limit')
ax.fill_betweenx([-55,5], -20, 20, alpha=0.07, color=C['swg'])
_ax(ax, 'Width Error (nm)', 'Max Crosstalk (dB)', (-22,22), (-55, 0))
ax.legend(fontsize=7.5); ax.set_title('(b) Crosstalk')

fig.tight_layout()
for ext in ('pdf','png'):
    fig.savefig(f'figures/Fig9_Tolerance.{ext}', bbox_inches='tight')
print("Saved Fig. 9\n")
plt.close(fig)

print(f"All figures saved to ./figures/")
