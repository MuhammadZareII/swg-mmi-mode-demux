#!/usr/bin/env python3
"""
draw_structures.py  –  Corrected publication-quality structure figures
González-Andrade et al., IEEE Photonics Journal, Vol.10, No.2, 2018.

Fixes applied vs. previous version
------------------------------------
FigS1  • Y-junction drawn in correct orientation: two branches on LEFT
         (connecting to PS), single multimode stem on RIGHT (Port 3).
       • Port 3 is ONE multimode waveguide, not two wires.
       • Arm y-positions unified: ±y_arm = ±0.60 µm throughout
         (taper, PS, Y-junction branches all consistent).
       • Dimension arrows spread to avoid label overlap.

FigS2  • Port labels unified: Port 1/2 left, Port 1/2 right (same device).
       • Inset annotations kept inside inset axes.
       • W_wire dim-arrow moved clear of port stub.

FigS3  • W_I label fixed (was rendering as "W_l=0 µm").
       • Two vertical dim-arrows placed at different x offsets.
       • Cross-section inset repositioned to top-right, clear of labels.
       • Mode arrows placed at actual waveguide exits.

FigS4  • Y-junction drawn with FULL width tapering formula every segment
         (was: only k=0 was stem-width, k≥1 jumped to W_wire → disconnect).
       • Smooth stem→branch transition throughout.

FigS5  • Minor label and layout cleanup.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, Polygon
import os

os.makedirs('figures', exist_ok=True)

matplotlib.rcParams.update({
    'font.family'    : 'serif',
    'font.serif'     : ['Times New Roman', 'DejaVu Serif'],
    'font.size'      : 9,
    'axes.labelsize' : 9,
    'figure.dpi'     : 150,
    'savefig.dpi'    : 300,
})

# ── Colours ────────────────────────────────────────────────────────────────────
SI_COL  = '#1B4F8A'
SWG_COL = '#5B9BD5'
SIO2_COL= '#EEF3FA'
SUB_COL = '#D0DDEF'
ANN_COL = '#C0392B'
GRN_COL = '#1A7A50'
RED_COL = '#C0392B'

def _save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(f'figures/{name}.{ext}', bbox_inches='tight', dpi=300)
    print(f'  Saved {name}')
    plt.close(fig)

# ── Drawing helpers ────────────────────────────────────────────────────────────
def si_rect(ax, x, y, w, h, color=SI_COL, zorder=3):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color,
                            edgecolor='none', zorder=zorder))

def hdim(ax, x1, x2, y, label, fontsize=7.5, color='#444', pad=0.08, va='bottom'):
    """Horizontal double-headed dimension arrow with centred label."""
    ax.annotate('', xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle='<->', lw=0.9, color=color))
    dy = pad if va == 'bottom' else -pad
    ax.text(0.5*(x1+x2), y+dy, label, ha='center', va=va,
            fontsize=fontsize, color=color)

def vdim(ax, x, y1, y2, label, ha='right', fontsize=7.5, color='#444', pad=0.08):
    """Vertical double-headed dimension arrow with rotated label."""
    ax.annotate('', xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle='<->', lw=0.9, color=color))
    dx = -pad if ha == 'right' else pad
    ax.text(x+dx, 0.5*(y1+y2), label, ha=ha, va='center',
            fontsize=fontsize, color=color, rotation=90)

def draw_yj_body(ax, x0, L_YJ, y_branch, W_branch, W_stem,
                 N=120, color=SI_COL, reversed_dir=False):
    """
    Draw a Y-junction body as N thin rectangular slices.

    reversed_dir=False  →  stem on LEFT  (x=x0),   branches on RIGHT (x=x0+L_YJ)
    reversed_dir=True   →  branches on LEFT (x=x0), stem on RIGHT    (x=x0+L_YJ)

    y_branch : centre-to-centre separation at the branch end  (half = ±y_branch/2)
    W_branch : width of each branch
    W_stem   : width of the stem
    """
    for k in range(N):
        t_mid = (k + 0.5) / N            # 0 → 1 from left to right

        # t_stem: parameter that is 0 at the stem side and 1 at the branch side
        t_stem = t_mid if not reversed_dir else (1 - t_mid)

        # Branch centres move outward from 0 (stem) to ±y_branch/2
        yc_top = +(y_branch / 2) * np.sin(np.pi / 2 * t_stem)
        yc_bot = -(y_branch / 2) * np.sin(np.pi / 2 * t_stem)

        # Width tapers from W_stem (t_stem=0) to W_branch (t_stem=1)
        w_k = W_stem * (1 - t_stem) + W_branch * t_stem
        w_k = max(w_k, W_branch)

        x_lo = x0 + k * L_YJ / N
        x_hi = x0 + (k + 1) * L_YJ / N

        si_rect(ax, x_lo, yc_top - w_k / 2, x_hi - x_lo, w_k, color=color)
        si_rect(ax, x_lo, yc_bot - w_k / 2, x_hi - x_lo, w_k, color=color)


# ═══════════════════════════════════════════════════════════════════════════════
# FigS1 — Full Device Top-View
# ═══════════════════════════════════════════════════════════════════════════════
def draw_full_device():
    # ── Parameters ────────────────────────────────────────────────────────────
    Lambda  = 0.190           # SWG pitch (µm)
    DC      = 0.50
    W_I     = 0.50            # single-mode wire width
    W_MMI   = 3.25            # MMI width
    L_MMI   = 14.06           # 74 × Λ
    N_MMI   = 74
    W_A     = 1.00            # taper width at MMI face (per arm, symmetric)
    N_T     = 30
    L_T     = N_T * Lambda    # 5.70 µm
    W_PS    = 0.70            # upper PS arm peak width
    L_PS    = 3.41
    W_stem  = 1.00            # multimode stem (Port 3)
    L_YJ    = 7.14
    br_sep  = 1.20            # branch / PS arm centre-to-centre
    L_stub  = 2.00
    y_arm   = br_sep / 2      # = 0.60 µm  — arm centre (top) or (bottom)

    # x-coordinates of each section (left → right)
    x_t1    = 0.0             # left SWG taper start
    x_mmi   = x_t1 + L_T     # MMI start
    x_t2    = x_mmi + L_MMI  # right SWG taper start
    x_ps    = x_t2 + L_T     # PS start
    x_yj    = x_ps + L_PS    # Y-junction start
    x_p3    = x_yj + L_YJ    # Port 3 stub start

    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.set_facecolor(SIO2_COL)
    for sp in ax.spines.values():
        sp.set_edgecolor('#AAAAAA')

    # ── Port 1 & 2 stubs (left) ───────────────────────────────────────────────
    si_rect(ax, x_t1 - L_stub, +y_arm - W_I/2, L_stub, W_I)
    si_rect(ax, x_t1 - L_stub, -y_arm - W_I/2, L_stub, W_I)

    # ── SWG Taper (left) — symmetric expansion around ±y_arm ─────────────────
    for k in range(N_T):
        frac = (k + 0.5) / N_T
        w_k  = W_I + frac * (W_A - W_I)          # per-arm width
        x_lo = x_t1 + k * Lambda
        x_hi = x_lo + DC * Lambda
        # Top arm centred at +y_arm
        si_rect(ax, x_lo, +y_arm - w_k/2, x_hi-x_lo, w_k, color=SWG_COL)
        # Bottom arm centred at -y_arm
        si_rect(ax, x_lo, -y_arm - w_k/2, x_hi-x_lo, w_k, color=SWG_COL)

    # ── SWG-MMI (74 periods, full width) ─────────────────────────────────────
    for k in range(N_MMI):
        x_lo = x_mmi + k * Lambda
        x_hi = x_lo + DC * Lambda
        si_rect(ax, x_lo, -W_MMI/2, x_hi-x_lo, W_MMI, color=SWG_COL)
    ax.add_patch(Rectangle((x_mmi, -W_MMI/2), L_MMI, W_MMI,
                            facecolor='none', edgecolor=SI_COL,
                            lw=0.7, linestyle='--', zorder=5))

    # ── SWG Taper (right) — symmetric contraction ─────────────────────────────
    for k in range(N_T):
        frac = 1.0 - (k + 0.5) / N_T
        w_k  = W_I + frac * (W_A - W_I)
        x_lo = x_t2 + k * Lambda
        x_hi = x_lo + DC * Lambda
        si_rect(ax, x_lo, +y_arm - w_k/2, x_hi-x_lo, w_k, color=SWG_COL)
        si_rect(ax, x_lo, -y_arm - w_k/2, x_hi-x_lo, w_k, color=SWG_COL)

    # ── Phase Shifter ─────────────────────────────────────────────────────────
    # Lower arm: straight, centred at -y_arm
    si_rect(ax, x_ps, -y_arm - W_I/2, L_PS, W_I)
    # Upper arm: trapezoidal, centred at +y_arm
    N_ps = 60
    for k in range(N_ps):
        t = (k + 0.5) / N_ps
        w_k = W_I + (W_PS - W_I) * (1 - abs(2*t - 1))   # triangle shape
        x_lo = x_ps + k * L_PS / N_ps
        x_hi = x_ps + (k + 1) * L_PS / N_ps
        si_rect(ax, x_lo, +y_arm - w_k/2, x_hi-x_lo, w_k)

    # ── Y-Junction — REVERSED: branches LEFT (at x_yj), stem RIGHT (Port 3) ──
    # reversed_dir=True means branches on left, stem on right
    draw_yj_body(ax, x_yj, L_YJ,
                 y_branch=br_sep, W_branch=W_I, W_stem=W_stem,
                 reversed_dir=True, color=SI_COL)

    # ── Port 3 stub — single multimode waveguide ──────────────────────────────
    si_rect(ax, x_p3, -W_stem/2, L_stub, W_stem)

    # ── Port labels ───────────────────────────────────────────────────────────
    fs = 9
    ax.text(x_t1 - L_stub - 0.15, +y_arm, 'Port 1', ha='right', va='center',
            fontsize=fs, color=GRN_COL, fontweight='bold')
    ax.text(x_t1 - L_stub - 0.15, -y_arm, 'Port 2', ha='right', va='center',
            fontsize=fs, color=RED_COL, fontweight='bold')
    ax.text(x_p3 + L_stub + 0.15, 0, 'Port 3\n(TE₀ + TE₁)', ha='left', va='center',
            fontsize=fs - 0.5, color='#333333', fontweight='bold')

    # ── Component labels (below device) ───────────────────────────────────────
    y_lbl = -W_MMI/2 - 0.55
    ax.text(x_t1 + L_T/2,          y_lbl, 'SWG Taper', ha='center', va='top',
            fontsize=7.5, style='italic', color='#333')
    ax.text(x_mmi + L_MMI/2,       y_lbl,
            'SWG-MMI Coupler\n($W_{MMI}$=3.25 µm, $L_{MMI}$=14.06 µm)',
            ha='center', va='top', fontsize=8, color=SI_COL, fontweight='bold')
    ax.text(x_t2 + L_T/2,          y_lbl, 'SWG Taper', ha='center', va='top',
            fontsize=7.5, style='italic', color='#333')
    ax.text(x_ps + L_PS/2,         y_lbl, '90° Phase\nShifter',
            ha='center', va='top', fontsize=7.5, style='italic', color='#333')
    ax.text(x_yj + L_YJ/2,         y_lbl, 'Sym. Y-\nJunction',
            ha='center', va='top', fontsize=7.5, style='italic', color='#333')

    # ── Dimension arrows (above device, staggered to avoid overlap) ───────────
    y_d1 = W_MMI/2 + 0.30
    y_d2 = W_MMI/2 + 0.68
    hdim(ax, x_t1,  x_t1+L_T,     y_d1, '$L_T$=5.7 µm',      fontsize=7)
    hdim(ax, x_mmi, x_mmi+L_MMI,  y_d2, '$L_{MMI}$=14.06 µm', fontsize=7)
    hdim(ax, x_t2,  x_t2+L_T,     y_d1, '$L_T$',              fontsize=7)
    hdim(ax, x_ps,  x_ps+L_PS,    y_d1, '$L_{PS}$=3.41 µm',   fontsize=7)
    hdim(ax, x_yj,  x_yj+L_YJ,   y_d2, '$L_Y$=7.14 µm',      fontsize=7)
    vdim(ax, x_mmi - 0.45, -W_MMI/2, W_MMI/2, '$W_{MMI}$\n3.25 µm',
         ha='right', fontsize=7)

    # ── Scale bar ─────────────────────────────────────────────────────────────
    sb_x = x_p3 + L_stub - 0.3
    sb_y = -W_MMI/2 - 1.0
    ax.plot([sb_x-5, sb_x], [sb_y, sb_y], 'k-', lw=1.5)
    for xx in [sb_x-5, sb_x]:
        ax.plot([xx, xx], [sb_y-0.1, sb_y+0.1], 'k-', lw=1.2)
    ax.text(sb_x-2.5, sb_y-0.18, '5 µm', ha='center', va='top', fontsize=8)

    # ── Legend ────────────────────────────────────────────────────────────────
    leg = [mpatches.Patch(facecolor=SI_COL,   label='Silicon (Si)'),
           mpatches.Patch(facecolor=SWG_COL,  label='Si pillars (SWG region)'),
           mpatches.Patch(facecolor=SIO2_COL, label='SiO₂ cladding',
                          edgecolor='#AAAAAA')]
    ax.legend(handles=leg, loc='upper right', fontsize=8, framealpha=0.9)

    ax.set_xlim(x_t1 - L_stub - 0.9,  x_p3 + L_stub + 2.5)
    ax.set_ylim(-W_MMI/2 - 1.35,       W_MMI/2 + 1.10)
    ax.set_aspect('equal')
    ax.set_xlabel('Propagation direction, x (µm)')
    ax.set_ylabel('Transverse direction, y (µm)')
    ax.set_title(
        'Fig. S1 — Full Device Top-View: Ultra-Broadband SWG-Based Mode DE/MUX\n'
        r'(SOI, $\lambda$ = 1400–1700 nm; left: Ports 1 & 2 (single-mode),'
        r'  right: Port 3 (multimode, TE₀ + TE₁))',
        fontsize=9.5, fontweight='bold')
    fig.tight_layout()
    _save(fig, 'FigS1_FullDevice_TopView')


# ═══════════════════════════════════════════════════════════════════════════════
# FigS2 — SWG-MMI Zoomed Detail
# ═══════════════════════════════════════════════════════════════════════════════
def draw_swg_mmi_detail():
    Lambda  = 0.190;  DC = 0.50
    W_MMI   = 3.25;   W_wire = 0.50;  W_A = 1.00
    N_T = 14;  N_MMI = 22          # partial view for clarity
    L_T  = N_T * Lambda
    y_arm = 0.60                    # arm centre (consistent with FigS1)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_facecolor(SIO2_COL)

    # Left taper
    for k in range(N_T):
        frac = (k + 0.5) / N_T
        w_k  = W_wire + frac * (W_A - W_wire)
        x_lo = k * Lambda;  x_hi = x_lo + DC * Lambda
        si_rect(ax, x_lo, +y_arm - w_k/2, x_hi-x_lo, w_k, color=SWG_COL)
        si_rect(ax, x_lo, -y_arm - w_k/2, x_hi-x_lo, w_k, color=SWG_COL)

    # MMI body
    x_mmi = L_T
    for k in range(N_MMI):
        x_lo = x_mmi + k * Lambda;  x_hi = x_lo + DC * Lambda
        si_rect(ax, x_lo, -W_MMI/2, x_hi-x_lo, W_MMI, color=SWG_COL)

    # Right taper
    x_tr = x_mmi + N_MMI * Lambda
    for k in range(N_T):
        frac = 1.0 - (k + 0.5) / N_T
        w_k  = W_wire + frac * (W_A - W_wire)
        x_lo = x_tr + k * Lambda;  x_hi = x_lo + DC * Lambda
        si_rect(ax, x_lo, +y_arm - w_k/2, x_hi-x_lo, w_k, color=SWG_COL)
        si_rect(ax, x_lo, -y_arm - w_k/2, x_hi-x_lo, w_k, color=SWG_COL)

    # Port stubs
    x_end = x_tr + L_T
    for xs in [-1.5, x_end]:
        si_rect(ax, xs, +y_arm - W_wire/2, 1.5, W_wire)
        si_rect(ax, xs, -y_arm - W_wire/2, 1.5, W_wire)

    # ── Annotations ───────────────────────────────────────────────────────────
    # Period arrow — choose a pillar well inside the MMI
    k_ex = N_T + 4
    x_p  = x_mmi + k_ex * Lambda
    hdim(ax, x_p, x_p + Lambda,    W_MMI/2 + 0.28,
         r'$\Lambda$=190 nm', fontsize=8)
    hdim(ax, x_p, x_p + DC*Lambda, W_MMI/2 + 0.65,
         r'DC=50%', fontsize=8, color='#555')

    # MMI width
    vdim(ax, x_mmi - 0.5, -W_MMI/2, W_MMI/2,
         '$W_{MMI}$=3.25 µm', ha='right', fontsize=8)

    # Wire width — place to the far left, clear of stubs
    vdim(ax, -1.7, +y_arm - W_wire/2, +y_arm + W_wire/2,
         '$W_{wire}$\n=0.50 µm', ha='right', fontsize=7.5)

    # Taper bracket and label
    ax.annotate('', xy=(L_T, W_MMI/2 + 0.12), xytext=(0, W_MMI/2 + 0.12),
                arrowprops=dict(arrowstyle='-', lw=1.1, color='#888',
                                connectionstyle='bar,fraction=-0.25'))
    ax.text(L_T/2, W_MMI/2 + 0.52,
            'SWG Taper  ($N_T$=30 periods)', ha='center',
            fontsize=8, style='italic', color='#333')

    ax.annotate('', xy=(x_tr + L_T, W_MMI/2 + 0.12),
                xytext=(x_tr, W_MMI/2 + 0.12),
                arrowprops=dict(arrowstyle='-', lw=1.1, color='#888',
                                connectionstyle='bar,fraction=-0.25'))
    ax.text(x_tr + L_T/2, W_MMI/2 + 0.52,
            'SWG Taper', ha='center', fontsize=8, style='italic', color='#333')

    ax.text(x_mmi + N_MMI*Lambda/2, -W_MMI/2 - 0.55,
            'SWG-MMI Multimode Section\n'
            '($N_{MMI}$=74 periods,  $L_{MMI}$=14.06 µm)',
            ha='center', fontsize=8.5, color=SI_COL, fontweight='bold')

    # ── Inset: one grating period ──────────────────────────────────────────────
    axin = ax.inset_axes([0.38, 0.60, 0.18, 0.32])
    axin.set_facecolor(SIO2_COL)
    axin.set_xlim(-0.02, Lambda + 0.02)
    axin.set_ylim(-0.06, 0.23)
    w_pil = DC * Lambda
    g_pil = Lambda - w_pil
    si_rect(axin, 0, 0, w_pil, 0.17, color=SWG_COL)
    # Gap arrow
    axin.annotate('', xy=(Lambda, 0.085), xytext=(w_pil, 0.085),
                  arrowprops=dict(arrowstyle='<->', lw=0.8, color='#333'))
    axin.text(w_pil + g_pil/2, 0.115, 'gap\n(SiO₂)',
              ha='center', fontsize=6, color='#333')
    # Pillar arrow
    axin.annotate('', xy=(w_pil, -0.04), xytext=(0, -0.04),
                  arrowprops=dict(arrowstyle='<->', lw=0.8, color='#333'))
    axin.text(w_pil/2, -0.055, 'Si pillar',
              ha='center', fontsize=6, color='#333')
    axin.set_xticks([]); axin.set_yticks([])
    axin.set_title('1 period', fontsize=7)
    ax.indicate_inset_zoom(axin, edgecolor='#777', lw=0.8)

    # ── Port labels (consistent naming with FigS1) ────────────────────────────
    ax.text(-1.65, +y_arm, 'Port 1', ha='right', va='center',
            fontsize=9, color=GRN_COL, fontweight='bold')
    ax.text(-1.65, -y_arm, 'Port 2', ha='right', va='center',
            fontsize=9, color=RED_COL, fontweight='bold')
    ax.text(x_end + 1.65, +y_arm, 'Port 1', ha='left', va='center',
            fontsize=9, color=GRN_COL, fontweight='bold')
    ax.text(x_end + 1.65, -y_arm, 'Port 2', ha='left', va='center',
            fontsize=9, color=RED_COL, fontweight='bold')

    ax.set_xlim(-2.1, x_end + 2.2)
    ax.set_ylim(-W_MMI/2 - 1.1, W_MMI/2 + 1.0)
    ax.set_aspect('equal')
    ax.set_xlabel('x (µm)');  ax.set_ylabel('y (µm)')
    ax.set_title(
        'Fig. S2 — SWG-MMI Coupler Detail (Top View)\n'
        r'$\Lambda$=190 nm, DC=50%, $W_{MMI}$=3.25 µm, 74 periods (22 shown)',
        fontweight='bold', fontsize=9.5)
    fig.tight_layout()
    _save(fig, 'FigS2_SWGMMI_Detail')


# ═══════════════════════════════════════════════════════════════════════════════
# FigS3 — Phase Shifter Detail
# ═══════════════════════════════════════════════════════════════════════════════
def draw_phase_shifter():
    W_I    = 0.50     # lower (reference) arm width
    W_PS   = 0.70     # upper arm peak width
    L_PS   = 3.41
    y_arm  = 0.65     # arm centre magnitude  (centre-to-centre = 1.30 µm)
    L_stub = 1.20

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.set_facecolor(SIO2_COL)

    y_up = +y_arm
    y_lo = -y_arm

    # ── Lower arm (reference): straight wire ───────────────────────────────────
    si_rect(ax, -L_stub, y_lo - W_I/2, L_stub + L_PS + L_stub, W_I)

    # ── Upper arm: input/output stubs + trapezoidal body ──────────────────────
    si_rect(ax, -L_stub, y_up - W_I/2, L_stub, W_I)   # input stub
    si_rect(ax, +L_PS,   y_up - W_I/2, L_stub, W_I)   # output stub
    N = 100
    for k in range(N):
        t    = (k + 0.5) / N
        w_k  = W_I + (W_PS - W_I) * (1 - abs(2*t - 1))   # ramp up then down
        x_lo = k * L_PS / N;  x_hi = (k + 1) * L_PS / N
        si_rect(ax, x_lo, y_up - w_k/2, x_hi - x_lo, w_k)

    # ── Dimension: L_PS ───────────────────────────────────────────────────────
    hdim(ax, 0, L_PS, y_up + W_PS/2 + 0.22, '$L_{PS}$ = 3.41 µm',
         fontsize=8.5)

    # ── Dimensions: arm widths (at different x offsets to avoid overlap) ──────
    # W_PS at the arm peak (centre of PS)
    vdim(ax, L_PS/2, y_up - W_PS/2, y_up + W_PS/2,
         '$W_{PS}$ = 0.70 µm', ha='right', fontsize=8, pad=0.10)

    # W_I for lower arm — placed to the LEFT of the stub
    vdim(ax, -L_stub - 0.22, y_lo - W_I/2, y_lo + W_I/2,
         '$W_{I}$ = 0.50 µm', ha='right', fontsize=8, pad=0.10)

    # W_I for upper arm (wire width at stub) — to the right
    vdim(ax, L_PS + L_stub + 0.22, y_up - W_I/2, y_up + W_I/2,
         '$W_{I}$', ha='left', fontsize=8, pad=0.10)

    # d_sep — placed further left than W_I arrow
    vdim(ax, -L_stub - 0.65, y_lo, y_up,
         '$d_{sep}$ = 1.30 µm', ha='right', fontsize=8, pad=0.10)

    # ── Arm labels ─────────────────────────────────────────────────────────────
    ax.text(L_PS/2, y_up,
            r'Upper arm: $n_{eff}^{upper} > n_{eff}^{lower}$' + '\n'
            r'$\Rightarrow \Delta\phi = +90°$ @ $\lambda$ = 1550 nm',
            ha='center', va='center', fontsize=8, color='white',
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=SI_COL, alpha=0.88))

    ax.text(L_PS/2, y_lo,
            'Lower arm: reference  ($W_{I}$ = 0.50 µm)',
            ha='center', va='center', fontsize=8, color='white',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#3A6EA5', alpha=0.85))

    # ── Port / mode labels ────────────────────────────────────────────────────
    ax.text(-L_stub - 0.18, y_up, 'TE₀ in',
            ha='right', va='center', fontsize=9, color=GRN_COL, fontweight='bold')
    ax.text(-L_stub - 0.18, y_lo, 'TE₀ in',
            ha='right', va='center', fontsize=9, color=RED_COL, fontweight='bold')
    ax.text(L_PS + L_stub + 0.18, y_up, 'TE₀ out\n(+90° lag)',
            ha='left', va='center', fontsize=8.5, color=GRN_COL, fontweight='bold')
    ax.text(L_PS + L_stub + 0.18, y_lo, 'TE₀ out\n(reference)',
            ha='left', va='center', fontsize=8.5, color=RED_COL, fontweight='bold')

    # Mode arrows at waveguide exits
    for yc, col in [(y_up, GRN_COL), (y_lo, RED_COL)]:
        ax.annotate('', xy=(L_PS + L_stub + 0.05, yc),
                    xytext=(L_PS + 0.90, yc),
                    arrowprops=dict(arrowstyle='->', lw=1.2, color=col))

    # ── Cross-section inset (top-right, clear of arm labels) ──────────────────
    axin = ax.inset_axes([0.72, 0.60, 0.24, 0.36])
    axin.set_facecolor(SUB_COL)
    axin.add_patch(Rectangle((-0.5, -0.28), 1.0, 0.28,
                              facecolor=SUB_COL, edgecolor='#8899BB', lw=0.6))
    axin.text(0, -0.14, 'SiO₂ substrate', ha='center', fontsize=5.5, color='#445')
    axin.add_patch(Rectangle((-0.22, 0), 0.44, 0.22,
                              facecolor=SI_COL, edgecolor='none'))
    axin.text(0, 0.11, 'Si 220 nm', ha='center', fontsize=5.5,
              color='white', fontweight='bold')
    axin.add_patch(Rectangle((-0.5, 0.22), 1.0, 0.22,
                              facecolor='#DDEEFF', edgecolor='#AABBCC', lw=0.4))
    axin.text(0, 0.28, 'SiO₂ clad', ha='center', fontsize=5.5, color='#445')
    axin.set_xlim(-0.55, 0.55);  axin.set_ylim(-0.32, 0.47)
    axin.set_xticks([]);  axin.set_yticks([])
    axin.set_title('Cross-section', fontsize=6.5)

    ax.set_xlim(-L_stub - 1.3,  L_PS + L_stub + 2.0)
    ax.set_ylim(-y_arm - 0.90,  y_arm + 0.85)
    ax.set_aspect('equal')
    ax.set_xlabel('x (µm)');  ax.set_ylabel('y (µm)')
    ax.set_title(
        'Fig. S3 — Phase Shifter Detail (Top View)\n'
        r'$W_{I}$=0.50 µm (lower), $W_{PS}$=0.70 µm (upper peak),'
        r'  $L_{PS}$=3.41 µm  →  $\Delta\phi$=+90° at $\lambda$=1550 nm',
        fontweight='bold', fontsize=9)
    fig.tight_layout()
    _save(fig, 'FigS3_PhaseShifter_Detail')


# ═══════════════════════════════════════════════════════════════════════════════
# FigS4 — Symmetric Y-Junction Detail
# ═══════════════════════════════════════════════════════════════════════════════
def draw_yjunction():
    W_stem  = 1.00    # stem width
    W_wire  = 0.50    # branch width
    br_sep  = 1.50    # branch centre-to-centre at output
    L_YJ    = 7.14
    L_stub  = 1.80

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_facecolor(SIO2_COL)

    y_top = +br_sep / 2    # +0.75 µm
    y_bot = -br_sep / 2    # -0.75 µm

    # ── Stem stub (left) ──────────────────────────────────────────────────────
    si_rect(ax, -L_stub, -W_stem/2, L_stub, W_stem)

    # ── Y-junction body: stem LEFT → branches RIGHT ───────────────────────────
    # Uses draw_yj_body with reversed_dir=False (stem on left, branches on right)
    draw_yj_body(ax, 0, L_YJ,
                 y_branch=br_sep, W_branch=W_wire, W_stem=W_stem,
                 reversed_dir=False, N=150)

    # ── Branch output stubs (right) ───────────────────────────────────────────
    si_rect(ax, L_YJ, y_top - W_wire/2, L_stub, W_wire)
    si_rect(ax, L_YJ, y_bot - W_wire/2, L_stub, W_wire)

    # ── Half-angle annotation ─────────────────────────────────────────────────
    theta   = np.radians(12)
    r_arc   = 1.8
    angs    = np.linspace(0, theta, 40)
    ax.plot(L_YJ*0.60 + r_arc*np.cos(angs),
             r_arc*np.sin(angs), color=ANN_COL, lw=1.0, ls='--')
    ax.annotate(r'$\theta$/2 = 12°',
                xy=(L_YJ*0.60 + r_arc*np.cos(theta), r_arc*np.sin(theta)),
                xytext=(L_YJ*0.60 + r_arc*np.cos(theta) + 0.7,
                        r_arc*np.sin(theta) + 0.25),
                fontsize=8.5, color=ANN_COL,
                arrowprops=dict(arrowstyle='->', lw=0.8, color=ANN_COL))

    # ── Dimension arrows ──────────────────────────────────────────────────────
    hdim(ax, 0, L_YJ, y_top + W_wire/2 + 0.35, '$L_Y$ = 7.14 µm', fontsize=8.5)

    vdim(ax, -L_stub - 0.3, -W_stem/2, W_stem/2,
         '$W_{stem}$\n= 1.0 µm', ha='right', fontsize=8)

    vdim(ax, L_YJ + L_stub + 0.25, y_bot, y_top,
         '$d_{sep}$ = 1.5 µm', ha='left', fontsize=8)

    vdim(ax, L_YJ + L_stub + 0.65, y_top - W_wire/2, y_top + W_wire/2,
         '$W_I$\n= 0.5 µm', ha='left', fontsize=7.5, color='#666')

    # ── Mode label in stem ────────────────────────────────────────────────────
    ax.text(-L_stub/2, 0, 'TE₀ or TE₁', ha='center', va='center',
            fontsize=8, color='white', fontweight='bold')

    # ── Port labels ───────────────────────────────────────────────────────────
    ax.text(-L_stub - 0.2, 0, 'Port 3', ha='right', va='center',
            fontsize=9, color='#333333', fontweight='bold')
    ax.text(L_YJ + L_stub + 0.2, y_top, 'Port C',
            ha='left', va='center', fontsize=9, color=GRN_COL, fontweight='bold')
    ax.text(L_YJ + L_stub + 0.2, y_bot, 'Port D',
            ha='left', va='center', fontsize=9, color=RED_COL, fontweight='bold')

    # ── Operation summary ─────────────────────────────────────────────────────
    op = ('DEMUX: TE₀ at Port 3 → in-phase TE₀ at C & D\n'
          '          TE₁ at Port 3 → anti-phase TE₀ at C & D\n'
          'MUX:   in-phase TE₀ at C, D → TE₀ at Port 3\n'
          '          anti-phase TE₀ at C, D → TE₁ at Port 3')
    ax.text(L_YJ*0.42, y_bot - 0.65, op, ha='center', va='top',
            fontsize=7.5, style='italic', color='#333',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#EEF5FF',
                      edgecolor='#AABBDD', lw=0.7))

    ax.set_xlim(-L_stub - 1.2,  L_YJ + L_stub + 1.8)
    ax.set_ylim(-br_sep - 1.05, br_sep + 0.95)
    ax.set_aspect('equal')
    ax.set_xlabel('x (µm)');  ax.set_ylabel('y (µm)')
    ax.set_title(
        'Fig. S4 — Symmetric Y-Junction Detail (Top View)\n'
        r'$W_{stem}$=1.0 µm,  $\theta$/2=12°,  $L_Y$=7.14 µm,  '
        r'branch sep.=1.5 µm',
        fontweight='bold', fontsize=9.5)
    fig.tight_layout()
    _save(fig, 'FigS4_Yjunction_Detail')


# ═══════════════════════════════════════════════════════════════════════════════
# FigS5 — SOI Cross-Section & Effective Medium
# ═══════════════════════════════════════════════════════════════════════════════
def draw_cross_section():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.5))

    # ── Left: SOI wire cross-section ──────────────────────────────────────────
    ax1.set_facecolor('white')
    w_si  = 500;  h_si  = 220
    h_sub = 280;  h_clad = 280

    # Substrate (BOX)
    ax1.add_patch(Rectangle((-600, -h_sub), 1200, h_sub,
                              facecolor='#D0DDEF', edgecolor='#8899BB', lw=0.7))
    ax1.text(0, -h_sub/2, 'SiO₂ Buried Oxide (BOX)',
             ha='center', va='center', fontsize=8, color='#445')

    # Si core
    ax1.add_patch(Rectangle((-w_si/2, 0), w_si, h_si,
                              facecolor=SI_COL, edgecolor='none'))
    ax1.text(0, h_si/2, 'Si  220 nm',
             ha='center', va='center', fontsize=8, color='white', fontweight='bold')

    # SiO2 cladding (sides)
    for xp, wp in [(-600, 600 - w_si/2), (w_si/2, 600 - w_si/2)]:
        ax1.add_patch(Rectangle((xp, 0), wp, h_si,
                                  facecolor='#E8F0FA', edgecolor='none'))
    # SiO2 cladding (top)
    ax1.add_patch(Rectangle((-600, h_si), 1200, h_clad,
                              facecolor='#E8F0FA', edgecolor='none'))
    ax1.text(0, h_si + h_clad/2, 'SiO₂ Cladding',
             ha='center', va='center', fontsize=8, color='#445')

    # TE0 mode profile
    y_m  = np.linspace(-h_sub, h_si + h_clad, 300)
    Ex   = np.exp(-((y_m - h_si/2) / (h_si * 0.62))**2)
    ax1.plot(Ex * 240, y_m, 'r-', lw=1.8, label='|$E_x$| (TE₀)', zorder=8)
    ax1.fill_betweenx(y_m, 0, Ex * 240, alpha=0.15, color='red', zorder=7)

    # Dimension arrows
    ax1.annotate('', xy=(w_si/2 + 30, h_si), xytext=(w_si/2 + 30, 0),
                 arrowprops=dict(arrowstyle='<->', lw=0.9, color='#444'))
    ax1.text(w_si/2 + 100, h_si/2, '220 nm',
             fontsize=7.5, va='center', color='#444')

    ax1.annotate('', xy=(w_si/2, -h_sub - 25), xytext=(-w_si/2, -h_sub - 25),
                 arrowprops=dict(arrowstyle='<->', lw=0.9, color='#444'))
    ax1.text(0, -h_sub - 65, '500 nm',
             ha='center', fontsize=7.5, color='#444')

    ax1.set_xlim(-640, 580);  ax1.set_ylim(-h_sub - 85, h_si + h_clad + 20)
    ax1.set_xlabel('y (nm)');  ax1.set_ylabel('z (nm)')
    ax1.set_title('(a) SOI Wire Cross-Section\n(500 × 220 nm single-mode waveguide)',
                  fontsize=9, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_xticks([-400, -200, 0, 200, 400])
    ax1.set_yticks([-200, 0, 220, 440])

    # ── Right: Conventional vs SWG effective medium ───────────────────────────
    ax2.set_facecolor('white')

    def wg_stack(ax, xc, title, n_core_txt, color, h=220):
        ax.add_patch(Rectangle((xc-200, -280), 400, 280,
                                facecolor='#D0DDEF', edgecolor='#8899BB', lw=0.6))
        ax.add_patch(Rectangle((xc-200, 0), 400, h,
                                facecolor=color, edgecolor='none'))
        ax.add_patch(Rectangle((xc-200, h), 400, 280,
                                facecolor='#E8F0FA', edgecolor='none', alpha=0.8))
        ax.text(xc, h/2, n_core_txt,
                ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        ax.text(xc, h + 160, title,
                ha='center', va='center', fontsize=8.5, fontweight='bold', color='#333')

    wg_stack(ax2, -290, 'Conventional\n($n$ = 3.48)', '$n_{Si}$ = 3.48', SI_COL)
    wg_stack(ax2, +290, 'SWG Effective\nMedium (EMT)',
             '$n_∥$ = 2.66\n$n_⊥$ = 1.89', SWG_COL)

    ax2.annotate('', xy=(90, 110), xytext=(-90, 110),
                 arrowprops=dict(arrowstyle='->', lw=1.5, color=ANN_COL))
    ax2.text(0, 155, 'SWG\nengineering', ha='center', va='bottom',
             fontsize=8, color=ANN_COL, fontweight='bold')

    ax2.text(-290, -150, '$n_{SiO_2}$ = 1.44',
             ha='center', fontsize=8, color='#556')
    ax2.text(+290, -150, '$n_{SiO_2}$ = 1.44',
             ha='center', fontsize=8, color='#556')

    ax2.text(0, -255,
             r'EMT: $\varepsilon_\parallel = DC\cdot\varepsilon_{Si}'
             r'+(1-DC)\cdot\varepsilon_{SiO_2}$'
             '\n'
             r'$\Rightarrow$ Engineered dispersion, flat $L_\pi$ across 300 nm BW',
             ha='center', va='center', fontsize=8, color='#333',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#EEF5FF',
                       edgecolor='#AABBDD', lw=0.7))

    ax2.set_xlim(-540, 540);  ax2.set_ylim(-310, 570)
    ax2.set_xticks([]);  ax2.set_yticks([])
    ax2.set_title('(b) Effective Medium Theory (EMT)\n'
                  r'SWG: $\Lambda$=190 nm, DC=50%',
                  fontsize=9, fontweight='bold')

    fig.suptitle(
        r'Fig. S5 — SOI Platform & SWG Effective Medium  '
        r'($n_{Si}$=3.476, $n_{SiO_2}$=1.444 @ $\lambda$=1.55 µm)',
        fontsize=10, fontweight='bold')
    fig.tight_layout()
    _save(fig, 'FigS5_CrossSection')


# ═══════════════════════════════════════════════════════════════════════════════
print('Drawing device structures …')
draw_full_device()
draw_swg_mmi_detail()
draw_phase_shifter()
draw_yjunction()
draw_cross_section()
print('\nAll structure figures saved to ./figures/')
