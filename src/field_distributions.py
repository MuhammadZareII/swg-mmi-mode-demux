"""
Field Distribution Figures — Figs 7 & 8
González-Andrade et al., IEEE Photonics Journal, 2018

Layout (matches paper):
  Z axis: vertical, 0 µm (bottom) → ~40 µm (top)
  X axis: horizontal, -2 µm → +2 µm
  Port 3 (multimode stem) at TOP (Z ≈ 40 µm)
  Ports 1 & 2 (single-mode outputs) at BOTTOM (Z = 0)

Signal flows TOP → BOTTOM in DEMUX direction.

Sections (bottom to top):
  [0,   2   ]  Output stubs       (Ports 1 & 2)
  [2,   7.7 ]  Output SWG taper
  [7.7, 21.76]  SWG-MMI coupler
  [21.76,27.46] Input SWG taper
  [27.46,30.87] Phase shifter
  [30.87,38.01] Symmetric Y-junction
  [38.01,40.01] Input stub         (Port 3)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def gaussian_filter(arr, sigma):
    """Simple separable Gaussian blur (replaces scipy)."""
    from numpy.fft import fft2, ifft2, fftfreq
    ny, nx = arr.shape if arr.ndim == 2 else (arr.shape[0], arr.shape[1])
    # Use a simple box-convolve approximation via repeated application
    s = sigma if hasattr(sigma, '__len__') else [sigma, sigma]
    out = arr.copy().astype(float)
    for ax_idx, sg in enumerate(s):
        if sg <= 0:
            continue
        kernel_size = max(1, int(6 * sg + 1)) | 1  # odd
        half = kernel_size // 2
        t = np.arange(-half, half + 1, dtype=float)
        k = np.exp(-t**2 / (2 * sg**2))
        k /= k.sum()
        # convolve along axis ax_idx
        if ax_idx == 0:
            for j in range(out.shape[1]):
                out[:, j] = np.convolve(out[:, j], k, mode='same')
        else:
            for i in range(out.shape[0]):
                out[i, :] = np.convolve(out[i, :], k, mode='same')
    return out
import os, warnings
warnings.filterwarnings('ignore')

OUT = './figures'
os.makedirs(OUT, exist_ok=True)

# ── Publication style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        9,
    'axes.labelsize':   9,
    'axes.titlesize':   8,
    'xtick.labelsize':  8,
    'ytick.labelsize':  8,
    'legend.fontsize':  8,
})

# ── Physical parameters (µm) ──────────────────────────────────────────────────
W_stem    = 1.00    # multimode stem (Port 3)
W_I       = 0.50    # single-mode wire
W_MMI     = 3.25    # MMI width
W_PS_up   = 0.70    # upper PS arm (wider)
L_T       = 5.70    # SWG taper length
L_MMI     = 14.06   # SWG-MMI length
L_PS      = 3.41    # phase shifter length
L_YJ      = 7.14    # Y-junction length
L_stub    = 2.00    # input/output stubs
LAM_C     = 1.55    # design wavelength

# Section z-boundaries (z increases bottom → top)
Z0  = 0.0
Z1  = Z0 + L_stub               #  2.00  end of output stub
Z2  = Z1 + L_T                  #  7.70  end of output taper
Z3  = Z2 + L_MMI                # 21.76  end of MMI
Z4  = Z3 + L_T                  # 27.46  end of input taper
Z5  = Z4 + L_PS                 # 30.87  end of PS
Z6  = Z5 + L_YJ                 # 38.01  end of Y-junction
Z7  = Z6 + L_stub               # 40.01  Port 3 (top)

# Port/arm positions
y_port   = W_MMI / 6            # ±0.542 µm  — standard 2×2 MMI port positions
y_arm    = y_port               # PS arm centres (match MMI ports)

# Calibrated SWG-MMI beat length
Lpi_0   = 9.373                  # µm at 1.55 µm
N_si    = 3.476
N_sio2  = 1.444

def Lpi(lam):
    """Beat length of SWG-MMI (near-flat dispersion)."""
    return Lpi_0 * (1.0 + 0.02 * (lam - LAM_C))   # very weak dispersion

def neff_wire(lam, W):
    """Approximate effective index of Si wire (TE mode)."""
    V = np.pi * W / lam * np.sqrt(N_si**2 - N_sio2**2)
    return N_sio2 + (N_si - N_sio2) * V**2 / (2 + V**2)

def delta_phi_ps(lam):
    """PS relative phase shift (upper – lower arm), calibrated to π/2 at 1.55 µm."""
    n_up  = neff_wire(lam, W_PS_up)
    n_low = neff_wire(lam, W_I)
    raw   = 2 * np.pi * (n_up - n_low) * L_PS / lam
    # calibrate so Δφ = π/2 at design wavelength
    raw_c = 2 * np.pi * (neff_wire(LAM_C, W_PS_up) - neff_wire(LAM_C, W_I)) * L_PS / LAM_C
    return raw * (np.pi / 2) / raw_c

# ── Grid ──────────────────────────────────────────────────────────────────────
NX = 250    # transverse (x): −2 … +2 µm
NZ = 700    # propagation (z): 0 … Z7 µm

x_ax = np.linspace(-2.0,  2.0, NX)
z_ax = np.linspace( Z0,   Z7,  NZ)

# ── Helpers ───────────────────────────────────────────────────────────────────
def gauss(x, x0, w, pw=2):
    """Super-Gaussian mode profile."""
    return np.exp(-((x - x0)**2 / w**2)**pw)

def hermite_gauss1(x, x0, w):
    """First Hermite-Gaussian (TE1-like antisymmetric profile)."""
    u = (x - x0) / w
    return u * np.exp(-u**2)

# ── Waveguide envelope mask ───────────────────────────────────────────────────
def wg_envelope(ix_arr, zv):
    """
    Returns a 1-D amplitude envelope (soft waveguide mask) at propagation
    position zv, for the transverse coordinate array x_ax.
    """
    x = x_ax

    if zv >= Z6:                          # ── input stub / Port 3
        return gauss(x, 0.0, W_stem / 2, pw=4)

    elif zv >= Z5:                        # ── Y-junction
        t = (Z6 - zv) / L_YJ             # 0 at top of YJ, 1 at bottom
        yc_top =  y_arm * t
        yc_bot = -y_arm * t
        w_cur  =  W_stem / 2 * (1 - t) + W_I / 2 * t
        return np.clip(gauss(x,  yc_top, w_cur, pw=3) +
                       gauss(x,  yc_bot, w_cur, pw=3), 0, 1)

    elif zv >= Z4:                        # ── phase shifter
        return (gauss(x, +y_arm, W_PS_up / 2, pw=4) +
                gauss(x, -y_arm, W_I    / 2, pw=4))

    elif zv >= Z3:                        # ── input SWG taper
        t = (Z4 - zv) / L_T              # 0 at top, 1 at bottom (MMI entry)
        yc_top =  y_arm * (1 - t)
        yc_bot = -y_arm * (1 - t)
        w_cur  =  W_I / 2 * (1 - t) + W_MMI / 2 * t
        env = np.clip(gauss(x, yc_top, w_cur, pw=2) +
                      gauss(x, yc_bot, w_cur, pw=2), 0, 1)
        return env * (np.abs(x) < W_MMI / 2 + 0.05)

    elif zv >= Z2:                        # ── SWG-MMI
        return (np.abs(x) < W_MMI / 2).astype(float)

    elif zv >= Z1:                        # ── output SWG taper
        t = (zv - Z1) / L_T              # 0 at bottom, 1 at top (MMI exit)
        yc_top =  y_port * (1 - t)
        yc_bot = -y_port * (1 - t)
        w_cur  =  W_I / 2 * (1 - t) + W_MMI / 2 * t
        env = np.clip(gauss(x, yc_top, w_cur, pw=2) +
                      gauss(x, yc_bot, w_cur, pw=2), 0, 1)
        return env * (np.abs(x) < W_MMI / 2 + 0.05)

    else:                                 # ── output stub / Ports 1 & 2
        return (gauss(x, +y_port, W_I / 2, pw=4) +
                gauss(x, -y_port, W_I / 2, pw=4))


# ── Field builder ─────────────────────────────────────────────────────────────
def build_field(lam, mode='TE0'):
    """
    Return 2-D intensity array I(NX, NZ) = |E(x,z)|² normalised to peak=1.
    Light propagates from TOP (Port 3, z=Z7) to BOTTOM (Ports 1&2, z=0).
    """
    E = np.zeros((NX, NZ), dtype=complex)
    k0   = 2 * np.pi / lam
    nw   = neff_wire(lam, W_I)
    nw_u = neff_wire(lam, W_PS_up)
    Lp   = Lpi(lam)

    # ── Y-junction split coefficients ─────────────────────────────────────────
    if mode == 'TE0':
        # TE0 → in-phase split
        a_top, a_bot = 1/np.sqrt(2)+0j,  1/np.sqrt(2)+0j
    else:
        # TE1 → anti-phase split
        a_top, a_bot = 1/np.sqrt(2)+0j, -1/np.sqrt(2)+0j

    # ── Phase accumulated in the PS ────────────────────────────────────────────
    # Extra phase in upper arm relative to lower (positive → upper lags)
    dphi = delta_phi_ps(lam)              # ≈ +π/2 at design wavelength

    # At end of PS (entering MMI taper), arm phases relative to a common reference:
    phi_top_ps = k0 * nw_u * L_PS        # upper arm propagation
    phi_bot_ps = k0 * nw   * L_PS        # lower arm propagation
    # Also include Y-junction propagation (common path, same for both arms):
    phi_yj     = k0 * nw   * L_YJ

    A_top_mmi  = a_top * np.exp(1j * (phi_yj + phi_top_ps))
    A_bot_mmi  = a_bot * np.exp(1j * (phi_yj + phi_bot_ps))

    # ── MMI mode coefficients ──────────────────────────────────────────────────
    # Symmetric (TE0-like) and antisymmetric (TE1-like) modes of the MMI waveguide
    # c0: symmetric excitation,  c1: antisymmetric excitation
    c0 = A_top_mmi + A_bot_mmi           # excites even  mode (ψ₀)
    c1 = A_top_mmi - A_bot_mmi           # excites odd   mode (ψ₁)

    # Beat between the two lowest MMI modes
    dBeta = np.pi / Lp                   # β₀ − β₁
    beta_avg = k0 * 2.3                  # typical average neff in MMI

    # ── Output amplitudes (from MMI S-matrix at z=Z2) ─────────────────────────
    Phi_mmi = dBeta * L_MMI              # ≈ 1.5π at design wavelength
    e = np.exp(1j * Phi_mmi)
    A_out1 = 0.5 * ((1 + e) * A_top_mmi + (1 - e) * A_bot_mmi)
    A_out2 = 0.5 * ((1 - e) * A_top_mmi + (1 + e) * A_bot_mmi)

    # ── Loop over z columns ───────────────────────────────────────────────────
    for iz, zv in enumerate(z_ax):

        # ── PORT 3 / INPUT STUB ───────────────────────────────────────────────
        if zv >= Z6:
            s   = Z7 - zv                # distance from Port 3 (increases downward)
            phi = k0 * nw * s
            if mode == 'TE0':
                prof = gauss(x_ax, 0, W_stem / 3)
            else:
                prof = hermite_gauss1(x_ax, 0, W_stem / 3.5)
            E[:, iz] = prof * np.exp(1j * phi)

        # ── Y-JUNCTION ────────────────────────────────────────────────────────
        elif zv >= Z5:
            t   = (Z6 - zv) / L_YJ      # 0 = top of YJ, 1 = bottom
            s   = Z7 - zv
            phi = k0 * nw * s

            yc_t =  y_arm * t
            yc_b = -y_arm * t
            w_cur = W_stem / 3 * (1 - t) + W_I / 3.5 * t

            if mode == 'TE0':
                stem_p   = gauss(x_ax, 0, W_stem / 3)
                branch_p = (a_top * gauss(x_ax, yc_t, w_cur) +
                            a_bot * gauss(x_ax, yc_b, w_cur))
            else:
                stem_p   = hermite_gauss1(x_ax, 0, W_stem / 3.5)
                branch_p = (a_top * gauss(x_ax, yc_t, w_cur) +
                            a_bot * gauss(x_ax, yc_b, w_cur))

            # Smooth cross-fade: stem → two branches
            t_fade = np.clip(t * 1.5, 0, 1)
            prof   = (1 - t_fade) * stem_p + t_fade * branch_p

            # Normalise profile amplitude (preserve intensity)
            norm = np.sqrt(np.sum(np.abs(prof)**2) + 1e-15)
            prof = prof / norm

            E[:, iz] = prof * np.exp(1j * phi)

        # ── PHASE SHIFTER ─────────────────────────────────────────────────────
        elif zv >= Z4:
            s_ps = Z5 - zv               # dist. from PS top (increases downward)
            phi_common = k0 * nw * L_YJ  # common YJ path phase

            phi_t = phi_common + k0 * nw_u * s_ps
            phi_b = phi_common + k0 * nw   * s_ps

            prof = (a_top * gauss(x_ax, +y_arm, W_PS_up / 3) * np.exp(1j * phi_t) +
                    a_bot * gauss(x_ax, -y_arm, W_I    / 3) * np.exp(1j * phi_b))
            E[:, iz] = prof

        # ── INPUT SWG TAPER (PS → MMI) ────────────────────────────────────────
        elif zv >= Z3:
            t = (Z4 - zv) / L_T          # 0 at PS exit, 1 at MMI entrance

            phi_t = k0 * nw * L_YJ + k0 * nw_u * L_PS
            phi_b = k0 * nw * L_YJ + k0 * nw   * L_PS

            yc_t =  y_arm * (1 - t)
            yc_b = -y_arm * (1 - t)
            w_t  =  W_PS_up / 3 * (1 - t) + W_MMI / 5 * t
            w_b  =  W_I    / 3 * (1 - t) + W_MMI / 5 * t

            prof = (a_top * gauss(x_ax, yc_t, w_t) * np.exp(1j * phi_t) +
                    a_bot * gauss(x_ax, yc_b, w_b) * np.exp(1j * phi_b))

            # Confine to MMI width
            prof *= (np.abs(x_ax) < W_MMI / 2)
            E[:, iz] = prof

        # ── SWG-MMI ───────────────────────────────────────────────────────────
        elif zv >= Z2:
            s_mmi = Z3 - zv              # propagation distance into MMI from top

            # Cosine modes of the multimode waveguide
            mask  = np.abs(x_ax) < W_MMI / 2
            psi0  = np.cos(    np.pi * x_ax / W_MMI) * mask   # symmetric (even)
            psi1  = np.cos(3 * np.pi * x_ax / W_MMI) * mask   # antisymmetric (odd)

            # Propagation phase for each mode
            phi0  = (beta_avg + dBeta / 2) * s_mmi
            phi1  = (beta_avg - dBeta / 2) * s_mmi

            field = (c0 * psi0 * np.exp(1j * phi0) +
                     c1 * psi1 * np.exp(1j * phi1))
            E[:, iz] = field

        # ── OUTPUT SWG TAPER (MMI → Ports 1 & 2) ────────────────────────────
        elif zv >= Z1:
            t = (zv - Z1) / L_T          # 0 at taper bottom, 1 at top (MMI exit)

            # Linearly interpolate between two narrow output spots and wide MMI field
            # At t=0 (bottom): two Gaussians at ±y_port
            # At t=1 (top): field fills MMI width

            # Output port amplitudes from MMI
            phi_prop = k0 * nw * (Z1 - zv)   # small additional stub phase

            yc_1 =  y_port * (1 - t)
            yc_2 = -y_port * (1 - t)
            w_1  = W_I / 3 * (1 - t) + W_MMI / 5 * t
            w_2  = w_1

            prof = (abs(A_out1) * gauss(x_ax, yc_1, w_1) * np.exp(1j * np.angle(A_out1)) +
                    abs(A_out2) * gauss(x_ax, yc_2, w_2) * np.exp(1j * np.angle(A_out2)))
            prof *= (np.abs(x_ax) < W_MMI / 2)

            # Blend MMI-exit field for top part of taper
            if t > 0.7:
                # Also include the actual MMI field at exit for a smooth join
                mask  = np.abs(x_ax) < W_MMI / 2
                psi0  = np.cos(    np.pi * x_ax / W_MMI) * mask
                psi1  = np.cos(3 * np.pi * x_ax / W_MMI) * mask
                phi0  = (beta_avg + dBeta / 2) * L_MMI
                phi1  = (beta_avg - dBeta / 2) * L_MMI
                f_exit = c0 * psi0 * np.exp(1j * phi0) + c1 * psi1 * np.exp(1j * phi1)
                blend  = (t - 0.7) / 0.3
                prof   = (1 - blend) * prof + blend * f_exit

            E[:, iz] = prof

        # ── OUTPUT STUB (Ports 1 & 2) ─────────────────────────────────────────
        else:
            phi_prop = k0 * nw * (Z1 - zv)
            prof = (abs(A_out1) * gauss(x_ax, +y_port, W_I / 3) *
                                   np.exp(1j * (np.angle(A_out1) + phi_prop)) +
                    abs(A_out2) * gauss(x_ax, -y_port, W_I / 3) *
                                   np.exp(1j * (np.angle(A_out2) + phi_prop)))
            E[:, iz] = prof

    # Apply waveguide envelope
    for iz, zv in enumerate(z_ax):
        E[:, iz] *= wg_envelope(None, zv)

    # Intensity
    I = np.abs(E)**2

    # Light gaussian smoothing to reduce pixel aliasing
    I = gaussian_filter(I, sigma=[0.5, 0.5])

    # Normalise
    I /= (I.max() + 1e-30)
    return I


# ── Figure generator ──────────────────────────────────────────────────────────
WAVELENGTHS   = [1.40, 1.55, 1.70]
PANEL_LETTERS = ['(a)', '(b)', '(c)']


def make_field_figure(mode_str, fig_num):
    """Three-panel portrait figure matching paper's Figs 7 & 8."""

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 5.5),
                              sharey=True,
                              gridspec_kw={'wspace': 0.08})

    for idx, (lam, ax, pan) in enumerate(zip(WAVELENGTHS, axes, PANEL_LETTERS)):
        I = build_field(lam, mode=mode_str)

        # I is (NX, NZ): rows=x, cols=z
        # For imshow: we want z on vertical axis (y of plot), x on horizontal
        # → transpose so shape becomes (NZ, NX), then extent=[x_min,x_max,z_min,z_max]
        im = ax.imshow(
            I.T,
            extent=[x_ax[0], x_ax[-1], z_ax[0], z_ax[-1]],
            origin='lower',
            aspect='auto',
            cmap='jet',
            vmin=0, vmax=1,
            interpolation='bilinear',
        )

        # Component boundary markers (dashed white lines)
        for zb, lbl in [(Z1, 'Ports\n1,2'), (Z2, 'SWG\ntaper'),
                        (Z3, 'SWG-\nMMI'), (Z4, 'taper'),
                        (Z5, 'PS'), (Z6, 'Y-junc.')]:
            ax.axhline(zb, color='white', lw=0.5, ls='--', alpha=0.4)

        # Section labels (only on first panel, to the right)
        if idx == 0:
            label_cfg = [
                (0.5*(Z0+Z1),   'Ports\n1,2'),
                (0.5*(Z1+Z2),   'SWG\ntaper'),
                (0.5*(Z2+Z3),   'SWG-MMI'),
                (0.5*(Z3+Z4),   'SWG\ntaper'),
                (0.5*(Z4+Z5),   'PS'),
                (0.5*(Z5+Z6),   'Y-junc.'),
                (0.5*(Z6+Z7),   'Port 3'),
            ]
            for zc, txt in label_cfg:
                ax.text(-1.85, zc, txt, fontsize=5.5, color='white',
                        va='center', ha='left')

        ax.set_xlabel('X (µm)', fontsize=8)
        if idx == 0:
            ax.set_ylabel('Z (µm)', fontsize=8)
        ax.set_xlim(-2, 2)
        ax.set_ylim(z_ax[0], z_ax[-1])
        ax.tick_params(labelsize=7)

        # Panel label
        ax.text(-1.8, z_ax[-1] - 1.5, pan, fontsize=9,
                fontweight='bold', color='white', va='top')

        # Wavelength label
        ax.text(0, 1.0, f'λ = {lam:.2f} µm', fontsize=7.5,
                color='white', va='top', ha='center',
                transform=ax.transAxes)

        # Port labels
        ax.text( 0.0, z_ax[-1] - 0.4, 'Port 3', fontsize=6.5,
                color='yellow', ha='center', va='top')
        ax.text(-y_port, 0.3, 'P1', fontsize=6,
                color='lime', ha='center', va='bottom')
        ax.text( y_port, 0.3, 'P2', fontsize=6,
                color='red',  ha='center', va='bottom')

    # Shared colourbar
    cbar_ax = fig.add_axes([0.92, 0.12, 0.018, 0.76])
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax)
    cb.set_label('|E|² (norm.)', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    mode_unicode = 'TE₀' if mode_str == 'TE0' else 'TE₁'
    fig.suptitle(
        f'Fig. {fig_num}  —  Field distribution of the designed ultra-broadband DE/MUX\n'
        f'when {mode_unicode} mode is injected through the multimode waveguide (port 3)\n'
        f'at wavelengths 1.4 µm (a), 1.55 µm (b) and 1.7 µm (c)',
        fontsize=8, y=1.02
    )

    for ext in ('pdf', 'png'):
        path = f'{OUT}/Fig{fig_num}_FieldDist_{mode_str}.{ext}'
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f'  Saved {path}')
    plt.close(fig)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('Building field distribution figures …')
    make_field_figure('TE0', fig_num=7)
    make_field_figure('TE1', fig_num=8)
    print('Done.')
