"""
mfc1_autofocus.py -- AUTOFOCUS with the MFC1: scan z, find where the emission spot on the
EM-CCD is BRIGHTEST, go there.

NOW (not on the microscope): the MFC1 MOVES FOR REAL, the EM-CCD IS SIMULATED -- from the REAL
EM-CCD images of the emission spot (30-11, BdJ1, 1060 nm: 07_emission's focus check), taken out
of focus around a hidden focus near the start with the optics and the noise of the real setup.
You watch the knob cap turn through the scans and stop at the focus it found; the figure at the
end shows the scans, the fits, the focus it chose and (simulation only) the true one.
LATER (on the microscope): CAMERA = "emccd" -- grab_frame() then takes an EM-CCD frame (EM gain
0, the dark off, as 07's focus check; the laser guarded as in 07). Nothing else changes.

THE EM-CCD (Andor iXon 888): 0.13 um per pixel at the sample (settings_v2.PIXEL_SIZE_UM), so the
emission spot at focus is ~1.3-1.5 um = ~10-11 px FWHM. The APD makes NO picture (one pixel, a
count rate): the brightness used here is what it would read.

SAFETY -- the objective must never hit the sample (mfc1_settings.py; mfc1.py checks EVERY move)
  * on the microscope it first asks: is the objective focused by eye / at a safe gap NOW? That
    position is the START; from it the lens may go at most MAX_TOWARD_UM toward the sample.
  * every scan stays INSIDE that limit; every scan and the final move come from the AWAY side
    (the extra BACKLASH_UM is always taken away from the sample, never toward it).
  * the spot still getting BRIGHTER at the limit = the focus is closer to the sample than
    allowed: it does NOT go further -- it says so and goes back to the start.
  * no clear spot in the scan = nothing chosen: it says so and goes back to the start.
  * INTERRUPT (the square) stops the motor at once.
  * on the microscope with TOWARD_SAMPLE unknown it refuses to run (find the direction first,
    see mfc1_settings.py).

HOW IT FOCUSES  (z below = 'toward the sample', from the start; not mounted: just +z)
  The measure is the spot's BRIGHTNESS: the EM-CCD counts within APERTURE_UM of the spot, its
  background off. Out of focus the laser spot on the sample grows and its intensity drops, and
  the PA emission (~ intensity^4) drops much faster: ~0.3 um out of focus it is half, ~1 um out
  it is GONE -- not a bigger spot, no spot. So it looks for the BRIGHTEST z, in small steps,
  close to where it starts: FOCUS BY EYE FIRST (within a few um).
  1. COARSE scan from COARSE_RANGE_UM away ... up to COARSE_RANGE_UM toward (never past the
     limit), in COARSE_STEP_UM: at each z the brightness (FRAMES_PER_POINT frames).
  2. its brightest point. Brightest at an END = the focus may lie beyond: the coarse scan
     shifts there (at most twice). No clear spot anywhere = nothing chosen.
  3. FINE scan  best +- FINE_RANGE_UM in FINE_STEP_UM -> a Gaussian through its bright points
     (a parabola through log(brightness)): its top is the focus.
  4. GO THERE, from BACKLASH_UM on the away side.
  5. one last frame AT the focus (its FWHM printed: 07's focus check had ~1.3 um). The
     figure + a CSV go to autofocus_results\\.

BEFORE  the 24 V power ON, the USB in, ZStepper Control CLOSED and MFC1-1.py's motor closed
        (one program per COM port).
RUN     Shift+Enter cell by cell (or: python mfc1_autofocus.py), in a Python with pylablib (the
        one MFC1-1.py runs in). FAKE_MOTOR = True runs it without the MFC1 (a pretend motor).
"""

#%% 1. Settings (the SAFETY limits are in mfc1_settings.py) --------------------------------
FAKE_MOTOR = False          # True: no MFC1 needed (a pretend motor)
CAMERA = "simulated"        # "simulated": EM-CCD frames made from REAL EM-CCD images (below);
                            # "emccd" once it is on the microscope
# the scans: the emission is seen only within ~+-1 um of focus, so small steps (below ~0.4 um),
# and the focus must lie inside the coarse scan -- focus by eye first
COARSE_RANGE_UM = 5.0       # coarse scan: the start +- this (toward the sample: within the limit)
COARSE_STEP_UM = 0.3
FINE_RANGE_UM = 0.6         # fine scan: the coarse best +- this
FINE_STEP_UM = 0.1
BACKLASH_UM = 10.0          # each scan / the final move starts this far on the AWAY side
SETTLE_S = 0.2              # wait after each move before the frame (the emission's rise time)
# the EM-CCD (EM gain 0, as 07's focus check)
EXPOSURE_S = 0.5            # per frame (at focus ~470 counts peak over ~16 noise)
FRAMES_PER_POINT = 1        # frames per z (their mean brightness)
ROI_PX = 128                # the frame: this many px square, centred on the spot (of 1024 x 1024)
PIXEL_UM = 0.13             # one EM-CCD pixel at the sample (settings_v2.PIXEL_SIZE_UM)
APERTURE_UM = 2.0           # the brightness: the counts within this radius of the ROI's centre

# the SIMULATED EM-CCD (CAMERA = "simulated"): the REAL emission spot, out of focus by the
# optics below, with the real camera's noise. Positions 'toward the sample', from the start
SIM_SPOTS_FILE = "sim_emccd_spots_20261130_BdJ1.npz"   # (this folder) 07's spots.npz of that run:
SIM_SPOTS_EXPOSURE_S = 2.0  # 64 x 64 px crops of the spot, EM gain 0, the dark off, 2 s each
SIM_FOCUS_UM = None         # the hidden focus; None = random within +-0.7 x COARSE_RANGE_UM
SIM_BRIGHTNESS = 1.0        # x the brightest real spot (0.71 kW/cm2: ~1.2e5 counts/s)
SIM_SLOPE = 4.3             # emission ~ intensity^SLOPE (that run: 2.3 x the intensity gave 36 x
                            # the APD rate); 1 = linear (a spot that only blurs)
SIM_LASER_FWHM_UM = 0.53    # the laser spot at focus (04_spot, 30-11: the core's FWHM) and
SIM_LASER_NM = 1060         # its wavelength -> its Rayleigh range: how fast it weakens off focus
SIM_NA = 0.9                # the objective's NA -- ASSUMED (not in settings_v2): out of focus the
                            # image blurs by 2 tan(asin NA) = 4.1 um per um
SIM_NOISE_COUNTS = 15.6     # per pixel (the real crops' edges: read noise, the dark subtracted)
SIM_OFFSET_COUNTS = 8.0     # each frame's offset jitter (the crops' edge medians vary so)
SIM_E_PER_COUNT = 4.0       # photoelectrons per count (settings_v2): the shot noise
SIM_JITTER_PX = 0.4         # the spot's position jitter (07's focus check: ~0.05 um)
SEED = None                 # a number = the same 'random' focus every run

import os, sys, time, csv, warnings   # (this folder, to find mfc1.py)
HERE = os.path.dirname(os.path.abspath(globals().get("__file__") or globals().get("__vsc_ipynb_file__")
                                        or os.path.join(os.getcwd(), "_")))
sys.path.insert(0, HERE)
import numpy as np
import matplotlib.pyplot as plt
from mfc1 import MFC1, MFC1Error

#%% 2. The camera (simulated now), the spot's brightness and size, the scans ----------------
rng = np.random.default_rng(SEED)
SIM_FOCUS = (float(SIM_FOCUS_UM) if SIM_FOCUS_UM is not None
             else float(rng.uniform(-0.7, 0.7) * COARSE_RANGE_UM))


class NoFocus(RuntimeError):
    """No focus is chosen (none in the scan, or beyond the safety limit); the message says why."""


def gauss2d(xy, a, x0, y0, sx, sy, b):
    xx, yy = xy
    return a * np.exp(-(xx - x0) ** 2 / (2 * sx ** 2) - (yy - y0) ** 2 / (2 * sy ** 2)) + b


def real_spot():
    """The REAL emission spot AT FOCUS, from SIM_SPOTS_FILE: its 8 brightest crops, each with its
    offset off (its edge median) and centred (a 2-D Gaussian fit), scaled to a sum of 1 and
    averaged. -> (that spot, sum 1; the brightest crop's counts per second)."""
    from scipy.optimize import curve_fit
    from scipy.ndimage import shift
    path = os.path.join(HERE, SIM_SPOTS_FILE)
    if not os.path.exists(path):
        raise SystemExit(f"the real EM-CCD spots are not here: {path}\n(on the Drive: the "
                         "emission_200020 run of 30-11, its spots.npz -- copied under this name)")
    crops = []
    with np.load(path) as z:
        for k in z.files:
            im = z[k].astype(float)
            if im.shape != (64, 64):                # (a crop cut short at the frame's edge)
                continue
            im -= np.median(np.concatenate([im[:4].ravel(), im[-4:].ravel(),
                                            im[:, :4].ravel(), im[:, -4:].ravel()]))
            y, x = np.mgrid[0:64, 0:64]
            try:
                p, _ = curve_fit(gauss2d, (x.ravel(), y.ravel()), im.ravel(),
                                 p0=(im.max(), 32, 32, 4, 4, 0), maxfev=4000)
            except RuntimeError:
                continue
            crops.append((p[0], shift(im, (31.5 - p[2], 31.5 - p[1]), order=1)))
    if len(crops) < 3:
        raise SystemExit(f"{SIM_SPOTS_FILE}: fewer than 3 usable spots")
    crops.sort(key=lambda t: t[0])
    best = [im for _, im in crops[-8:]]
    return np.mean([im / im.sum() for im in best], axis=0), best[-1].sum() / SIM_SPOTS_EXPOSURE_S


if CAMERA == "simulated":
    from scipy.special import j1
    SPOT, SPOT_RATE = real_spot()
    W0_UM = SIM_LASER_FWHM_UM / np.sqrt(2 * np.log(2))     # the laser's 1/e^2 radius at focus
    ZR_UM = np.pi * W0_UM ** 2 / (SIM_LASER_NM / 1000.0)    # its Rayleigh range
    _N2 = 2 * ROI_PX                                        # (padded: no wrap-around)
    _canvas = np.zeros((_N2, _N2))
    _a = _N2 // 2 - 32
    _canvas[_a:_a + 64, _a:_a + 64] = SPOT
    _SPOT_F = np.fft.rfft2(_canvas)
    _FY, _FX = np.fft.fftfreq(_N2)[:, None], np.fft.rfftfreq(_N2)[None, :]
    _FR = np.hypot(_FX, _FY)
    _half = (f"{ZR_UM * np.sqrt(2 ** (1 / (SIM_SLOPE - 1)) - 1):.2f} um" if SIM_SLOPE > 1
             else "never (it only blurs)")
    print(f"simulated EM-CCD: the real spot of {SIM_SPOTS_FILE} "
          f"({SPOT_RATE * SIM_BRIGHTNESS:.3g} counts/s at focus), {PIXEL_UM} um/px, a {ROI_PX} px ROI; "
          f"out of focus the emission halves at {_half}")


def sim_spot(d_um):
    """The noise-free simulated frame (counts in EXPOSURE_S) at d_um: the real spot, out of focus
    by d_um - SIM_FOCUS. The laser spot on the sample grows (its Rayleigh range), so the emission
    drops ((1 + (dz/zR)^2)^(1 - SLOPE): the excitation weaker, the emitting area larger) and its
    area grows a little; the image blurs (a disc 2 tan(asin NA) |dz| wide)."""
    dz = d_um - SIM_FOCUS
    zeta = dz / ZR_UM
    level = (1 + zeta ** 2) ** (1 - SIM_SLOPE)
    u = np.pi * (2 * abs(dz) * np.tan(np.arcsin(SIM_NA)) / PIXEL_UM) * _FR
    otf = np.ones_like(u)
    m = u > 1e-9
    otf[m] = 2 * j1(u[m]) / u[m]                                  # the defocus disc
    sig_px = W0_UM * abs(zeta) / (2 * np.sqrt(SIM_SLOPE)) / PIXEL_UM   # the emitting area grows
    jy, jx = rng.normal(0, SIM_JITTER_PX, 2)                      # pointing jitter
    otf = otf * np.exp(-2 * np.pi ** 2 * sig_px ** 2 * _FR ** 2 - 2j * np.pi * (_FX * jx + _FY * jy))
    img = np.fft.irfft2(_SPOT_F * otf, s=(_N2, _N2))
    a = _N2 // 2 - ROI_PX // 2
    return (np.clip(img[a:a + ROI_PX, a:a + ROI_PX], 0, None)
            * SPOT_RATE * SIM_BRIGHTNESS * EXPOSURE_S * level)


def grab_frame(d_um):
    """One EM-CCD frame (counts, the dark off) at d_um (um toward the sample, from the start;
    read back from the MFC1)."""
    if CAMERA == "simulated":
        time.sleep(EXPOSURE_S)                                    # (as long as the real one)
        lam = sim_spot(d_um)
        e = rng.poisson(lam * SIM_E_PER_COUNT) / SIM_E_PER_COUNT  # the shot noise
        return np.round(e + rng.normal(0, SIM_NOISE_COUNTS, lam.shape)
                        + rng.normal(0, SIM_OFFSET_COUNTS))
    raise NotImplementedError(
        "CAMERA = 'emccd' is not wired yet: once the MFC1 is on the microscope, grab_frame() takes "
        "an EM-CCD frame (EM gain 0, EXPOSURE_S, minus a dark frame, an ROI_PX square around the "
        "spot -- as 07's focus check) -- the rest stays.")


_R_UM = np.hypot(*(np.mgrid[0:ROI_PX, 0:ROI_PX] - (ROI_PX - 1) / 2)) * PIXEL_UM   # from the centre


def spot_brightness(frame):
    """(the counts within APERTURE_UM of the ROI's centre -- the frame's median beyond 2.5 x that
    as zero --, their noise)."""
    out = frame[_R_UM > 2.5 * APERTURE_UM]
    ap = _R_UM <= APERTURE_UM
    return float((frame[ap] - np.median(out)).sum()), float(out.std() * np.sqrt(ap.sum()))


def spot_fwhm(frame):
    """The spot's FWHM in px (geometric mean of x and y), from a 2-D Gaussian fit; NaN if no
    clear spot (too faint, outside the frame, or a blur filling it)."""
    from scipy.optimize import curve_fit
    edge = np.concatenate([frame[0], frame[-1], frame[:, 0], frame[:, -1]])
    img = frame - np.median(edge)
    pos = np.clip(img, 0, None)
    if pos.sum() <= 0:
        return np.nan
    y, x = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    cy, cx = (pos * y).sum() / pos.sum(), (pos * x).sum() / pos.sum()
    s0 = max(np.sqrt((pos * ((x - cx) ** 2 + (y - cy) ** 2)).sum() / pos.sum() / 2), 1.0)
    try:
        p, _ = curve_fit(gauss2d, (x.ravel(), y.ravel()), img.ravel(),
                         p0=(img.max(), cx, cy, s0, s0, 0.0), maxfev=4000)
    except (RuntimeError, ValueError):
        return np.nan
    fwhm = 2.3548 * np.sqrt(abs(p[3] * p[4]))
    real = (np.all(np.isfinite(p)) and p[0] > 5 * np.std(edge)          # clearly above the noise
            and 0 <= p[1] < img.shape[1] and 0 <= p[2] < img.shape[0]      # inside the frame
            and fwhm < 0.5 * min(img.shape))                               # not a blur filling it
    return fwhm if real else np.nan


def fwhm_text(f):
    return f"{f * PIXEL_UM:4.2f} um ({f:4.1f} px)" if np.isfinite(f) else "  --  (no clear spot)"


def fit_peak(ds, bs, sig):
    """(d of the focus, (log-parabola coefficients, d span it was fitted on) or None, index of the
    brightest point). The points around the brightest that are above 20 % of it and 5 x their
    noise: a parabola through log(brightness) -- a Gaussian peak; its top is the focus.
    The brightest must stand clearly above the noise, else NoFocus."""
    ds, bs, sig = (np.asarray(v, float) for v in (ds, bs, sig))
    i = int(np.argmax(bs))
    if bs[i] < 10 * np.median(sig):
        raise NoFocus(f"no spot in the scan (the brightest {bs[i]:.0f} counts, the noise "
                      f"{np.median(sig):.0f}): the focus is not inside it -- focus by eye first "
                      "(or: the laser? the filters? the EM-CCD?)")
    bright = lambda j: 0 <= j < len(bs) and bs[j] > max(0.2 * bs[i], 5 * sig[j])
    lo, hi = i, i
    while bright(lo - 1):
        lo -= 1
    while bright(hi + 1):
        hi += 1
    k = np.arange(lo, hi + 1)
    if len(k) >= 3:
        a, b, c = np.polyfit(ds[k], np.log(bs[k]), 2, w=bs[k] / sig[k])
        if a < 0 and ds[k].min() <= -b / (2 * a) <= ds[k].max():
            return float(-b / (2 * a)), ((a, b, c), (ds[k].min(), ds[k].max())), i
    return float(ds[i]), None, i


#%% 3. Connect and focus ------------------------------------------------------------------
motor = MFC1(fake=FAKE_MOTOR)                  # (on the microscope: asks first) the START = 0
if motor.mounted and motor.toward is None:
    motor.close()
    raise SystemExit("ON THE MICROSCOPE with TOWARD_SAMPLE unknown: find the direction first "
                     "(mfc1_settings.py) -- autofocus refused, nothing moved.")
S_ = motor.toward or 1                         # z = S_ * d   (d = toward the sample)
D_MIN = motor.z_min * S_ if S_ == 1 else -motor.z_max      # the furthest AWAY allowed (d)
D_MAX = motor.z_max * S_ if S_ == 1 else -motor.z_min      # the furthest TOWARD allowed (d)
print(f"the sample side: d > 0; allowed d = {D_MIN:+.1f} ... {D_MAX:+.1f} um")


def go(d_um):
    """Move to d (toward the sample, um); returns d read back."""
    return motor.move_to(S_ * d_um) * S_


def measure():
    """Here: (d read back, the brightness (the mean of FRAMES_PER_POINT frames), its noise, the
    spot's FWHM (px; NaN: no clear spot), the last frame)."""
    time.sleep(SETTLE_S)
    dr = motor.position * S_
    frames = [grab_frame(dr) for _ in range(FRAMES_PER_POINT)]
    b = np.array([spot_brightness(fr) for fr in frames])
    with warnings.catch_warnings():                 # (no spot: NaN, quietly)
        warnings.simplefilter("ignore")
        f = spot_fwhm(np.mean(frames, axis=0))
    return dr, float(b[:, 0].mean()), float(b[:, 1].mean() / np.sqrt(len(frames))), f, frames[-1]


def scan(centre, half, step, label, rows):
    """From the AWAY side toward the sample, point by point; never past D_MAX."""
    lo = max(centre - half, D_MIN + BACKLASH_UM)
    hi = min(centre + half, D_MAX)
    if hi < lo:
        raise NoFocus(f"no room to scan around {centre:+.1f} um inside the safety limits")
    ds = np.arange(lo, hi + step / 2, step)
    ds = ds[ds <= hi + 1e-9]
    if hi - ds[-1] > 0.2 * step:                    # end exactly AT the limit, not short of it
        ds = np.append(ds, hi)
    print(f"\n{label} scan: {ds[0]:+.2f} ... {ds[-1]:+.2f} um toward the sample, {step:g} um steps "
          f"({len(ds)} points)")
    go(ds[0] - BACKLASH_UM)                    # the extra bit on the AWAY side
    out = []
    for dt in ds:
        go(dt)
        dr, b, s, f, _ = measure()
        out.append((dr, b, s))
        rows.append((label, dt, dr, S_ * dr, b, s, f * PIXEL_UM))
        print(f"  {dr:+8.2f} um   {b:9.0f} counts   FWHM {fwhm_text(f)}")
    dr, b, s = map(np.array, zip(*out))
    return dr, b, s, hi >= D_MAX - 1e-9


rows, fits = [], []
focus = None
t_start = time.time()
try:
    try:
        centre = 0.0
        for attempt in range(3):                          # the coarse scan
            dc, bc, sc, at_limit = scan(centre, COARSE_RANGE_UM, COARSE_STEP_UM, "coarse", rows)
            best, par, i = fit_peak(dc, bc, sc)
            fits.append(("coarse", dc, par))
            if i == len(dc) - 1:                          # brightest at the TOWARD end
                if at_limit:
                    raise NoFocus(f"the spot is still getting BRIGHTER at the SAFETY LIMIT ({D_MAX:g} um "
                                  "toward the sample): the focus is closer to the sample than "
                                  "allowed. NOT going further. Check the gap by eye; only if it "
                                  "really allows it, raise MAX_TOWARD_UM in mfc1_settings.py")
                if attempt == 2:
                    break
                centre = min(dc[-1], D_MAX)
                print(f"  brightest at the toward end: the focus may lie beyond -- shifting to "
                      f"{centre:+.2f} um (the limit stays {D_MAX:g} um)")
                continue
            if i == 0 and dc[0] > D_MIN + BACKLASH_UM + 1e-9 and attempt < 2:
                centre = dc[0]
                print(f"  brightest at the AWAY end: the focus may lie further away -- shifting to "
                      f"{centre:+.2f} um")
                continue
            break
        print(f"  coarse best: {best:+.2f} um")

        df, bf, sf, _ = scan(best, FINE_RANGE_UM, FINE_STEP_UM, "fine", rows)
        focus, par, i = fit_peak(df, bf, sf)
        fits.append(("fine", df, par))
        if par is None:
            print("  (no clean peak in the fine scan: taking its brightest point)")
        focus = min(focus, D_MAX)
        print(f"\nGOING TO THE FOCUS {focus:+.2f} um (from {BACKLASH_UM:g} um on the away side)")
        go(max(focus - BACKLASH_UM, D_MIN))
        go(focus)
        d_end, b_end, s_end, f_end, frame_end = measure()
        print(f"AT FOCUS: {d_end:+.2f} um toward the sample, {b_end:.0f} counts, FWHM "
              f"{fwhm_text(f_end)}   ({time.time() - t_start:.0f} s in all)")
    except NoFocus as e:
        focus = None
        print(f"\nNO FOCUS CHOSEN -- {e}.\nBack to the start (from the away side).")
        go(max(-BACKLASH_UM, D_MIN))
        go(0.0)
        d_end, b_end, s_end, f_end, frame_end = measure()
finally:
    motor.close()                                         # it stays where it is; port released
if CAMERA == "simulated":
    print(f"(simulation) the true focus was {SIM_FOCUS:+.2f} um" +
          (f": off by {focus - SIM_FOCUS:+.3f} um (the emission halves at {_half} out of focus)"
           if focus is not None else ""))

#%% 4. The figure and the CSV -------------------------------------------------------------
INK, MUTED, LIMIT_RED = "#191919", "#666666", "#dc3c3d"
COLOR = {"coarse": "#257de0", "fine": "#f47230"}
MARK = {"coarse": "o", "fine": "s"}
out_dir = os.path.join(HERE, "autofocus_results")
os.makedirs(out_dir, exist_ok=True)
stamp = time.strftime("%Y-%m-%d_%H%M%S")

fig = plt.figure(figsize=(11, 5.2))
gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], height_ratios=[2.2, 1])
ax, ax_w, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
ax_w.sharex(ax)
for label in ("coarse", "fine"):
    pts = [(r[2], r[4], r[6]) for r in rows if r[0] == label]
    if pts:
        dd, bb, ww = zip(*pts)
        ax.plot(dd, bb, MARK[label], ms=5, color=COLOR[label], mec="white", mew=0.6,
                label=f"{label} scan")
        ax_w.plot(dd, ww, MARK[label], ms=4, color=COLOR[label], mec="white", mew=0.5)
for label, dr, par in fits:
    if par is not None:                            # (only over the points it was fitted on)
        dd = np.linspace(par[1][0], par[1][1], 200)
        ax.plot(dd, np.exp(np.polyval(par[0], dd)), "-", lw=1.2, color=MUTED, zorder=1)
for a_ in (ax, ax_w):
    if focus is not None:
        a_.axvline(focus, color=INK, lw=1.5, label=f"focus found: {focus:+.2f} um")
    if CAMERA == "simulated":
        a_.axvline(SIM_FOCUS, color=MUTED, lw=1.2, ls="--",
                   label=f"true focus (simulated): {SIM_FOCUS:+.2f} um")
    if motor.mounted:
        lo_x, hi_x = a_.get_xlim()
        if D_MAX < hi_x:
            a_.axvspan(D_MAX, hi_x, color=LIMIT_RED, alpha=0.12, lw=0,
                       label=f"past the safety limit ({D_MAX:g} um toward the sample)")
            a_.set_xlim(lo_x, hi_x)
    a_.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        a_.spines[s].set_visible(False)
ax.set_ylabel(f"brightness (counts in {APERTURE_UM:g} um)")
ax_w.set_ylabel("spot FWHM (um)")
ax_w.set_xlabel("z toward the sample (um from the start)" if motor.mounted else "z (um from the start)")
plt.setp(ax.get_xticklabels(), visible=False)
ax.set_title("Autofocus" + (" -- SIMULATED EM-CCD (the real spot of 30-11), " +
                            ("pretend motor" if FAKE_MOTOR else "real MFC1 moves")
                            if CAMERA == "simulated" else "") +
             ("" if focus is not None else " -- NO focus chosen"), fontsize=11, loc="left")
ax.legend(frameon=False, fontsize=8)
w_um = ROI_PX * PIXEL_UM
ax2.imshow(frame_end, cmap="gray", extent=(0, w_um, w_um, 0))
ax2.add_patch(plt.Circle((w_um / 2, w_um / 2), APERTURE_UM, fill=False, color=COLOR["fine"],
                         lw=0.8, ls=":"))
ax2.set_title((f"EM-CCD at the focus: {b_end:.0f} counts\nFWHM {fwhm_text(f_end)}"
               if focus is not None else "EM-CCD back at the start"), fontsize=10, loc="left")
ax2.set_xlabel("um")
fig.tight_layout()
png = os.path.join(out_dir, f"autofocus_{stamp}.png")
fig.savefig(png, dpi=150)
with open(os.path.join(out_dir, f"autofocus_{stamp}.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["scan", "toward_target_um", "toward_read_um", "z_read_um", "brightness_counts",
                "noise_counts", "fwhm_um"])
    w.writerows(rows)
    w.writerow(["focus" if focus is not None else "no focus (back at start)", focus, d_end,
                S_ * d_end, b_end, s_end, f_end * PIXEL_UM])
print(f"saved: {png} (+ .csv)")
plt.show()
