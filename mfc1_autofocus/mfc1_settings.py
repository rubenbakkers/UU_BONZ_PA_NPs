"""
mfc1_settings.py -- the MFC1's SAFETY settings. mfc1.py reads them, so they hold for EVERY
script that moves it (mfc1_move_test.py, mfc1_autofocus.py, ...). Change them only HERE.

THE DANGER: the objective driven INTO the sample. The lens then pushes against the sample and
lifts it -- bad for the lens (its front lens and coating), the sample and the alignment. The
MFC1 cannot feel this: it has no encoder and no force sensor, it just counts its own steps and
keeps turning the knob. The ONLY protection is that it is never ALLOWED that far: these limits.

HOW THE LIMITS WORK (mfc1.py checks every target BEFORE anything moves; refused = nothing moved)
  * every position counts from the START = where the objective is when a script connects.
    Once MOUNTED, the script first asks you to confirm the objective is focused by eye on the
    sample (or further away) -- so the gap to the sample at the start is known.
  * TOWARD the sample: at most MAX_TOWARD_UM from the start. Keep it well BELOW the gap between
    the lens and the sample at the start (at focus that gap is about the objective's working
    distance -- look it up on the objective; with immersion oil it is small).
  * AWAY from the sample: at most MAX_AWAY_UM (the harmless direction).
  * MAX_STEP_UM: no single move larger than this.
  * INTERRUPT (the square) during a move STOPS it where it is.
  * re-zeroing while MOUNTED moves the limits along: the scripts ask before they do it.
  Not on the microscope (MOUNTED = False): +-NOT_MOUNTED_LIMIT_UM both ways, nothing asked.

THE FIRST TIME ON THE MICROSCOPE -- which way is 'toward the sample'?
  1. MOUNTED = True, TOWARD_SAMPLE = None. The laser OFF, the lamp on, the sample focused by
     eye in the eyepiece. Run mfc1_move_test.py: with the direction unknown it only allows
     +-DIRECTION_TEST_UM (and skips its big demo moves).
  2. In its cell 3 type  r 3  : look which way the objective went (or which way the image
     went out of focus: is the lens now CLOSER to the sample?). Then  0  to go back.
     Closer -> TOWARD_SAMPLE = +1. Further away -> TOWARD_SAMPLE = -1.
  3. Set TOWARD_SAMPLE here, and MAX_TOWARD_UM well below the working distance.
"""
MOUNTED = False             # True as soon as the knob cap is on the microscope's fine-focus knob
TOWARD_SAMPLE = None        # +1 or -1: the sign of z that moves the objective TOWARD the sample
MAX_TOWARD_UM = 20.0        # never further TOWARD the sample than this from the start
MAX_AWAY_UM = 200.0         # never further AWAY from the sample than this
DIRECTION_TEST_UM = 5.0     # MOUNTED but TOWARD_SAMPLE unknown: only +- this (to find the direction)
NOT_MOUNTED_LIMIT_UM = 500.0    # MOUNTED = False: +- this (no sample to hit)
MAX_STEP_UM = 200.0         # the largest single move (the DLL's own pop-up starts at 400 um)

# where Thorlabs' MFC1 software folder is (its bin\x64\ZStepperSettings.xml gives mfc1.py the
# um per motor step). None = this folder
# if it holds it, else <your user folder>\Downloads\MFC1_v2.4. Set it if you move that folder.
MFC1_FOLDER = None
