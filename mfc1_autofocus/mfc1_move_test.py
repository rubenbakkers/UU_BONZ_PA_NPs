"""
mfc1_move_test.py -- SEE THE MFC1 MOVE. Not on the microscope (now): big moves to watch.
On the microscope: only what the SAFETY settings allow (mfc1_settings.py), and the way to find
which direction is 'toward the sample'.

WHAT IT DOES
  1. finds the MFC1's COM port by itself and connects; where it stands now = the START (0)
     (on the microscope it first asks: the objective focused by eye / at a safe gap?)
  2. moves to watch -- NOT on the microscope (mfc1_settings.MOUNTED = False):
       +100 um (about ONE TURN of the knob cap), back to 0, -100 um, back to 0; then 10 steps
       of +10 um (about a tenth of a turn each) and back to 0
     ON the microscope: only 10 um AWAY from the sample and back (direction known), or nothing
     (direction not known yet -- use cell 3 to find it, see mfc1_settings.py).
     Each line: the target, the position read back, how long it took.
  3. YOU type where it goes:  50 = to +50 um   -20 = to -20 um   r 5 / r -5 = 5 um up / down
                              z = this is the new start (0)      Enter = stop
     Every target goes through the safety check first; refused = nothing moved.
  INTERRUPT (the square) during a move STOPS it. The COM port is released at the end.

BEFORE  the 24 V power ON, the USB in, ZStepper Control CLOSED and MFC1-1.py's motor closed
        (one program per COM port).
        Tip: a strip of tape on the knob cap makes the turning easy to see.
RUN     Shift+Enter cell by cell (or: python mfc1_move_test.py).
        FAKE = True runs the same without the MFC1 (a pretend motor) -- to try it anywhere.
"""

#%% 1. Settings (the SAFETY limits are in mfc1_settings.py) --------------------------------
FAKE = False            # True: no MFC1 needed (a pretend motor)
VELOCITY = None         # None = 100, as MFC1-1.py (TMCL units, 8 ... 2047; higher = faster)

import os, sys, time    # (this folder, to find mfc1.py)
HERE = os.path.dirname(os.path.abspath(globals().get("__file__") or globals().get("__vsc_ipynb_file__")
                                        or os.path.join(os.getcwd(), "_")))
sys.path.insert(0, HERE)
from mfc1 import MFC1, MFC1Error

#%% 2. Connect and the moves to watch -------------------------------------------------------
z = MFC1(velocity=VELOCITY, fake=FAKE)


def where(pos):
    """The position, and on the microscope also how far toward the sample that is."""
    if z.toward is None:
        return f"{pos:+.2f} um"
    d = pos * z.toward
    if abs(d) < 0.005:
        return f"{pos:+.2f} um = the start"
    return f"{pos:+.2f} um = {abs(d):.2f} um {'TOWARD' if d > 0 else 'away from'} the sample"


def go(target):
    t0 = time.time()
    got = z.move_to(target)
    print(f"  target {target:+8.2f} um   read back {got:+9.3f} um   ({time.time() - t0:.2f} s)")


try:
    if not z.mounted:
        print("\nONE TURN UP and back, ONE TURN DOWN and back:")
        for t in (100, 0, -100, 0):
            go(t)
        print("\n10 steps of +10 um (a tenth of a turn each), then back to 0:")
        for i in range(1, 11):
            go(10.0 * i)
        go(0)
        print("\nDONE -- the knob cap should be back where it started.")
    elif z.toward is not None:
        away = -10.0 * z.toward
        print("\nON THE MICROSCOPE: 10 um AWAY from the sample and back:")
        go(away)
        go(0)
    else:
        print("\nON THE MICROSCOPE, the direction NOT known yet: no demo moves. In cell 3 type  r 3 ,"
              "\nlook which way the objective went (closer to the sample = +1, further = -1), type 0 to"
              "\ngo back, and set TOWARD_SAMPLE in mfc1_settings.py.")
except BaseException:
    z.close()
    raise

#%% 3. You type where it goes (Enter = stop) ------------------------------------------------
print("\n50 = to +50 um | -20 = to -20 um | r 5 / r -5 = 5 um up / down | z = new start here | "
      "Enter = stop\nallowed: " + z.describe_limits())
try:
    while True:
        a = input(f"[at {where(z.position)}] > ").strip().lower()
        if not a:
            break
        try:
            if a == "z":
                if z.mounted:
                    ok = input("  the new START = here, and the safety limits move along with it. "
                               "The objective at a SAFE gap (focused by eye)? y / Enter = no > ")
                    if not ok.strip().lower().startswith("y"):
                        print("  not changed")
                        continue
                z.zero(confirm=True)
                print("  the start (0) is here now")
            elif a.startswith("r"):
                print(f"  read back {z.move_by(float(a[1:])):+.3f} um")
            else:
                print(f"  read back {z.move_to(float(a)):+.3f} um")
        except MFC1Error as e:
            print("  REFUSED:", e)
        except ValueError:
            print("  ? not understood")
finally:
    z.close()
