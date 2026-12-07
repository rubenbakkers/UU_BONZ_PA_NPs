"""
mfc1.py -- the Thorlabs MFC1 motorized focus controller from Python. It speaks TMCL, the
controller's own serial language, through pylablib's Trinamic driver -- as MFC1-1.py does -- so
Thorlabs' ThorZStepper.dll (and the Visual C++ 2012 runtime it needs) is NOT used. The COM port
is found by itself (mfc1_find_port.py) and the SAFETY limits of mfc1_settings.py are checked
before EVERY move.

    from mfc1 import MFC1
    with MFC1() as z:            # finds the port, connects; where it stands now = the START (0)
        z.move_to(10)            # um, absolute (from the start)
        z.move_by(-5)            # um, relative to the last target
        print(z.position)        # um, read back from the controller
        z.toward                 # +1 / -1: the sign of z toward the sample (None: unknown)

    MFC1(fake=True)              # a PRETEND motor (no MFC1): to try scripts anywhere

UNITS  um here, counted from the START. The controller counts microsteps; the conversion comes
       from Thorlabs' ZStepperSettings.xml (bin\\x64): mmPerRot per motor turn of 200 full steps
       x 'microstep' -- 0.019305 mm / 3200 = 0.00603 um per microstep (the knob: 100 um per
       turn, through the 5.18:1 gearbox, as in MFC1-1.py). The controller's own step count is
       NOT reset: the START is kept here as an offset, so MFC1-1.py's absolute positions stay
       valid. The MFC1 has NO encoder: it counts its own steps -- if the knob cap slips, the
       number is wrong without anyone knowing.
SAFETY (all in mfc1_settings.py -- read its text)
       * MOUNTED: before connecting it ASKS you to confirm the objective is focused by eye /
         at a safe gap (that position becomes the start);
       * every target is checked against MAX_TOWARD_UM (toward the sample) / MAX_AWAY_UM,
         the XML's own range and MAX_STEP_UM BEFORE anything moves: refused = nothing moved;
       * MOUNTED with TOWARD_SAMPLE unknown: only +-DIRECTION_TEST_UM;
       * INTERRUPT during a move STOPS it where it is; so does a move that takes too long;
       * the motor standing still short of its target = an error, not 'arrived';
       * zero() while MOUNTED needs confirm=True (it moves the limits along);
       * with ... / close() stops a move still going and releases the COM port; a new MFC1()
         in the same kernel first closes the previous one.
MOTOR  set at every connect, as MFC1-1.py: 16 microsteps (from the XML), speed 100 (TMCL
       units, 8 ... 2047; velocity= changes it), acceleration 50, motor power off 200 ms after
       a move.
NEEDS  pylablib + pyserial (pip install pylablib pyserial). One program per COM port: ZStepper
       Control closed, MFC1-1.py's motor closed (z_motor.close()), no other kernel connected.
"""
import atexit
import os
import time
import xml.etree.ElementTree as ET

import mfc1_find_port as FP
import mfc1_settings as S

XML = os.path.join(FP.HERE, "bin", "x64", "ZStepperSettings.xml")   # Thorlabs' own settings
FULL_STEPS_PER_TURN = 200                   # (Documents\MFC1 Direct Serial Commutication.docx)
SPEED, ACCEL, FREEWHEEL_MS = 100, 50, 200   # as MFC1-1.py (TMCL units; ms)
AP_SPEED_NOW, AP_FREEWHEEL = 3, 204         # TMCL axis parameters: actual speed, freewheel delay
_current = None                             # the MFC1 open in this kernel (one at a time)


class MFC1Error(RuntimeError):
    """Something refused or failed; the message says what. A refused move moved NOTHING."""


def read_xml(path=XML):
    """(microsteps per full step, um per microstep, (lowest, highest) um) from Thorlabs'
    ZStepperSettings.xml -- or Thorlabs' values for the current motor if it is not there."""
    microstep, mm_per_rot, lo, hi = 16, 0.019305, -2.0, 2.0
    if os.path.isfile(path):
        root = ET.parse(path).getroot()
        sc, rc = root.find("StepConfig"), root.find("RangeConfig")
        if sc is not None:
            microstep = int(float(sc.get("microstep", microstep)))
            mm_per_rot = float(sc.get("mmPerRot", mm_per_rot))
        if rc is not None:
            lo, hi = float(rc.get("minMM", lo)), float(rc.get("maxMM", hi))
    if microstep < 1 or microstep & (microstep - 1) or mm_per_rot <= 0:
        raise MFC1Error(f"{path}: microstep must be a power of 2 and mmPerRot > 0")
    return microstep, mm_per_rot * 1000.0 / (FULL_STEPS_PER_TURN * microstep), (lo * 1000.0, hi * 1000.0)


def safety_range(settings=S):
    """(lowest z, highest z, toward) allowed from the start, from mfc1_settings.py."""
    if not settings.MOUNTED:
        L = float(settings.NOT_MOUNTED_LIMIT_UM)
        return -L, L, None
    toward = settings.TOWARD_SAMPLE if settings.TOWARD_SAMPLE in (1, -1) else None
    if toward is None:
        L = float(settings.DIRECTION_TEST_UM)
        return -L, L, None
    t, a = float(settings.MAX_TOWARD_UM), float(settings.MAX_AWAY_UM)
    if t < 0 or a < 0:
        raise MFC1Error("mfc1_settings.py: MAX_TOWARD_UM and MAX_AWAY_UM must be >= 0")
    return (-a, t, 1) if toward == 1 else (-t, a, -1)


class MFC1:
    def __init__(self, port=None, velocity=None, fake=False, ask=True, timeout_s=60.0, verbose=True):
        global _current
        if _current is not None:                    # (a cell run again: release the old one)
            _current.close()
        self.mounted = bool(S.MOUNTED)
        self.z_min, self.z_max, self.toward = safety_range()
        self.max_step_um = float(S.MAX_STEP_UM)
        self.timeout_s, self.verbose, self.fake = float(timeout_s), verbose, fake
        self.microstep, self.um_per_step, self.range_um = read_xml()
        self.speed = SPEED if velocity is None else int(velocity)
        if not 8 <= self.speed <= 2047:
            raise MFC1Error(f"velocity = {velocity}: allowed 8 ... 2047 (TMCL units)")
        self._dev, self._open = None, False
        self._start = self._target = 0              # controller microsteps: the START, the last target
        self._still_since = None
        self.target_um = 0.0
        self.port = "fake" if fake else None
        if self.mounted and ask:
            self._confirm_start()
        if fake:
            self._fake_until, self._fake_from, self._fake_to, self._fake_t0 = 0.0, 0.0, 0.0, 0.0
            self._open = True
            self._say("MFC1: PRETEND motor (fake=True) -- nothing moves")
        else:
            self._connect(port)
        self._say("  allowed: " + self.describe_limits())
        _current = self
        atexit.register(self.close)

    def toward_limit(self):
        """How far (um) it may go TOWARD the sample from the start (unknown direction: either way)."""
        if self.toward is None:
            return max(abs(self.z_min), abs(self.z_max))
        return self.z_max if self.toward == 1 else -self.z_min

    def describe_limits(self):
        if not self.mounted:
            return f"+-{self.z_max:g} um (NOT on the microscope: mfc1_settings.MOUNTED = False)"
        if self.toward is None:
            return (f"+-{self.z_max:g} um only -- TOWARD_SAMPLE not set yet (mfc1_settings.py): "
                    "find the direction first")
        tw = self.toward_limit()
        aw = -self.z_min if self.toward == 1 else self.z_max
        return (f"at most {tw:g} um TOWARD the sample (z {'+' if self.toward == 1 else '-'}) and "
                f"{aw:g} um away, from the start")

    def _confirm_start(self):
        print("\n" + "!" * 92)
        print("!! The MFC1 is ON THE MICROSCOPE (mfc1_settings.MOUNTED = True).")
        print("!! The START = where the objective is NOW. From here it may move " + self.describe_limits()
              + ".")
        print("!! Is the objective NOW focused by eye on the sample (or further away), with MORE than "
              f"{self.toward_limit():g} um between the lens and the sample?")
        print("!" * 92)
        a = input("Enter = yes, it is at a safe gap / n = stop > ").strip().lower()
        if a.startswith("n"):
            raise MFC1Error("stopped: bring the objective to a safe gap (focused by eye) first")

    # -- connecting ------------------------------------------------------------------------------
    def _connect(self, port):
        try:
            from pylablib.devices import Trinamic
        except ImportError:
            raise MFC1Error("pylablib is missing in this Python: pip install pylablib "
                            "(MFC1-1.py uses it too)") from None
        self.port = port or FP.find_port(verbose=self.verbose)          # found + checked (moves nothing)
        try:
            self._dev = Trinamic.TMCMx110((self.port, FP.BAUD))
        except Exception as e:
            raise MFC1Error(f"could not open the MFC1 on {self.port}: {e}\n  In use? Close ZStepper "
                            "Control / MFC1-1.py's motor (z_motor.close()) / the other kernel.") from None
        self._open = True
        try:
            d = self._dev
            d.stop()                                # (a move left going by an earlier script)
            self._wait_still()
            d.set_microstep_resolution(self.microstep)
            if d.get_microstep_resolution() != self.microstep:
                raise MFC1Error(f"the controller would not take {self.microstep} microsteps: the "
                                "um per step would be wrong -- not using it")
            d.setup_velocity(speed=self.speed, accel=ACCEL)
            d.set_axis_parameter(AP_FREEWHEEL, FREEWHEEL_MS)
            self._start = self._target = d.get_position()              # here = the START (0)
            um_s = self.speed * d.get_velocity_factor() * self.um_per_step
        except BaseException:
            self.close()
            raise
        self._say(f"MFC1 on {self.port}: connected, the START = here (controller step {self._start}); "
                  f"{self.um_per_step * 1000:.2f} nm per microstep, about {um_s:.0f} um/s")

    def _say(self, text):
        if self.verbose:
            print(text)

    def _wait_still(self, timeout_s=5.0):
        t0 = time.time()
        while self._dev.get_axis_parameter(AP_SPEED_NOW) and time.time() - t0 < timeout_s:
            time.sleep(0.01)

    # -- moving --------------------------------------------------------------------------------
    @property
    def position(self):
        """um from the start, read back from the controller (its step count, not a measurement)."""
        if self.fake:
            return self._fake_now() * 1000.0
        return (self._dev.get_position() - self._start) * self.um_per_step

    def check_target(self, z_um):
        """Raises MFC1Error if z_um is not allowed (nothing moves); else returns it as float."""
        z_um = float(z_um)
        eps = 1e-9
        if z_um > self.z_max + eps or z_um < self.z_min - eps:
            toward_side = self.toward is not None and (z_um > self.z_max if self.toward == 1
                                                       else z_um < self.z_min)
            raise MFC1Error(
                f"{z_um:+.2f} um is past the SAFETY limit" +
                (" TOWARD THE SAMPLE" if toward_side else "") +
                f" (allowed: {self.describe_limits()}): refused, nothing moved")
        if not self.range_um[0] - eps <= z_um <= self.range_um[1] + eps:
            raise MFC1Error(f"{z_um:+.2f} um is outside the XML range {self.range_um[0]:+.0f} ... "
                            f"{self.range_um[1]:+.0f} um: refused, nothing moved")
        if abs(z_um - self.target_um) > self.max_step_um + eps:
            raise MFC1Error(f"a single move of {z_um - self.target_um:+.1f} um is more than "
                            f"MAX_STEP_UM = {self.max_step_um:g} um: refused, nothing moved -- "
                            "move in smaller steps")
        return z_um

    def move_to(self, z_um, wait=True):
        """Absolute move (um from the start), after the safety checks."""
        if not self._open:
            raise MFC1Error("the MFC1 is closed")
        z_um = self.check_target(z_um)
        if self.fake:
            self._fake_start(z_um / 1000.0)
        else:
            self._target = self._start + int(round(z_um / self.um_per_step))
            self._still_since = None
            self._dev.move_to(self._target)
        self.target_um = z_um
        return self.wait() if wait else None

    def move_by(self, dz_um, wait=True):
        """Relative move, from the last TARGET (so small steps do not add up rounding)."""
        return self.move_to(self.target_um + float(dz_um), wait=wait)

    def busy(self):
        """True while the last move is still going. Standing still SHORT of the target for more
        than a second (a refused or cut-off move) raises MFC1Error."""
        if self.fake:
            return time.time() < self._fake_until
        if self._dev.get_axis_parameter(AP_SPEED_NOW):             # turning
            self._still_since = None
            return True
        short = self._target - self._dev.get_position()
        if short == 0:                                             # there, standing still
            return False
        now = time.time()                       # (still, not there: normal just after the command)
        if self._still_since is None:
            self._still_since = now
        elif now - self._still_since > 1.0:
            raise MFC1Error(f"the motor stands still {short * self.um_per_step:+.2f} um short of its "
                            "target: the move did not finish")
        return True

    def wait(self):
        """Until the move is done; returns the position read back (um). INTERRUPT = STOP."""
        t0 = time.time()
        try:
            while self.busy():
                if time.time() - t0 > self.timeout_s:
                    self.halt()
                    raise MFC1Error(f"the move did not finish within {self.timeout_s:g} s: stopped")
                time.sleep(0.02)
        except KeyboardInterrupt:
            self.halt()
            raise
        return self.position

    def halt(self):
        """STOP a move: the target becomes where it is now."""
        if self.fake:
            now = self._fake_now()
            self._fake_from = self._fake_to = now
            self._fake_until = 0.0
        else:
            self._dev.stop()
            self._wait_still()
            self._target = self._dev.get_position()
        self.target_um = self.position
        print(f"MFC1 STOPPED at {self.target_um:+.2f} um")

    def zero(self, confirm=False):
        """Where it stands now becomes the START (0) -- and the safety limits move ALONG with it.
        While MOUNTED only with confirm=True: the objective focused by eye / at a safe gap NOW."""
        if self.mounted and not confirm:
            raise MFC1Error("zero() moves the safety limits along: only with the objective at a SAFE gap "
                            "(focused by eye) -- then zero(confirm=True)")
        if self.fake:
            self._fake_to = self._fake_from = 0.0
            self._fake_until = 0.0
        else:
            self._start = self._target = self._dev.get_position()
        self.target_um = 0.0

    # -- the pretend motor: moves at 100 um/s, so the scripts take a realistic time ------------
    def _fake_now(self):
        if time.time() >= self._fake_until:
            return self._fake_to
        f = 1.0 - (self._fake_until - time.time()) / max(self._fake_until - self._fake_t0, 1e-9)
        return self._fake_from + f * (self._fake_to - self._fake_from)

    def _fake_start(self, to_mm):
        self._fake_from, self._fake_to = self._fake_now(), to_mm
        self._fake_t0 = time.time()
        self._fake_until = self._fake_t0 + abs(to_mm - self._fake_from) / 0.1 + 0.02

    # -- releasing -----------------------------------------------------------------------------
    def close(self):
        """Stops a move still going, releases the COM port (the motor keeps its place). Safe to
        call twice."""
        global _current
        if self._dev is not None:
            try:
                if self._dev.get_axis_parameter(AP_SPEED_NOW):       # never leave it turning
                    self._dev.stop()
                    print("MFC1: a move was still going -- STOPPED")
            except Exception:
                pass
            try:
                self._dev.close()
            except Exception:
                pass
            self._dev = None
            self._say(f"MFC1 on {self.port}: released")
        self._open = False
        if _current is self:
            _current = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
