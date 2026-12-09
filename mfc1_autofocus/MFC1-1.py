"""
Object-oriented driver for the Thorlabs MFC1 microscope controller.

The MFC1 uses a Trinamic stepper motor controller and is accessed through
PyLabLib's Trinamic.TMCMx110 interface.
"""

from pylablib.devices import Trinamic
import time

import mfc1_find_port as FP


class MFC1:
    """Interface to the MFC1 microscope Z-axis controller."""

    # TMCM axis parameters
    FREEWHEEL_PARAM = 204
    LOAD_PARAM = 206

    def __init__(
        self,
        port: str | None = None,
        microstep_resolution: int = 16,
        speed: int = 100,
        acceleration: int = 50,
        freewheel_time: int = 200,
        gear_ratio: float = 5.18,
        steps: int = 200,

    ):
        """
        Create an MFC1 controller object.

        Parameters
        ----------
        port :
            Serial COM port used by the controller, e.g. "COM5".
            None (default): found automatically with mfc1_find_port
            (by USB ID, checked with a harmless TMCL firmware query).

        microstep_resolution :
            Number of microsteps per full motor step.

        speed :
            Maximum velocity setting passed to the Trinamic controller.

        acceleration :
            Acceleration setting passed to the Trinamic controller.

        freewheel_time :
            Time in milliseconds before motor power is removed after
            reaching zero velocity. 0 means motor power remains enabled.
        """

        self.port = port
        self.steps = steps
        self.gear_ratio = gear_ratio
        self.microstep_resolution = microstep_resolution
        self.speed = speed
        self.acceleration = acceleration
        self.freewheel_time = freewheel_time

        self._motor = None
        self.connect()

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self):
        """Open the connection and configure the controller."""

        if self._motor is not None:
            return

        # An MFC1 object from an earlier run in this same Python/Jupyter
        # session may still hold the port (e.g. the run stopped with an
        # error before close()). Close it first, otherwise the port is
        # "IN USE". (Stored on the mfc1_find_port module because that
        # survives re-running this file; the MFC1 class itself does not.)
        previous = getattr(FP, "_mfc1_open", None)
        if previous is not None and previous is not self:
            print("Closing the MFC1 connection left open by an earlier run.")
            try:
                previous.close()
            except Exception as e:
                print(f"  (could not close it cleanly: {e})")
            FP._mfc1_open = None

        if self.port is None:
            # Raises FP.MFC1NotFound (with the reason) if no usable MFC1 port
            self.port = FP.find_port()

        self._motor = Trinamic.TMCMx110(self.port)
        FP._mfc1_open = self

        self._motor.set_microstep_resolution(
            self.microstep_resolution
        )

        self._motor.setup_velocity(
            speed=self.speed,
            accel=self.acceleration
        )

        self._motor.set_axis_parameter(
            self.FREEWHEEL_PARAM,
            self.freewheel_time
        )

        print(f"MFC1 connected on {self.port}")
        print(f"Initial position: {self.get_position()}")

    def close(self):
        """Close the connection to the motor controller."""

        if self._motor is not None:
            self._motor.close()
            self._motor = None
            print("MFC1 connection closed.")
        if getattr(FP, "_mfc1_open", None) is self:
            FP._mfc1_open = None

    def __enter__(self):
        """Allow use with a Python 'with' statement."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Always close the connection when leaving a 'with' block."""
        self.close()

    # ------------------------------------------------------------------
    # Internal checks
    # ------------------------------------------------------------------

    def _check_connection(self):
        if self._motor is None:
            raise RuntimeError(
                "MFC1 is not connected. Call connect() first."
            )

    # ------------------------------------------------------------------
    # Position
    # ------------------------------------------------------------------

    def get_position(self) -> int:
        """Return the current motor position in microsteps."""

        self._check_connection()
        return self._motor.get_position()

    def set_position_reference(self, position: int = 0):
        """
        Redefine the current physical position as `position`.

        This does not move the motor.
        """

        self._check_connection()
        return self._motor.set_position_reference(position)

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def move_by(self, distance: int, wait: bool = True):
        """
        Move relative to the current position.

        Parameters
        ----------
        distance :
            Relative displacement in motor microsteps.

        wait :
            If True, block until the movement has completed.
        """

        self._check_connection()

        self._send_move(self._motor.move_by, distance)

        if wait:
            self.wait_until_stopped()

    def move_to(self, position: int, wait: bool = True):
        """
        Move to an absolute motor position.

        Parameters
        ----------
        position :
            Target position in motor microsteps.

        wait :
            If True, block until movement has completed.
        """

        self._check_connection()

        self._send_move(self._motor.move_to, position)

        if wait:
            self.wait_until_stopped()

    @property
    def full_rev(self) -> int:
        """Microsteps per full revolution of the gearbox output
        (gear_ratio * steps * microstep_resolution = 16576 by default)."""

        return int(round(self.gear_ratio * self.steps
                         * self.microstep_resolution))

    def rotate(self, turns: float = 5, wait: bool = True):
        """
        Rotate by a number of full revolutions, relative to the current position.

        Parameters
        ----------
        turns :
            Number of revolutions (default 5). Negative turns the other way;
            fractions such as 0.5 are allowed.

        wait :
            If True, block until the rotation has completed.
        """

        self.move_by(int(round(turns * self.full_rev)), wait=wait)

    @staticmethod
    def _send_move(move, value):
        """Send a move command; explain the controller's 'command not available'."""

        try:
            move(int(value))
        except Trinamic.TrinamicError as e:
            if "status: 6" in str(e):
                raise RuntimeError(
                    "The MFC1 refused the move (TMCL status 6, 'Command not "
                    "available'). It talks over USB but will not drive the "
                    "motor: is the MFC1's 24 V power supply ON? (USB alone "
                    "powers the electronics, not the motor.)"
                ) from e
            raise

    def stop(self):
        """Immediately request the motor to stop."""

        self._check_connection()
        self._motor.stop()

    def is_moving(self) -> bool:
        """Return True while the motor is moving."""

        self._check_connection()
        return self._motor.is_moving()

    def wait_until_stopped(self):
        """Wait until the active movement has completed."""

        self._check_connection()
        self._motor.wait_move()

    # ------------------------------------------------------------------
    # Motor configuration
    # ------------------------------------------------------------------

    def set_velocity(self, speed: int, acceleration: int):
        """Set maximum motor speed and acceleration."""

        self._check_connection()

        self.speed = speed
        self.acceleration = acceleration

        return self._motor.setup_velocity(
            speed=speed,
            accel=acceleration
        )

    def get_velocity(self):
        """Return the current velocity parameters."""

        self._check_connection()
        return self._motor.get_velocity_parameters()

    def get_current(self):
        """Return motor run and hold-current parameters."""

        self._check_connection()
        return self._motor.get_current_parameters()

    # ------------------------------------------------------------------
    # Load / StallGuard
    # ------------------------------------------------------------------

    def get_load(self) -> int:
        """
        Read the Trinamic load value.

        Axis parameter 206 is the actual load value used by StallGuard.
        """

        self._check_connection()

        return self._motor.get_axis_parameter(
            self.LOAD_PARAM
        )

    def set_freewheel_time(self, milliseconds: int):
        """
        Set the time before motor current is removed after stopping.

        0 means that motor power is never automatically removed.
        """

        self._check_connection()

        self.freewheel_time = milliseconds

        return self._motor.set_axis_parameter(
            self.FREEWHEEL_PARAM,
            milliseconds
        )

    # ------------------------------------------------------------------
    # Timing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def timestamp_ns() -> int:
        """
        Return a monotonic host-computer timestamp.

        Useful later for correlating motor events with detector events.
        """

        return time.perf_counter_ns()
    

    # Example usage (test block)
if __name__ == "__main__":
    z_motor = MFC1(microstep_resolution=16, speed=100,
         acceleration=50)

    print('Position:', z_motor.get_position())
    print('Load', z_motor.get_load())

    full_rev = int(z_motor.gear_ratio*z_motor.microstep_resolution*z_motor.steps)

    # z_motor.move_by(-.100)
    # z_motor.move_to(127485)
    z_motor.rotate(2)          # 5 full turns (rotate(-5) = back)
    z_motor.rotate(-2)
    z_motor.rotate(1)
    z_motor.rotate(-5)

    # print('New position', z_motor.get_position())
    # time.sleep(0.3)

    # z_motor.move_by(-2*full_rev)


    print('New position', z_motor.get_position())

    z_motor.close()