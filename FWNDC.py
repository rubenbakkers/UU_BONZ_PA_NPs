
"""Package for controlling continuous ND filter wheels.

The code to communicate with the Arduino is based on:
https://forum.arduino.cc/t/two-ways-communication-between-python3-and-arduino/1219738
"""

#%%
"""...................................PACKAGES..............................."""

import numpy as np
import time
import sys
import threading
import queue
import serial
import serial.tools.list_ports
import warnings


#%%
"""....................................FUNCTIONS..............................."""

def showPorts() -> list:
    """Print devices connected to the computer and their COM ports."""

    ports = serial.tools.list_ports.comports()

    print('PORT\tDEVICE\t\t\tMANUFACTURER\t\t\tSERIAL NUMBER')

    for index, value in enumerate(sorted(ports)):
        print(
            index,
            '\t', value.name,
            '\t', value.manufacturer,
            '\t', value.serial_number
        )

    return ports


#%%
"""....................................CLASSES..............................."""

class CNDWheel:
    """Control a continuously variable ND filter wheel using Arduino."""

    STEPS_PER_REV = 1600  # Steps per revolution at 1/8 microstepping

    LUT = [
        ("000", 942),
        ("001", 213),
        ("010", 517),
        ("110", 366),
        ("101", 63),
        ("011", 1510),
        ("111", 1170),
    ]
    LOWER_BOUNDRY = 945
    UPPER_BOUNDRY = 1345
    OVERSHOOT_CORRECTION = 25
    VALID_MICROSTEPS = [1, 2, 4, 8, 16, 32]

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def __init__(
        self,
        COM_port=None,
        baudRate=115200,
        init_ack="OK",
        time_out=5,
        serial_number=None,
        microsteps=8
    ):

        if microsteps not in self.VALID_MICROSTEPS:
            raise ValueError(
                f"Microsteps must be one of {self.VALID_MICROSTEPS}."
            )

        self.baudRate = baudRate
        self.init_ack = init_ack
        self.time_out = time_out
        self.serial_number = serial_number

        self.arduinoQueue = queue.Queue(64)
        self._continuous_moving = False

        # Position tracking
        self.microsteps = microsteps
        self.microstep_scale = microsteps / 8
        self.steps_per_rev = round(
            self.STEPS_PER_REV * self.microstep_scale
        )

        self.current_position = None
        self.position_offset = None
        self.position_valid = False

        if COM_port is not None:
            self.port = COM_port
        else:
            self.port = self.select_COM_Arduino()

        # Establish serial connection
        self.configureArduino()

        # Set the requested microstepping configuration
        response = self.setMicroSteps(microsteps)

        if response == -1:
            self.close_port()
            raise RuntimeError("Could not set the requested microstepping.")

        # Verify microstepping configuration
        settings = self.systemInfo()

        if settings['microsteps'] != microsteps:
            self.close_port()
            raise RuntimeError("Microstepping configuration mismatch.")

        # Find a known sensor location and calibrate position
        try:
            self.calibratePosition()
        except Exception:
            self.close_port()
            raise

    # ------------------------------------------------------------------
    # Arduino connection
    # ------------------------------------------------------------------

    def select_COM_Arduino(self) -> str:
        """Return the COM port corresponding to the Arduino serial number."""

        ports = serial.tools.list_ports.comports()

        for value in ports:
            if self.serial_number == value.serial_number:
                return value.device

        raise IOError('Arduino not detected')

    def listenToArduino(self) -> None:
        """Listen asynchronously to messages from Arduino."""

        message = b''

        while self.serial.is_open:
            try:
                incoming = self.serial.read()

                if incoming == b'\n':
                    self.arduinoQueue.put(
                        message.decode('utf-8').strip().upper()
                    )
                    message = b''

                elif incoming not in (b'', b'\r'):
                    message += incoming

            except (serial.SerialException, OSError):
                break

    def configureArduino(self) -> None:
        """Open serial communication and check the Arduino connection."""

        if self.port is None:
            self.port = self.select_COM_Arduino()

        self.serial = serial.Serial(
            self.port,
            baudrate=self.baudRate,
            timeout=0.1
        )

        arduinoThread = threading.Thread(
            target=self.listenToArduino,
            daemon=True
        )
        arduinoThread.start()

        # Give Arduino time to reset after opening serial
        time.sleep(2)

        # Clear messages generated during startup
        while not self.arduinoQueue.empty():
            self.arduinoQueue.get()

        # Request system information
        self.serial.write(b'I\n')

        start_timeout = time.time()

        while time.time() - start_timeout <= self.time_out:

            if not self.arduinoQueue.empty():
                response = self.arduinoQueue.get()

                if response:
                    print("Arduino settings:", response)
                    print("Arduino successfully connected")
                    return

            time.sleep(0.01)

        self.serial.close()

        raise TimeoutError(
            "Arduino did not respond to system information request."
        )

    def commandReturn(self, set_value=None, return_type='int'):
        """Wait for and process the Arduino response."""

        start_timeout = time.time()

        while time.time() - start_timeout <= self.time_out:

            try:
                return_message = self.arduinoQueue.get(timeout=0.01)

            except queue.Empty:
                continue

            if return_message == "-1":
                warnings.warn(
                    f'Arduino could not set {set_value}'
                )

            if return_type == 'int':
                return int(return_message)

            elif return_type == 'str':
                return return_message

            elif return_type == 'float':
                return float(return_message)

            raise ValueError(f"Unknown return type: {return_type}")

        raise TimeoutError(
            'System timeout, Arduino did not respond.'
        )

    # ------------------------------------------------------------------
    # Position calibration
    # ------------------------------------------------------------------

    def calibratePosition(self):
        """
        Calibrate the Arduino motor counter against the LUT.

        The LUT coordinates are defined at 1/8 microstepping.
        They are scaled to the selected microstepping configuration.
        """

        # Find a known sensor location
        sensor_values = self.findKnownLocation()

        # Convert the sensor list into a five-bit string
        pattern = ''.join(str(int(x)) for x in sensor_values)

        # Identify the corresponding LUT coordinate
        reference_position = self.findLUTPosition(pattern)

        # Convert the LUT coordinate to the current microstep setting
        reference_position = round(
            reference_position * self.microstep_scale
        )

        # Read the Arduino's current motor counter
        motor_position = self.get_position()

        # Calculate the offset between Arduino and calibrated coordinates
        self.position_offset = reference_position - motor_position

        self.position_valid = True

        self.current_position = reference_position

        return reference_position

    def getCalibratedPosition(self):
        """
        Return the estimated wheel position relative to the LUT calibration.

        The returned position is normalized to one revolution.
        """

        if not self.position_valid:
            raise RuntimeError(
                "Position has not been calibrated."
            )


        calibrated_position = (self.get_position() + self.position_offset) % self.steps_per_rev

        self.current_position = calibrated_position

        return calibrated_position

    # ------------------------------------------------------------------
    # Motor settings
    # ------------------------------------------------------------------

    def setAccel(self, acceleration: int) -> int:
        """Set motor acceleration."""

        acceleration = int(acceleration)

        message = 'A' + str(acceleration) + '\n'
        self.serial.write(message.encode('utf-8'))

        return self.commandReturn(acceleration)

    def setSpeed(self, speed: int) -> int:
        """Set motor speed."""

        speed = int(speed)

        message = 'S' + str(speed) + '\n'
        self.serial.write(message.encode('utf-8'))

        return self.commandReturn(speed)

    def setMoveMode(self, movemode: int) -> int:
        """
        Set movement mode.

        0 = continuous movement
        1 = discrete movement
        """

        movemode = int(movemode)

        if movemode not in [0, 1]:
            warnings.warn(
                f'MoveMode should be either 0 or 1, not {movemode}'
            )
            return -1

        message = 'M' + str(movemode) + '\n'
        self.serial.write(message.encode('utf-8'))

        return self.commandReturn(movemode)

    def setMicroSteps(self, microstep: int) -> int:
        """
        Set the DRV8825 microstepping configuration.

        Changing microstepping after calibration invalidates the
        position estimate because the Arduino counter may no longer
        represent the same physical coordinate.
        """

        microstep = int(microstep)

        if microstep not in self.VALID_MICROSTEPS:
            warnings.warn(
                f'Microsteps must be one of {self.VALID_MICROSTEPS}, '
                f'not {microstep}'
            )
            return -1

        message = 'P' + str(microstep) + '\n'
        self.serial.write(message.encode('utf-8'))

        response = self.commandReturn(microstep)

        if response == -1:
            return response

        if microstep != self.microsteps:

            # The old calibration is no longer valid
            self.position_valid = False
            self.position_offset = None
            self.current_position = None

            self.microsteps = microstep
            self.microstep_scale = microstep / 8

            self.steps_per_rev = round(
                self.STEPS_PER_REV * self.microstep_scale
            )

        return response

    # ------------------------------------------------------------------
    # Motor movement
    # ------------------------------------------------------------------

    def setNumSteps(self, numSteps: int, timeout: float = 60) -> int:
        """Move a relative number of microsteps and wait until finished."""

        numSteps = int(numSteps)

        if numSteps == 0:
            return self.get_position()

        self.serial.write(
            f'D{numSteps}\n'.encode('utf-8')
        )

        response = self.commandReturn(return_type='str')

        if response == "BUSY":
            raise RuntimeError(
                "Arduino is busy. Movement was not started."
            )

        if response != "STARTED":
            raise RuntimeError(
                f"Unexpected Arduino response: {response}"
            )

        start_time = time.time()

        while time.time() - start_time < timeout:

            try:
                response = self.arduinoQueue.get(timeout=0.1)

            except queue.Empty:
                continue

            if response == "DONE":
                return self.get_position()

            if response == "BUSY":
                raise RuntimeError(
                    "Arduino reported that it is busy."
                )

        raise TimeoutError(
            "Motor movement did not finish within the timeout."
        )

    def get_position(self) -> int:
        """Get the current Arduino motor position counter."""

        self.serial.write(b'Q\n')

        response = self.commandReturn(return_type='str')

        fields = response.split(',')

        if len(fields) != 3 or fields[0] != "POS":
            raise RuntimeError(
                f"Unexpected position response: {response}"
            )

        return int(fields[1])

    def goUp(self):
        """Start continuous movement in the upward direction."""

        self.serial.write(b'C2\n')

        response = self.commandReturn(return_type='str')

        if response == "STARTED":
            self._continuous_moving = True

        return response

    def goDown(self):
        """Start continuous movement in the downward direction."""

        self.serial.write(b'C1\n')

        response = self.commandReturn(return_type='str')

        if response == "STARTED":
            self._continuous_moving = True

        return response

    def stopMovement(self, timeout=10):
        """Stop continuous movement and wait for Arduino confirmation."""

        self.serial.write(b'X\n')

        start_time = time.time()

        while time.time() - start_time < timeout:

            try:
                response = self.arduinoQueue.get(timeout=0.1)

            except queue.Empty:
                continue

            if response == "STOPPED":
                self._continuous_moving = False
                return True

            if response == "BUSY":
                raise RuntimeError(
                    "Arduino could not stop the requested movement."
                )

        raise TimeoutError(
            "Arduino did not confirm that the motor stopped."
        )

    def moveUntil(self, direction, condition, speed=None, timeout=30):
        """
        Usage:
        
        FW.moveUntil(
            "up",
            lambda: read_power() >= target_power,
            speed=200,
            timeout=10
        )
        
        So with external condition given.
        """
        if speed is not None:
            self.setSpeed(speed)

        start_time = time.time()

        try:
            if direction == "up":
                self.goUp()
            elif direction == "down":
                self.goDown()
            else:
                raise ValueError("Direction must be 'up' or 'down'.")

            while time.time() - start_time < timeout:
                if condition():
                    return self.readSensors()

                time.sleep(0.01)

            raise TimeoutError("Movement condition was not reached.")

        finally:
            self.stopMovement()
    # ------------------------------------------------------------------
    # Sensor functions
    # ------------------------------------------------------------------

    def readSensors(self) -> list:
        """Read the five optical sensors S0-S4."""

        self.serial.write(b'L\n')

        response = self.commandReturn(return_type='str')

        if not response.startswith('L') or len(response) != 6:
            raise RuntimeError(
                f"Invalid sensor response: {response}"
            )

        sensor_values = [
            int(value) for value in response[1:]
        ]

        return sensor_values

    def readPattern(self):
        """Return the five optical sensor readings as a string."""

        return ''.join(
            str(int(x)) for x in self.readSensors()
        )

    # ------------------------------------------------------------------
    # Homing
    # ------------------------------------------------------------------

    def findKnownLocation(self, fast_speed=200, slow_speed=50,
                        org_stepsize=8, settle_time=0.5,
                        movement_timeout=30):

        original_speed = self.systemInfo()['speed']
        original_microsteps = self.microsteps

        def valid_location(location):
            return location[0] == 0 and location[4] == 0

        def wait_for_sensor(expected_valid):
            start_time = time.time()

            while time.time() - start_time < movement_timeout:
                location = self.readSensors()

                if valid_location(location) == expected_valid:
                    self.stopMovement()
                    return location

                time.sleep(0.01)

            self.stopMovement()
            raise TimeoutError("Sensor location not found.")

        try:
            # 1. Move up quickly until a valid sensor location is found
            self.setSpeed(fast_speed)
            self.goUp()
            location = wait_for_sensor(True)
            time.sleep(settle_time)

            # 2. Move down slowly until leaving the valid sensor region
            self.setSpeed(slow_speed)
            self.setMicroSteps(32)
            self.goDown()
            location = wait_for_sensor(True)
            time.sleep(settle_time)

            # 4. Verify the final sensor reading
            final_location = self.readSensors()

            if not valid_location(final_location):
                raise RuntimeError("Unstable sensor reading.")

            print("Known location successfully found.")
            return final_location

        finally:
            self.stopMovement()
            self.setMicroSteps(8)
            self.setSpeed(200)
            time.sleep(1)

    # ------------------------------------------------------------------
    # Optical density control
    # ------------------------------------------------------------------

    # def setOD(self, OD: float) -> float:
    #     """Set the OD value using the Arduino's predefined OD command."""

    #     OD = float(OD)

    #     if OD < 0 or OD > 4:
    #         warnings.warn(
    #             f'OD should be in range 0 to 4, not {OD}.'
    #         )

    #     message = 'O' + str(OD) + '\n'
    #     self.serial.write(message.encode('utf-8'))

    #     return self.commandReturn(
    #         OD,
    #         return_type='float'
    #     )

    def linODCalc(self, OD=None, steps=None,
                lowerOD_steps=LOWER_BOUNDRY,
                upperOD_steps=UPPER_BOUNDRY,
                overshoot_steps = OVERSHOOT_CORRECTION):
        """
        Convert between optical density and motor position.

        OD provided:
            Returns the corresponding motor position and OD.

        Steps provided:
            Returns the motor position and calculated OD.

        OD 0 corresponds to the midpoint of the uncoated section.
        Positions in the uncoated section return OD 0.
        """

        if (OD is None) == (steps is None):
            raise ValueError("Provide either OD or steps, but not both.")

        m = 0.0148
        OD_max = 4.0

        # Scale reference positions for current microstepping
        lower = round(lowerOD_steps * self.microstep_scale)
        upper = round(upperOD_steps * self.microstep_scale)

        rev = self.steps_per_rev

        # Coated and uncoated section lengths
        coated_steps = (lower - upper) % rev
        uncoated_steps = rev - coated_steps

        # OD -> motor position
        if OD is not None:

            OD = float(OD)

            if not 0.0 <= OD <= OD_max:
                raise ValueError(f"OD must be between 0.0 and {OD_max}.")

            # OD 0: midpoint of uncoated section
            if OD == 0:
                position = (lower + uncoated_steps / 2) % rev
                return round(position), 0.0

            # Convert OD to angle
            theta = min(OD / m, 270.0)

            # Convert angle to steps
            relative_steps = round((theta / 360.0) * rev)

            if relative_steps > coated_steps:
                raise ValueError("Requested OD is outside the coated region.")

            # Coating runs in the negative step direction
            position = (lower - relative_steps) % rev
            
            relative_steps = (lower - position) % rev

            if relative_steps < overshoot_steps:
                position = (lower - overshoot_steps) % rev

            elif relative_steps > coated_steps - overshoot_steps:
                position = (lower - (coated_steps - overshoot_steps)) % rev

            return position, OD

        # Motor position -> OD
        if steps is not None:

            steps = int(steps) % rev

            # Position relative to coating start
            relative_steps = (lower - steps) % rev

            # Uncoated section
            if relative_steps > coated_steps:
                return steps, 0.0

            # Convert steps to angle
            theta = (relative_steps / rev) * 360.0

            # Convert angle to OD
            OD = theta * m

            # Correct rounded manufacturer slope at coating endpoint
            if relative_steps == coated_steps:
                OD = OD_max

            return steps, OD

    def setOD(self, OD: float, safe: bool = True):
        
        cur_pos , cur_OD = self.linODCalc(steps=self.getCalibratedPosition())
        print(f"CURRENT OD : {cur_OD}")
        print(f"CURRENT POS: {cur_pos}")
        target_pos , _ = self.linODCalc(OD=OD)
        print(f"REQUESTED OD : {OD}")
        print(f"REQUESTED POS: {target_pos}")
        
        if safe:
            if abs(OD) < 1e-9 and abs(cur_OD) < 1e-9:
                print("TAKING SHORTEST PATH")
                steps = self.shortestMove(cur_pos,target_pos)
                
            elif OD > cur_OD:
                print("MOVING UP IN OD")
                # steps = (target_pos - cur_pos) % self.steps_per_rev
                steps = -((cur_pos - target_pos) % self.steps_per_rev)
                
            
            elif OD < cur_OD:
                print("MOVING DOWN IN OD")
                # steps = -((cur_pos - target_pos) % self.steps_per_rev)
                steps = (target_pos - cur_pos) % self.steps_per_rev
                
                
            else:
                steps = 0
        else:
            print("TAKING SHORTEST PATH")
            steps = self.shortestMove(cur_pos,target_pos)
        
        if steps != 0:
            self.setNumSteps(steps)
        
        _ , cur_OD_level = self.linODCalc(steps=self.getCalibratedPosition())
        
        return round(cur_OD_level,2)
    
    def getOD(self):
        _, OD = self.linODCalc(steps=self.getCalibratedPosition())
        return round(OD,2)
    # ------------------------------------------------------------------
    # System information
    # ------------------------------------------------------------------

    def systemInfo(self, return_raw=False):
        """Request the current Arduino parameter settings."""

        self.serial.write(b'I\n')

        return_message = self.commandReturn(
            return_type='str'
        )

        if return_raw:
            return return_message

        params = {
            'P': 'microsteps',
            'A': 'acceleration',
            'S': 'speed',
            'M': 'movement_mode',
            'O': 'OD'
        }

        system_info = {
            'microsteps': 1,
            'acceleration': 1,
            'speed': 1,
            'movement_mode': 1,
            'OD': 0.0
        }

        # Preserve the parsing approach used in your original script
        index = 0
        return_message = return_message[::-1]

        for i, char in enumerate(return_message):

            if char.isalpha():

                key = params[char]

                system_info[key] = float(
                    return_message[index:i][::-1]
                )

                index = i + 1

        return system_info

    # ------------------------------------------------------------------
    # LUT navigation
    # ------------------------------------------------------------------

    def shortestMove(self, current, target):
        """Calculate the shortest relative movement around the wheel."""

        delta = (
            target - current
        ) % self.steps_per_rev

        if delta > self.steps_per_rev / 2:
            delta -= self.steps_per_rev

        return int(delta)

    def findLUTPosition(self, pattern):
        """Identify the calibrated position from the sensor identifier."""

        # Accept either a list of sensor readings or a string
        if not isinstance(pattern, str):
            pattern = ''.join(
                str(int(x)) for x in pattern
            )

        if len(pattern) != 5:
            raise ValueError(
                "Sensor pattern must contain five bits."
            )

        identifier = pattern[1:4]

        candidates = [
            position
            for code, position in self.LUT
            if code == identifier
        ]

        if not candidates:
            raise RuntimeError(
                f"Sensor pattern {pattern} not found in LUT."
            )

        if len(candidates) > 1:
            raise RuntimeError(
                f"Ambiguous starting location: {pattern}. "
                f"Possible positions: {candidates}"
            )

        return candidates[0]

    def moveToKnownLocation(self, target_pattern="01110", correction_steps=3):
        """
        Navigate to a filter using the calibrated LUT.

        Returns True if the destination sensor pattern is reached.
        """

        if (
            len(target_pattern) != 5
            or not set(target_pattern) <= {"0", "1"}
        ):
            raise ValueError(
                "Target must be a five-bit sensor pattern."
            )

        if (
            target_pattern[0] != "0"
            or target_pattern[4] != "0"
        ):
            raise ValueError(
                "Target must have the form 0xxx0."
            )

        # Read current position
        initial_pattern = self.readPattern()

        if (
            initial_pattern[0] != "0"
            or initial_pattern[4] != "0"
        ):
            raise RuntimeError(
                "Wheel is not at a valid sensor location."
            )

        current_location = self.findLUTPosition(
            initial_pattern
        )

        # Identify destination
        target_id = target_pattern[1:4]

        target_candidates = [
            position
            for code, position in self.LUT
            if code == target_id
        ]

        if len(target_candidates) != 1:
            raise RuntimeError(
                f"Target {target_pattern} has "
                f"{len(target_candidates)} matching LUT locations: "
                f"{target_candidates}"
            )

        target_location = target_candidates[0]

        # Scale LUT coordinates to current microstepping
        current_location = round(
            current_location * self.microstep_scale
        )

        target_location = round(
            target_location * self.microstep_scale
        )

        # Calculate movement
        steps = self.shortestMove(
            current_location,
            target_location
        )

        if steps:
            self.setNumSteps(steps)

        time.sleep(0.3)

        # Verify destination
        final_pattern = self.readPattern()

        if final_pattern == target_pattern:
            return True

        # Try a small correction in either direction
        for direction in (1, -1):

            if direction == -1:
                self.setNumSteps(correction_steps)

            for _ in range(correction_steps):

                self.setNumSteps(direction)

                time.sleep(0.1)

                final_pattern = self.readPattern()

                print(
                    "Correction reading:",
                    final_pattern
                )

                if final_pattern == target_pattern:
                    print(
                        "PASS: Destination reached after correction"
                    )
                    return True

            if direction == 1:
                self.setNumSteps(-correction_steps)

        return False
    
    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def close_port(self) -> int:
        """Stop movement and close serial communication."""

        if (
            getattr(self, '_continuous_moving', False)
            and hasattr(self, 'serial')
            and self.serial.is_open
        ):
            self.stopMovement()

        if (
            hasattr(self, 'serial')
            and self.serial.is_open
        ):
            self.serial.close()

        print("Arduino connection closed.")

        return 0

    def checkConnection(self) -> bool:
        """Check whether the Arduino is powered on and communicating."""

        try:
            settings = self.systemInfo()

            if settings:
                print(
                    "Arduino is ON and connected."
                )
                return True

        except Exception as e:
            print(
                f"Arduino is OFF or not responding: {e}"
            )

        return False

# %%
