from config import *

from hardware.devices.filter_wheels import CNDWheel
from hardware.devices.power_meters import PM100D

FW = CNDWheel(COM_port='COM29')
PM = PM100D(532)


FW.setOD(0)
time.sleep(2)
try:
    NUM_OD_STEPS = 25

    OD_RANGE = np.linspace(0,4,NUM_OD_STEPS)

    for od in OD_RANGE:
        FW.setOD(od)
        time.sleep(.5)
        power = PM.read_power()
        print(power)
        print(FW.getOD())
        time.sleep(.5)

finally:
    FW.close_port()