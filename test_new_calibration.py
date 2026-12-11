from config import *

from hardware.devices.filter_wheels import CNDWheel

# FW = CNDWheel(COM_port='/dev/cu.usbmodem3C8427C4B41C2')
FW = CNDWheel(COM_port='COM29')

print(FW.getCalibratedPosition())
print(FW.readSensors())

# quit()
FW.stopMovement()
time.sleep(1)
print(FW.readSensors())
print(FW.getCalibratedPosition())
print(FW.getOD())
FW.goDown()
time.sleep(3)
print(FW.getOD())
print(FW.readSensors())
FW.stopMovement()
time.sleep(1)
print(FW.readSensors())
print(FW.getOD())
print(FW.getCalibratedPosition())

FW.setOD(0)

print(FW.readSensors())
print(FW.getCalibratedPosition())
time.sleep(1)



FW.setOD(2.9)
print(FW.readSensors())
print(FW.getCalibratedPosition())
time.sleep(1)

FW.setOD(0)

print(FW.readSensors())
print(FW.getCalibratedPosition())
time.sleep(1)
quit()







input("PRESS ENTER TO CONTINUE")
for od in np.linspace(0, 4, 9):
    pos, _ = FW.linODCalc(OD=od)
    print(f"OD {od:.2f} -> position {pos}")


for od in np.linspace(0, 4, 9):
    print(FW.setOD(od))
    time.sleep(5)
    
quit()
# #     pos, _ = FW.linODCalc(OD=od)
# #     print(f"OD {od:.2f} -> position {pos}")
# # FW.moveToOD(4,safe=False)
start = time.time()

def read_power():
    return (time.time() - start) * 2

target_power = 5

FW.moveUntil(
    "up",
    lambda: read_power() >= target_power,
    speed=200,
    timeout=10
)


FW.close_port()


# start = time.time()
# FW.setSpeed(50)
# while True:
#     FW.goUp()
#     print(FW.getOD())
#     time.sleep(0.1)
#     if time.time() - start >= 30:
#         break
# FW.stopMovement()
# FW.setSpeed(200)

# FW.close_port()
# quit()