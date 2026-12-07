"""
mfc1_find_port.py -- finds the COM port of the Thorlabs MFC1 focus controller BY ITSELF and
writes it into ZStepperSettings.xml, so the port number never has to be looked up by hand.

HOW IT FINDS IT
  1. Every COM port Windows knows is listed (pyserial). The MFC1's controller is a Trinamic
     stepper module: it shows up with USB ID VID 2A3C / PID 0100, named "TRINAMIC Stepper
     Device" (Driver\\Trinamic.inf). ONLY a port with that ID (or that name) is used -- the
     other COM ports (lasers, filter wheels, ...) are never opened or written to.
  2. The port is CHECKED with one harmless question in TMCL, the MFC1's own language:
     'firmware version' (command 136; it moves nothing). A correct answer = it is the MFC1
     and the port is free.
  3. portID="..." in ZStepperSettings.xml (Application\\ and bin\\x64\\) is set to that number;
     the rest of the file stays exactly as it was. The first time, the original is kept as
     ZStepperSettings_backup_voor_autoport.xml next to it.

USE
  * the control program: double-click 'Start ZStepper Control.bat' (this folder). It does the
    same with PowerShell (no Python needed) and then opens ZStepper_Control.exe.
  * from a terminal:  python mfc1_find_port.py            find, check, write the XMLs
                      python mfc1_find_port.py --launch   ... and open ZStepper Control
  * from your own script (e.g. the autofocus), BEFORE ThorZStepper.dll's FindDevices:
        import mfc1_find_port as M
        port = M.prepare()          # e.g. 'COM5': found, checked, written into the XMLs
    (M.find_port() only finds + checks; M.set_port(port, files=[...]) writes other XMLs.)
  Needs pyserial (Anaconda has it; otherwise: pip install pyserial).

IF IT FAILS (it says why, and lists every COM port it does see)
  * no MFC1 found: the 24 V power on? the USB cable in? the driver installed? (Device
    Manager: 'TRINAMIC Stepper Device' under 'Other devices' = no driver yet -> Update
    driver -> Browse -> the Driver folder here; then unplug/replug the USB.)
  * IN USE: ZStepper Control, or another Python kernel, has the port open -- close it.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

def _software_folder():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        import mfc1_settings
        if getattr(mfc1_settings, "MFC1_FOLDER", None):
            return mfc1_settings.MFC1_FOLDER
    except ImportError:
        pass
    if os.path.isdir(os.path.join(here, "bin", "x64")):
        return here
    return os.path.join(os.path.expanduser("~"), "Downloads", "MFC1_v2.4")


HERE = _software_folder()                     # Thorlabs' MFC1 software folder
APP = os.path.join(HERE, "Application")
XML_FILES = [os.path.join(APP, "ZStepperSettings.xml"),
             os.path.join(HERE, "bin", "x64", "ZStepperSettings.xml")]
VID, PID = 0x2A3C, 0x0100               # Trinamic, 'TRINAMIC Stepper Device' (Driver\Trinamic.inf)
NAME = re.compile(r"trinamic|tmcm", re.I)
BAUD = 115200                           # (ZStepperSettings.xml: baudRate)
ADDRESS = 1                             # (ZStepperSettings.xml: address)
BACKUP = "ZStepperSettings_backup_voor_autoport.xml"
HINT = ("  Check: the MFC1's 24 V power ON? the USB cable in? the driver installed (Device Manager:\n"
        "  'TRINAMIC Stepper Device' under 'Other devices' = no driver -> Update driver -> Browse ->\n"
        f"  {os.path.join(HERE, 'Driver')}; then unplug and replug the USB)?")


class MFC1NotFound(RuntimeError):
    """No usable MFC1 port; the message says why."""


def _ports():
    try:
        from serial.tools import list_ports
    except ImportError:
        raise MFC1NotFound("pyserial is missing: pip install pyserial") from None
    return list(list_ports.comports())


def _is_mfc1(p):
    """The USB ID decides when Windows reports one; otherwise the name."""
    if p.vid is not None:
        return p.vid == VID and p.pid == PID
    text = " ".join(str(x) for x in (p.description, p.manufacturer, p.product, p.hwid) if x)
    return bool(NAME.search(text))


def tmcl(ser, command, type_=0, value=0, motor=0, address=ADDRESS):
    """One TMCL command: 9 bytes (Documents\\MFC1 Direct Serial Commutication.docx).
    Returns (status, value) of the reply, or None (no reply / wrong checksum). Status 100 = OK."""
    pkt = bytes([address, command, type_, motor]) + int(value).to_bytes(4, "big", signed=True)
    pkt += bytes([sum(pkt) & 0xFF])
    ser.reset_input_buffer()
    ser.write(pkt)
    r = ser.read(9)
    if len(r) != 9 or (sum(r[:8]) & 0xFF) != r[8]:
        return None
    return r[2], int.from_bytes(r[4:8], "big", signed=True)


def check(port):
    """(True, what answered) -- or (False, why this port cannot be used)."""
    import serial
    try:
        with serial.Serial(port, BAUD, timeout=0.5, write_timeout=0.5) as ser:
            reply = tmcl(ser, 136, 1)                     # firmware version: moves nothing
    except (serial.SerialException, OSError) as e:
        if re.search(r"access|denied|busy|in use|permission", str(e), re.I):
            return False, "IN USE -- close ZStepper Control (or the other Python kernel that has it)"
        return False, f"could not be opened ({e})"
    if reply is None:
        return False, "opened, but no TMCL answer (the MFC1's 24 V power off?)"
    status, value = reply
    if status != 100:
        return False, f"answered with TMCL status {status} (100 = OK)"
    module = value >> 16
    return True, (f"TMCM-{module}" if module in (110, 1110, 1140) else "a TMCL module") + \
        f" answered (version 0x{value:08X})"


def find_port(check_it=True, verbose=True):
    """The MFC1's port, e.g. 'COM5'. Raises MFC1NotFound (with the reason) if there is none."""
    ports = _ports()
    found = sorted((p for p in ports if _is_mfc1(p)),
                   key=lambda p: int(re.sub(r"\D", "", p.device) or 0))
    if not found:
        seen = "\n".join(f"    {p.device}: {p.description}  [{p.hwid}]" for p in ports) or "    (none)"
        raise MFC1NotFound("no MFC1 (TRINAMIC Stepper Device, USB 2A3C:0100) among the COM ports.\n"
                           f"  COM ports seen:\n{seen}\n{HINT}")
    if not check_it:
        if verbose:
            print(f"MFC1: {found[0].device} ({found[0].description}), not checked")
        return found[0].device
    why = []
    for p in found:
        ok, what = check(p.device)
        if ok:
            if verbose:
                print(f"MFC1: {p.device} ({p.description}) -- {what}")
            return p.device
        why.append(f"{p.device}: {what}")
    raise MFC1NotFound("the MFC1's port is there but not usable:\n  " + "\n  ".join(why))


def set_port(port, files=XML_FILES, verbose=True):
    """Writes portID (the number of 'COMn') into the <Connection> tag of each XML; nothing else
    in the files changes. Returns n."""
    m = re.fullmatch(r"(?i)COM(\d+)", str(port).strip())
    if not m:
        raise ValueError(f"not a COM port: {port!r}")
    n = m.group(1)
    rx = re.compile(r'(<Connection\b[^>]*?\bportID\s*=\s*")(\d*)(")')
    for f in files:
        if not os.path.isfile(f):
            continue
        with open(f, "rb") as fh:
            raw = fh.read()
        bom = raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8-sig")
        hit = rx.search(text)
        if hit is None:
            raise MFC1NotFound(f"no portID in the <Connection> tag of {f}")
        if hit.group(2) == n:
            if verbose:
                print(f"  {f}: portID already {n}")
            continue
        backup = os.path.join(os.path.dirname(f), BACKUP)
        if not os.path.exists(backup):
            shutil.copy2(f, backup)
        text = text[:hit.start(2)] + n + text[hit.end(2):]
        with open(f, "wb") as fh:
            fh.write((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
        if verbose:
            print(f"  {f}: portID {hit.group(2) or '(empty)'} -> {n}")
    return int(n)


def prepare(files=XML_FILES, verbose=True):
    """find_port() + set_port(): call this before ThorZStepper.dll's FindDevices."""
    port = find_port(verbose=verbose)
    set_port(port, files, verbose=verbose)
    return port


def launch():
    """ZStepper Control, started IN its own folder (it loads .\\ThorZStepper.dll and the XML
    from the folder it is started in)."""
    subprocess.Popen([os.path.join(APP, "ZStepper_Control.exe")], cwd=APP)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Find the MFC1's COM port and write it into "
                                             "ZStepperSettings.xml.")
    ap.add_argument("--launch", action="store_true", help="then open ZStepper Control")
    ap.add_argument("--no-check", action="store_true", help="skip the TMCL check")
    a = ap.parse_args()
    try:
        port = find_port(check_it=not a.no_check)
        set_port(port)
    except MFC1NotFound as e:
        print("MFC1 NOT FOUND --", e)
        sys.exit(1)
    if a.launch:
        launch()
