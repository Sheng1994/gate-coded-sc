#!/usr/bin/env python3
"""Log the MicroZed console in as root (no password) after a reboot.

The UART helper appends its own marker to every command, which a login
prompt takes as the user name, so the login itself is done with raw writes.

    python3 fpga/microzed/board_login.py [/dev/ttyUSB0]
"""
import sys, time
import serial

port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyUSB0"
p = serial.Serial(port, 115200, timeout=1)


def send(text, wait=2.0):
    p.write(text.encode())
    time.sleep(wait)
    return p.read(8000).decode("latin1")


send("\r\n")
out = send("\r\n")
if "login:" in out or "Password" in out:
    out = send("root\r\n", 3)
    if "Password" in out:
        out = send("\r\n", 3)
out = send("uptime\r\n")
print(out.strip().splitlines()[-2:])
sys.exit(0 if "load average" in out else 1)
