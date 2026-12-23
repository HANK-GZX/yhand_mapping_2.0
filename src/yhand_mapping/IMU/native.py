"""Forsense V1.1. Decode native wire w,x,y,z without normalization or Euler conversion."""

import fcntl
import math
import os
import select
import struct
import termios
import time
from contextlib import contextmanager

# Packet lengths and CRC match yhand_imu/protocol.py. Consume Euler packets as
# complete frames, never search their payload for an embedded quaternion.
LENGTHS = {0x02: 44, 0x22: 49, 0x23: 53, 0x64: 4, 0x753D: 4}


def crc32(data):
    crc = 1
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xEDB88320 if crc & 1 else 0)
    return crc


class Decoder:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data):
        self.buffer.extend(data)
        while True:
            start = self.buffer.find(b"\xaa\x55")
            if start < 0:
                self.buffer[:] = b"\xaa" if self.buffer.endswith(b"\xaa") else b""
                return
            del self.buffer[:start]
            if len(self.buffer) < 6:
                return
            ident, size = struct.unpack_from("<HH", self.buffer, 2)
            if LENGTHS.get(ident) != size:
                del self.buffer[0]
                continue
            end = 10 + size
            if len(self.buffer) < end:
                return
            packet = bytes(self.buffer[:end])
            if crc32(packet[:-4]) != struct.unpack_from("<I", packet, end - 4)[0]:
                del self.buffer[0]
                yield None, None
                continue
            del self.buffer[:end]
            self.packet = packet  # Original CRC-checked bytes for calibration only.
            yield ident, packet[6:-4]


def native_sample(ident, payload, received):
    if ident != 0x23:
        return None
    timer_us, *wxyz = struct.unpack_from("<I4f", payload)
    if not all(map(math.isfinite, wxyz)) or not any(wxyz):
        return None
    return (received, timer_us, *wxyz)


@contextmanager
def uart(port, *, configure=False):
    # The collector only opens O_RDONLY. Mode commands live in initialize.py.
    flags = os.O_RDWR if configure else os.O_RDONLY
    fd = os.open(port, flags | os.O_NOCTTY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.ioctl(fd, termios.TIOCEXCL)
        attrs = termios.tcgetattr(fd)
        attrs[0] = attrs[1] = attrs[3] = 0
        attrs[2] = (attrs[2] & ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.CRTSCTS)
                    | termios.CS8 | termios.CREAD | termios.CLOCAL)
        attrs[4] = attrs[5] = termios.B115200
        attrs[6][termios.VMIN] = attrs[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        yield fd
    finally:
        os.close(fd)


def read_channel(port, publish, stopped, *, on_native=None):
    """Run only on a background reader. No device writes, retries or stream gates."""
    decoder = Decoder()
    try:
        with uart(port) as fd:
            while not stopped.is_set():
                if not select.select([fd], [], [], 0.2)[0]:
                    continue
                try:
                    data = os.read(fd, 4096)
                except BlockingIOError:
                    continue
                received = time.monotonic()
                if not data:
                    raise OSError("serial EOF")
                for ident, payload in decoder.feed(data):
                    if ident not in (0x64, 0x753D):
                        sample = native_sample(ident, payload, received)
                        publish(sample)
                        if sample is not None and on_native is not None:
                            on_native(sample, decoder.packet)
    finally:
        publish(None)
