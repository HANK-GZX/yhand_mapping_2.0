"""Explicit IMU initialization only. Never imported by either collector."""

import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import time

from . import CHANNELS
from .native import Decoder, crc32, native_sample, uart


def mode52():
    packet = struct.pack("<2sHHffIIii", b"\x55\xaa", 3, 24, 52.0, 0.0, 0, 0, 0, 0)
    return packet + struct.pack("<I", crc32(packet))


def check_port(port):
    # The old rig has one approved 1a86:55d9 adapter on USB 3-1.
    tty = Path("/sys/class/tty") / Path(port).name
    adapter = Path("/sys/bus/usb/devices/3-1").resolve(strict=True)
    ids = tuple((adapter / key).read_text().strip() for key in ("idVendor", "idProduct"))
    if ids != ("1a86", "55d9") or adapter not in (tty / "device").resolve(strict=True).parents:
        raise ValueError("WCH 适配器或 USB 位置不匹配")
    device = os.stat(port, follow_symlinks=False).st_rdev
    if (tty / "dev").read_text().strip() != f"{os.major(device)}:{os.minor(device)}":
        raise ValueError("串口设备号不匹配")
    users = subprocess.run(["/usr/bin/fuser", port], capture_output=True, timeout=3)
    if users.returncode != 1 or users.stdout.strip() or users.stderr.strip():
        raise ValueError("串口在用或无法确认占用情况")


def batches(fd, decoder, seconds):
    # Only this separately invoked setup command waits for a reply.
    end = time.monotonic() + seconds
    while (remaining := end - time.monotonic()) > 0:
        if not select.select([fd], [], [], remaining)[0]:
            break
        data = os.read(fd, 4096)
        if not data:
            raise OSError("serial EOF")
        yield list(decoder.feed(data))


def configure(fd):
    decoder = Decoder()
    sent = acknowledged = native = False
    for packets in batches(fd, decoder, 1.5):
        for ident, payload in packets:
            if native_sample(ident, payload, time.monotonic()) is not None:
                return "已在输出 0x23，未发送指令"
            if ident != 0x02:
                raise ValueError("非预期帧，未发送指令")
        if packets:
            break
    else:
        raise ValueError("未收到完整数据帧，未发送指令")

    # Match the old temporary CMD3 path. After draining the backlog use the
    # next single complete 0x02 boundary, never retry a partial write.
    for packets in batches(fd, decoder, 1.0):
        if any(ident != 0x02 for ident, _ in packets):
            raise ValueError("数据流变化，未发送指令")
        if len(packets) == 1 and not decoder.buffer and not select.select([fd], [], [], 0)[0]:
            command = mode52()
            if os.write(fd, command) != len(command):
                raise OSError("CMD3 写入不完整，不重试")
            sent = True
            break
    if not sent:
        raise ValueError("没有新的完整单帧边界，未发送指令")

    for packets in batches(fd, decoder, 5.0):
        for ident, payload in packets:
            if ident == 0x64:
                command, result = struct.unpack("<HH", payload)
                if command == 3:
                    if result != 1:
                        raise ValueError("设备拒绝 CMD3")
                    acknowledged = True
            if native_sample(ident, payload, time.monotonic()) is not None:
                native = True
        if acknowledged and native:
            return "临时 mode52 已应答，已收到 0x23"
    raise ValueError("未同时收到 CMD3 成功应答和 0x23，不重试")


def main():
    for channel, segment, port in CHANNELS:
        try:
            check_port(port)
            with uart(port, configure=True) as fd:
                print(channel, segment, port, configure(fd))
        except Exception as exc:
            print(f"警告 {channel} {port} 初始化未确认，跳过该通道。{exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
