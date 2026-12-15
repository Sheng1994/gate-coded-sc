#!/usr/bin/env python3
"""Add the autorun hook to a PetaLinux u-boot ramdisk (legacy image header + gzip + newc cpio), without root:
etc/init.d/autorun-sd (0755) and the link etc/rc5.d/S98autorun -> ../init.d/autorun-sd, inserted before the trailer.

    python3 patch_ramdisk_autorun.py uramdisk.image.gz autorun-sd uramdisk.image.gz.autorun
"""
import binascii, gzip, struct, sys
from pathlib import Path

src, hook, dst = sys.argv[1:4]
blob = Path(src).read_bytes()
hdr = bytearray(blob[:64])
assert struct.unpack(">I", hdr[:4])[0] == 0x27051956, "not a u-boot legacy image"
cpio = gzip.decompress(blob[64:64 + struct.unpack(">I", hdr[12:16])[0]])

names, pos, trailer, prefix = [], 0, None, None
while True:
    h = cpio[pos:pos + 110]
    assert h[:6] in (b"070701", b"070702"), f"bad magic at {pos}"
    fsize, nsize = int(h[54:62], 16), int(h[94:102], 16)
    name = cpio[pos + 110:pos + 110 + nsize - 1].decode()
    if name == "TRAILER!!!":
        trailer = pos
        break
    names.append(name)
    if name.endswith("etc/init.d/rcS"):
        prefix = name[:-len("etc/init.d/rcS")]
    pos = (((pos + 110 + nsize) + 3) & ~3) + fsize
    pos = (pos + 3) & ~3
assert prefix is not None, "etc/init.d/rcS not found"
for n in ("etc/init.d/autorun-sd", "etc/rc5.d/S98autorun"):
    assert prefix + n not in names, f"{n} already present"


def entry(name, mode, data, ino):
    nb = name.encode() + b"\0"
    fields = [ino, mode, 0, 0, 1, 0, len(data), 0, 0, 0, 0, len(nb), 0]
    h = b"070701" + b"".join(f"{v:08x}".encode() for v in fields)
    out = h + nb
    out += b"\0" * ((-len(out)) & 3)
    out += data + b"\0" * ((-len(data)) & 3)
    return out


add = entry(prefix + "etc/init.d/autorun-sd", 0o100755, Path(hook).read_bytes(), 0x7ff00001)
add += entry(prefix + "etc/rc5.d/S98autorun", 0o120777, b"../init.d/autorun-sd", 0x7ff00002)
new = cpio[:trailer] + add + cpio[trailer:]
payload = gzip.compress(new, compresslevel=9, mtime=0)
struct.pack_into(">I", hdr, 12, len(payload))
struct.pack_into(">I", hdr, 24, binascii.crc32(payload) & 0xffffffff)
struct.pack_into(">I", hdr, 4, 0)
struct.pack_into(">I", hdr, 4, binascii.crc32(bytes(hdr)) & 0xffffffff)
Path(dst).write_bytes(bytes(hdr) + payload)
print(f"prefix={prefix!r} entries={len(names)} cpio {len(cpio)} -> {len(new)} bytes, image {len(blob)} -> {64 + len(payload)}")
