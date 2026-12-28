"""Verify xorriso's HFS+ catalog and optionally clear its regular-file Finder codes.

Run only on a fresh staging ISO before UDIF compression. Never modify a DMG,
an installed volume, file data, or the special slnk/rhap codes on symlinks.
"""
import argparse
import stat
import struct
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def catalog(stream):
    # xorriso's Apple Partition Map uses 512-byte sectors in this build.
    stream.seek(512)
    first = stream.read(512)
    entries = struct.unpack_from(">I", first, 4)[0]
    require(first[:2] == b"PM" and 1 <= entries <= 64, "Unexpected partition map")
    for i in range(1, entries + 1):
        stream.seek(i * 512)
        entry = stream.read(512)
        if entry[48:80].rstrip(b"\0") == b"Apple_HFS":
            break
    else:
        raise ValueError("Missing Apple_HFS partition")
    start, sectors = struct.unpack_from(">II", entry, 8)
    stream.seek(start * 512 + 1024)
    header = stream.read(512)
    require(header[:4] == b"H+\0\x04", "Expected an HFS+ volume")
    files, folders, block = struct.unpack_from(">III", header, 32)
    # Only handle a contiguous catalog fork, as emitted by xorriso.
    size, _, blocks, offset, length = struct.unpack_from(">QIIII", header, 272)
    require(length == blocks and 0 < size == blocks * block <= 128 << 20
            and offset * block >= 2048 and (offset + blocks) * block <= sectors * 512,
            "Unexpected catalog extent")
    base = start * 512 + offset * block
    stream.seek(base)
    data = bytearray(stream.read(size))
    require(len(data) == size, "Truncated catalog")
    return base, data, files, folders


def inspect_image(path, fix=False):
    with Path(path).open("r+b" if fix else "rb") as stream:
        base, data, files, folders = catalog(stream)
        _, _, records, node, last, width, _, count = struct.unpack_from(">H4IHHI", data, 14)
        require(width >= 512 and count * width == len(data), "Invalid catalog B-tree")
        previous = regular = links = directories = seen = 0
        changes = []
        while node:
            pos = node * width
            require(node < count and data[pos + 8] == 255, "Invalid leaf")
            following, back, _, _, items = struct.unpack_from(">IIBBH", data, pos)
            require(back == previous and 0 < items <= records - seen, "Invalid leaf chain")
            seen += items
            for i in range(items):
                end, key = struct.unpack_from(">HH", data, pos + width - 4 - i * 2)
                require(14 <= key < end <= width - 2 * (items + 1), "Invalid record")
                value = key + 2 + struct.unpack_from(">H", data, pos + key)[0]
                require(value + 2 <= end, "Invalid key")
                record = pos + value
                kind = struct.unpack_from(">H", data, record)[0]
                if kind in (3, 4):  # Catalog thread records have no Finder fields.
                    continue
                require(kind in (1, 2) and value + 80 <= end, "Unknown catalog record")
                mode = struct.unpack_from(">H", data, record + 42)[0]
                info = data[record + 48:record + 80]
                if kind == 1:
                    require(not any(info), "Unexpected folder metadata")
                    directories += 1
                elif stat.S_ISLNK(mode):
                    require(info == b"slnkrhap" + bytes(24), "Unexpected symlink metadata")
                    links += 1
                else:
                    require(stat.S_ISREG(mode), "Unexpected file type")
                    regular += 1
                    if info == b"????????" + bytes(24):
                        changes.append(record + 48)
                    else:
                        require(not any(info), "Unexpected FinderInfo on regular file")
            previous, node = node, following
        require(previous == last and seen == records and regular + links == files
                and regular and directories == folders + 1, "Incomplete catalog scan")
        if changes:
            require(fix, f"Found {len(changes)} regular files with xorriso FinderInfo")
            # Validate the entire tree before writing. Offsets refer only to catalog metadata.
            for offset in changes:
                data[offset:offset + 8] = bytes(8)
            stream.seek(base)
            require(stream.write(data) == len(data), "Incomplete catalog write")
        return regular, links, len(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iso", type=Path)
    parser.add_argument("--fix", action="store_true", help="Normalize a new staging ISO in place")
    args = parser.parse_args()
    regular, links, changed = inspect_image(args.iso, args.fix)
    print(f"HFS+ regular files {regular}, symlinks {links}, FinderInfo cleared {changed}")
