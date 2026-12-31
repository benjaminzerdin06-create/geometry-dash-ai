"""Lists levels made by other players that were opened in the game, from the game's own save.

Only level entries are read, and the save is never changed. Copies go to data/online/,
which stays on this computer.
"""
import base64
import os
import re
import zlib
from pathlib import Path

SAVE = Path(os.environ["LOCALAPPDATA"]) / "GeometryDash" / "CCGameManager.dat"
OUT = Path(__file__).parent / "data" / "online"


def unpack(raw: bytes) -> bytes:
    raw = raw.strip(b"\0 \n").replace(b"-", b"+").replace(b"_", b"/")
    return zlib.decompress(base64.b64decode(raw + b"=" * (-len(raw) % 4)), 47)


def main():
    text = unpack(bytes(b ^ 11 for b in SAVE.read_bytes())).decode("utf8", "replace")
    OUT.mkdir(parents=True, exist_ok=True)
    for m in re.finditer(r"<k>k4</k><s>([^<]+)</s>", text):
        # the entry's id and name come just before its objects
        before = text[max(0, m.start() - 3000):m.start()]
        number = re.findall(r"<k>k1</k><i>(\d+)</i>", before)
        name = re.findall(r"<k>k2</k><s>([^<]*)</s>", before)
        if number:
            (OUT / f"{number[-1]}.txt").write_text(m[1])
            print(number[-1], name[-1] if name else "?", len(m[1]))


if __name__ == "__main__":
    main()
