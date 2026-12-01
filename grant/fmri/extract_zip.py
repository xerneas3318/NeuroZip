"""Extract members of the chunk-downloaded betas_csv.zip without concatenating.

usage: python -I grant/fmri/extract_zip.py <parts_dir> <out_dir> [substr ...]
Presents part_000..part_NNN as one seekable file to zipfile (zip64 aware).
"""
import io
import os
import shutil
import sys
import zipfile


class MultiPart(io.RawIOBase):
    def __init__(self, paths):
        self.paths = paths
        self.sizes = [os.path.getsize(p) for p in paths]
        self.starts = [sum(self.sizes[:i]) for i in range(len(paths))]
        self.total = sum(self.sizes)
        self.pos = 0
        self.fh = [None] * len(paths)

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.total + off)
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        n = len(b); got = 0
        while got < n and self.pos < self.total:
            i = max(j for j, s in enumerate(self.starts) if s <= self.pos)
            if self.fh[i] is None:
                self.fh[i] = open(self.paths[i], "rb")
            f = self.fh[i]; f.seek(self.pos - self.starts[i])
            chunk = f.read(min(n - got, self.sizes[i] - (self.pos - self.starts[i])))
            if not chunk:
                break
            b[got:got + len(chunk)] = chunk
            got += len(chunk); self.pos += len(chunk)
        return got


def main():
    parts_dir, out_dir, subs = sys.argv[1], sys.argv[2], sys.argv[3:]
    parts = sorted(os.path.join(parts_dir, p) for p in os.listdir(parts_dir)
                   if p.startswith("part_") and not p.endswith(".tmp"))
    z = zipfile.ZipFile(io.BufferedReader(MultiPart(parts), 1 << 22))
    os.makedirs(out_dir, exist_ok=True)
    for info in z.infolist():
        name = info.filename
        if name.endswith("/") or name.startswith("__MACOSX") or "/" in name.strip("/").split("/", 1)[-1]:
            continue
        if subs and not any(s in name for s in subs):
            continue
        dst = os.path.join(out_dir, os.path.basename(name))
        if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
            print("have", dst, flush=True); continue
        print("extract", name, info.file_size, flush=True)
        with z.open(info) as src, open(dst + ".tmp", "wb") as out:
            shutil.copyfileobj(src, out, 1 << 24)
        os.replace(dst + ".tmp", dst)
    print("EXTRACT_DONE", flush=True)


if __name__ == "__main__":
    main()
