"""Download the part of ImageNet-C that the CTTA runs use: severity 5 of the 15 corruptions, images
ILSVRC2012_val_00000001 ... 00009999 (the first 5,000 of them by file name are streamed).

The four Zenodo tar files (record 2235448: blur, digital, noise, weather; about 60 GB together) are streamed
through `tar` with a wildcard, so only the needed JPEG files (about 2-4 GB) are written to disk. The four
downloads run in parallel; an incomplete corruption folder is downloaded again (up to --retries times).

On success the file <out>/READY is written, on failure <out>/FAILED (with the reason). The Kaggle notebooks start
this script in the background and run CIFAR work while it downloads.

    python experiments/download_imagenetc.py --out /tmp/data/ImageNet-C --hours 3
"""

from __future__ import annotations

import argparse
import subprocess
import threading
import time
from pathlib import Path

URL = "https://zenodo.org/records/2235448/files/{}.tar"
GROUPS = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog", "brightness"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
PATTERN = "*/5/*/ILSVRC2012_val_0000*"


def count(out: Path, corruption: str) -> int:
    n = 0
    for d in out.rglob(corruption):
        if (d / "5").is_dir():
            n += sum(1 for _ in (d / "5").glob("*/*.JPEG"))
    return n


UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
VARIANTS = ["https://zenodo.org/records/2235448/files/{}.tar",
            "https://zenodo.org/records/2235448/files/{}.tar?download=1",
            "https://zenodo.org/api/records/2235448/files/{}.tar/content"]


def probe(group: str):
    """(url, gzip?) of the first URL form that sends the archive: a gzip stream (the Zenodo files are gzip-compressed
    although named .tar; tar cannot detect that on a pipe) or a plain tar header ('ustar' at byte 257). Else None,
    after logging what Zenodo sent."""
    for v in VARIANTS:
        url = v.format(group)
        try:
            r = subprocess.run(["curl", "-sSL", "-A", UA, "-r", "0-1023", "--max-time", "60", "-D", "/dev/stderr",
                                "-o", "-", url], capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            print(f"[{group}] {url}: no answer in 120 s", flush=True)
            continue
        head, data = r.stderr.decode("latin-1"), r.stdout  # headers (all redirects) / first bytes of the body
        if data[:2] == b"\x1f\x8b":
            return url, True
        if data[257:262] == b"ustar":
            return url, False
        lines = head.splitlines()
        status = [l for l in lines if l.startswith("HTTP/")]
        ctype = [l for l in lines if l.lower().startswith(("content-type", "content-encoding"))]
        print(f"[{group}] {url}: not a tar file. status {status} {ctype} first bytes {data[:160]!r}", flush=True)
    return None


def fetch(group: str, out: Path, need: int, retries: int, deadline: float, status: dict) -> None:
    for attempt in range(1, retries + 1):
        if all(count(out, c) >= need for c in GROUPS[group]):
            break
        left = deadline - time.time()
        if left < 60:
            status[group] = "deadline reached"
            return
        t0 = time.time()
        if attempt > 1:  # Zenodo refuses too many requests (HTTP 429): wait 2, 4, 8, ... min, before the deadline
            time.sleep(min(120 * 2 ** (attempt - 2), 1200, max(0.0, deadline - time.time() - 120)))
        found = probe(group)
        if found is None:
            print(f"[{group}] attempt {attempt}: Zenodo did not send the tar file (see the lines above)", flush=True)
            continue
        url, gz = found
        cmd = (f"set -o pipefail; curl -sSL --fail -A '{UA}' --retry 8 --retry-delay 60 --connect-timeout 60 "
               f"'{url}' "
               f"| tar -x{'z' if gz else ''} -C '{out}' --wildcards '{PATTERN}'")
        try:
            r = subprocess.run(["bash", "-c", cmd], timeout=left)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        got = {c: count(out, c) for c in GROUPS[group]}
        print(f"[{group}] attempt {attempt} ({'gzip' if gz else 'tar'}): rc={rc}, {time.time() - t0:.0f}s, images per corruption {got}", flush=True)
    ok = all(count(out, c) >= need for c in GROUPS[group])
    status[group] = "ok" if ok else "incomplete"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--need", type=int, default=5000, help="Images needed per corruption.")
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--hours", type=float, default=3.0, help="Give up after this many hours.")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("READY", "FAILED"):
        (out / f).unlink(missing_ok=True)
    deadline = time.time() + 3600 * args.hours
    status: dict = {}
    threads = [threading.Thread(target=fetch, args=(g, out, args.need, args.retries, deadline, status)) for g in GROUPS]
    for t in threads:  # start the four downloads 20 s apart (fewer simultaneous requests to Zenodo)
        t.start()
        time.sleep(20)
    for t in threads:
        t.join()
    bad = {g: s for g, s in status.items() if s != "ok"}
    if bad:
        (out / "FAILED").write_text(f"ImageNet-C download incomplete: {bad}\n")
        print("FAILED", bad, flush=True)
    else:
        (out / "READY").write_text("ok\n")
        print("ImageNet-C ready:", {c: count(out, c) for cs in GROUPS.values() for c in cs}, flush=True)


if __name__ == "__main__":
    main()
