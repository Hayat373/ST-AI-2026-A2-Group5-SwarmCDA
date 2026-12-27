"""Write blank (not yet executed) Kaggle notebooks for the revision experiments to notebooks/revision/blank/.

The executed notebooks in notebooks/revision/ keep the outputs of the runs that produced results/; this script
never touches them. Its JOBS cover the same runs, regrouped without the failed ImageNet-C download attempts.

    python notebooks/revision/make_revision_notebooks.py           # all notebooks
    python notebooks/revision/make_revision_notebooks.py 12_vit     # only notebooks whose name contains "12_vit"

Every notebook is self-contained: the project code is stored inside it as a base64 zip. It downloads its data and
source models, runs its tasks on all GPUs of the session and writes one JSON log per (method, domain order) to
results_<RUN_ID>.zip, which `experiments/merge_results.py` copies into results/.

Work is a queue of units (the methods of one domain order, about CHUNK_MIN minutes each) in priority order. A unit
only starts if it fits before SESSION_HOURS, so a session that is cut short still delivers its first runs; running
the notebook again with its earlier output attached skips the finished runs.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "runs"))
from make_run_notebooks import CARRY_CELL, MODEL_CELL, UNPACK, code, md  # noqa: E402  (cells shared with runs/)

SESSION_HOURS = 9.3   # below Kaggle's 12 h session limit
CHUNK_MIN = 45.0

# ---------------------------------------------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------------------------------------------
SWARM_S = "SwarmCDA-S (stable fitness)"
FIXED = "Abl: Fixed weights (no PSO)"
OURS = "SwarmCDA (Ours)"
# Short streams (2,000 images per corruption): Source-Only, BN-Adapt, SwarmCDA and the fixed weighting do not depend
# on the update budget and come from results/ctta/<bench>/matched; Tent and SHOT-IM with one Adam step on CIFAR-100-C
# from results/ctta/cifar100c/default.
PUB10 = ["Tent", "SHOT-IM", "EATA", "CoTTA", "SAR", "RoTTA", SWARM_S]
PUB100 = ["EATA", "CoTTA", "SAR", "RoTTA", SWARM_S]
ALL = ["Source-Only", "BN-Adapt", "Tent", "SHOT-IM", "EATA", "CoTTA", "SAR", "RoTTA", OURS, SWARM_S, FIXED]
# ViT-B/16 has no BatchNorm: BN-Adapt equals Source-Only and RoTTA does not apply; CoTTA with 32 augmentations of a
# ViT-B does not fit in one session.
VIT = ["Source-Only", "Tent", "SHOT-IM", "EATA", "SAR", OURS, SWARM_S, FIXED]

# Seconds per batch on one T4 (WideResNet-28-10 / ResNeXt-29 at batch 200; ResNet-50 and ViT-B/16 at batch 64).
SEC = {
    "cifar10c": {"Source-Only": 0.94, "BN-Adapt": 0.95, "Tent": 1.89, "SHOT-IM": 1.89, "EATA": 1.90, "CoTTA": 8.0,
                 "SAR": 3.8, "RoTTA": 3.6, OURS: 6.65, SWARM_S: 6.65, FIXED: 2.84},
    "cifar100c": {"Source-Only": 0.26, "BN-Adapt": 0.27, "Tent": 0.58, "SHOT-IM": 0.58, "EATA": 0.59, "CoTTA": 5.3,
                  "SAR": 1.16, "RoTTA": 1.0, OURS: 2.02, SWARM_S: 2.02, FIXED: 0.89},
    "imagenetc": {"Source-Only": 0.16, "BN-Adapt": 0.16, "Tent": 0.42, "SHOT-IM": 0.42, "EATA": 0.42, "CoTTA": 1.2,
                  "SAR": 0.82, "RoTTA": 0.68, OURS: 1.1, SWARM_S: 1.1, FIXED: 0.47},
    "imagenetc_vit": {"Source-Only": 0.75, "Tent": 2.0, "SHOT-IM": 2.0, "EATA": 2.0, "SAR": 3.9, OURS: 5.2,
                      SWARM_S: 5.2, FIXED: 2.2},
}
BATCHES = {"paper": 150, "full": 750, "gradual": 675, "recurring": 750, "imagenetc": 1185}
EXTRA_MIN = {("cifar10c", "paper"): 5.7, ("cifar100c", "paper"): 2.3}  # accuracy matrix + start-up


def est_min(bench: str, protocol: str, method: str) -> float:
    nb = BATCHES["imagenetc" if bench.startswith("imagenetc") else protocol]
    return SEC[bench][method] * nb / 60.0 + EXTRA_MIN.get((bench, protocol), 1.0)


def T(bench: str, protocol: str, perms, methods) -> dict:
    return dict(bench=bench, protocol=protocol, budget="published", perms=list(perms), methods=list(methods))


R = lambda a, b: list(range(a, b))  # noqa: E731

# ---------------------------------------------------------------------------------------------------------------
# Notebooks: run id -> (description, tasks in priority order)
# ---------------------------------------------------------------------------------------------------------------
JOBS = {
    "01_main_cifar10c_o00-04_cifar100c_o00-09": (
        "Main comparison at the published settings: CIFAR-10-C orders 0-4, CIFAR-100-C orders 0-9",
        [T("cifar10c", "paper", R(0, 5), PUB10), T("cifar100c", "paper", R(0, 10), PUB100)]),
    "02_main_cifar10c_o05-09_cifar100c_o10-19": (
        "Main comparison at the published settings: CIFAR-10-C orders 5-9, CIFAR-100-C orders 10-19",
        [T("cifar10c", "paper", R(5, 10), PUB10), T("cifar100c", "paper", R(10, 20), PUB100)]),
    "03_main_cifar100c_o20-29_cifar10c_o10-14": (
        "Main comparison at the published settings: CIFAR-100-C orders 20-29, CIFAR-10-C orders 10-14",
        [T("cifar100c", "paper", R(20, 30), PUB100), T("cifar10c", "paper", R(10, 15), PUB10)]),
    "04_main_cifar10c_o15-21": (
        "Main comparison at the published settings: CIFAR-10-C orders 15-21",
        [T("cifar10c", "paper", R(15, 22), PUB10)]),
    "05_main_cifar10c_o22-29": (
        "Main comparison at the published settings: CIFAR-10-C orders 22-29",
        [T("cifar10c", "paper", R(22, 30), PUB10)]),
    "06_long_cifar100c_o00-03": (
        "Standard 10,000-image streams on CIFAR-100-C, orders 0-3",
        [T("cifar100c", "full", R(0, 4), ALL)]),
    "07_long_cifar100c_o04-07": (
        "Standard 10,000-image streams on CIFAR-100-C, orders 4-7",
        [T("cifar100c", "full", R(4, 8), ALL)]),
    "08_long_cifar10c_o00_gradual_cifar100c_o00-01": (
        "Standard 10,000-image stream on CIFAR-10-C (canonical order); gradual shift on CIFAR-100-C, orders 0-1",
        [T("cifar10c", "full", [0], ALL), T("cifar100c", "gradual", R(0, 2), ALL)]),
    "09_gradual_recurring_cifar100c_o02-03": (
        "Gradual and recurring shifts on CIFAR-100-C, orders 2-3",
        [T("cifar100c", "gradual", R(2, 4), ALL), T("cifar100c", "recurring", R(2, 4), ALL)]),
    "10_imagenetc_r50_o00-02_recurring_cifar100c_o00-01": (
        "ImageNet-C with ResNet-50, orders 0-2; recurring shift on CIFAR-100-C, orders 0-1",
        [T("imagenetc", "full", R(0, 3), ALL), T("cifar100c", "recurring", R(0, 2), ALL)]),
    "11_imagenetc_r50_o03-04_vit_o00_gradual_cifar100c_o04": (
        "ImageNet-C with ViT-B/16, order 0, and ResNet-50, orders 3-4; gradual shift on CIFAR-100-C, order 4",
        [T("imagenetc_vit", "full", [0], VIT), T("imagenetc", "full", R(3, 5), ALL),
         T("cifar100c", "gradual", [4], ALL)]),
    "12_vit_imagenetc_o01": (
        "ImageNet-C with ViT-B/16, order 1",
        [T("imagenetc_vit", "full", [1], VIT)]),
}


def units(tasks):
    """Methods of one domain order grouped into units of about CHUNK_MIN minutes (as the notebook does)."""
    out = []
    for t in tasks:
        for p in t["perms"]:
            cur, tot = [], 0.0
            for m in t["methods"]:
                e = est_min(t["bench"], t["protocol"], m)
                if cur and tot + e > CHUNK_MIN:
                    out.append(tot)
                    cur, tot = [], 0.0
                cur.append(m)
                tot += e
            if cur:
                out.append(tot)
    return out


def gpu_hours(tasks, n_gpu: int = 2) -> float:
    load = [0.0] * n_gpu
    for e in units(tasks):
        load[load.index(min(load))] += e
    return max(load) / 60.0


def code_zip_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted((ROOT / "src").rglob("*.py")):
            z.write(f, f.relative_to(ROOT).as_posix())
        for f in ("experiments/run_ctta.py", "experiments/extract_features.py", "experiments/download_imagenetc.py",
                  "requirements.txt"):
            z.write(ROOT / f, f)
    return base64.b64encode(buf.getvalue()).decode()


NAMES = {"cifar10c": "CIFAR-10-C (WideResNet-28-10)", "cifar100c": "CIFAR-100-C (ResNeXt-29 AugMix)",
         "imagenetc": "ImageNet-C (ResNet-50)", "imagenetc_vit": "ImageNet-C (ViT-B/16)"}
PROTOCOLS = {"paper": "2,000 images per corruption", "full": "10,000 images per corruption",
             "gradual": "gradual shift", "recurring": "recurring shift (10 rounds)"}

HEADER = """# SwarmCDA: continual test-time adaptation, {what}

| Benchmark | Stream | Domain orders | Methods |
|---|---|---|---|
{rows}

Requirements: GPU session with internet access. Output: `results_{run_id}.zip` with one JSON log per run and
the package versions; merge it into `results/` with `python experiments/merge_results.py results_*.zip`.
"""

CONFIG = """
RUN_ID = {run_id!r}
TASKS = {tasks}
EST_MIN = {est}   # estimated minutes per run: "bench|protocol" -> method -> minutes
SESSION_HOURS = {hours}   # no unit starts unless it fits before this time
SAFETY = 1.2
CHUNK_MIN = {chunk}
IMNET_HOURS = 4.5        # give up the ImageNet-C download after this time
N_STREAM = {{"paper": 2000, "full": 0, "gradual": 0, "recurring": 0}}

import base64, glob, io, json, os, re, shutil, signal, subprocess, sys, time, zipfile
T0 = time.time()
W = os.environ.get("WORK_DIR", "/kaggle/working")
PROJECT_DIR = os.environ.get("PROJECT_DIR", "/tmp/project")
DATA = os.environ.get("DATA_DIR", "/tmp/data")   # outside W: data is not saved as output
IMNET_DIR = f"{{DATA}}/ImageNet-C"
RES = f"{{W}}/results_out/results"
ZIP_NAME = f"{{W}}/results_{{RUN_ID}}.zip"
os.makedirs(RES, exist_ok=True)
try:
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
except FileNotFoundError:
    print("WARNING: no GPU found")
print(RUN_ID, "-", sum(len(t["perms"]) * len(t["methods"]) for t in TASKS), "runs")
"""

DATA_CELL = """
# Datasets. ImageNet-C: an attached copy if there is one, otherwise severity 5 from Zenodo in the background.
BENCHES = sorted({t["bench"] for t in TASKS})
DATASETS = [b for b in BENCHES if not b.startswith("imagenetc")]
os.makedirs(DATA, exist_ok=True)
IMNET_PROC = None
if any(b.startswith("imagenetc") for b in BENCHES):
    att = [a for d in range(1, 8) for a in glob.glob("/kaggle/input/" + "*/" * d + "gaussian_noise/5")]
    if att:
        IMNET_DIR = os.path.dirname(os.path.dirname(att[0]))
        open(f"{DATA}/IMNET_READY", "w").write(IMNET_DIR)
        print("attached ImageNet-C:", IMNET_DIR)
    else:
        print("downloading ImageNet-C in the background (log: imagenetc_download.log)")
        IMNET_PROC = subprocess.Popen([sys.executable, "-u", "experiments/download_imagenetc.py", "--out", IMNET_DIR,
                                       "--hours", str(IMNET_HOURS)], stdout=open(f"{W}/imagenetc_download.log", "a"),
                                      stderr=subprocess.STDOUT, start_new_session=True)

URL = {"cifar10c": ("CIFAR-10-C", "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar"),
       "cifar100c": ("CIFAR-100-C", "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar")}
for ds in DATASETS:
    folder, url = URL[ds]
    for attempt in range(4):
        if os.path.exists(f"{DATA}/{folder}/labels.npy"):
            break
        r = subprocess.run(["wget", "-q", "-O", f"/tmp/{ds}.tar", url])
        if r.returncode == 0 and subprocess.run(["tar", "-xf", f"/tmp/{ds}.tar", "-C", DATA]).returncode == 0:
            os.remove(f"/tmp/{ds}.tar")
        else:
            print(f"{folder}: download failed (attempt {attempt + 1}/4), retrying in 1 min", flush=True)
            time.sleep(60)
    assert os.path.exists(f"{DATA}/{folder}/labels.npy"), f"{folder} could not be downloaded"
    print(folder, "ready", flush=True)
"""

IMNET_MODEL_CELL = """
# ImageNet source models: ResNet-50 (RobustBench 'Standard_R50') and ViT-B/16 (timm).
if "imagenetc_vit" in BENCHES:
    if subprocess.run([sys.executable, "-c", "import timm"]).returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"])
    r = subprocess.run([sys.executable, "-c", f"from src.ctta.benchmarks import load_vit_b16; load_vit_b16('{DATA}/models')"])
    print("ViT-B/16 ready" if r.returncode == 0 else "WARNING: ViT-B/16 download failed")
if "imagenetc" in BENCHES:
    r = subprocess.run([sys.executable, "-c",
        f"from robustbench.utils import load_model; load_model(model_name='Standard_R50', dataset='imagenet', "
        f"threat_model='corruptions', model_dir='{DATA}/models')"])
    print("ResNet-50 ready" if r.returncode == 0 else "WARNING: ResNet-50 download failed")
"""

RUN_CELL = """
# Priority queue of units on all GPUs.
import torch

def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

def is_imnet(t):
    return t["bench"].startswith("imagenetc")

def out_dir(t):
    tag = t["bench"] + ("" if t["protocol"] == "paper" or is_imnet(t) else "_" + t["protocol"])
    return f"{RES}/ctta/{tag}/{t['budget']}"

def run_file(t, m, p):
    return f"{out_dir(t)}/{slug(m)}__perm{p:02d}.json"

def make_units():
    out = []
    for ti, t in enumerate(TASKS):
        for p in t["perms"]:
            cur, tot = [], 0.0
            for m in t["methods"]:
                if os.path.exists(run_file(t, m, p)):
                    continue
                e = EST_MIN[t["bench"] + "|" + t["protocol"]][m]
                if cur and tot + e > CHUNK_MIN:
                    out.append(dict(task=ti, perm=p, methods=cur, est=tot))
                    cur, tot = [], 0.0
                cur.append(m)
                tot += e
            if cur:
                out.append(dict(task=ti, perm=p, methods=cur, est=tot))
    return out

def imnet_state():
    if os.path.exists(f"{DATA}/IMNET_READY"):
        return "ready", open(f"{DATA}/IMNET_READY").read().strip()
    if os.path.exists(f"{IMNET_DIR}/READY"):
        return "ready", IMNET_DIR
    if os.path.exists(f"{IMNET_DIR}/FAILED") or (IMNET_PROC is not None and IMNET_PROC.poll() is not None):
        return "failed", None
    return "waiting", None

def command(u):
    t = TASKS[u["task"]]
    c = [sys.executable, "-u", "experiments/run_ctta.py", "--benchmark", t["bench"], "--budget", t["budget"],
         "--n-perms", "30", "--perms", str(u["perm"]), "--methods", ",".join(u["methods"]), "--output-dir", out_dir(t)]
    if is_imnet(t):
        c += ["--data-root", imnet_state()[1], "--model-dir", f"{DATA}/models", "--n-stream", "5000"]
    else:
        c += ["--data-root", DATA, "--protocol", t["protocol"], "--n-stream", str(N_STREAM[t["protocol"]]),
              "--seg-size", "1000", "--rounds", "10"]
    return c

def launch(gpu, u):
    t = TASKS[u["task"]]
    log = open(f"{W}/run_gpu{gpu}.log", "a")
    log.write(f"\\n### {time.strftime('%H:%M')} {t['bench']}/{t['protocol']} order {u['perm']}: {', '.join(u['methods'])}\\n")
    log.flush()
    return subprocess.Popen(command(u), env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)

def zip_results():
    subprocess.run(f"cd {W}/results_out && zip -qr {ZIP_NAME} results", shell=True)

files = [run_file(t, m, p) for t in TASKS for p in t["perms"] for m in t["methods"]]
queue = make_units()
n_gpu = max(1, torch.cuda.device_count())
print(f"{len(files)} runs, {sum(map(os.path.exists, files))} already done; {len(queue)} units on {n_gpu} GPU(s)", flush=True)
running, last_report = {}, 0.0
while True:
    hrs = (time.time() - T0) / 3600
    for g, (proc, u, t0) in list(running.items()):
        if proc.poll() is not None:
            del running[g]
            t = TASKS[u["task"]]
            miss = [m for m in u["methods"] if not os.path.exists(run_file(t, m, u["perm"]))]
            if miss:
                print(f"  GPU{g}: {t['bench']}/{t['protocol']} order {u['perm']} ended (code {proc.returncode}) "
                      f"without {miss}; see run_gpu{g}.log", flush=True)
    if hrs > SESSION_HOURS:
        print(f"Session limit of {SESSION_HOURS} h reached: stopping the running units.", flush=True)
        for proc, u, t0 in running.values():
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait()
        running = {}
        break
    st = imnet_state()[0]
    if st == "failed" and any(is_imnet(TASKS[u["task"]]) for u in queue):
        print("ImageNet-C is not available: its runs are skipped (see imagenetc_download.log)", flush=True)
        queue = [u for u in queue if not is_imnet(TASKS[u["task"]])]
    left_min = (SESSION_HOURS - hrs) * 60
    for g in range(n_gpu):
        if g in running:
            continue
        pick = next((u for u in queue if (st == "ready" or not is_imnet(TASKS[u["task"]]))
                     and u["est"] * SAFETY <= left_min), None)
        if pick is not None:
            queue.remove(pick)
            running[g] = (launch(g, pick), pick, time.time())
    waiting_imnet = st == "waiting" and any(is_imnet(TASKS[u["task"]]) for u in queue)
    if not running and not (waiting_imnet and any(u["est"] * SAFETY <= left_min for u in queue)):
        break
    if time.time() - last_report > 600:
        last_report = time.time()
        print(time.strftime("%H:%M"), f"[{hrs:4.1f} h] {sum(map(os.path.exists, files))} / {len(files)} runs finished, "
              f"{len(queue)} units queued" + (", waiting for ImageNet-C" if waiting_imnet else ""), flush=True)
        zip_results()
    time.sleep(30)

if IMNET_PROC is not None and IMNET_PROC.poll() is None:
    os.killpg(IMNET_PROC.pid, signal.SIGTERM)
zip_results()
missing = [f.split("/results/", 1)[1] for f in files if not os.path.exists(f)]
print(f"\\n{len(files) - len(missing)} / {len(files)} runs finished in {(time.time() - T0) / 3600:.1f} h -> {ZIP_NAME}")
if missing:
    print("Not run:", *missing, sep="\\n  ")
"""

_NCHECK = '    if json.loads(data).get("meta", {}).get("n_stream") not in (None, N_STREAM):\n        return 0\n'
assert _NCHECK in CARRY_CELL
CARRY = CARRY_CELL.replace(_NCHECK, "")  # several stream lengths in one notebook: no stream-length filter


def header(run_id: str, what: str, tasks) -> str:
    rows = []
    for t in tasks:
        p = t["perms"]
        orders = str(p[0]) if len(p) == 1 else f"{p[0]}-{p[-1]}"
        rows.append(f"| {NAMES[t['bench']]} | {PROTOCOLS['full' if t['bench'].startswith('imagenetc') else t['protocol']]}"
                    f" | {orders} | {', '.join(t['methods'])} |")
    return HEADER.format(what=what[0].lower() + what[1:], rows="\n".join(rows), run_id=run_id)


def build(run_id: str, what: str, tasks, b64: str) -> dict:
    est = {}
    for t in tasks:
        est.setdefault(t["bench"] + "|" + t["protocol"], {}).update(
            {m: round(est_min(t["bench"], t["protocol"], m), 1) for m in t["methods"]})
    has_imnet = any(t["bench"].startswith("imagenetc") for t in tasks)
    cells = [md(header(run_id, what, tasks)),
             code(CONFIG.format(run_id=run_id, tasks=json.dumps(tasks), est=json.dumps(est), hours=SESSION_HOURS,
                                chunk=CHUNK_MIN)),
             code(UNPACK.format(b64=b64)),
             code(DATA_CELL),
             code(MODEL_CELL)]
    if has_imnet:
        cells.append(code(IMNET_MODEL_CELL))
    cells += [code(CARRY), code(RUN_CELL)]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    only = sys.argv[1:]
    b64 = code_zip_b64()
    for run_id, (what, tasks) in JOBS.items():
        if only and not any(o in run_id for o in only):
            continue
        (HERE / "blank").mkdir(exist_ok=True)
        (HERE / "blank" / f"{run_id}.ipynb").write_text(json.dumps(build(run_id, what, tasks, b64), indent=1))
        n = sum(len(t["perms"]) * len(t["methods"]) for t in tasks)
        print(f"{run_id + '.ipynb':58s} {n:4d} runs  ~{gpu_hours(tasks):.1f} GPU-h per GPU")


if __name__ == "__main__":
    main()
