"""Build blank (not yet executed) copies of the self-contained Kaggle notebooks in notebooks/runs/.

The executed notebooks in notebooks/runs/ keep the outputs of the runs that produced results/; this script
writes fresh copies to notebooks/runs/blank/ and never touches them.

    python notebooks/runs/make_run_notebooks.py                                    # all notebooks
    python notebooks/runs/make_run_notebooks.py budget_check_one_step_cifar100c    # only the named ones

A task is (benchmark, n_perms, orders, methods) or (benchmark, n_perms, orders, methods, budget); budget
"matched" (default) writes to results/ctta/<bench>/matched, "default" (one gradient step per batch, the
published setting) to results/ctta/<bench>/default.

Every notebook carries the project code inside it (a base64 zip of src/ and the two scripts it needs),
so it is self-contained and independent of the other notebooks. Re-run this script after any code change.
"""
from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

MAIN = ["Source-Only", "BN-Adapt", "Tent", "SHOT-IM", "EATA", "CoTTA", "SwarmCDA (Ours)"]
ABL = ["Abl: Entropy-only fitness", "Abl: Static PSO (no re-div)", "Abl: Entropy-only + Static",
       "Abl: Fixed weights (no PSO)", "Abl: Random search (same E)"]
ORACLE = ["Diag: Oracle re-div (true boundaries)"]
# Methods re-run on orders 0-9 after the EATA margin and CoTTA augmentation settings were finalized.
REDO = ["EATA", "CoTTA", "Abl: Random search (same E)"]
LATENCY = ["Source-Only", "BN-Adapt", "Tent", "SHOT-IM", "EATA", "CoTTA", "SwarmCDA (Ours)",
           "Abl: Fixed weights (no PSO)", "Abl: Random search (same E)"]
TUNE = ["Tune: V0 current", "Tune: Fixed weights", "Tune: V1 anchor floor", "Tune: V2 stability fitness",
        "Tune: V3 next-batch fitness", "Tune: V4 fast shift detector", "Tune: V5 = V1+V3+V4", "Tune: V6 = V2+V3+V4"]
R = lambda a, b: list(range(a, b))

# run id -> what it runs. TASKS run on both GPUs; SOLO runs afterwards, alone on one GPU (latency).
JOBS = {
    "cifar10c_orders10-14": dict(what="CIFAR-10-C, orders 10-14, all 12 methods",
                       tasks=[("cifar10c", 30, R(10, 15), MAIN + ABL)]),
    "cifar10c_orders15-19": dict(what="CIFAR-10-C, orders 15-19, all 12 methods",
                       tasks=[("cifar10c", 30, R(15, 20), MAIN + ABL)]),
    "cifar10c_orders20-24": dict(what="CIFAR-10-C, orders 20-24, all 12 methods",
                         tasks=[("cifar10c", 30, R(20, 25), MAIN + ABL)]),
    "cifar10c_orders25-29": dict(what="CIFAR-10-C, orders 25-29, all 12 methods",
                       tasks=[("cifar10c", 30, R(25, 30), MAIN + ABL)]),
    "cifar100c_orders10-19": dict(what="CIFAR-100-C, orders 10-19, all 13 methods",
                       tasks=[("cifar100c", 30, R(10, 20), MAIN + ABL + ORACLE)]),
    "cifar100c_orders20-29_and_office_home": dict(what="CIFAR-100-C orders 20-29 (13 methods) + all Office-Home runs + Office-Home clean latency",
                       tasks=[("cifar100c", 30, R(20, 30), MAIN + ABL + ORACLE),
                              ("office_home", 30, R(10, 30), MAIN + ABL + ORACLE),
                              ("office_home", 30, R(0, 10), REDO + ORACLE)],
                       solo=[("office_home", 30, [0], LATENCY)]),
    "cifar_orders00-09_eata_cotta_random_search": dict(what="EATA, CoTTA and random search (final settings) on orders 0-9 of CIFAR-10-C and CIFAR-100-C",
                         tasks=[("cifar10c", 30, R(0, 10), REDO),
                                ("cifar100c", 30, R(0, 10), REDO + ORACLE)]),
    "design_study_and_clean_latency": dict(what="Design study on the validation corruptions + clean latency on CIFAR-10-C and CIFAR-100-C",
                       tasks=[("cifar10c_val", 5, R(0, 5), TUNE), ("cifar100c_val", 5, R(0, 5), TUNE)],
                       solo=[("cifar10c", 30, [0], LATENCY), ("cifar100c", 30, [0], LATENCY)]),
    # Budget check: the gradient baselines with one gradient step per batch (their published setting).
    "budget_check_one_step_cifar100c": dict(what="CIFAR-100-C, Tent, SHOT-IM and EATA with one gradient step per batch, orders 0-29",
                       tasks=[("cifar100c", 30, R(0, 30), ["Tent", "SHOT-IM", "EATA"], "default")]),
    "budget_check_one_step_office_home": dict(what="Office-Home, Tent, SHOT-IM and EATA with one gradient step per batch, orders 0-29",
                       tasks=[("office_home", 30, R(0, 30), ["Tent", "SHOT-IM", "EATA"], "default")]),
}

# Minutes per run on one T4 while the other T4 of the machine runs too (from wall_sec of the first runs;
# EATA with epsilon 0.4 now back-propagates like Tent; CoTTA has more augmentations).
EST = {
    "cifar10c": {"Source-Only": 6.0, "BN-Adapt": 6.0, "Tent": 17.4, "SHOT-IM": 17.4, "EATA": 17.4, "CoTTA": 22.0,
                 "Abl: Fixed weights (no PSO)": 10.6, "_swarm": 19.8},
    "cifar100c": {"Source-Only": 1.8, "BN-Adapt": 1.8, "Tent": 5.1, "SHOT-IM": 5.1, "EATA": 5.2, "CoTTA": 6.8,
                  "Abl: Fixed weights (no PSO)": 3.2, "_swarm": 5.8},
    "office_home": {"_swarm": 0.2},
    "cifar10c_val": {"Tune: Fixed weights": 2.9, "_swarm": 5.3},
    "cifar100c_val": {"Tune: Fixed weights": 0.9, "_swarm": 1.6},
    "synthetic": {"_swarm": 0.05},  # local test only
    "cifar100c@default": {"_swarm": 2.9},  # one gradient step per batch: about Source-Only + 1/3 of the 3-step cost
    "synthetic@default": {"_swarm": 0.02},
    "office_home@default": {"_swarm": 0.1},
}


def est(bench: str, m: str, budget: str = "matched") -> float:
    e = EST.get(f"{bench}@{budget}", EST[bench])
    return e.get(m, e["_swarm"])


def halves(ms):
    """Split a method list into the main methods and the variants, so that orders balance over 2 GPUs."""
    a = [m for m in ms if not m.startswith(("Abl:", "Diag:", "Tune:"))]
    b = [m for m in ms if m not in a]
    return [x for x in (a, b) if x]


def bud(task) -> str:
    return task[4] if len(task) > 4 else "matched"


def hours(tasks, n_gpu: int = 2) -> float:
    units = sorted(((t[0], p, h, bud(t)) for t in tasks for p in t[2] for h in halves(t[3])),
                   key=lambda u: -sum(est(u[0], m, u[3]) for m in u[2]))
    load = [0.0] * n_gpu
    for b, p, ms, bg in units:
        load[load.index(min(load))] += sum(est(b, m, bg) for m in ms)
    return max(load) / 60.0


def code_zip_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted((ROOT / "src").rglob("*.py")):
            z.write(f, f.relative_to(ROOT).as_posix())
        for f in ("experiments/run_ctta.py", "experiments/extract_features.py", "requirements.txt"):
            z.write(ROOT / f, f)
    return base64.b64encode(buf.getvalue()).decode()


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


HEADER = """# SwarmCDA continual test-time adaptation runs: {what}

Self-contained Kaggle notebook (GPU T4 x2). It unpacks the project code stored in the notebook, downloads the
datasets and source models, runs the experiments below in parallel on both GPUs and writes one JSON log per run,
together with the package versions, to a results zip that is merged into `results/` with
`experiments/merge_results.py`.

**Runs:** {n_runs} ({what_runs}); about {hours:.1f} h on GPU T4 x2.
{oh}"""

OH_NOTE = """
**Data:** Office-Home (folders *Art, Clipart, Product, Real World*) from an attached Kaggle dataset.
"""

CONFIG = """
# ================= configuration ===========================================
RUN_ID = {run_id!r}
TASKS = {tasks}   # (benchmark, n_perms, orders, methods): run on both GPUs
SOLO_TASKS = {solo}   # latency: one process ALONE on one GPU, after TASKS
OFFICE_LINK = "https://drive.google.com/file/d/1SRVM-u42-pylUkTVg92Mz_fcikZh8Lqv/view?usp=sharing"
N_STREAM = 2000      # same stream length as all earlier runs
MAX_HOURS = 11.0
# ===========================================================================
import base64, glob, io, json, os, re, shlex, shutil, signal, subprocess, sys, time, zipfile
T0 = time.time()
W = os.environ.get("SIM_W", "/kaggle/working")          # SIM_* only for local testing
PROJECT_DIR = os.environ.get("SIM_PROJECT", "/tmp/project")
DATA = os.environ.get("SIM_DATA", "/tmp/data")          # not in /kaggle/working: data is not saved as output
RES = f"{{W}}/results_out/results"
ZIP_NAME = f"{{W}}/results_{{RUN_ID}}.zip"
os.makedirs(RES, exist_ok=True)
try:
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
except FileNotFoundError:
    print("no nvidia-smi (CPU)")
"""

UNPACK = """
# Unpack the project code stored in this notebook, install RobustBench, record the versions used.
CODE_ZIP_B64 = "{b64}"
shutil.rmtree(PROJECT_DIR, ignore_errors=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE_ZIP_B64))).extractall(PROJECT_DIR)
os.chdir(PROJECT_DIR)
print("code unpacked in", PROJECT_DIR)
if not os.environ.get("SIM_W"):
    import socket, time
    def _online(host):
        try:
            socket.create_connection((host, 443), timeout=10).close(); return True
        except OSError:
            return False
    if not (_online("github.com") or _online("pypi.org")):
        raise SystemExit("No internet access in this session: enable it and run again.")
    _srcs = ["git+https://github.com/RobustBench/robustbench.git",
             "https://github.com/RobustBench/robustbench/archive/refs/heads/master.zip",
             "https://codeload.github.com/RobustBench/robustbench/zip/refs/heads/master"]
    _ok = False
    for _try in range(3):
        for _src in _srcs:
            print(f"installing RobustBench from {{_src}}", flush=True)
            try:
                _r = subprocess.run([sys.executable, "-m", "pip", "-q", "install", _src],
                                    capture_output=True, text=True, timeout=15 * 60)
            except subprocess.TimeoutExpired:
                print("  timed out", flush=True); continue
            if _r.returncode == 0:
                _ok = True; break
            print("  failed:", (_r.stderr or _r.stdout).strip()[-600:], flush=True)
        if _ok:
            break
        time.sleep(30)
    if not _ok:
        raise SystemExit("RobustBench could not be installed (GitHub not reachable).")
    print("RobustBench installed", flush=True)
env = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
keep = [l for l in env.splitlines() if re.match(r"(?i)(torch|torchvision|robustbench|numpy|scipy)\\b", l)]
try:
    import importlib.metadata as _md
    keep.append("robustbench direct_url: " + (_md.distribution("robustbench").read_text("direct_url.json") or "").strip())
except Exception as e:  # not installed (local test)
    keep.append(f"robustbench: {{e}}")
open(f"{{RES}}/env_{{RUN_ID}}.txt", "w").write(sys.version + "\\n" + "\\n".join(keep) + "\\n")
print("\\n".join(keep))
"""

DATA_CELL = """
# Datasets needed by this notebook (CIFAR-C from Zenodo; Office-Home attached or from Google Drive).
BENCHES = sorted({t[0] for t in TASKS + SOLO_TASKS})
DATASETS = sorted({b.replace("_val", "") for b in BENCHES})
URL = {"cifar10c": ("CIFAR-10-C", "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar"),
       "cifar100c": ("CIFAR-100-C", "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar")}
os.makedirs(DATA, exist_ok=True)

def drive_id(link):
    m = re.search(r"/d/([A-Za-z0-9_-]+)", link) or re.search(r"[?&]id=([A-Za-z0-9_-]+)", link)
    return m.group(1) if m else link.strip()

for ds in DATASETS:
    if ds in URL:
        folder, url = URL[ds]
        for attempt in range(4):
            if os.path.exists(f"{DATA}/{folder}/labels.npy"):
                break
            r = subprocess.run(["wget", "-q", "-O", "/tmp/c.tar", url])
            if r.returncode == 0 and subprocess.run(["tar", "-xf", "/tmp/c.tar", "-C", DATA]).returncode == 0:
                os.remove("/tmp/c.tar")
            else:
                print(f"download of {folder} failed (attempt {attempt + 1}/4), retrying in 1 min", flush=True)
                time.sleep(60)
        assert os.path.exists(f"{DATA}/{folder}/labels.npy"), f"{folder} could not be downloaded from Zenodo: run again later."
        print(folder, "ready")
    elif ds == "office_home" and not os.path.exists("data/cache/office_home/Art.pt"):
        def find_art(root):
            return [d for d in glob.glob(f"{root}/**/", recursive=True)
                    if os.path.basename(d.rstrip("/")).lower() == "art" and "__MACOSX" not in d
                    and os.path.isdir(os.path.join(os.path.dirname(d.rstrip("/")), "Clipart"))]
        art = find_art("/kaggle/input")
        zips = [z for z in glob.glob("/kaggle/input/**/*.zip", recursive=True) if "office" in z.lower()]
        if art:
            shutil.copytree(os.path.dirname(art[0].rstrip("/")), f"{DATA}/OfficeHome", dirs_exist_ok=True)
        elif zips:
            subprocess.run(["unzip", "-q", "-o", zips[0], "-d", DATA], check=True)
        else:
            r = subprocess.run(["gdown", drive_id(OFFICE_LINK), "-O", "/tmp/officehome.zip"])
            assert r.returncode == 0, "Office-Home download failed: attach the Office-Home dataset"
            subprocess.run(["unzip", "-q", "-o", "/tmp/officehome.zip", "-d", DATA], check=True)
        art = find_art(DATA)
        assert art, "Office-Home folders (Art, Clipart, Product, Real World) not found in the attachment."
        root = os.path.dirname(art[0].rstrip("/"))
        for alt in ["Real_World", "RealWorld", "real_world"]:
            if os.path.isdir(os.path.join(root, alt)):
                os.rename(os.path.join(root, alt), os.path.join(root, "Real World"))
        subprocess.run([sys.executable, "experiments/extract_features.py", "--dataset", "office_home", "--data-root", root,
                        "--cache-dir", "data/cache/office_home", "--batch-size", "128"], check=True)
print("datasets ready:", DATASETS)
"""

MODEL_CELL = """
# CIFAR source models (RobustBench), downloaded once before the parallel runs; an attached .pt file is used if present.
for ds_c in [d for d in DATASETS if d.startswith("cifar")]:
    from torchvision import datasets as tvd
    (tvd.CIFAR10 if ds_c == "cifar10c" else tvd.CIFAR100)(root=DATA, train=False, download=True)
    name, ds = ("Standard", "cifar10") if ds_c == "cifar10c" else ("Hendrycks2020AugMix_ResNeXt", "cifar100")
    gid = {"cifar10": "1t98aEuzeTL8P7Kpd5DIrCoCL21BNZUhC", "cifar100": "1ocnHbvDdOBLvgNr6K7vEYL08hUdkD1Rv"}[ds]
    mdir = f"{DATA}/models/{ds}/corruptions"
    mpath = f"{mdir}/{name}.pt"
    os.makedirs(mdir, exist_ok=True)
    key = "standard" if ds == "cifar10" else "augmix"
    att = [p for p in glob.glob("/kaggle/input/**/*.pt", recursive=True)
           if os.path.basename(p) == f"{name}.pt" or key in os.path.basename(p).lower()]
    if not os.path.exists(mpath) and att:
        shutil.copy(att[0], mpath)
        print("using attached model:", att[0])
    for attempt in range(6):
        if os.path.exists(mpath) and os.path.getsize(mpath) > 1_000_000:
            break
        r = subprocess.run([sys.executable, "-c",
            f"from robustbench.utils import load_model; load_model(model_name='{name}', dataset='{ds}', "
            f"threat_model='corruptions', model_dir='{DATA}/models')"])
        if r.returncode != 0:
            if os.path.exists(mpath) and os.path.getsize(mpath) < 1_000_000:
                os.remove(mpath)
            print(f"model download failed (attempt {attempt + 1}/6), retrying in 2 min ...", flush=True)
            time.sleep(120)
    assert os.path.exists(mpath) and os.path.getsize(mpath) > 1_000_000, (
        f"source-model download failed: get https://drive.google.com/uc?id={gid}, save it as {name}.pt and attach it")
    print("source model ready:", mpath)
"""

CARRY_CELL = """
# Resume: copy the finished runs of an attached earlier output of this notebook (they are skipped).
def carry(rel, read):
    rel = rel.split("results/", 1)[-1]
    if not re.match(r"(ctta|ctta_latency)/.+__perm\\d+\\.json$", rel):
        return 0
    dst = f"{RES}/{rel}"
    if os.path.exists(dst):
        return 0
    data = read()
    if json.loads(data).get("meta", {}).get("n_stream") not in (None, N_STREAM):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write(data)
    return 1

n_in = 0
for p in glob.glob("/kaggle/input/**/results/ctta*/**/*__perm*.json", recursive=True):
    n_in += carry(p, lambda p=p: open(p, "rb").read())
for z in glob.glob(f"/kaggle/input/**/results_{RUN_ID}.zip", recursive=True):
    with zipfile.ZipFile(z) as zf:
        for name in zf.namelist():
            if name.endswith(".json"):
                n_in += carry(name, lambda name=name: zf.read(name))
print(f"{n_in} finished runs carried over from an earlier version (they will be skipped).")
"""

RUN_CELL = """
# Run TASKS on all GPUs in parallel (balanced by estimated time), then SOLO_TASKS alone on one GPU.
import numpy as np, torch
EST = {est}

def est(b, m, bud="matched"):
    e = EST.get(f"{{b}}@{{bud}}", EST[b])
    return e.get(m, e["_swarm"])

def bud(t):
    return t[4] if len(t) > 4 else "matched"

def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

def out_dir(b, solo, bg="matched"):
    return f"{{RES}}/ctta_latency/{{b}}" if solo else f"{{RES}}/ctta/{{b}}/{{bg}}"

def expected(tasks, solo):
    return [f"{{out_dir(t[0], solo, bud(t))}}/{{slug(m)}}__perm{{p:02d}}.json" for t in tasks for p in t[2] for m in t[3]]

def n_done(files):
    return sum(os.path.exists(f) for f in files)

def zip_results():
    subprocess.run(f"cd {{W}}/results_out && zip -qr {{ZIP_NAME}} results", shell=True)

def commands(units, solo):
    groups = {{}}
    for b, n, p, ms, bg in units:
        groups.setdefault((b, n, ms, bg), []).append(p)
    cmds = []
    for (b, n, ms, bg), ps in groups.items():
        c = [sys.executable, "-u", "experiments/run_ctta.py", "--benchmark", b, "--n-perms", str(n),
             "--perms", ",".join(map(str, sorted(ps))), "--n-stream", str(N_STREAM), "--budget", bg,
             "--methods", ",".join(ms), "--output-dir", out_dir(b, solo, bg)]
        c += ["--data-root", DATA] if b.startswith("cifar") else ["--cache-dir", "data/cache/office_home"]
        cmds.append(c)
    return cmds

def launch(gpu, cmds, tag):
    script = f"{{W}}/run_{{tag}}.sh"
    open(script, "w").write("\\n".join(shlex.join(c) + " || echo 'COMMAND FAILED'" for c in cmds) + "\\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    log = open(f"{{W}}/run_{{tag}}.log", "a")
    return subprocess.Popen(["bash", script], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

def watch(procs, tags, files, label):
    stopped = False
    while any(p.poll() is None for p in procs):
        time.sleep(int(os.environ.get("SIM_POLL", "300")))
        hrs = (time.time() - T0) / 3600
        print(time.strftime("%H:%M"), f"[{{hrs:4.1f}} h] {{label}}: {{n_done(files)}} / {{len(files)}} runs finished", flush=True)
        for t in tags:
            lines = open(f"{{W}}/run_{{t}}.log").read().strip().splitlines()
            print(f"   {{t}}:", lines[-1][:150] if lines else "(starting)", flush=True)
        zip_results()
        if hrs > MAX_HOURS:
            print(f"Time limit of {{MAX_HOURS}} h reached: stopping (finished runs are kept).", flush=True)
            for p in procs:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
            for p in procs:
                p.wait()
            stopped = True
    return stopped

def halves(ms):  # main methods / variants as separate units, so that orders balance over the GPUs
    a = [m for m in ms if not m.startswith(("Abl:", "Diag:", "Tune:"))]
    return [x for x in (a, [m for m in ms if m not in a]) if x]

n_gpu = max(1, torch.cuda.device_count())
units = sorted(((t[0], t[1], p, tuple(h), bud(t)) for t in TASKS for p in t[2] for h in halves(t[3])),
               key=lambda u: -sum(est(u[0], m, u[4]) for m in u[3]))
plan, load = [[] for _ in range(n_gpu)], [0.0] * n_gpu
for u in units:
    g = int(np.argmin(load))
    plan[g].append(u)
    load[g] += sum(est(u[0], m, u[4]) for m in u[3])
files = expected(TASKS, False)
print(f"{{len(files)}} runs on {{n_gpu}} GPU(s); estimated {{max(load) / 60:.1f}} h", flush=True)
procs, tags = [], []
for g in range(n_gpu):
    if plan[g]:
        tags.append(f"gpu{{g}}")
        procs.append(launch(g, commands(plan[g], False), tags[-1]))
        print(f"GPU{{g}}: " + ", ".join(f"{{u[0]}} order {{u[2]}}" for u in plan[g]), flush=True)
stopped = watch(procs, tags, files, "parallel runs")

solo_files = expected(SOLO_TASKS, True)
if SOLO_TASKS and not stopped:
    solo_units = [(t[0], t[1], p, tuple(t[3]), "matched") for t in SOLO_TASKS for p in t[2]]
    need = sum(est(u[0], m) for u in solo_units for m in u[3]) / 60 * 0.8
    left = MAX_HOURS - (time.time() - T0) / 3600
    if need > left:
        print(f"Not enough time left for the latency runs ({{need:.1f}} h needed, {{left:.1f}} h left).")
        stopped = True
    else:
        print("Latency runs: ONE process on GPU0, nothing else running.", flush=True)
        stopped = watch([launch(0, commands(solo_units, True), "solo")], ["solo"], solo_files, "latency runs")

zip_results()
done, total = n_done(files) + n_done(solo_files), len(files) + len(solo_files)
for t in tags + (["solo"] if os.path.exists(f"{{W}}/run_solo.log") else []):
    txt = open(f"{{W}}/run_{{t}}.log").read()
    if "COMMAND FAILED" in txt or "Traceback" in txt:
        print(f"\\n--- {{t}}: an error occurred; last 30 log lines ---\\n" + "\\n".join(txt.splitlines()[-30:]))
print(f"\\n{{done}} / {{total}} runs finished.")
print("ALL RUNS FINISHED" if done >= total else
      "NOT FINISHED: run again with this output attached (finished runs are skipped).")
"""

ZIP_CELL = """
# The results zip appears under Output of this version.
zip_results()
print(ZIP_NAME, f"{os.path.getsize(ZIP_NAME) / 1e6:.2f} MB")
"""


def build(run_id: str, job: dict, b64: str) -> dict:
    tasks, solo = job["tasks"], job.get("solo", [])
    n_runs = sum(len(t[2]) * len(t[3]) for t in tasks + solo)
    h = hours(tasks) + sum(est(b, m) for b, n, ps, ms in solo for p in ps for m in ms) / 60 * 0.8 + 0.5
    has_oh = any(t[0] == "office_home" for t in tasks + solo)
    what_runs = "; ".join(f"{t[0]}: orders {t[2][0]}-{t[2][-1]} x {len(t[3])} methods"
                          + ("" if bud(t) == "matched" else f" (budget {bud(t)})") for t in tasks)
    if solo:
        what_runs += "; then clean latency: " + ", ".join(f"{b} order 0 x {len(ms)}" for b, n, ps, ms in solo)
    cells = [
        md(HEADER.format(run_id=run_id, what=job["what"], hours=h, oh=OH_NOTE if has_oh else "",
                         n_runs=n_runs, what_runs=what_runs)),
        code(CONFIG.format(run_id=run_id, tasks=json.dumps(tasks), solo=json.dumps(solo))),
        code(UNPACK.format(b64=b64)),
        code(DATA_CELL),
        code(MODEL_CELL),
        code(CARRY_CELL),
        code(RUN_CELL.format(est=json.dumps(EST))),
        code(ZIP_CELL),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    import sys
    only = set(sys.argv[1:])
    b64 = code_zip_b64()
    for run_id, job in JOBS.items():
        if only and run_id not in only:
            continue
        nb = build(run_id, job, b64)
        (HERE / "blank").mkdir(exist_ok=True)
        path = HERE / "blank" / f"{run_id}.ipynb"
        path.write_text(json.dumps(nb, indent=1))
        tasks, solo = job["tasks"], job.get("solo", [])
        h = hours(tasks) + sum(est(b, m) for b, n, ps, ms in solo for p in ps for m in ms) / 60 * 0.8 + 0.5
        print(f"{path.name:48s} {h:5.1f} h  {job['what']}")
    print(f"embedded code: {len(b64) / 1e3:.0f} kB (base64)")


if __name__ == "__main__":
    main()
