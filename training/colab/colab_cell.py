# Train the klein LoRA on a free Colab T4. One cell. Put colab_klein.zip into /content first (Files panel, Upload).
# Results: /content/out/klein_v7_step_XXXXXX.zip every 125 steps. To continue a stopped run, put the newest of these zips
# into /content/out before you start the cell again. No login and no key is necessary.
import glob, os, re, shutil, subprocess, sys, time, zipfile
W, OUT, RUN = "/content/klein", "/content/out", "/content/klein/runs/klein_v7"
STEPS = 2000
assert os.path.exists("/content/colab_klein.zip"), "Upload colab_klein.zip to /content first."
gpu = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
assert gpu, "No GPU. In the menu: Runtime > Change runtime type > T4 GPU."
print("GPU:", gpu, flush=True)
os.makedirs(W, exist_ok=True); os.makedirs(OUT, exist_ok=True); os.makedirs(RUN, exist_ok=True)
zipfile.ZipFile("/content/colab_klein.zip").extractall(W)
os.environ.update(PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
os.environ.pop("HF_TOKEN", None)

def run(cmd, show=lambda l: True):
    p = subprocess.Popen(cmd, shell=True, cwd=W, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-25:]
        if show(line):
            print(line.rstrip(), flush=True)
    if p.wait():
        print("\n".join(tail)); raise SystemExit(f"This step failed: {cmd[:80]}")

t0 = time.time()
run(open(f"{W}/install.txt").read().strip().format(py=sys.executable), show=lambda l: "ERROR" in l)
print(f"Packages ready after {time.time() - t0:.0f} s. Next: the model (about 16 GB).", flush=True)
run(f"{sys.executable} fetch.py klein", show=lambda l: "ready" in l)
print(f"Model ready after {time.time() - t0:.0f} s. Next: read the photos and captions (about 5 minutes).", flush=True)
run(f"{sys.executable} klein_prep.py --manifest v7.jsonl --images photos --cache cache --levels lo,hi", show=lambda l: "PREP_DONE" in l)

for z in sorted(glob.glob(f"{OUT}/klein_v7_step_*.zip"))[-1:]:          # continue a stopped run
    zipfile.ZipFile(z).extractall(RUN); print("Continue from", os.path.basename(z), flush=True)

def pack():
    for d in sorted(glob.glob(f"{RUN}/step_*")):
        z = f"{OUT}/klein_v7_{os.path.basename(d)}.zip"
        if not os.path.exists(z) and os.path.exists(f"{d}/DONE") and os.path.exists(f"{d}/state.pt"):
            with zipfile.ZipFile(z + ".part", "w", zipfile.ZIP_STORED) as f:
                for n in sorted(os.listdir(d)):
                    f.write(f"{d}/{n}", f"{os.path.basename(d)}/{n}")
                if os.path.exists(f"{RUN}/loss.csv"):
                    f.write(f"{RUN}/loss.csv", "loss.csv")
            os.replace(z + ".part", z); print(f"READY TO DOWNLOAD: {z} ({os.path.getsize(z) / 1e6:.0f} MB)", flush=True)

def show(line):
    if line.startswith("saved step_"):
        pack()
    m = re.match(r"step (\d+) ", line)
    return bool(m and int(m[1]) % 50 == 0) or line.startswith(("resumed", "overflow", "TRAIN_DONE", "trainable")) or "Error" in line

shares = subprocess.run(f"{sys.executable} shares.py v7.jsonl", shell=True, cwd=W, capture_output=True, text=True).stdout.strip()
run(f"{sys.executable} klein_train.py --manifest v7.jsonl --cache cache --out {RUN} --steps {STEPS} --save-every 125 --keep-every 250 "
    f"--levels lo:0.5,hi:0.5 --no-ckpt-blocks 8 --seed 42 --shares '{shares}'", show=show)
pack()
print("Finished. Download the files in /content/out.")
