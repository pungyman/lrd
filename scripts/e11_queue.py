"""A small GPU job queue for E11 on a box without SLURM: keeps every card busy while nobody watches.

    python scripts/e11_queue.py add queue.json jobs.json      # append jobs (a JSON list) to the queue
    setsid nohup python scripts/e11_queue.py serve queue.json >> logs/e11/queue.log 2>&1 &
    python scripts/e11_queue.py status queue.json

One job per GPU slot (GPUS, default 0-3), and at most `<queue>.max_runs` agent runs at once. Every POLL seconds the server reaps finished jobs and
starts the next pending one on each free slot: scoring jobs first, then the rest in queue order. A
job is a dict: `name`, `kind`, `model`, `args` (list), optional `after` (names that must be done),
`not_before` (unix time), `gpu` (pin to a slot). Kinds:

  run     an agent run: `scripts/e11_run_agent.py --run <name> --model <model> <args>`, console log
          logs/e11/<name>.log. Finished means `final.json`; then a `score` job for it is queued. A run
          that dies unfinished is relaunched with `--resume` (up to MAX_RESUMES times).
  score   `scripts/e11_score.py score results/E11/<tag>/<name>`; fills only missing shards.
  frozen  `scripts/e11_score.py score --frozen <model>`; fills only missing shards.
  check   `scripts/e11_gpu_check.py --model <model> <args>`.
  hold    occupies a slot until `pid` exits (a job started outside the queue).

An arg `{pass_minutes:<lang>}` is replaced at launch by minutes for a 512 + 64 panel, from the newest
passing gpu_check report for the model that timed that language (4 x its 128-problem pass, plus the
English pass, rounded). Runs inherit the environment the server was started with, so start it
after `source /localstorage/vaibhav/lrd/env.sh`.
"""
from __future__ import annotations

import glob
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("PYTHON", str(ROOT / ".venv" / "bin" / "python"))
GPUS = [int(g) for g in os.environ.get("E11_QUEUE_GPUS", "0,1,2,3").split(",")]
POLL = int(os.environ.get("E11_QUEUE_POLL", "120"))
MAX_RESUMES = 3


def log(msg: str) -> None:
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def save(path: Path, q: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(q, indent=1))
    tmp.replace(path)


CHILDREN: dict[int, subprocess.Popen] = {}     # processes this server started: poll() also reaps them


def alive(pid: int | None) -> bool:
    if not pid:
        return False
    if pid in CHILDREN:
        return CHILDREN[pid].poll() is None
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    return not stat.exists() or stat.read_text().split()[2] != "Z"   # a zombie counts as dead


def run_dir(job: dict) -> Path:
    return ROOT / "results" / "E11" / job["model"].split("/")[-1] / job["name"]


def pass_minutes(model: str, lang: str) -> int:
    tag, host = model.split("/")[-1], socket.gethostname()
    reps = sorted(glob.glob(str(ROOT / f"results/E11/{tag}/gpu_check/{host}-*.json")))
    for p in reversed(reps):
        r = json.loads(Path(p).read_text())
        if r.get("ok") and f"pass_seconds_{lang}" in r and "pass_seconds_en" in r:
            return max(1, round((4 * r[f"pass_seconds_{lang}"] + r["pass_seconds_en"]) / 60))
    raise LookupError(f"no passing gpu_check timing {lang} for {tag} on {host}")


def resolve(args: list[str], model: str) -> list[str]:
    out = []
    for a in args:
        if a.startswith("{pass_minutes:") and a.endswith("}"):
            a = str(pass_minutes(model, a[len("{pass_minutes:"):-1]))
        out.append(a)
    return out


def command(job: dict) -> tuple[list[str], Path]:
    logs = ROOT / "logs" / "e11"
    k, m = job["kind"], job.get("model", "")
    if k == "run":
        cmd = [PY, "scripts/e11_run_agent.py", "--run", job["name"], "--engine", "vllm", "--python", PY,
               "--model", m] + resolve(job.get("args", []), m)
        meta = run_dir(job) / "agent.json"
        if meta.exists() and json.loads(meta.read_text()).get("session_id"):
            cmd.append("--resume")
        return cmd, logs / f"{job['name']}.log"
    if k == "score":
        return [PY, "scripts/e11_score.py", "score", str(run_dir(job))] + job.get("args", []), \
            logs / f"score_{job['name']}.log"
    if k == "frozen":
        return [PY, "scripts/e11_score.py", "score", "--frozen", m] + job.get("args", []), \
            logs / f"{job['name']}.log"
    if k == "check":
        return [PY, "scripts/e11_gpu_check.py", "--model", m] + job.get("args", []), logs / f"{job['name']}.log"
    raise ValueError(f"unknown kind {k}")


def reap(q: list[dict]) -> None:
    for job in q:
        if job.get("status") != "running" or alive(job.get("pid")):
            continue
        job["ended"] = time.time()
        if job["kind"] == "run":
            if (run_dir(job) / "final.json").exists():
                job["status"] = "done"
                if not any(j["kind"] == "score" and j["name"] == job["name"] for j in q):
                    q.append({"name": job["name"], "kind": "score", "model": job["model"], "status": "pending"})
                    log(f"{job['name']} finished; queued its scoring")
            elif job.get("resumes", 0) < MAX_RESUMES:
                job["resumes"] = job.get("resumes", 0) + 1
                job["status"] = "pending"
                job.pop("gpu", None)      # its old slot is not a pin: resume on whichever card frees first
                log(f"{job['name']} exited unfinished; will resume ({job['resumes']}/{MAX_RESUMES})")
            else:
                job["status"] = "failed"
                log(f"{job['name']} exited unfinished {MAX_RESUMES + 1} times; marked failed")
        elif job["kind"] == "hold":
            job["status"] = "done"
            log(f"slot {job['gpu']} released by {job['name']}")
        else:
            rc = None
            try:
                tail = Path(job["log"]).read_text().splitlines()[-1]
                rc = int(tail.split()[-1]) if tail.startswith("QUEUE-EXIT") else None
            except (OSError, IndexError, ValueError):
                pass
            job["status"] = "done" if rc == 0 else "failed"
            log(f"{job['name']} ({job['kind']}) {job['status']} rc={rc}")


def launch(job: dict, gpu: int) -> None:
    cmd, logf = command(job)
    logf.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    if job["kind"] == "run":     # the run log is its own record; append, as e11_run_arm.sh does
        f = open(logf, "a")
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    else:                        # wrap to record the exit code in the log
        sh = " ".join(f"'{c}'" for c in cmd) + f' >> "{logf}" 2>&1; echo "QUEUE-EXIT $?" >> "{logf}"'
        p = subprocess.Popen(["bash", "-c", sh], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    CHILDREN[p.pid] = p
    job.update(status="running", pid=p.pid, gpu=gpu, started=time.time(), log=str(logf), cmd=cmd)
    log(f"started {job['name']} ({job['kind']}) on GPU {gpu}, pid {p.pid}")


def ready(job: dict, q: list[dict]) -> bool:
    """Pending, past `not_before`, and every `after` entry ("name" or "name:kind") has a done job."""
    if job.get("status", "pending") != "pending" or time.time() < job.get("not_before", 0):
        return False
    done = {(j["name"], j["kind"]) for j in q if j.get("status") == "done"}
    names = {n for n, _ in done}
    return all((tuple(a.split(":", 1)) in done) if ":" in a else (a in names) for a in job.get("after", []))


def max_agent_runs(path: Path) -> int:
    """How many agent runs may run at once: `<queue>.max_runs` (one integer, re-read every poll, so it
    can change without a restart), else E11_QUEUE_MAX_RUNS, else one per GPU. Agent runs share one
    Claude seat, so on a standard seat this is 1; scoring and checks are not limited by it."""
    f = path.with_suffix(".max_runs")
    try:
        return int(f.read_text().strip())
    except (OSError, ValueError):
        return int(os.environ.get("E11_QUEUE_MAX_RUNS", len(GPUS)))


def step(path: Path) -> None:
    q = load(path)
    for j in q:
        j.setdefault("status", "pending")
    reap(q)
    busy = {j["gpu"] for j in q if j.get("status") == "running" and j.get("gpu") is not None}
    for j in q:   # holds start "running" on their slot at once
        if j["kind"] == "hold" and j["status"] == "pending":
            j.update(status="running", started=time.time())
            busy.add(j["gpu"])
    order = [j for j in q if j["kind"] == "score"] + [j for j in q if j["kind"] != "score"]
    max_runs = max_agent_runs(path)
    for gpu in GPUS:
        if gpu in busy:
            continue
        for job in order:
            if job["kind"] == "run" and sum(j["kind"] == "run" and j.get("status") == "running" for j in q) >= max_runs:
                continue
            if ready(job, q) and job.get("gpu", gpu) == gpu and job["kind"] != "hold":
                try:
                    launch(job, gpu)
                except LookupError as e:     # e.g. a timing not measured yet: try again next poll
                    log(f"cannot start {job['name']} yet: {e}")
                    continue
                busy.add(gpu)
                break
    save(path, q)


def main() -> None:
    cmd, path = sys.argv[1], Path(sys.argv[2])
    if cmd == "add":
        q = load(path)
        new = json.loads(Path(sys.argv[3]).read_text())
        names = {(j["name"], j["kind"]) for j in q}
        for j in new:
            if (j["name"], j["kind"]) in names:
                sys.exit(f"duplicate job {j['name']} ({j['kind']})")
            j.setdefault("status", "pending")
        save(path, q + new)
        print(f"queued {len(new)}; {len(q) + len(new)} in {path}")
    elif cmd == "serve":
        log(f"serving {path} on GPUs {GPUS}, poll {POLL}s, pid {os.getpid()}")
        while True:
            try:
                step(path)
            except Exception as e:      # never let one bad poll stop the queue
                log(f"poll error: {e!r}")
            time.sleep(POLL)
    elif cmd == "status":
        for j in load(path):
            extra = f"GPU {j.get('gpu')}" if j.get("status") == "running" else ""
            print(f"{j.get('status', 'pending'):8s} {j['kind']:6s} {j['name']:28s} {extra}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
