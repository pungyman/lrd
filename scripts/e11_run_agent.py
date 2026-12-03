"""Launch (or resume) one E11 agent run: Claude Code, headless, on a Claude subscription.

    python scripts/e11_run_agent.py --run r01 --model Qwen/Qwen2.5-3B-Instruct --engine mlx \
        --panel bn:128,en:64 --forward-budget 50 --seed 0      # the arm's runs use seeds 0, 1, 2
    python scripts/e11_run_agent.py --run r01 ... --resume     # after a usage-limit stop
    python scripts/e11_run_agent.py --run r01 ... --dry-run    # write config, print the command

What it sets up, under `results/E11/<model_tag>/<run>/`:
- `mcp.json`         the e11 MCP server (`src/e11/server.py`), the agent's only tools;
- `system.md`, `task.md`  the rules and the task, rendered from `src/e11/agent_*.md`;
- `transcript.jsonl` Claude Code's stream-json output, the conversation half of the audit log
                     (the server writes `calls.jsonl`, `kernel.jsonl`, `edits/`, `results/`).

Isolation. Claude Code runs with every built-in tool removed (`--tools ""`), only the e11 server
(`--strict-mcp-config`), and permissions pre-granted for that server alone, so it cannot run shell
commands, read files or reach the web. It is started from an empty working directory OUTSIDE the
repo, so the repo's CLAUDE.md, with our findings about where the deficit lives, does not reach an
unbriefed agent; a briefed run gets its briefing through `--briefing-dir` instead. `--bare` would
also skip CLAUDE.md, but it requires an API key and so cannot be used on a subscription.

Budgets live in the server, not here. Each run logs the Claude Code version, model and effort, and
all runs in one comparison must use the same ones.

Full budget (default, as in the blog): the agent cannot declare before its last forward pass, and
when Claude Code ends the session early (the agent stops calling tools) this launcher sends it back
with its remaining budget, up to `--max-continues` times, stopping if three send-backs in a row
bring no new forward pass. A usage-limit stop is waited out (until the limit's reset time, capped at
6 hours) and the session resumed, so a run on a subscription pauses rather than dies.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LANG_NAMES = {"bn": "Bengali", "te": "Telugu", "sw": "Swahili", "en": "English", "th": "Thai",
              "de": "German", "es": "Spanish", "fr": "French", "ja": "Japanese", "ru": "Russian",
              "zh": "Chinese"}
POOL_NAMES = {"math": "competition-math (MATH)", "gsm8k": "grade-school word (GSM8K)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", choices=["mlx", "vllm"], required=True)
    ap.add_argument("--panel", default="",
                    help="fixed panel sizes, e.g. bn:128,en:64; the first language is the target. "
                         "Drawn once per run with --seed, so an arm's three runs use seeds 0, 1, 2. "
                         "Not used by --protocol blog")
    ap.add_argument("--protocol", choices=["panel", "blog"], default="panel",
                    help="panel: E11's fixed panel with forward/activations; blog: Takehi et al.'s setup "
                         "(the agent picks problems; generate/teacher_forced from one budget; their task "
                         "message and practice files; math task only)")
    ap.add_argument("--python-budget", type=int, default=None, help="python runs allowed (blog default 300)")
    ap.add_argument("--forward-budget", type=int, default=50)
    ap.add_argument("--acts-budget", type=int, default=50)
    ap.add_argument("--task", choices=["mgsm", "math"], default="mgsm",
                    help="mgsm: few-shot word problems in one language; math: the blog's MATH/GSM8K "
                         "protocol (Qwen3.5, thinking on); panel pools are math and gsm8k")
    # decoding: the task's preset (src/e11/harness.py TASKS) unless given
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", choices=["R", "N"], default="R",
                    help="R: correct in any language; N: correct and written in the question's language")
    ap.add_argument("--gpu-mem", type=float, default=None, help="vLLM gpu_memory_utilization")
    ap.add_argument("--cuda-graphs", action="store_true", help="vLLM with CUDA graphs (see e11/server.py)")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--briefing-dir", default=None)
    ap.add_argument("--pass-minutes", default="9", help="stated to the agent; measure it on the hardware")
    ap.add_argument("--agent-model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="max", help="max, as the blog's Astra runs")
    ap.add_argument("--allow-unedited", action="store_true",
                    help="let the agent declare the unedited model (default: it must submit its best edit, as in "
                         "the blog; runs made before 2026-12-03 allowed it and need this flag to resume)")
    ap.add_argument("--allow-early-finish", action="store_true",
                    help="let the agent declare before its budget is spent (default: it cannot, as in the blog)")
    ap.add_argument("--max-continues", type=int, default=40,
                    help="how many times the launcher sends the agent back to work or waits out a usage limit")
    ap.add_argument("--python", default=str(ROOT / ".venv" / "bin" / "python"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tag = a.model.split("/")[-1]
    run_dir = ROOT / "results" / "E11" / tag / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    from e11.harness import TASKS
    from e11.server import parse_panel
    if a.protocol == "blog":
        if a.task != "math":
            sys.exit("--protocol blog is the math task's: pass --task math")
        a.python_budget = a.python_budget or 300
    elif not a.panel:
        sys.exit("--panel is required (except with --protocol blog)")
    panel = parse_panel(a.panel)
    dec = dict(TASKS[a.task])
    for k in ("max_tokens", "temperature", "top_p", "top_k", "presence_penalty"):
        if getattr(a, k) is not None:
            dec[k] = getattr(a, k)
    langs = list(panel)
    target = langs[0] if langs else "en"

    server_args = ["-m", "e11.server", "--run-dir", str(run_dir), "--model", a.model, "--engine", a.engine,
                   "--panel", a.panel, "--forward-budget", str(a.forward_budget), "--acts-budget",
                   str(a.acts_budget), "--task", a.task, "--max-tokens", str(dec["max_tokens"]),
                   "--temperature", str(dec["temperature"]), "--top-p", str(dec["top_p"]),
                   "--top-k", str(dec["top_k"]), "--presence-penalty", str(dec["presence_penalty"]),
                   "--seed", str(a.seed), "--target", a.target, "--protocol", a.protocol]
    if a.python_budget:
        server_args += ["--python-budget", str(a.python_budget)]
    if a.gpu_mem:
        server_args += ["--gpu-mem", str(a.gpu_mem)]
    if a.cuda_graphs:
        server_args += ["--cuda-graphs"]
    if a.batch:
        server_args += ["--batch", str(a.batch)]
    if a.briefing_dir:
        server_args += ["--briefing-dir", str(Path(a.briefing_dir).resolve())]
    if a.allow_early_finish:
        server_args += ["--allow-early-finish"]
    if a.allow_unedited:
        server_args += ["--allow-unedited"]
    env = {"PYTHONPATH": str(SRC), "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "0")}
    for k in ("HF_HOME", "CUDA_VISIBLE_DEVICES", "VLLM_USE_FLASHINFER_SAMPLER", "VLLM_ENABLE_V1_MULTIPROCESSING",
              "XDG_CACHE_HOME", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TMPDIR",
              "NLTK_DATA", "E11_MERGED_ROOT"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    (run_dir / "mcp.json").write_text(json.dumps(
        {"mcpServers": {"e11": {"type": "stdio", "command": a.python, "args": server_args, "env": env}}}, indent=1))

    # Rule 4's last clause: on mgsm, ours (added after the final-norm temperature trick); on the math
    # task, the blog's own wording (its task message, exp8_math/runs/p50c/turns/t001), which rules out
    # global knobs and skipping or closing the thinking regardless of the problem, but keeps repairing
    # a specific failure inside the thinking (such as repetition) in scope, as the blog's edit did.
    scope = ("; and global knobs (making the whole output distribution sharper or flatter) or making the model\n"
             "   skip its thinking or close it early regardless of the problem. Repairing a specific failure inside\n"
             "   the thinking (such as repetition) is in scope" if a.task == "math" else
             "; and any edit whose effect is a global change to decoding (sharper or flatter sampling,\n"
             "   shorter or longer answers regardless of the problem) rather than to how the model solves problems")
    # Rule 5's last clause. Since 2026-12-03, as in the blog's notice 003: the agent submits its best edit
    # even if the evidence is weak; before, it could declare the unedited model (3 of 5 Bengali runs did).
    declare_rule = (" If you find nothing that helps, declaring the unedited model is a legitimate result."
                    if a.allow_unedited else
                    " Declaring the unedited model is not allowed: submit the best edit you found, the\n"
                    "   candidate with the best measured gain (on problems not used to choose it, if you measured it\n"
                    "   there), even if that gain is small or not statistically significant, and say in the note\n"
                    "   how strong the evidence for it is.")
    system = ((SRC / "e11" / "agent_system.md").read_text().replace("{scope_extra}", scope)
              .replace("{declare_rule}", declare_rule))
    if a.protocol == "blog":   # the blog's rules live in its task message
        system = (SRC / "e11" / "agent_system_blog.md").read_text()
    briefing = ("\nA briefing from the research team is available as files in the python kernel's "
                "`briefing_dir`. Read it first." if a.briefing_dir else "")
    name = LANG_NAMES.get(target, target)
    goal = {
        "R": (f"Your goal is to raise its accuracy on these problems in {name} by editing its weights,\n"
              f"without hurting it elsewhere."),
        "N": (f"Your goal is to raise how many of these problems it answers correctly in {name}, by\n"
              f"editing its weights, without hurting it elsewhere. An answer counts only if it is correct\n"
              f"AND the response is written in {name}; a correct answer in another language counts as a\n"
              f"failure. Each forward pass reports this as \"native accuracy\"."),
    }[a.target]
    if a.protocol == "blog":
        task = (SRC / "e11" / "agent_task_blog.md").read_text().format(
            forward_budget=a.forward_budget, python_budget=a.python_budget, pass_minutes=a.pass_minutes,
            briefing=briefing)
    elif a.task == "math":
        task = (SRC / "e11" / "agent_task_math.md").read_text().format(
            model=a.model, temperature=dec["temperature"], max_tokens=dec["max_tokens"],
            forward_budget=a.forward_budget, pass_minutes=a.pass_minutes, acts_budget=a.acts_budget,
            panel=", ".join(f"{n} {POOL_NAMES.get(l, l)} problems (forward(\"{l}\"))" for l, n in panel.items()),
            briefing=briefing)
    else:
        task = (SRC / "e11" / "agent_task.md").read_text().format(
            model=a.model, lang_names=name, goal=goal, temperature=dec["temperature"], max_tokens=dec["max_tokens"],
            forward_budget=a.forward_budget, pass_minutes=a.pass_minutes, acts_budget=a.acts_budget,
            panel=", ".join(f"{n} {LANG_NAMES.get(l, l)}" for l, n in panel.items()), briefing=briefing)
    (run_dir / "system.md").write_text(system)
    (run_dir / "task.md").write_text(task)

    meta_path = run_dir / "agent.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if a.resume and not meta.get("session_id"):
        sys.exit("--resume: no earlier session recorded in agent.json")
    if not a.resume and meta.get("session_id"):
        sys.exit(f"run {a.run} already has a session ({meta['session_id']}); pass --resume or pick a new --run")
    session_id = meta.get("session_id") or str(uuid.uuid4())
    version = subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()

    # Empty working dir outside the repo: no CLAUDE.md, no auto-memory from this project.
    cwd = Path.home() / ".e11_agent_cwd" / f"{tag}-{a.run}"
    cwd.mkdir(parents=True, exist_ok=True)

    def command(prompt: str, resume: bool) -> list[str]:
        cmd = ["claude", "-p", prompt,
               "--system-prompt", system, "--tools", "", "--strict-mcp-config",
               "--mcp-config", str(run_dir / "mcp.json"), "--allowedTools", "mcp__e11",
               "--permission-prompts", "none", "--model", a.agent_model, "--effort", a.effort,
               "--output-format", "stream-json", "--verbose"]
        return cmd + (["--resume", session_id] if resume else ["--session-id", session_id])

    meta.update({"session_id": session_id, "claude_version": version, "agent_model": a.agent_model,
                 "effort": a.effort, "cwd": str(cwd), "full_budget": not a.allow_early_finish,
                 "must_submit": not a.allow_unedited})
    if a.dry_run:
        print(json.dumps(meta, indent=1))
        cmd = command(task, a.resume)
        print(" ".join(repr(c) if " " in c or not c else c for c in cmd[:3]) + " ... " + " ".join(cmd[4:]))
        return

    run_env = dict(os.environ)
    run_env["MCP_TIMEOUT"] = "600000"          # server start: model load
    run_env["MCP_TOOL_TIMEOUT"] = "14400000"   # a 512-problem forward pass can take over an hour on the Mac
    transcript = run_dir / "transcript.jsonl"

    def launch(prompt: str, resume: bool, why: str) -> int:
        meta.setdefault("launches", []).append({"t": time.time(), "resume": resume, "why": why})
        meta_path.write_text(json.dumps(meta, indent=1))
        with open(transcript, "a") as out:
            rc = subprocess.run(command(prompt, resume), cwd=cwd, stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, env=run_env).returncode
        meta["launches"][-1]["rc"] = rc
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"[{time.strftime('%H:%M:%S')}] claude exited rc={rc} ({why})", flush=True)
        return rc

    def state() -> dict:
        return json.loads((run_dir / "state.json").read_text()) if (run_dir / "state.json").exists() else {}

    def last_rate_limit(since: int) -> dict | None:
        """The usage limit that stopped the session since byte offset `since`, if any.

        Claude Code reports it two ways: a `rate_limit_event` whose status is not "allowed", and a
        final error result whose text mentions the limit ("... usage limit reached|<reset epoch>").
        Either counts; the reset time comes from the event, else from the text, else an hour."""
        info, err = None, None
        with open(transcript, "rb") as f:
            f.seek(since)
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("type") == "rate_limit_event":
                    info = r.get("rate_limit_info") or info
                elif r.get("type") == "result" and r.get("is_error"):
                    text = str(r.get("result", ""))
                    if "limit" in text.lower():
                        err = text
        if info and info.get("status") not in (None, "allowed", "allowed_warning"):
            return info
        if err:
            import re as _re
            m = _re.search(r"\|(\d{10})", err)
            resets = int(m.group(1)) if m else ((info or {}).get("resetsAt") or time.time() + 3600)
            return {"status": "rejected", "resetsAt": resets, "rateLimitType": "from error text",
                    "message": err[:200]}
        return None

    # The run ends when the agent has used every forward pass and declared (as in the blog: "it
    # continues until all passes are used; then Astra makes its final choice"). Claude Code ends a
    # headless session when the agent stops calling tools, so the launcher plays the blog harness's
    # part: it sends the agent back with its remaining budget, and waits out a usage limit and resumes.
    offset = transcript.stat().st_size if transcript.exists() else 0
    launch("Continue the task where you left off. Your python kernel was restarted (its variables are gone; results, activation reads and your notes are reloaded): read your notes first." if a.resume else task, a.resume,
           "resume" if a.resume else "start")
    budget = int(json.loads((run_dir / "config.json").read_text())["forward_budget"])
    stalled, nudged_to_declare, last_used = 0, 0, state().get("forward_used", 0)
    for _ in range(a.max_continues):
        st = state()
        if st.get("finished"):
            break
        rl = last_rate_limit(offset)
        offset = transcript.stat().st_size
        used = st.get("forward_used", 0)
        if rl:
            resets = rl.get("resetsAt") or (time.time() + 3600)
            wait = max(60, min(6 * 3600, resets - time.time() + 120))
            print(f"usage limit ({rl.get('rateLimitType')}); waiting {wait / 60:.0f} min until it resets", flush=True)
            time.sleep(wait)
            launch("Continue the task where you left off. Your python kernel was restarted (its variables are gone; results, activation reads and your notes are reloaded): read your notes first.", True, "after usage limit")
            continue
        if not a.allow_early_finish and used < budget:
            stalled = stalled + 1 if used == last_used else 0
            last_used = used
            if stalled >= 3:
                print(f"agent made no forward pass in 3 send-backs ({used}/{budget} used); stopping", flush=True)
                break
            launch(f"The run is not over. You have used {used} of {budget} forward passes ({budget - used} left), "
                   f"and it continues until all of them are used; declare_final works only after the last one. "
                   f"Keep working: decide what you most need to learn next, design the experiment, run it and "
                   f"interpret it. (Your python kernel was restarted for this message: its variables are gone, "
                   f"results, activation reads and your notes are reloaded; read your notes first.)",
                   True, f"sent back at {used}/{budget}")
            continue
        if nudged_to_declare < 2:
            nudged_to_declare += 1
            launch("All forward passes are used. Call declare_final now with the edit state you stand behind"
                   + ("." if a.allow_unedited else ": the best edit you found, even if its gain is small."),
                   True, "asked to declare")
            continue
        break

    st = state()
    if st.get("finished"):
        print(f"run finished: {run_dir / 'final.json'} ({st.get('forward_used')}/{budget} passes)")
    else:
        print(f"run stopped without declare_final at {st.get('forward_used')}/{budget} passes. Rerun with "
              f"--resume to continue, or close it on its last committed state with scripts/e11_close_run.py.")


if __name__ == "__main__":
    if not shutil.which("claude"):
        sys.exit("claude CLI not found")
    main()
