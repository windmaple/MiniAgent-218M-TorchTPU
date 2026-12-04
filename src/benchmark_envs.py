from concurrent.futures import ProcessPoolExecutor
import ast
import copy
import glob
import itertools
import json
import math
import multiprocessing
import os
import random
import re
import signal
import subprocess
import sys
import uuid
from typing import Any, Dict, List, Optional, Tuple

import bfcl_eval
import reasoning_gym
import textworld
from alfworld.agents.environment.alfred_tw_env import (
    AlfredDemangler,
    AlfredExpert,
    AlfredExpertType,
    AlfredInfos,
)
from bfcl_eval.constants.executable_backend_config import CLASS_FILE_PATH_MAPPING
from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call
from datasets import load_dataset

from tokenizer_utils import extract_think_and_response


def _fmt_call(name: str, args: Dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"


def _fmt_resp(obs: Any) -> str:
    return f"<tool_response>\n{json.dumps(obs, ensure_ascii=False)}\n</tool_response>"


# ============================================================
# 1. ALFWorld (Official Embodied Multi-Turn RL Benchmark)
# ============================================================

ALFWORLD_TOOL_SCHEMA = [
    {
        "name": "act",
        "description": "Execute an exact admissible command in the ALFWorld household environment.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "One of the admissible commands from the environment."}
            },
            "required": ["command"],
        },
    }
]


def _compact_admissible(cmds: List[str], limit: int = 18) -> List[str]:
    clean = [c for c in cmds if c not in ("help", "inventory")]
    if len(clean) <= limit:
        return clean
    # Always prioritize non-"go to" manipulation commands + first navigation commands
    non_nav = [c for c in clean if not c.startswith("go to ")]
    nav = [c for c in clean if c.startswith("go to ")]
    out = non_nav[: max(8, limit // 2)]
    rem = limit - len(out)
    out.extend(nav[:rem])
    return out


class ALFWorldRegistry:
    _cache: Dict[str, List[str]] = {}

    @classmethod
    def get_games(cls, split: str = "train") -> List[str]:
        if split not in cls._cache:
            aw_root = os.path.expanduser(os.environ.get("ALFWORLD_DATA", "~/data/cache/alfworld"))
            sp_dir = os.path.join(aw_root, "json_2.1.1", split)
            games = sorted(glob.glob(os.path.join(sp_dir, "**", "game.tw-pddl"), recursive=True))
            if not games:
                raise FileNotFoundError(f"No ALFWorld games found in {sp_dir}")
            cls._cache[split] = games
        return cls._cache[split]


class ALFWorldEnv:
    env_name = "alfworld"
    max_turns = 20

    def __init__(self, split: str = "train", game_idx: int = 0, max_turns: int = 20):
        self.split = split
        self.game_idx = game_idx
        self.max_turns = max_turns
        self.env = None
        self.won = False
        self.done = False
        self.valid_actions = 0
        self.noop_actions = 0
        self.seen_obs = set()
        self.last_admissible: List[str] = []

    def reset(self) -> Tuple[List[Dict[str, Any]], str]:
        games = ALFWorldRegistry.get_games(self.split)
        gamefile = games[self.game_idx % len(games)]
        req = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
        wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
        self.env = textworld.start(gamefile, request_infos=req, wrappers=wrappers)
        gs = self.env.reset()
        self.won = bool(gs.won)
        self.done = False
        self.valid_actions = 0
        self.noop_actions = 0
        self.last_admissible = list(gs.admissible_commands)
        obs_txt = gs.feedback.strip()
        self.seen_obs = {obs_txt}
        adm = _compact_admissible(self.last_admissible)
        prompt = (
            f"{obs_txt}\n\n"
            f"Admissible commands: {json.dumps(adm)}\n"
            f"Use the `act` tool step-by-step to complete the task."
        )
        return ALFWORLD_TOOL_SCHEMA, prompt

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if self.done or self.env is None:
            return {"obs": "Episode already finished.", "won": self.won, "done": True}
        if tool_name != "act":
            self.noop_actions += 1
            return {"error": f"Unknown tool '{tool_name}'. Use 'act' with 'command'."}
        cmd = str(arguments.get("command", "")).strip()
        if not cmd:
            self.noop_actions += 1
            return {"error": "Empty command."}
        is_adm = cmd in self.last_admissible
        gs, _rew, done = self.env.step(cmd)
        self.won = bool(gs.won)
        self.done = bool(done or self.won)
        self.last_admissible = list(gs.admissible_commands)
        fb = gs.feedback.strip()
        if "Nothing happens." in fb or not is_adm:
            self.noop_actions += 1
        elif fb not in self.seen_obs:
            self.seen_obs.add(fb)
            self.valid_actions += 1
        adm = _compact_admissible(self.last_admissible)
        if self.done:
            self.close()
        return {"obs": fb, "admissible_commands": adm, "won": self.won, "done": self.done}

    def close(self):
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
            self.env = None

    def evaluate(self, final_text: str, tool_calls_made: List[dict], malformed: int) -> Tuple[float, Dict[str, Any]]:
        self.close()
        reward = 0.0
        if self.won:
            reward += 1.00
        # Gentle progress credit for exploring novel states cleanly without looping
        reward += 0.15 * min(1.0, self.valid_actions / 6.0)
        reward -= min(0.30, 0.06 * self.noop_actions)
        if malformed > 0:
            reward -= 0.25
        elif len(tool_calls_made) > 0:
            reward += 0.05
        return reward, {"correct": float(self.won), "valid_acts": self.valid_actions, "env": f"alfworld_{self.split}" if self.split != "train" else "alfworld"}


def _alfworld_worker_stdio():
    """Isolated CPU-only ALFWorld worker subprocess (ZERO torch/libtpu imports!) communicating via clean JSONL on dup'd fd."""
    # Redirect C-level fd 1 (stdout) -> fd 2 (stderr) so fast-downward/textworld C prints never corrupt our JSONL pipe!
    real_out_fd = os.dup(1)
    os.dup2(2, 1)
    real_out = os.fdopen(real_out_fd, "w", buffering=1)
    envs: Dict[int, ALFWorldEnv] = {}
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)
        cmd = msg.get("cmd")
        if cmd == "quit":
            for e in envs.values():
                e.close()
            envs.clear()
            break
        elif cmd == "reset_batch":
            out = []
            for slot, split, game_idx, max_turns in msg["items"]:
                if slot in envs:
                    envs[slot].close()
                e = ALFWorldEnv(split=split, game_idx=int(game_idx), max_turns=int(max_turns))
                tools, prompt = e.reset()
                envs[slot] = e
                out.append([slot, tools, prompt])
            real_out.write(json.dumps(out, ensure_ascii=False) + "\n")
            real_out.flush()
        elif cmd == "step_batch":
            out = []
            for slot, tname, targs in msg["items"]:
                e = envs[slot]
                obs = e.step(tname, targs)
                out.append([slot, obs, bool(e.done), bool(e.won)])
            real_out.write(json.dumps(out, ensure_ascii=False) + "\n")
            real_out.flush()
        elif cmd == "eval_batch":
            out = []
            for slot, final_text, n_calls, malformed in msg["items"]:
                e = envs.pop(slot, None)
                if e is not None:
                    r, inf = e.evaluate(final_text, [{}] * int(n_calls), int(malformed))
                else:
                    r, inf = 0.0, {"correct": 0.0, "valid_acts": 0, "env": "alfworld"}
                out.append([slot, r, inf])
            real_out.write(json.dumps(out, ensure_ascii=False) + "\n")
            real_out.flush()


class ALFWorldWorkerPool:
    """Persistent 8-subprocess CPU-only worker pool for parallel ALFWorld reset/step/eval (never touches torch/TPU!)."""

    _singleton: Optional["ALFWorldWorkerPool"] = None

    def __init__(self, num_workers: int = 8, recycle_every: int = 15):
        self.num_workers = num_workers
        self.recycle_every = recycle_every
        self._reset_calls = 0
        self.procs: List[subprocess.Popen] = []
        self._spawn_all()

    def _spawn_all(self):
        script_path = os.path.abspath(__file__)
        self.procs = []
        for _ in range(self.num_workers):
            p = subprocess.Popen(
                [sys.executable, "-u", script_path, "--alfworld-worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            self.procs.append(p)

    @classmethod
    def get_shared(cls, num_workers: int = 8) -> "ALFWorldWorkerPool":
        if cls._singleton is None:
            cls._singleton = cls(num_workers=num_workers)
        return cls._singleton

    def _scatter_gather(self, cmd: str, items: List[tuple]) -> Dict[int, Any]:
        if not items:
            return {}
        buckets: List[List[list]] = [[] for _ in range(self.num_workers)]
        for it in items:
            slot = int(it[0])
            buckets[slot % self.num_workers].append(list(it))
        active_w = []
        for w, b in enumerate(buckets):
            if b:
                self.procs[w].stdin.write(json.dumps({"cmd": cmd, "items": b}, ensure_ascii=False) + "\n")
                self.procs[w].stdin.flush()
                active_w.append(w)
        out: Dict[int, Any] = {}
        for w in active_w:
            resp_line = self.procs[w].stdout.readline()
            if not resp_line:
                raise RuntimeError(f"ALFWorld worker {w} closed unexpectedly (rc={self.procs[w].poll()})")
            for row in json.loads(resp_line):
                out[int(row[0])] = tuple(row[1:])
        return out

    def reset_batch(self, items: List[Tuple[int, str, int, int]]) -> Dict[int, Tuple[List[Dict[str, Any]], str]]:
        # Recycle worker subprocesses every recycle_every resets to free TextWorld/PDDL unlinked temp fds cleanly!
        if self._reset_calls > 0 and self._reset_calls % self.recycle_every == 0:
            self.close()
            self._spawn_all()
        self._reset_calls += 1
        return self._scatter_gather("reset_batch", items)

    def step_batch(self, items: List[Tuple[int, str, Dict[str, Any]]]) -> Dict[int, Tuple[Dict[str, Any], bool, bool]]:
        return self._scatter_gather("step_batch", items)

    def eval_batch(self, items: List[Tuple[int, str, int, int]]) -> Dict[int, Tuple[float, Dict[str, Any]]]:
        return self._scatter_gather("eval_batch", items)

    def close(self):
        for p in self.procs:
            try:
                p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                p.stdin.flush()
                p.stdin.close()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
        self.procs = []


def _alrm_handler(signum, frame):
    raise TimeoutError("ALFWorld single game timed out")


def _solve_single_alfworld_game(args_tuple: Tuple[str, int]) -> Optional[Dict[str, Any]]:
    gf, max_steps = args_tuple
    req = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
    env = None
    prev_handler = signal.signal(signal.SIGALRM, _alrm_handler)
    signal.alarm(12)
    try:
        wrappers = [AlfredDemangler(shuffle=False), AlfredInfos, AlfredExpert(expert_type=AlfredExpertType.HANDCODED)]
        env = textworld.start(gf, request_infos=req, wrappers=wrappers)
        gs = env.reset()
        obs_txt = gs.feedback.strip()
        adm = _compact_admissible(list(gs.admissible_commands))
        prompt = (
            f"{obs_txt}\n\n"
            f"Admissible commands: {json.dumps(adm)}\n"
            f"Use the `act` tool step-by-step to complete the task."
        )
        msgs = [{"role": "user", "content": prompt}]
        won = False
        for _step in range(max_steps):
            plan = gs.get("extra.expert_plan")
            if not plan:
                break
            cmd = plan[0]
            msgs.append({
                "role": "assistant",
                "content": f"<think>\nBased on the goal and current observation, I should execute: {cmd}.\n</think>\n{_fmt_call('act', {'command': cmd})}",
            })
            gs, _r, done = env.step(cmd)
            won = bool(gs.won)
            fb = gs.feedback.strip()
            adm = _compact_admissible(list(gs.admissible_commands))
            msgs.append({"role": "tool", "content": _fmt_resp({"obs": fb, "admissible_commands": adm, "won": won, "done": bool(done or won)})})
            if won or done:
                break
        if won:
            msgs.append({"role": "assistant", "content": "<think>\nThe environment confirmed the task is completed.\n</think>\nTask completed!"})
            return {"env": "alfworld", "tools": ALFWORLD_TOOL_SCHEMA, "messages": msgs}
    except Exception:
        pass
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    return None


def generate_alfworld_sft_trajectories(max_trajs: int = 800, max_steps: int = 20, seed: int = 42, workers: int = 8) -> List[Dict[str, Any]]:
    """Collect verified ALFWorld official-train PDDL expert trajectories (<= max_steps) in parallel using spawn."""
    games = list(ALFWorldRegistry.get_games("train"))
    rng = random.Random(seed)
    rng.shuffle(games)
    trajs = []
    batch_sz = 120
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for start in range(0, len(games), batch_sz):
            if len(trajs) >= max_trajs:
                break
            chunk = [(gf, max_steps) for gf in games[start : start + batch_sz]]
            batch_won = 0
            for res in ex.map(_solve_single_alfworld_game, chunk):
                if res is not None:
                    trajs.append(res)
                    batch_won += 1
                    if len(trajs) >= max_trajs:
                        break
            print(f"    [ALFWorld SFT] scanned={min(start + batch_sz, len(games))}/{len(games)} | batch_won={batch_won}/{len(chunk)} | total={len(trajs)}/{max_trajs}", flush=True)
    return trajs


# ============================================================
# 2. BFCL v4 Multi-Turn Stateful Python API Benchmark
# ============================================================

def _compact_bfcl_schema(raw_func: Dict[str, Any]) -> Dict[str, Any]:
    desc = str(raw_func.get("description", "")).strip()
    # Keep concise first sentence (<= 110 chars) so 15-25 BFCL tools fit comfortably in T=1536!
    if "Tool description:" in desc:
        desc = desc.split("Tool description:", 1)[1].strip()
    dot = desc.find(". ")
    if 0 < dot <= 110:
        desc = desc[: dot + 1]
    elif len(desc) > 110:
        desc = desc[:107] + "..."
    raw_params = raw_func.get("parameters", {})
    props = {}
    for pk, pv in raw_params.get("properties", {}).items():
        if isinstance(pv, dict):
            props[pk] = {"type": pv.get("type", "string")}
    return {
        "name": raw_func["name"],
        "description": desc,
        "parameters": {
            "type": "object",
            "properties": props,
            "required": raw_params.get("required", []),
        },
    }


def _compact_bfcl_mt_sig(raw_func: Dict[str, Any]) -> str:
    """Compact Python signature string for 17-39 tool BFCL multi-turn episodes (fits 100% inside prefill_len=1152!)."""
    raw_params = raw_func.get("parameters", {})
    req = list(raw_params.get("required", []))
    props = raw_params.get("properties", {})
    short_t = {
        "string": "str",
        "integer": "int",
        "boolean": "bool",
        "number": "num",
        "array": "list",
        "object": "dict",
        "float": "float",
    }
    ordered = req + [k for k in props.keys() if k not in req]
    sig_parts = []
    for pk in ordered:
        pv = props.get(pk, {})
        t = short_t.get(str(pv.get("type", "str")).lower(), str(pv.get("type", "str")))
        sig_parts.append(f"{pk}:{t}{'*' if pk in req else ''}")
    return f"{raw_func['name']}({','.join(sig_parts)})"


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _call_dict_to_bfcl_str(call: Dict[str, Any]) -> Optional[str]:
    name = str(call.get("name", "")).strip()
    if not _IDENT_RE.match(name):
        return None
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        return f"{name}()"
    parts = []
    for k, v in args.items():
        ks = str(k).strip()
        if not _IDENT_RE.match(ks):
            continue
        parts.append(f"{ks}={repr(v)}")
    return f"{name}({', '.join(parts)})"


def _bfcl_str_to_call_dict(call_str: str, tools: Optional[List[Any]] = None) -> Optional[Dict[str, Any]]:
    try:
        tree = ast.parse(call_str.strip(), mode="eval")
        if not isinstance(tree.body, ast.Call):
            return None
        func = tree.body.func
        name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else None)
        if not name:
            return None
        args = {}
        # Map any positional args in BFCL ground truth to parameter names from tool schema/signature
        if tree.body.args:
            param_names = []
            if tools:
                for t in tools:
                    if isinstance(t, str) and t.startswith(f"{name}(") and t.endswith(")"):
                        inner = t[len(name) + 1 : -1].strip()
                        if inner:
                            param_names = [seg.split(":", 1)[0].strip() for seg in inner.split(",") if seg.strip()]
                        break
                    elif isinstance(t, dict) and t.get("name") == name:
                        req = list(t.get("parameters", {}).get("required", []))
                        props = list(t.get("parameters", {}).get("properties", {}).keys())
                        param_names = req + [p for p in props if p not in req]
                        break
            for idx_a, a_node in enumerate(tree.body.args):
                if idx_a < len(param_names):
                    args[param_names[idx_a]] = ast.literal_eval(a_node)
                else:
                    return None
        for kw in tree.body.keywords:
            if kw.arg is not None:
                args[kw.arg] = ast.literal_eval(kw.value)
        return {"name": name, "arguments": args}
    except Exception:
        return None


class BFCLRegistry:
    _loaded = False
    _class_docs: Dict[str, List[Dict[str, Any]]] = {}
    _splits: Dict[str, List[Tuple[dict, dict, str]]] = {}

    @classmethod
    def ensure_loaded(cls):
        if cls._loaded:
            return
        data_dir = os.path.join(os.path.dirname(bfcl_eval.__file__), "data")
        doc_dir = os.path.join(data_dir, "multi_turn_func_doc")
        for cls_name, mod_path in CLASS_FILE_PATH_MAPPING.items():
            doc_fn = mod_path.rsplit(".", 1)[-1] + ".json"
            fp = os.path.join(doc_dir, doc_fn)
            if os.path.exists(fp):
                cls._class_docs[cls_name] = [json.loads(l) for l in open(fp) if l.strip()]

        def load_cat(cat_file: str, cat_name: str):
            qs = [json.loads(l) for l in open(os.path.join(data_dir, cat_file))]
            ans_map = {
                r["id"]: r
                for r in (json.loads(l) for l in open(os.path.join(data_dir, "possible_answer", cat_file)))
            }
            return [(q, ans_map[q["id"]], cat_name) for q in qs if q["id"] in ans_map]

        base = load_cat("BFCL_v4_multi_turn_base.json", "multi_turn_base")
        mfunc = load_cat("BFCL_v4_multi_turn_miss_func.json", "multi_turn_miss_func")
        mparam = load_cat("BFCL_v4_multi_turn_miss_param.json", "multi_turn_miss_param")

        # Strict disjoint train / val / test splits!
        cls._splits["train"] = base[:120] + mfunc[:160] + mparam[:160]
        cls._splits["val"] = base[120:140]
        cls._splits["test"] = base[140:200]
        cls._loaded = True

    @classmethod
    def get_tools_for_entry(cls, entry: dict) -> List[str]:
        cls.ensure_loaded()
        excluded = set(entry.get("excluded_function", []))
        tools = []
        seen = set()
        for cname in entry.get("involved_classes", []):
            for raw in cls._class_docs.get(cname, []):
                if raw["name"] not in excluded and raw["name"] not in seen:
                    seen.add(raw["name"])
                    tools.append(_compact_bfcl_mt_sig(raw))
        return tools

    @classmethod
    def get_split(cls, split: str) -> List[Tuple[dict, dict, str]]:
        cls.ensure_loaded()
        return cls._splits[split]


def _cleanup_bfcl_globals(prefix: str):
    to_del = [k for k in list(multi_turn_utils.__dict__.keys()) if k.startswith(prefix)]
    for k in to_del:
        multi_turn_utils.__dict__.pop(k, None)


class BFCLMultiTurnEnv:
    env_name = "bfcl_multi_turn"
    max_steps_per_user_turn = 3

    def __init__(self, split: str = "train", idx: int = 0):
        self.split = split
        self.idx = idx
        self.entry: dict = {}
        self.answer: dict = {}
        self.category: str = "multi_turn_base"
        self.run_id: str = f"m_{uuid.uuid4().hex[:10]}"
        self.user_turn_idx = 0
        self.decoded_turns: List[List[List[str]]] = []
        self.cur_turn_steps: List[List[str]] = []
        self.valid_exec_calls = 0
        self.exec_errors = 0

    def reset(self) -> Tuple[List[Dict[str, Any]], str]:
        data = BFCLRegistry.get_split(self.split)
        self.entry, self.answer, self.category = data[self.idx % len(data)]
        self.run_id = f"m_{uuid.uuid4().hex[:10]}"
        self.user_turn_idx = 0
        self.decoded_turns = []
        self.cur_turn_steps = []
        self.valid_exec_calls = 0
        self.exec_errors = 0
        tools = BFCLRegistry.get_tools_for_entry(self.entry)
        first_q = self.entry["question"][0][0]["content"] if self.entry["question"][0] else "Proceed."
        return tools, first_q

    def execute_step_calls(self, calls: List[Dict[str, Any]]) -> List[str]:
        call_strs = []
        bad_msgs = []
        for c in calls:
            cs = _call_dict_to_bfcl_str(c)
            if cs is None:
                self.exec_errors += 1
                bad_msgs.append(f"Error: invalid function name '{c.get('name', '')}'")
            else:
                call_strs.append(cs)
        if not call_strs:
            return bad_msgs or ["Error: no valid calls."]
        self.cur_turn_steps.append(call_strs)
        try:
            results, _ = execute_multi_turn_func_call(
                func_call_list=call_strs,
                initial_config=self.entry["initial_config"],
                involved_classes=self.entry["involved_classes"],
                model_name=self.run_id,
                test_entry_id=self.entry["id"],
                long_context=False,
                is_evaL_run=False,
            )
        except Exception as e:
            self.exec_errors += len(call_strs)
            results = [f"Error during execution: {str(e)[:200]}"]
        clean_res = []
        for r in results:
            rs = str(r)
            if "Error during execution" in rs or "error" in rs.lower():
                self.exec_errors += 1
            else:
                self.valid_exec_calls += 1
            clean_res.append(rs[:450] + ("..." if len(rs) > 450 else ""))
        return bad_msgs + clean_res

    def finish_user_turn_and_get_next(self) -> Optional[str]:
        self.decoded_turns.append(self.cur_turn_steps)
        self.cur_turn_steps = []
        self.user_turn_idx += 1
        if self.user_turn_idx < len(self.entry["question"]):
            turn_msgs = self.entry["question"][self.user_turn_idx]
            if turn_msgs:
                return turn_msgs[0]["content"]
            return "Please continue."
        return None

    def evaluate(self, malformed: int) -> Tuple[float, Dict[str, Any]]:
        if self.cur_turn_steps or len(self.decoded_turns) < len(self.entry["question"]):
            self.decoded_turns.append(self.cur_turn_steps)
            self.cur_turn_steps = []
        while len(self.decoded_turns) < len(self.entry["question"]):
            self.decoded_turns.append([])

        eval_prefix = f"chk_{uuid.uuid4().hex[:10]}"
        gt = self.answer["ground_truth"]
        try:
            chk = multi_turn_checker(
                multi_turn_model_result_list_decoded=self.decoded_turns,
                multi_turn_ground_truth_list=gt,
                test_entry=self.entry,
                test_category=self.category,
                model_name=eval_prefix,
            )
            valid = bool(chk.get("valid", False))
        except Exception:
            valid = False
        finally:
            _cleanup_bfcl_globals(self.run_id)
            _cleanup_bfcl_globals(eval_prefix)

        # Compute turn-level function-name overlap for smooth GRPO partial reward
        gt_names = [s.split("(")[0].strip() for turn in gt for s in turn]
        pred_names = [s.split("(")[0].strip() for turn in self.decoded_turns for step in turn for s in step]
        if gt_names:
            gt_bag = list(gt_names)
            hits = 0
            for pn in pred_names:
                if pn in gt_bag:
                    hits += 1
                    gt_bag.remove(pn)
            name_overlap = hits / len(gt_names)
        else:
            name_overlap = 1.0 if not pred_names else 0.0

        reward = (1.00 if valid else 0.0) + 0.30 * name_overlap
        if self.valid_exec_calls > 0 and malformed == 0:
            reward += 0.05
        if malformed > 0:
            reward -= 0.25
        reward -= min(0.20, 0.05 * self.exec_errors)
        return reward, {"correct": float(valid), "name_overlap": round(name_overlap, 3), "env": "bfcl_multi_turn"}


def generate_bfcl_mt_sft_trajectories(max_episodes: int = 120) -> List[Dict[str, Any]]:
    """Replay official BFCL v4 multi-turn train ground-truth calls to generate clean SFT warm-start trajectories."""
    train_data = BFCLRegistry.get_split("train")[:max_episodes]
    trajs = []
    for idx in range(len(train_data)):
        env = BFCLMultiTurnEnv(split="train", idx=idx)
        tools, q0 = env.reset()
        gt_turns = env.answer["ground_truth"]
        msgs = [{"role": "user", "content": q0}]
        ok = True
        for t_idx, gt_calls in enumerate(gt_turns):
            if t_idx > 0:
                nxt = env.finish_user_turn_and_get_next()
                if nxt is None:
                    break
                msgs.append({"role": "user", "content": nxt})
            parsed_calls = []
            for cs in gt_calls:
                cd = _bfcl_str_to_call_dict(cs, tools=tools)
                if cd is None:
                    ok = False
                    break
                parsed_calls.append(cd)
            if not ok:
                break
            if parsed_calls:
                call_names = ", ".join(c["name"] for c in parsed_calls)
                call_txt = "\n".join(_fmt_call(c["name"], c["arguments"]) for c in parsed_calls)
                msgs.append({"role": "assistant", "content": f"<think>\nTo satisfy the user request, I will call: {call_names}.\n</think>\n{call_txt}"})
                results = env.execute_step_calls(parsed_calls)
                resp_txt = "\n".join(f"<tool_response>\n{r}\n</tool_response>" for r in results)
                msgs.append({"role": "tool", "content": resp_txt})
                msgs.append({"role": "assistant", "content": "<think>\nThe API calls succeeded. I will summarize the result clearly.\n</think>\nDone! I executed the requested actions."})
            else:
                msgs.append({"role": "assistant", "content": "<think>\nNo available function applies or required information is missing, so I should inform the user.\n</think>\nI cannot complete that action because the required tool or information is unavailable."})
        _cleanup_bfcl_globals(env.run_id)
        if ok:
            trajs.append({"env": "bfcl_multi_turn", "tools": tools, "messages": msgs})
    return trajs


# ============================================================
# 3. MBPP Multi-Turn Python Execution & Traceback Debug Sandbox
# ============================================================

MBPP_TOOL_SCHEMA = [
    {
        "name": "run_python",
        "description": "Execute Python code against the sample unit test in a sandbox. Returns pass status or Traceback error.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Complete Python function implementation."}},
            "required": ["code"],
        },
    }
]


def _run_python_tests(code: str, setup_code: str, tests: List[str], timeout: float = 2.0) -> Tuple[int, int, str]:
    passed = 0
    first_err = ""
    for tst in tests:
        script = f"{setup_code}\n{code}\n{tst}\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode == 0:
                passed += 1
            elif not first_err:
                err_txt = (proc.stderr or proc.stdout or "Assertion failed").strip()
                first_err = err_txt[-350:]
        except subprocess.TimeoutExpired:
            if not first_err:
                first_err = "TimeoutError: execution exceeded 2.0s"
        except Exception as e:
            if not first_err:
                first_err = str(e)[:250]
    return passed, len(tests), first_err


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return ""


class MBPPRegistry:
    _cache: Dict[str, List[dict]] = {}

    @classmethod
    def get_split(cls, split: str = "train") -> List[dict]:
        if split not in cls._cache:
            ds = load_dataset("google-research-datasets/mbpp", "full", split=split)
            cls._cache[split] = [dict(r) for r in ds]
        return cls._cache[split]


class MBPPSandboxEnv:
    env_name = "mbpp_sandbox"
    max_turns = 3

    def __init__(self, split: str = "train", idx: int = 0):
        self.split = split
        self.idx = idx
        self.row: dict = {}
        self.last_code: str = ""
        self.sample_passed: bool = False

    def reset(self) -> Tuple[List[Dict[str, Any]], str]:
        rows = MBPPRegistry.get_split(self.split)
        self.row = rows[self.idx % len(rows)]
        self.last_code = ""
        self.sample_passed = False
        sample_test = self.row["test_list"][0] if self.row["test_list"] else ""
        prompt = (
            f"{self.row['text'].strip()}\n\n"
            f"Sample test:\n{sample_test}\n\n"
            f"Use the `run_python` tool to test your Python implementation and debug any errors before giving your final answer."
        )
        return MBPP_TOOL_SCHEMA, prompt

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name != "run_python":
            return {"error": f"Unknown tool '{tool_name}'. Use 'run_python'."}
        code = str(arguments.get("code", "")).strip()
        if not code:
            return {"error": "Empty code string."}
        self.last_code = code
        sample_tests = self.row["test_list"][:1]
        p, tot, err = _run_python_tests(code, self.row.get("test_setup_code", ""), sample_tests, timeout=2.0)
        self.sample_passed = (p == tot and tot > 0)
        if self.sample_passed:
            return {"sample_test_passed": True, "message": "Sample test passed!"}
        return {"sample_test_passed": False, "error": err}

    def evaluate(self, final_text: str, tool_calls_made: List[dict], malformed: int) -> Tuple[float, Dict[str, Any]]:
        code = self.last_code or _extract_python_code(final_text)
        tests = self.row.get("test_list", [])
        if not code or not tests:
            return (-0.20 if malformed > 0 else 0.0), {"correct": 0.0, "env": "mbpp_sandbox"}
        syntax_ok = False
        try:
            ast.parse(code)
            syntax_ok = True
        except Exception:
            syntax_ok = False
        p, tot, _ = _run_python_tests(code, self.row.get("test_setup_code", ""), tests, timeout=2.0)
        all_ok = (p == tot and tot > 0)
        reward = (1.00 if all_ok else 0.35 * (p / max(1, tot))) + (0.05 if syntax_ok else 0.0)
        if malformed > 0:
            reward -= 0.25
        return reward, {"correct": float(all_ok), "tests_passed": p, "tests_total": tot, "env": "mbpp_sandbox"}


def generate_mbpp_sft_trajectories() -> List[Dict[str, Any]]:
    rows = MBPPRegistry.get_split("train")
    trajs = []
    for i, r in enumerate(rows):
        env = MBPPSandboxEnv(split="train", idx=i)
        tools, prompt = env.reset()
        code = r["code"].strip()
        obs = env.step("run_python", {"code": code})
        if not obs.get("sample_test_passed"):
            continue
        msgs = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"<think>\nLet me write the Python function to match the problem statement and test it with `run_python`.\n</think>\n{_fmt_call('run_python', {'code': code})}"},
            {"role": "tool", "content": _fmt_resp(obs)},
            {"role": "assistant", "content": f"<think>\nThe sample test passed.\n</think>\nHere is the verified Python solution:\n```python\n{code}\n```"},
        ]
        trajs.append({"env": "mbpp_sandbox", "tools": tools, "messages": msgs})
    return trajs


# ============================================================
# 4. Countdown-3to4 (TinyZero / DeepSeek-R1-Zero Official RLVR)
# ============================================================

class CountdownRegistry:
    _ds = None

    @classmethod
    def get_split(cls, split: str = "train") -> List[dict]:
        if cls._ds is None:
            cls._ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
        if split == "train":
            return cls._ds.select(range(0, 20000))
        if split == "val":
            return cls._ds.select(range(20000, 20030))
        return cls._ds.select(range(25000, 25200))


def _safe_arith_eval(expr: str) -> Optional[float]:
    expr = expr.strip()
    if not expr or not re.fullmatch(r"[\d\s\+\-\*/\(\)\.]+", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
        def _ev(n):
            if isinstance(n, ast.Expression):
                return _ev(n.body)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return float(n.value)
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
                v = _ev(n.operand)
                return v if isinstance(n.op, ast.UAdd) else -v
            if isinstance(n, ast.BinOp):
                l, r = _ev(n.left), _ev(n.right)
                if isinstance(n.op, ast.Add): return l + r
                if isinstance(n.op, ast.Sub): return l - r
                if isinstance(n.op, ast.Mult): return l * r
                if isinstance(n.op, ast.Div):
                    if abs(r) < 1e-12: raise ZeroDivisionError()
                    return l / r
            raise ValueError("Unsupported op")
        return _ev(tree)
    except Exception:
        return None


def score_countdown(text: str, nums: List[int], target: int) -> Tuple[float, Dict[str, Any]]:
    th, resp = extract_think_and_response(text)
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    expr = m.group(1).strip() if m else (resp.strip().splitlines()[-1] if resp.strip() else "")
    # Strip trailing "= target" if model wrote "a + b = 98"
    if "=" in expr:
        expr = expr.split("=")[0].strip()
    expr = expr.strip("`$. ")
    used_nums = [int(x) for x in re.findall(r"\b\d+\b", expr)]
    exact_nums = (sorted(used_nums) == sorted(int(x) for x in nums))
    val = _safe_arith_eval(expr)
    ok = bool(exact_nums and val is not None and abs(val - float(target)) < 1e-5)

    reward = 0.0
    if ok:
        reward += 1.00
    elif exact_nums and val is not None:
        # Smooth closeness bonus when using exact numbers with valid syntax
        err = abs(val - float(target))
        reward += 0.15 * max(0.0, 1.0 - err / max(10.0, abs(float(target))))
    if m is not None and th and len(th) >= 15 and "</think>" in text:
        reward += 0.08
    if "<tool_call>" in text:
        reward -= 0.25
    return reward, {"correct": float(ok), "env": "countdown"}


def solve_countdown_bruteforce(nums: List[int], target: int) -> Optional[str]:
    """Small recursive solver for 3-4 numbers (used ONLY on train split for SFT warm-start!)."""
    items = [(float(n), str(int(n))) for n in nums]
    def _rec(cur):
        if len(cur) == 1:
            if abs(cur[0][0] - target) < 1e-6:
                return cur[0][1]
            return None
        for i in range(len(cur)):
            for j in range(len(cur)):
                if i == j:
                    continue
                rest = [cur[k] for k in range(len(cur)) if k != i and k != j]
                a, sa = cur[i]
                b, sb = cur[j]
                cands = [
                    (a + b, f"({sa} + {sb})"),
                    (a - b, f"({sa} - {sb})"),
                    (a * b, f"({sa} * {sb})"),
                ]
                if abs(b) > 1e-9:
                    cands.append((a / b, f"({sa} / {sb})"))
                for v, sv in cands:
                    res = _rec(rest + [(v, sv)])
                    if res is not None:
                        return res
        return None
    ans = _rec(items)
    if ans and ans.startswith("(") and ans.endswith(")"):
        ans = ans[1:-1]
    return ans


def generate_countdown_sft_examples(n: int = 1500) -> List[Dict[str, Any]]:
    ds = CountdownRegistry.get_split("train")
    out = []
    for i in range(min(n * 2, len(ds))):
        if len(out) >= n:
            break
        row = ds[i]
        nums, target = list(row["nums"]), int(row["target"])
        sol = solve_countdown_bruteforce(nums, target)
        if not sol:
            continue
        prompt = (
            f"Using the numbers {nums}, create an arithmetic expression using +, -, *, / "
            f"(each number used exactly once) that equals {target}. "
            f"Show your reasoning in <think>...</think> and put the final expression inside <answer>...</answer>."
        )
        reply = f"<think>\nWe need to combine {nums} to reach {target}. Trying {sol} gives {target}, using each number exactly once.\n</think>\n<answer>{sol}</answer>"
        out.append({"env": "countdown", "tools": None, "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]})
    return out


# ============================================================
# 5. Reasoning-Gym (Official Procedural RLVR Benchmarks)
# ============================================================

RG_TASKS = ["knights_knaves", "leg_counting", "chain_sum", "basic_arithmetic"]


class ReasoningGymRegistry:
    _cache: Dict[Tuple[str, str], Any] = {}

    @classmethod
    def get_dataset(cls, task: str, split: str = "train"):
        key = (task, split)
        if key not in cls._cache:
            if split == "train":
                seed, size = 1000, 4000
            elif split == "val":
                seed, size = 180000, 10
            else:
                seed, size = 200000, 40
            cls._cache[key] = reasoning_gym.create_dataset(task, size=size, seed=seed)
        return cls._cache[key]


def score_reasoning_gym(text: str, task: str, split: str, idx: int) -> Tuple[float, Dict[str, Any]]:
    ds = ReasoningGymRegistry.get_dataset(task, split)
    entry = ds[idx % len(ds)]
    th, resp = extract_think_and_response(text)
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    pred = m.group(1).strip() if m else (resp.strip().splitlines()[-1].strip() if resp.strip() else "")
    pred = re.sub(r"^(?:the answer is|answer:|final answer:)\s*", "", pred, flags=re.IGNORECASE).strip(" .*`")
    try:
        sc = float(ds.score_answer(pred, entry))
    except Exception:
        sc = 0.0
    ok = sc >= 0.99
    reward = sc + (0.08 if (th and len(th) >= 15 and "</think>" in text) else 0.0) - (0.25 if "<tool_call>" in text else 0.0)
    return reward, {"correct": float(ok), "rg_score": round(sc, 3), "env": f"rg_{task}"}


# ============================================================
# 6. Official BFCL v4 Single-Turn & Irrelevance Eval (100% Zero-Shot!)
# ============================================================

def load_bfcl_single_turn_eval(n_simple: int = 100, n_parallel: int = 50, n_live: int = 50, n_irrel: int = 100) -> List[Dict[str, Any]]:
    data_dir = os.path.join(os.path.dirname(bfcl_eval.__file__), "data")
    out = []

    def _add(fname: str, cat: str, limit: int, is_irrel: bool = False):
        qs = [json.loads(l) for l in open(os.path.join(data_dir, fname))][:limit]
        ans_map = {}
        if not is_irrel:
            ans_map = {r["id"]: r["ground_truth"] for r in (json.loads(l) for l in open(os.path.join(data_dir, "possible_answer", fname)))}
        for q in qs:
            tools = [_compact_bfcl_schema(f) for f in q.get("function", [])]
            user_msg = q["question"][0][0]["content"]
            out.append({
                "id": q["id"],
                "category": cat,
                "user_message": user_msg,
                "tools": tools,
                "should_abstain": is_irrel,
                "ground_truth": ans_map.get(q["id"], []),
            })

    _add("BFCL_v4_simple_python.json", "simple_python", n_simple, False)
    _add("BFCL_v4_parallel.json", "parallel", n_parallel, False)
    _add("BFCL_v4_live_simple.json", "live_simple", n_live, False)
    _add("BFCL_v4_irrelevance.json", "irrelevance", n_irrel, True)
    return out


def _norm_bfcl_val(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, str):
        s = v.strip().lower()
        try:
            return round(float(s), 4)
        except Exception:
            return s
    if isinstance(v, list):
        return [_norm_bfcl_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k).strip().lower(): _norm_bfcl_val(val) for k, val in v.items()}
    return v


def score_bfcl_single_turn(pred_calls: List[dict], gt_list: List[dict], should_abstain: bool) -> Tuple[bool, bool]:
    """Check official BFCL v4 possible_answer AST match (handles acceptable value lists & optional '' defaults)."""
    if should_abstain:
        return (len(pred_calls) == 0), (len(pred_calls) == 0)
    if len(pred_calls) != len(gt_list):
        # Still check name match
        gt_names = [list(g.keys())[0].lower() for g in gt_list]
        pred_names = [c["name"].strip().lower() for c in pred_calls]
        return False, (pred_names == gt_names)

    used = set()
    name_hits = 0
    exact_hits = 0
    for g_dict in gt_list:
        g_name = list(g_dict.keys())[0]
        g_params = g_dict[g_name]
        best_match = -1
        name_found = False
        for j, pc in enumerate(pred_calls):
            if j in used:
                continue
            if pc["name"].strip().lower() != g_name.strip().lower():
                continue
            name_found = True
            p_args = pc.get("arguments", {}) or {}
            # Verify every GT parameter matches one of its acceptable values (or optional "")
            ok = True
            for pk, acc_vals in g_params.items():
                if pk not in p_args:
                    if "" in acc_vals or None in acc_vals:
                        continue
                    ok = False
                    break
                pv = _norm_bfcl_val(p_args[pk])
                acc_norm = [_norm_bfcl_val(a) for a in acc_vals]
                if pv not in acc_norm:
                    ok = False
                    break
            # Reject unexpected extra args not in g_params
            for pk in p_args:
                if pk not in g_params:
                    ok = False
                    break
            if ok:
                best_match = j
                break
        if name_found:
            name_hits += 1
        if best_match >= 0:
            used.add(best_match)
            exact_hits += 1
    return (exact_hits == len(gt_list)), (name_hits == len(gt_list))


if __name__ == "__main__":
    if "--alfworld-worker" in sys.argv:
        _alfworld_worker_stdio()
        sys.exit(0)
    print("=== Running CPU Verification Across All Standard Benchmarks ===", flush=True)
    # 1. ALFWorld
    aw = ALFWorldEnv(split="train", game_idx=0)
    t, p = aw.reset()
    obs = aw.step("act", {"command": aw.last_admissible[0]})
    aw.close()
    print(f"[OK] ALFWorld: step obs={obs['obs'][:80]}", flush=True)

    # 2. BFCL v4 Multi-Turn (test 10 official episodes!)
    bf_ok = 0
    for idx_b in range(10):
        bf = BFCLMultiTurnEnv(split="train", idx=idx_b)
        bt, bp = bf.reset()
        gt0 = bf.answer["ground_truth"]
        for ti, gcalls in enumerate(gt0):
            if ti > 0:
                bf.finish_user_turn_and_get_next()
            parsed = [_bfcl_str_to_call_dict(c, tools=bt) for c in gcalls]
            parsed = [p for p in parsed if p is not None]
            if parsed:
                bf.execute_step_calls(parsed)
        br, bi = bf.evaluate(malformed=0)
        bf_ok += int(bi["correct"] >= 1.0)
    assert bf_ok == 10, f"BFCL oracle passed {bf_ok}/10"
    print(f"[OK] BFCL v4 Multi-Turn: {bf_ok}/10 official oracle replays valid!", flush=True)

    # 3. MBPP Sandbox
    mb = MBPPSandboxEnv(split="train", idx=0)
    mt, mp = mb.reset()
    mo = mb.step("run_python", {"code": mb.row["code"]})
    mr, mi = mb.evaluate("", [{"name": "run_python"}], malformed=0)
    assert mi["correct"] == 1.0, f"MBPP oracle failed: {mr} {mi}"
    print(f"[OK] MBPP Sandbox: oracle reward={mr:.2f}, info={mi}", flush=True)

    # 4. Countdown-3to4
    cd_row = CountdownRegistry.get_split("train")[0]
    sol = solve_countdown_bruteforce(list(cd_row["nums"]), int(cd_row["target"]))
    cr, ci = score_countdown(f"<think>\nTesting {sol}.\n</think>\n<answer>{sol}</answer>", list(cd_row["nums"]), int(cd_row["target"]))
    assert ci["correct"] == 1.0, f"Countdown oracle failed: {cr} {ci}"
    print(f"[OK] Countdown-3to4: nums={cd_row['nums']} target={cd_row['target']} sol={sol} reward={cr:.2f}", flush=True)

    # 5. Reasoning-Gym
    for rt in RG_TASKS:
        rds = ReasoningGymRegistry.get_dataset(rt, "train")
        rr, ri = score_reasoning_gym(f"<think>\nStep by step reasoning.\n</think>\n<answer>{rds[0]['answer']}</answer>", rt, "train", 0)
        assert ri["correct"] == 1.0, f"RG {rt} failed: {rr} {ri}"
    print(f"[OK] Reasoning-Gym ({RG_TASKS}): all 4 verified 100%!", flush=True)

    # 6. BFCL v4 Single-Turn Eval
    st_eval = load_bfcl_single_turn_eval()
    print(f"[OK] BFCL v4 Single-Turn & Irrelevance Eval loaded: {len(st_eval)} official tasks!", flush=True)
