"""Strictly Non-FrozenLake Spatial Grid-World & Stochastic MDP Environments.

Zero FrozenLake leakage:
  - Strictly excludes {S, F, H, G} from all dynamic ASCII map legends.
  - Strictly avoids FrozenLake terminology ('frozen', 'lake', 'ice', 'hole', 'slippery').
  - Zero spoon-fed neighbor-dict crutches in tool responses (forces genuine 2D ASCII lookup).
  - Algorithmically faithful <think> traces:
      * Restates legend symbols (safe, fatal, goal) on every turn.
      * Explicitly inspects all 4 adjacent cells with FATAL->REJECT vs SAFE filtering.
      * Verifies 2-3 step safe corridors on large (6x6..9x9) deterministic maps.
      * Evaluates ALL 4 candidate actions over their 3 stochastic outcomes (intended + perp L/R)
        in stochastic MDPs, explicitly highlighting zero-risk & wall-bounce actions.

Provides 7 distinct non-FrozenLake spatial/MDP environments:
  1. grid_nav_det        (4x4..9x9 deterministic hazard grids)
  2. corridor_detour     (6x6..9x9 U-turn / barrier detour hazard grids)
  3. stochastic_drift_mdp(4x4..6x6 stochastic crosswind/turbulence MDP via Value Iteration)
  4. windy_corridor_hard (4x4..5x5 wall-bounce / narrow-corridor stochastic MDP)
  5. grid_map_lookup     (4x4..9x9 coordinate lookup & safe-move verification micro-tasks)
  6. key_door_maze       (4x4..7x7 two-phase subgoal planning: Key -> Exit)
  7. portal_grid_nav     (5x5..7x7 hazard grid with warp pads for instant re-localization)
"""
from collections import deque
import json
import random
from typing import Any, Dict, List, Optional, Set, Tuple


DIR_DELTAS = {
    "up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1),
    "north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1),
    "n": (-1, 0), "s": (1, 0), "w": (0, -1), "e": (0, 1),
}

NAV_SCHEMAS = [
    ("move", "direction", ["up", "down", "left", "right"]),
    ("step", "dir", ["north", "south", "east", "west"]),
    ("go", "action", ["N", "S", "E", "W"]),
]

# Full role-randomized symbol alphabet (STRICTLY disjoint from {'S', 'F', 'H', 'G'}!)
# ANY character in this pool can be assigned to ANY role (agent, safe, wall, fatal, goal, start)
# so the model CANNOT memorize fixed role letters and MUST read/copy the Legend!
_BANNED_LEGEND = {"S", "F", "H", "G", "s", "f", "h", "g"}
_UPPER_POOL = [c for c in "ABCDEIJKLMNOPQRTUVWXYZ" if c not in _BANNED_LEGEND]
_LOWER_POOL = [c for c in "abcdeijklmnopqrtuvwxyz" if c not in _BANNED_LEGEND]
_SYM_POOL = [".", "_", "*", "+", "~", "^", "!", "@", "#", "%", "=", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
_FULL_CHAR_POOL = _UPPER_POOL + _UPPER_POOL + _UPPER_POOL + _LOWER_POOL + _SYM_POOL  # 70% uppercase bias, all roles possible!

_AGENT_NAMES = ["Player", "Robot", "Drone", "Rover", "Unit", "Agent", "Scout"]
_SAFE_NAMES = ["Safe ground", "Open floor", "Clear path", "Solid tile", "Safe deck", "Passable lane", "Safe surface", "Firm ground"]
_HAZ_NAMES = ["Pit", "Lava", "Trap", "Chasm", "Abyss", "Mine", "Crater", "Void", "Spike", "Hazard"]
_WALL_NAMES = ["Wall", "Pillar", "Barrier", "Block", "Rock"]
_GOAL_NAMES = ["Goal", "Target", "Exit", "Finish", "Vault", "Beacon"]


def fmt_tool_call(name: str, args: Dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"


def fmt_tool_resp(obj: Any) -> str:
    return f"<tool_response>\n{json.dumps(obj, ensure_ascii=False)}\n</tool_response>"


def _sample_legend(rng: random.Random):
    while True:
        # Sample 6 distinct chars (agent, safe, wall, fatal, goal, start_mark) from the FULL pool
        picked = []
        used = set()
        for _ in range(6):
            ch = rng.choice(_FULL_CHAR_POOL)
            if ch not in used and ch not in _BANNED_LEGEND:
                used.add(ch)
                picked.append(ch)
        if len(picked) == 6:
            ag, op, wl, hz, gl, st = picked
            # 35% of the time use 'P' for agent (still non-{S,F,H,G}) to match common grid conventions
            if rng.random() < 0.35 and "P" not in used:
                ag = "P"
            return (
                ag, op, wl, hz, gl,
                rng.choice(_AGENT_NAMES),
                rng.choice(_SAFE_NAMES),
                rng.choice(_WALL_NAMES),
                rng.choice(_HAZ_NAMES),
                rng.choice(_GOAL_NAMES),
                st,
            )


def _shuffle_resp(rng: random.Random, base: Dict[str, Any], trailing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build tool response with randomized key ordering & optional trailing booleans so 'solved' is never positionally guessed."""
    if trailing and rng.random() < 0.65:
        out = dict(base)
        for k, v in trailing.items():
            out[k] = v
        return out
    items = list(base.items()) + (list(trailing.items()) if trailing else [])
    if rng.random() < 0.50:
        rng.shuffle(items)
    return dict(items)


def _make_nav_schema(tool_name: str, arg_name: str, dirs: List[str]) -> List[Dict[str, Any]]:
    return [
        {
            "name": tool_name,
            "description": f"Move one cell on the grid in direction {dirs}.",
            "parameters": {
                "type": "object",
                "properties": {
                    arg_name: {"type": "string", "enum": dirs, "description": "Movement direction"},
                },
                "required": [arg_name],
            },
        }
    ]


def _fmt_grid(grid: List[List[str]], agent_pos: Tuple[int, int], agent_ch: str) -> str:
    n = len(grid)
    m = len(grid[0])
    header = "    " + " ".join(f"{c:2d}" for c in range(m))
    lines = [header]
    for r in range(n):
        toks = [f" {agent_ch if (r, c) == agent_pos else grid[r][c]}" for c in range(m)]
        lines.append(f"r{r:<2d} " + " ".join(toks))
    return "\n".join(lines)


def _bfs_path(
    grid: List[List[str]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    blocked: Set[str],
    dirs: List[str],
) -> Optional[List[Tuple[str, Tuple[int, int]]]]:
    n, m = len(grid), len(grid[0])
    q = deque([start])
    parent: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], str]]] = {start: None}
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            path = []
            cur = goal
            while parent[cur] is not None:
                prev, dname = parent[cur]
                path.append((dname, cur))
                cur = prev
            return list(reversed(path))
        for dname in dirs:
            dr, dc = DIR_DELTAS[dname.lower()]
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < m and grid[nr][nc] not in blocked and (nr, nc) not in parent:
                parent[(nr, nc)] = ((r, c), dname)
                q.append((nr, nc))
    return None


def _faithful_det_reason(
    grid: List[List[str]],
    pos: Tuple[int, int],
    goal: Tuple[int, int],
    dirs: List[str],
    open_ch: str,
    haz_ch: str,
    goal_ch: str,
    wall_ch: Optional[str],
    path: List[Tuple[str, Tuple[int, int]]],
    extra_note: str = "",
) -> str:
    """Build an algorithmically faithful 4-neighbor filter + verified corridor CoT."""
    n = len(grid)
    r, c = pos
    nxt_dir, nxt_pos = path[0]
    checks = []
    safe_dirs = []
    for d in dirs:
        dr, dc = DIR_DELTAS[d.lower()]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < n and 0 <= nc < n):
            checks.append(f"{d}:EDGE")
        else:
            ch = grid[nr][nc]
            if ch == haz_ch:
                checks.append(f"{d}[{nr},{nc}]={ch}(FATAL)")
            elif wall_ch and ch == wall_ch:
                checks.append(f"{d}[{nr},{nc}]={ch}(WALL)")
            elif ch == goal_ch:
                checks.append(f"{d}[{nr},{nc}]={ch}(GOAL)")
                safe_dirs.append(d)
            else:
                checks.append(f"{d}[{nr},{nc}]={ch}(ok)")
                safe_dirs.append(d)
    # Explicitly verify next 2..3 corridor coordinates on the map
    corridor = "->".join(
        f"{d}[{p[0]},{p[1]}]={grid[p[0]][p[1]]}" for d, p in path[: min(3, len(path))]
    )
    prefix = (extra_note + " ") if extra_note else ""
    return (
        f"{prefix}Pos {list(pos)}->{list(goal)} (solved=false), legend safe='{open_ch}' fatal='{haz_ch}' goal='{goal_ch}'. "
        f"Adj: {', '.join(checks)}. Safe={safe_dirs}. "
        f"Plan({len(path)}): {corridor}. Pick '{nxt_dir}' to {list(nxt_pos)} (tile='{grid[nxt_pos[0]][nxt_pos[1]]}' != '{haz_ch}')."
    )


# ============================================================
# 1. Deterministic Hazard Grid Navigation (4x4..9x9)
# ============================================================

class GridNavDetEnv:
    name = "grid_nav_det"

    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = random.Random(seed)
        schema_idx = self.rng.choices([0, 1, 2], weights=[0.75, 0.15, 0.10], k=1)[0]
        self.tool_name, self.arg_name, self.dirs = NAV_SCHEMAS[schema_idx]
        self.tool_schema = _make_nav_schema(self.tool_name, self.arg_name, self.dirs)
        leg = _sample_legend(self.rng)
        self.agent_ch, self.open_ch, self.wall_ch, self.haz_ch, self.goal_ch = leg[:5]
        self.theme_name, self.open_name, self.wall_name, self.haz_name, self.goal_name, self.start_ch = leg[5:]
        self.use_walls = self.rng.random() < 0.15  # 85% pure-hazard grids
        self.prompt_style = self.rng.choice(["compact", "start_legend", "legend_inline", "rules_list"])
        self.resp_style = self.rng.choice(["minimal", "with_actual", "with_flag"])
        self.extra_flag_key = self.rng.choice(["moved", "stepped", "active", "safe_step"])

        for _ in range(120):
            grid = [[self.open_ch for _ in range(n)] for _ in range(n)]
            if self.rng.random() < 0.80:
                start, goal = (0, 0), (n - 1, n - 1)
            else:
                start = (self.rng.randint(0, n - 1), self.rng.randint(0, n - 1))
                goal = (self.rng.randint(0, n - 1), self.rng.randint(0, n - 1))
                if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) < max(3, n - 1):
                    continue
            grid[goal[0]][goal[1]] = self.goal_ch
            density = self.rng.uniform(0.18, 0.28)
            for r in range(n):
                for c in range(n):
                    if (r, c) in (start, goal):
                        continue
                    if self.rng.random() < density:
                        grid[r][c] = self.wall_ch if (self.use_walls and self.rng.random() < 0.45) else self.haz_ch
            blocked = {self.haz_ch, self.wall_ch} if self.use_walls else {self.haz_ch}
            path = _bfs_path(grid, start, goal, blocked, self.dirs)
            if path is not None and len(path) >= max(3, n - 1):
                self.grid = grid
                self.start = start
                self.pos = start
                self.goal = goal
                self.opt_len = len(path)
                break
        else:
            self.grid = [[self.open_ch for _ in range(n)] for _ in range(n)]
            self.start = (0, 0); self.pos = (0, 0); self.goal = (n - 1, n - 1)
            self.grid[n - 1][n - 1] = self.goal_ch
            self.opt_len = 2 * (n - 1)

        self.blocked = {self.haz_ch, self.wall_ch} if self.use_walls else {self.haz_ch}
        self.max_turns = min(28, self.opt_len + 6)
        self.valid_moves = 0
        self.invalid_moves = 0
        self.best_dist = self.opt_len
        self.fatal = False

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_templates = [
            (
                "You are a precise 2D grid-navigation agent. In <think>...</think>, read the legend symbols "
                "(safe, fatal, goal) from the prompt, track your current [row, col], check adjacent tiles on the map "
                f"to avoid fatal tiles, trace a safe path to the goal, and call `{self.tool_name}`."
            ),
            (
                "You are a deterministic grid solver. On every turn in <think>...</think>, copy the exact safe/fatal/goal "
                "characters from the Legend, inspect all 4 neighbors on the ASCII map to reject fatal cells, "
                f"plan a safe multi-step corridor, and call `{self.tool_name}` until `solved` is true."
            ),
            (
                "Navigate the grid map carefully. Inside <think>...</think>, verify the legend characters, "
                "check all 4 adjacent coordinates against the map to avoid fatal traps, pick a safe move toward the goal, "
                f"and emit `{self.tool_name}`."
            ),
        ]
        sys_msg = self.rng.choice(sys_templates)
        wall_rule = f"'{self.wall_ch}'={self.wall_name} (blocked), " if self.use_walls else ""
        if self.prompt_style == "compact":
            user_msg = (
                f"{self.theme_name} Grid {self.n}x{self.n} (0-indexed rows r0..r{self.n-1}, cols 0..{self.n-1}).\n"
                f"Legend: '{self.agent_ch}'=Start/You at {list(self.start)}, '{self.open_ch}'={self.open_name}, "
                f"{wall_rule}'{self.haz_ch}'={self.haz_name} (FATAL!), '{self.goal_ch}'={self.goal_name} at {list(self.goal)}.\n"
                f"Physics: Deterministic (moving into an outer edge keeps you in place).\n\n"
                f"Map:\n{_fmt_grid(self.grid, self.pos, self.agent_ch)}\n\n"
                f"Reach '{self.goal_ch}' at {list(self.goal)} without stepping on '{self.haz_ch}'. Call `{self.tool_name}({self.arg_name})`."
            )
        elif self.prompt_style == "start_legend":
            user_msg = (
                f"{self.theme_name} {self.n}x{self.n} (0-indexed rows r0..r{self.n-1}, cols 0..{self.n-1}).\n"
                f"Legend: '{self.agent_ch}'={self.theme_name} (Start '{self.start_ch}' at {list(self.start)}), "
                f"'{self.open_ch}'={self.open_name}, {wall_rule}'{self.haz_ch}'={self.haz_name} (FATAL!), "
                f"'{self.goal_ch}'={self.goal_name} at {list(self.goal)}.\n"
                f"Physics: Deterministic (moving into an outer edge keeps you in place).\n\n"
                f"Map:\n{_fmt_grid(self.grid, self.pos, self.agent_ch)}\n\n"
                f"Reach {self.goal_name} '{self.goal_ch}' at {list(self.goal)} without entering any {self.haz_name} '{self.haz_ch}'. Call `{self.tool_name}({self.arg_name})`."
            )
        elif self.prompt_style == "legend_inline":
            user_msg = (
                f"Navigate this {self.n}x{self.n} {self.theme_name} map from {list(self.start)} to {list(self.goal)}.\n"
                f"Tiles: '{self.agent_ch}'=You, '{self.open_ch}'=Safe, {wall_rule}'{self.haz_ch}'=Fatal Hazard, '{self.goal_ch}'=Goal.\n"
                f"Deterministic movement; outer boundary edges keep you in place.\n\n"
                f"Map:\n{_fmt_grid(self.grid, self.pos, self.agent_ch)}\n\n"
                f"Call `{self.tool_name}({self.arg_name})` with one of {self.dirs}."
            )
        else:
            user_msg = (
                f"Solve this {self.n}x{self.n} deterministic grid navigation task.\n"
                f"Rules:\n"
                f"1. Start at {list(self.start)} ('{self.agent_ch}'), reach Goal '{self.goal_ch}' at {list(self.goal)}.\n"
                f"2. Safe tiles are '{self.open_ch}'. Stepping onto '{self.haz_ch}' ({self.haz_name}) ends the episode immediately.\n"
                f"3. Moving off the grid edge keeps you in your current cell.\n\n"
                f"Map (rows r0..r{self.n-1}, cols 0..{self.n-1}):\n{_fmt_grid(self.grid, self.pos, self.agent_ch)}\n\n"
                f"Take one step using `{self.tool_name}({self.arg_name})`."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != self.tool_name:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Unknown tool '{tool_name}'; expected '{self.tool_name}'."}, False
        raw_d = str(args.get(self.arg_name, "")).strip()
        match_d = next((d for d in self.dirs if d.lower() == raw_d.lower()), None)
        if match_d is None:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Invalid {self.arg_name} '{raw_d}'; allowed: {self.dirs}."}, False

        dr, dc = DIR_DELTAS[match_d.lower()]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        if not (0 <= nr < self.n and 0 <= nc < self.n) or (self.use_walls and self.grid[nr][nc] == self.wall_ch):
            self.invalid_moves += 1
            resp = _shuffle_resp(
                self.rng,
                {"ok": True, "pos": list(self.pos), "tile": self.grid[self.pos[0]][self.pos[1]], "solved": False},
                {"blocked": True},
            )
            return resp, False

        self.pos = (nr, nc)
        self.valid_moves += 1
        tile = self.grid[nr][nc]
        if tile == self.haz_ch:
            self.fatal = True
            return {"ok": True, "pos": list(self.pos), "actual_move": match_d, "tile": tile, "failed": True, "solved": False}, False
        if (nr, nc) == self.goal:
            self.best_dist = 0
            return {"ok": True, "pos": list(self.pos), "actual_move": match_d, "tile": tile, "solved": True}, True

        rem = _bfs_path(self.grid, self.pos, self.goal, self.blocked, self.dirs)
        if rem is not None:
            self.best_dist = min(self.best_dist, len(rem))
        base = {"ok": True, "pos": list(self.pos), "tile": tile, "solved": False}
        trailing = None
        if self.resp_style == "with_actual":
            trailing = {"actual_move": match_d}
        elif self.resp_style == "with_flag":
            trailing = {"actual_move": match_d, self.extra_flag_key: True}
        return _shuffle_resp(self.rng, base, trailing), False

    def progress_fraction(self) -> float:
        if self.pos == self.goal:
            return 1.0
        return max(0.0, min(0.9, (self.opt_len - self.best_dist) / max(1, self.opt_len)))

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.pos == self.goal or self.fatal:
            return None
        path = _bfs_path(self.grid, self.pos, self.goal, self.blocked, self.dirs)
        if not path:
            return None
        reason = _faithful_det_reason(
            self.grid, self.pos, self.goal, self.dirs,
            self.open_ch, self.haz_ch, self.goal_ch,
            self.wall_ch if self.use_walls else None, path,
        )
        return self.tool_name, {self.arg_name: path[0][0]}, reason


# ============================================================
# 2. Corridor Detour Hazard Grid (6x6..9x9 non-greedy detours!)
# ============================================================

class CorridorDetourEnv(GridNavDetEnv):
    """6x6..9x9 hazard grids with hazard ridges forcing genuine multi-step detours (non-greedy!)."""
    name = "corridor_detour"

    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = random.Random(seed)
        schema_idx = self.rng.choices([0, 1], weights=[0.80, 0.20], k=1)[0]
        self.tool_name, self.arg_name, self.dirs = NAV_SCHEMAS[schema_idx]
        self.tool_schema = _make_nav_schema(self.tool_name, self.arg_name, self.dirs)
        leg = _sample_legend(self.rng)
        self.agent_ch, self.open_ch, self.wall_ch, self.haz_ch, self.goal_ch = leg[:5]
        self.theme_name, self.open_name, self.wall_name, self.haz_name, self.goal_name, self.start_ch = leg[5:]
        self.use_walls = False
        self.prompt_style = self.rng.choice(["compact", "start_legend", "legend_inline", "rules_list"])
        self.resp_style = self.rng.choice(["minimal", "with_actual", "with_flag"])
        self.extra_flag_key = self.rng.choice(["moved", "stepped", "active", "safe_step"])

        for _ in range(150):
            grid = [[self.open_ch for _ in range(n)] for _ in range(n)]
            start, goal = (0, 0), (n - 1, n - 1)
            grid[goal[0]][goal[1]] = self.goal_ch
            # Build 1..2 hazard barriers with narrow gaps + scattered hazards
            for _b in range(self.rng.choice([1, 2])):
                if self.rng.random() < 0.5:
                    br = self.rng.randint(1, n - 2)
                    gap = self.rng.randint(0, n - 1)
                    for c in range(n):
                        if c != gap and (br, c) not in (start, goal) and self.rng.random() < 0.80:
                            grid[br][c] = self.haz_ch
                else:
                    bc = self.rng.randint(1, n - 2)
                    gap = self.rng.randint(0, n - 1)
                    for r in range(n):
                        if r != gap and (r, bc) not in (start, goal) and self.rng.random() < 0.80:
                            grid[r][bc] = self.haz_ch
            for r in range(n):
                for c in range(n):
                    if (r, c) not in (start, goal) and grid[r][c] == self.open_ch and self.rng.random() < 0.12:
                        grid[r][c] = self.haz_ch
            path = _bfs_path(grid, start, goal, {self.haz_ch}, self.dirs)
            # Require at least some detour beyond pure Manhattan or long 8x8 path
            if path is not None and len(path) >= 2 * (n - 1):
                self.grid = grid
                self.start = start
                self.pos = start
                self.goal = goal
                self.opt_len = len(path)
                break
        else:
            super().__init__(n, seed + 17)
            return

        self.blocked = {self.haz_ch}
        self.max_turns = min(28, self.opt_len + 6)
        self.valid_moves = 0
        self.invalid_moves = 0
        self.best_dist = self.opt_len
        self.fatal = False


# ============================================================
# 3. Stochastic Drift MDP (Compare-All-4-Actions Exact Value Iteration)
# ============================================================

class StochasticDriftMDPEnv:
    """Stochastic perpendicular-drift MDP (4x4..6x6, strictly zero FrozenLake!).

    Evaluates ALL 4 candidate actions over their 3 stochastic outcomes (intended + perp L/R)
    in <think>, explicitly identifying zero-risk moves & wall-bounces, and uses diverse
    stochastic response keys ('drifted', 'deviated', 'deflected', 'off_course') so unseen
    boolean keys never confuse the agent.
    """
    name = "stochastic_drift_mdp"

    def __init__(self, n: int, seed: int, hard_corridor: bool = False):
        self.n = n
        self.rng = random.Random(seed)
        schema_idx = self.rng.choices([0, 1], weights=[0.80, 0.20], k=1)[0]
        self.tool_name, self.arg_name, self.dirs = NAV_SCHEMAS[schema_idx]
        self.tool_schema = _make_nav_schema(self.tool_name, self.arg_name, self.dirs)
        leg = _sample_legend(self.rng)
        self.agent_ch, self.open_ch, self.wall_ch, self.haz_ch, self.goal_ch = leg[:5]
        self.theme_name, self.open_name, self.wall_name, self.haz_name, self.goal_name, self.start_ch = leg[5:]
        self.p_intended = self.rng.choice([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.5])
        self.p_perp = (1.0 - self.p_intended) / 2.0
        self.cyc = [self.dirs[0], self.dirs[3], self.dirs[1], self.dirs[2]]  # up, right, down, left
        self.drift_key = self.rng.choice(["drifted", "deviated", "deflected", "off_course", "veered", "shifted"])
        self.phys_style = self.rng.choice(["unstable_frac", "deflected_frac", "turbulent_frac", "percent", "crosswind"])
        self.prompt_style = self.rng.choice(["plain_start_legend", "plain_compact", "stoch_prefix"])

        min_v = 0.72 if not hard_corridor else 0.76
        for _ in range(180):
            grid = [[self.open_ch for _ in range(n)] for _ in range(n)]
            start, goal = (0, 0), (n - 1, n - 1)
            grid[goal[0]][goal[1]] = self.goal_ch
            haz_lo, haz_hi = (0.18, 0.28) if hard_corridor else (0.15, 0.25)
            n_haz = max(2, int(n * n * self.rng.uniform(haz_lo, haz_hi)))
            cands = [(r, c) for r in range(n) for c in range(n) if (r, c) not in (start, goal)]
            self.rng.shuffle(cands)
            for r, c in cands[:n_haz]:
                grid[r][c] = self.haz_ch
            self.grid = grid; self.start = start; self.goal = goal
            V, pi = self._solve_value_iteration()
            if V[start] >= min_v:
                if hard_corridor:
                    # Require at least one cell where optimal policy differs from naive direct move
                    has_nontrivial = any(
                        pi.get((r, c)) in (self.dirs[0], self.dirs[2])  # up or left (wall-bounce/safe detour!)
                        for r in range(n) for c in range(n)
                        if (r, c) in pi and (r, c) != goal
                    )
                    if not has_nontrivial:
                        continue
                self.V = V; self.pi = pi
                break
        else:
            self.grid = [[self.open_ch for _ in range(n)] for _ in range(n)]
            self.start = (0, 0); self.goal = (n - 1, n - 1)
            self.grid[n - 1][n - 1] = self.goal_ch
            self.grid[1][1] = self.haz_ch
            self.V, self.pi = self._solve_value_iteration()

        self.pos = self.start
        self.last_drift_note = ""
        self.max_turns = min(24, n * 6)
        self.valid_moves = 0
        self.invalid_moves = 0
        self.best_v = self.V[self.start]
        self.fatal = False

    def _transitions(self, pos: Tuple[int, int], dname: str) -> List[Tuple[float, Tuple[int, int], str]]:
        idx = self.cyc.index(dname)
        outcomes = [
            (self.p_intended, self.cyc[idx]),
            (self.p_perp, self.cyc[(idx - 1) % 4]),
            (self.p_perp, self.cyc[(idx + 1) % 4]),
        ]
        res = []
        r, c = pos
        for prob, actual_d in outcomes:
            dr, dc = DIR_DELTAS[actual_d.lower()]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < self.n and 0 <= nc < self.n):
                nr, nc = r, c
            res.append((prob, (nr, nc), actual_d))
        return res

    def _solve_value_iteration(self, gamma: float = 0.99, iters: int = 140):
        V = {(r, c): (1.0 if (r, c) == self.goal else 0.0) for r in range(self.n) for c in range(self.n)}
        pi: Dict[Tuple[int, int], str] = {}
        for _ in range(iters):
            newV = dict(V)
            for r in range(self.n):
                for c in range(self.n):
                    if (r, c) == self.goal or self.grid[r][c] == self.haz_ch:
                        continue
                    best_val = -1.0; best_d = self.dirs[0]
                    for d in self.dirs:
                        q = sum(p * gamma * V[npos] for p, npos, _ in self._transitions((r, c), d))
                        if q > best_val:
                            best_val = q; best_d = d
                    newV[(r, c)] = best_val; pi[(r, c)] = best_d
            V = newV
        return V, pi

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_templates = [
            (
                "You are a risk-aware grid navigation agent. Movement is UNSTABLE: your chosen direction happens "
                "with 1/3 chance, and perpendicular left/right deflections each happen with 1/3 chance (edges keep you in place). "
                "In <think>...</think>, copy the safe/fatal/goal legend symbols, check all 3 possible outcomes (intended + perpendiculars) "
                f"to avoid fatal hazards, re-plan from your actual reported position, and call `{self.tool_name}` until `solved` is true."
            ),
            (
                "You are a risk-aware stochastic grid agent. Actions execute with perpendicular side-drift "
                "(grid edges safely keep you in place). On every turn in <think>...</think>, restate your actual [row, col] "
                "and legend characters, evaluate ALL 4 candidate actions across their 3 outcomes (intended + perp L/R), "
                f"prefer zero-risk moves or wall-bounces, and call `{self.tool_name}` until `solved` is true."
            ),
            (
                "Navigate the uncertain grid safely. Your action may veer perpendicular left or right with equal chance "
                "(boundaries keep you in place). Inside <think>...</think>, inspect the legend, evaluate all 4 actions' 3 outcomes, "
                f"re-localize from tool `pos`, and call `{self.tool_name}`."
            ),
        ]
        sys_msg = self.rng.choice(sys_templates)
        p_pct = int(round(self.p_intended * 100)); q_pct = int(round(self.p_perp * 100))
        is_third = abs(self.p_intended - 1.0 / 3.0) < 0.01
        if self.phys_style == "unstable_frac" and is_third:
            phys = "Physics: UNSTABLE (1/3 intended, 1/3 perpendicular left, 1/3 perpendicular right; grid edges keep you in place)."
        elif self.phys_style == "deflected_frac" and is_third:
            phys = "Physics: DEFLECTED (1/3 intended, 1/3 perpendicular left, 1/3 perpendicular right; grid edges keep you in place)."
        elif self.phys_style == "turbulent_frac" and is_third:
            phys = "Physics: TURBULENT (1/3 intended, 1/3 perpendicular left, 1/3 perpendicular right; edges keep you in place)."
        elif self.phys_style == "crosswind":
            phys = f"Physics: Crosswind turbulence ({p_pct}% chosen direction, {q_pct}% side-left, {q_pct}% side-right; edges bounce you safely in place)."
        else:
            phys = f"Physics: Stochastic ({p_pct}% intended, {q_pct}% perp left, {q_pct}% perp right; edges keep you in place)."

        if self.prompt_style == "plain_start_legend":
            user_msg = (
                f"{self.theme_name} {self.n}x{self.n} (0-indexed rows r0..r{self.n-1}, cols 0..{self.n-1}).\n"
                f"Legend: '{self.agent_ch}'={self.theme_name} (Start '{self.start_ch}' at {list(self.start)}), "
                f"'{self.open_ch}'={self.open_name}, '{self.haz_ch}'={self.haz_name} (FATAL!), "
                f"'{self.goal_ch}'={self.goal_name} at {list(self.goal)}.\n"
                f"{phys}\n\n"
                f"Map:\n{_fmt_grid(self.grid, self.pos, self.agent_ch)}\n\n"
                f"Reach {self.goal_name} '{self.goal_ch}' at {list(self.goal)} without entering any {self.haz_name} '{self.haz_ch}'. Call `{self.tool_name}({self.arg_name})`."
            )
        elif self.prompt_style == "plain_compact":
            user_msg = (
                f"{self.theme_name} Grid {self.n}x{self.n} (0-indexed rows r0..r{self.n-1}, cols 0..{self.n-1}).\n"
                f"Legend: '{self.agent_ch}'=You at {list(self.start)}, '{self.open_ch}'={self.open_name}, "
                f"'{self.haz_ch}'={self.haz_name} (FATAL!), '{self.goal_ch}'={self.goal_name} at {list(self.goal)}.\n"
                f"{phys}\n\n"
                f"Map:\n{_fmt_grid(self.grid, self.pos, self.agent_ch)}\n\n"
                f"Reach '{self.goal_ch}' at {list(self.goal)} safely without landing on '{self.haz_ch}'. Call `{self.tool_name}({self.arg_name})`."
            )
        else:
            user_msg = (
                f"Stochastic {self.theme_name} Grid {self.n}x{self.n} (0-indexed rows r0..r{self.n-1}, cols 0..{self.n-1}).\n"
                f"Legend: '{self.agent_ch}'=Start/You at {list(self.start)}, '{self.open_ch}'={self.open_name}, "
                f"'{self.haz_ch}'={self.haz_name} (FATAL!), '{self.goal_ch}'={self.goal_name} at {list(self.goal)}.\n"
                f"{phys}\n\n"
                f"Map:\n{_fmt_grid(self.grid, self.pos, self.agent_ch)}\n\n"
                f"Reach '{self.goal_ch}' at {list(self.goal)} safely without landing on '{self.haz_ch}'. Call `{self.tool_name}({self.arg_name})`."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != self.tool_name:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Unknown tool '{tool_name}'; expected '{self.tool_name}'."}, False
        raw_d = str(args.get(self.arg_name, "")).strip()
        match_d = next((d for d in self.dirs if d.lower() == raw_d.lower()), None)
        if match_d is None:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Invalid {self.arg_name} '{raw_d}'; allowed: {self.dirs}."}, False

        trans = self._transitions(self.pos, match_d)
        u = self.rng.random()
        cum = 0.0
        actual_pos, actual_d = trans[0][1], trans[0][2]
        for prob, npos, ad in trans:
            cum += prob
            if u <= cum:
                actual_pos, actual_d = npos, ad
                break

        self.pos = actual_pos
        self.valid_moves += 1
        drifted = (actual_d != match_d)
        self.last_drift_note = f"Veered({actual_d})->at {list(self.pos)}." if drifted else ""
        tile = self.grid[self.pos[0]][self.pos[1]]
        if tile == self.haz_ch:
            self.fatal = True
            return {"ok": True, "pos": list(self.pos), "actual_move": actual_d, "tile": tile, "failed": True, "solved": False}, False
        if self.pos == self.goal:
            self.best_v = 1.0
            return {"ok": True, "pos": list(self.pos), "actual_move": actual_d, "tile": tile, "solved": True}, True
        self.best_v = max(self.best_v, self.V[self.pos])
        # CRITICAL: Put 'solved': False BEFORE trailing boolean drift key 65%+ of the time so agent never confuses trailing true} with solved=true!
        base = {"ok": True, "pos": list(self.pos), "tile": tile, "solved": False}
        trailing = {"actual_move": actual_d, self.drift_key: drifted}
        return _shuffle_resp(self.rng, base, trailing), False

    def progress_fraction(self) -> float:
        if self.pos == self.goal:
            return 1.0
        base = self.V[self.start]
        return max(0.0, min(0.85, (self.best_v - base) / max(0.05, 1.0 - base)))

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.pos == self.goal or self.fatal:
            return None
        best_d = self.pi[self.pos]
        # Compact faithful compare-all-4-actions 3-outcome risk table (~165 tokens max, NEVER clips 256!)
        act_evals = []
        zero_risk_acts = []
        for d in self.dirs:
            trans = self._transitions(self.pos, d)
            n_haz = sum(1 for _, p, _ in trans if self.grid[p[0]][p[1]] == self.haz_ch)
            out_s = ",".join(f"{p[0]}{p[1]}:{self.grid[p[0]][p[1]]}" for _, p, _ in trans)
            tag = "0/3OK" if n_haz == 0 else f"{n_haz}/3HAZ"
            if n_haz == 0:
                zero_risk_acts.append(d)
            act_evals.append(f"{d}({out_s})={tag}")
        prefix = (self.last_drift_note + " ") if self.last_drift_note else ""
        note = "0/3 safe" if best_d in zero_risk_acts else "max survival"
        reason = (
            f"{prefix}Pos {list(self.pos)}->{list(self.goal)} (solved=false), legend safe='{self.open_ch}' fatal='{self.haz_ch}' goal='{self.goal_ch}'. "
            f"3-outcomes: {'; '.join(act_evals)}. Safe0={zero_risk_acts}. Pick '{best_d}' ({note})."
        )
        return self.tool_name, {self.arg_name: best_d}, reason


# ============================================================
# 4. Hard Wall-Bounce Stochastic Corridor MDP
# ============================================================

class WindyCorridorHardEnv(StochasticDriftMDPEnv):
    name = "windy_corridor_hard"

    def __init__(self, n: int, seed: int):
        super().__init__(n=n, seed=seed, hard_corridor=True)


# ============================================================
# 5. Grid Map Lookup & Path-Safety Verification (1-2 turns, 4x4..9x9)
# ============================================================

class GridMapLookupEnv(GridNavDetEnv):
    """Single-turn / 2-turn safe first-move & 4-neighbor verification on arbitrary-legend 4x4..9x9 maps.

    Starts the agent at a random interior coordinate (r, c) on a large grid (often 8x8/9x9) so
    the model masters exact row/col indexing anywhere on the map (not just near [0,0]!).
    """
    name = "grid_map_lookup"

    def __init__(self, n: int, seed: int):
        super().__init__(n=n, seed=seed)
        # Re-place agent at a random reachable safe cell mid-grid (not just [0,0])!
        safe_cells = [
            (r, c) for r in range(n) for c in range(n)
            if (r, c) != self.goal and self.grid[r][c] not in self.blocked
        ]
        self.rng.shuffle(safe_cells)
        for cand in safe_cells[:25]:
            p = _bfs_path(self.grid, cand, self.goal, self.blocked, self.dirs)
            if p is not None and len(p) >= 2:
                self.start = cand
                self.pos = cand
                self.opt_len = len(p)
                self.best_dist = len(p)
                break
        self.target_steps = self.rng.choice([1, 2])
        self.max_turns = self.target_steps + 1

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        resp, solved = super().step(tool_name, args)
        if solved:
            return resp, True
        if resp.get("ok") and not self.fatal and not resp.get("blocked") and self.valid_moves >= self.target_steps:
            # Verify move stayed strictly safe & progressed or stayed reachable
            rem = _bfs_path(self.grid, self.pos, self.goal, self.blocked, self.dirs)
            if rem is not None:
                resp["solved"] = True
                return resp, True
        return resp, False


# ============================================================
# 6. Key-Door Two-Phase Maze (4x4..7x7, dynamic legends!)
# ============================================================

class KeyDoorMazeEnv:
    name = "key_door_maze"

    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = random.Random(seed)
        self.tool_name, self.arg_name, self.dirs = NAV_SCHEMAS[0]
        self.tool_schema = _make_nav_schema(self.tool_name, self.arg_name, self.dirs)
        leg = _sample_legend(self.rng)
        self.agent_ch, self.open_ch, _, self.haz_ch, self.goal_ch = leg[:5]
        self.key_ch = "K" if "K" not in {self.agent_ch, self.open_ch, self.haz_ch, self.goal_ch} else "9"
        for _ in range(100):
            grid = [[self.open_ch for _ in range(n)] for _ in range(n)]
            start, goal = (0, 0), (n - 1, n - 1)
            key = (self.rng.randint(0, n - 1), self.rng.randint(0, n - 1))
            if key in (start, goal):
                continue
            grid[key[0]][key[1]] = self.key_ch
            grid[goal[0]][goal[1]] = self.goal_ch
            for r in range(n):
                for c in range(n):
                    if (r, c) not in (start, goal, key) and self.rng.random() < 0.22:
                        grid[r][c] = self.haz_ch
            p1 = _bfs_path(grid, start, key, {self.haz_ch}, self.dirs)
            p2 = _bfs_path(grid, key, goal, {self.haz_ch}, self.dirs)
            if p1 and p2 and len(p1) + len(p2) <= 20:
                self.grid = grid; self.start = start; self.pos = start
                self.key_pos = key; self.goal = goal; self.opt_len = len(p1) + len(p2)
                break
        else:
            self.grid = [[self.open_ch for _ in range(n)] for _ in range(n)]
            self.start = (0, 0); self.pos = (0, 0); self.key_pos = (0, n - 1); self.goal = (n - 1, n - 1)
            self.grid[0][n - 1] = self.key_ch; self.grid[n - 1][n - 1] = self.goal_ch
            self.opt_len = 2 * (n - 1)
        self.has_key = False
        self.max_turns = min(24, self.opt_len + 6)
        self.valid_moves = 0
        self.invalid_moves = 0
        self.fatal = False

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a multi-phase 2D grid planning agent. On every turn in <think>...</think>, "
            "restate your [row, col], whether you hold the key, and the fatal legend symbol, "
            "check all 4 neighbors to reject fatal tiles, trace a safe path, and call `move`."
        )
        user_msg = (
            f"Key-Vault Grid {self.n}x{self.n} (0-indexed rows r0..r{self.n-1}, cols 0..{self.n-1}).\n"
            f"Legend: '{self.agent_ch}'=You at {list(self.start)}, '{self.open_ch}'=Safe, "
            f"'{self.haz_ch}'=Fatal Trap, '{self.key_ch}'=Key at {list(self.key_pos)}, '{self.goal_ch}'=Exit at {list(self.goal)}.\n"
            f"First collect '{self.key_ch}', then reach '{self.goal_ch}' without stepping on '{self.haz_ch}'.\n\n"
            f"Map:\n{_fmt_grid(self.grid, self.pos, self.agent_ch)}\n\n"
            f"Call `move(direction)`."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != "move":
            self.invalid_moves += 1
            return {"ok": False, "error": "Expected tool 'move'."}, False
        d = str(args.get("direction", "")).strip().lower()
        if d not in self.dirs:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Invalid direction '{d}'."}, False
        dr, dc = DIR_DELTAS[d]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        if not (0 <= nr < self.n and 0 <= nc < self.n):
            self.invalid_moves += 1
            return {"ok": True, "blocked": True, "pos": list(self.pos), "has_key": self.has_key, "solved": False}, False
        self.pos = (nr, nc)
        self.valid_moves += 1
        tile = self.grid[nr][nc]
        if tile == self.haz_ch:
            self.fatal = True
            return {"ok": True, "pos": list(self.pos), "tile": tile, "failed": True, "solved": False}, False
        if self.pos == self.key_pos and not self.has_key:
            self.has_key = True
            self.grid[nr][nc] = self.open_ch
        solved = (self.pos == self.goal and self.has_key)
        return {"ok": True, "pos": list(self.pos), "has_key": self.has_key, "tile": tile, "solved": solved}, solved

    def progress_fraction(self) -> float:
        if self.pos == self.goal and self.has_key:
            return 1.0
        return 0.5 if self.has_key else 0.0

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if (self.pos == self.goal and self.has_key) or self.fatal:
            return None
        tgt = self.goal if self.has_key else self.key_pos
        path = _bfs_path(self.grid, self.pos, tgt, {self.haz_ch}, self.dirs)
        if not path:
            return None
        note = f"has_key={self.has_key}, target={'Exit' if self.has_key else 'Key'}."
        reason = _faithful_det_reason(
            self.grid, self.pos, tgt, self.dirs,
            self.open_ch, self.haz_ch, self.goal_ch if self.has_key else self.key_ch,
            None, path, extra_note=note,
        )
        return "move", {"direction": path[0][0]}, reason


# ============================================================
# 7. Portal / Warp Pad Grid Navigation (Instant Re-Localization!)
# ============================================================

class PortalGridNavEnv(GridNavDetEnv):
    """5x5..7x7 hazard grid with a one-way warp pad that relocates the agent to a new [r, c].

    Teaches instant re-planning from the tool-reported [row, col] coordinate after an
    unexpected jump (directly reinforcing post-slip re-localization!).
    """
    name = "portal_grid_nav"

    def __init__(self, n: int, seed: int):
        super().__init__(n=n, seed=seed)
        self.use_walls = False
        self.blocked = {self.haz_ch}
        # Pick a warp tile along an early step and a safe landing coordinate
        path = _bfs_path(self.grid, self.start, self.goal, {self.haz_ch}, self.dirs)
        self.warp_src: Optional[Tuple[int, int]] = None
        self.warp_dst: Optional[Tuple[int, int]] = None
        self.warped = False
        if path and len(path) >= 4:
            self.warp_src = path[1][1]
            cands = [
                (r, c) for r in range(n) for c in range(n)
                if (r, c) not in (self.start, self.goal, self.warp_src) and self.grid[r][c] == self.open_ch
            ]
            self.rng.shuffle(cands)
            for dst in cands[:15]:
                if _bfs_path(self.grid, dst, self.goal, {self.haz_ch}, self.dirs) is not None:
                    self.warp_dst = dst
                    break

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        resp, solved = super().step(tool_name, args)
        if resp.get("ok") and not solved and not self.fatal and not self.warped and self.warp_src and self.warp_dst:
            if self.pos == self.warp_src:
                self.warped = True
                self.pos = self.warp_dst
                resp["pos"] = list(self.pos)
                resp["relocated"] = True
                resp["tile"] = self.grid[self.pos[0]][self.pos[1]]
        return resp, solved


# ============================================================
# Unified Factory & Trajectory Generator (Strictly Zero FrozenLake!)
# ============================================================

SPATIAL_ENV_FAMILIES = [
    "grid_nav_det",
    "corridor_detour",
    "stochastic_drift_mdp",
    "windy_corridor_hard",
    "grid_map_lookup",
    "key_door_maze",
    "portal_grid_nav",
]


def make_spatial_env(family: str, seed: int, difficulty: str = "medium"):
    rng = random.Random(seed)
    if family == "grid_nav_det":
        n = rng.choice([4, 4, 5, 6, 7, 8, 8, 9]) if difficulty == "medium" else rng.choice([4, 5, 6, 8])
        return GridNavDetEnv(n=n, seed=seed)
    elif family == "corridor_detour":
        n = rng.choice([6, 7, 8, 8, 9])
        return CorridorDetourEnv(n=n, seed=seed)
    elif family == "stochastic_drift_mdp":
        n = rng.choice([4, 4, 4, 5, 5, 6])
        return StochasticDriftMDPEnv(n=n, seed=seed)
    elif family == "windy_corridor_hard":
        n = rng.choice([4, 4, 5])
        return WindyCorridorHardEnv(n=n, seed=seed)
    elif family == "grid_map_lookup":
        n = rng.choice([4, 6, 8, 8, 9])
        return GridMapLookupEnv(n=n, seed=seed)
    elif family == "key_door_maze":
        n = rng.choice([4, 5, 6, 7])
        return KeyDoorMazeEnv(n=n, seed=seed)
    elif family == "portal_grid_nav":
        n = rng.choice([5, 6, 7])
        return PortalGridNavEnv(n=n, seed=seed)
    else:
        raise ValueError(f"Unknown spatial family: {family}")


def generate_spatial_trajectory(
    family: str,
    seed: int,
    include_error_recovery: bool = False,
) -> Tuple[List[Dict[str, str]], List[dict]]:
    rng = random.Random(seed)
    env = make_spatial_env(family, seed=seed, difficulty=rng.choice(["easy", "medium"]))
    msgs = env.prompt_messages()
    tools = env.tool_schema

    did_err = False
    for _ in range(env.max_turns):
        mv = env.expert_step()
        if mv is None:
            break
        tname, targs, reason = mv
        # Optional non-fatal boundary bounce recovery turn so agent handles blocked moves cleanly
        if include_error_recovery and not did_err and rng.random() < 0.12 and family == "grid_nav_det":
            r, c = env.pos
            for bd in env.dirs:
                dr, dc = DIR_DELTAS[bd.lower()]
                if not (0 <= r + dr < env.n and 0 <= c + dc < env.n):
                    did_err = True
                    resp, _ = env.step(tname, {env.arg_name: bd})
                    msgs.append({"role": "assistant", "content": f"<think>\nTest edge direction '{bd}' from {list(env.pos)}.\n</think>\n{fmt_tool_call(tname, {env.arg_name: bd})}"})
                    msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})
                    reason = "Edge bounce kept us in place; re-checking 4 neighbors. " + reason
                    break

        resp, solved = env.step(tname, targs)
        msgs.append({"role": "assistant", "content": f"<think>\n{reason}\n</think>\n{fmt_tool_call(tname, targs)}"})
        msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})
        if solved:
            msgs.append({"role": "assistant", "content": "<think>\nGoal reached and verified (solved=true).\n</think>\nGoal reached!"})
            break
        if getattr(env, "fatal", False):
            break
    return msgs, tools
