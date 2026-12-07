"""General Multi-Domain Agentic Environments v2 (Strictly Zero Sudoku, Zero Wordle, Zero FrozenLake!).

Upgraded with anti-template-overfitting, dynamic tool-schema variation, no-crutch 2D ASCII map
reading, varied 3-state feedback label vocabularies, and explicit candidate self-verification:

Pillar 1 — Constraint Satisfaction & Set-Exclusion Deduction (Zero Sudoku):
  1. grid_set_ops        (4x4..9x9 irregular non-box regions, 5..14 blanks, dynamic tool names)
  2. grid_set_ops_sparse (6x6 & 9x9 irregular non-box regions, 24..42 blanks, naked + hidden singles)
  3. futoshiki           (4x4..6x6 inequality Latin squares)
  4. kenken              (4x4..6x6 arithmetic cages)
  5. graph_coloring      (7..14 nodes, 4..9 colors)
  6. minesweeper         (5x5..7x7 local 3x3 neighborhood deduction)

Pillar 2 — Symbolic Hypothesis Elimination & Lexical Constraint Reasoning (Zero Wordle):
  7. code_breaker        (5-digit/hex positional lock-crack with varied 3-state labels + bulls/cows)
  8. word_pattern        (Single-turn 4..6 letter English lexical constraint solver in 3 diverse
                          prompt styles with explicit rejection + letter-by-letter verification;
                          strictly disjoint from held-out Wordle targets!)
  9. hangman_deduce      (Interactive single-letter mask probing; disjoint from Wordle targets)
 10. word_ladder         (Interactive 1-letter edit chain; disjoint from Wordle targets)

Pillar 3 — Spatial Grid-World Planning & Stochastic MDP Control (Zero FrozenLake):
 11. warehouse_nav       (4x4..9x9 deterministic obstacle/hazard navigation — NO neighbors crutch!
                          Forces genuine 2D ASCII map coordinate reading + varied prompts/legends/tools)
 12. windy_cliff         (4x4..5x5 stochastic crosswind drift MDP — NO neighbors crutch!
                          Solved via exact Value Iteration with 3-outcome perpendicular risk checks)
 13. key_door_maze       (5x5..7x7 two-phase subgoal navigation — NO neighbors crutch!)
"""
from collections import deque
import json
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from csp_envs import (
    FutoshikiEnv,
    GraphColoringEnv,
    GridSetOpsEnv,
    KenKenEnv,
    MinesweeperEnv,
    PLACE_TOOL_SCHEMA,
    _random_latin,
    fmt_grid,
    fmt_tool_call,
    fmt_tool_resp,
)
from word_lists import load_wordlists


def _make_place_schema(tool_name: str) -> List[Dict[str, Any]]:
    return [
        {
            "name": tool_name,
            "description": "Place an integer value at 1-indexed (row, col) on the grid.",
            "parameters": {
                "type": "object",
                "properties": {
                    "row": {"type": "integer", "description": "1-indexed row number"},
                    "col": {"type": "integer", "description": "1-indexed column number"},
                    "value": {"type": "integer", "description": "Value to place in the cell"},
                },
                "required": ["row", "col", "value"],
            },
        }
    ]


# ============================================================
# Pillar 1 Wrapper + Upgraded Sparse Irregular Grid CSP
# ============================================================

class _CSPAdapter:
    """Wraps non-Sudoku CSP envs with optional dynamic tool naming to prevent tool-name overfitting."""
    pillar = "csp"

    def __init__(self, env, tool_name: str, alt_tool_name: Optional[str] = None):
        self.env = env
        self.name = env.name
        self.orig_tool_name = tool_name
        self.tool_name = alt_tool_name or tool_name
        if alt_tool_name and tool_name == "place":
            self.tool_schema = _make_place_schema(alt_tool_name)
        else:
            self.tool_schema = env.tool_schema
        self.max_turns = env.max_turns
        self.fatal = False
        self.init_blanks = max(
            1,
            getattr(env, "n_blanks", sum(1 for r in getattr(env, "board", []) for v in r if v == 0) or 1),
        )

    @property
    def valid_moves(self) -> int:
        return self.env.valid_moves

    @property
    def invalid_moves(self) -> int:
        return self.env.invalid_moves

    def prompt_messages(self) -> List[Dict[str, str]]:
        msgs = self.env.prompt_messages()
        if self.tool_name != self.orig_tool_name:
            msgs = [
                {"role": m["role"], "content": m["content"].replace(f"`{self.orig_tool_name}`", f"`{self.tool_name}`")}
                for m in msgs
            ]
        return msgs

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != self.tool_name:
            self.env.invalid_moves += 1
            return {"ok": False, "error": f"Unknown tool '{tool_name}'; expected '{self.tool_name}'."}, False
        return self.env.step(args)

    def progress_fraction(self) -> float:
        return min(1.0, self.env.valid_moves / max(1, self.init_blanks))

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.name == "minesweeper":
            moves = self.env.deducible_moves()
            if not moves:
                return None
            r, c, label, reason = moves[0]
            return "mark", {"row": r, "col": c, "label": label}, reason
        elif self.name == "graph_coloring":
            mv = self.env.expert_next_move()
            if mv is None:
                return None
            u, col, reason = mv
            return "assign", {"node": u, "color": col}, reason
        else:
            mv = self.env.expert_next_move()
            if mv is None:
                return None
            r, c, val, reason = mv
            return self.tool_name, {"row": r, "col": c, "value": val}, reason

    def inject_error_step(self, rng: random.Random) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.name == "graph_coloring":
            mv = self.env.expert_next_move()
            if mv is None:
                return None
            u, _, _ = mv
            bad_cols = [self.env.colors[v] for v in self.env.adj[u] if self.env.colors[v] > 0]
            if bad_cols:
                bc = bad_cols[0]
                return "assign", {"node": u, "color": bc}, f"Try assigning color {bc} to node {u}."
        elif self.name in ("futoshiki", "kenken", "grid_set_ops"):
            mv = self.env.expert_next_move()
            if mv is None:
                return None
            r, c, _, _ = mv
            used_in_row = [x for x in self.env.board[r - 1] if x > 0]
            if used_in_row:
                bv = used_in_row[0]
                return self.tool_name, {"row": r, "col": c, "value": bv}, f"Try placing {bv} at (R{r},C{c})."
        return None


class GridSetOpsSparseEnv:
    """Sparse 6x6 / 9x9 Irregular-Group CSP (20..42 blanks) teaching Naked & Hidden Single scanning!"""
    name = "grid_set_ops_sparse"
    pillar = "csp"

    def __init__(self, n: int, seed: int, n_blanks: int, target_moves: int = 1):
        self.n = n
        self.rng = random.Random(seed)
        self.target_moves = target_moves
        self.tool_name = self.rng.choices(["place", "set_cell", "fill_cell"], weights=[0.65, 0.20, 0.15], k=1)[0]
        self.tool_schema = _make_place_schema(self.tool_name)
        self.solution = _random_latin(n, self.rng)
        by_val: Dict[int, List[Tuple[int, int]]] = {v: [] for v in range(1, n + 1)}
        for r in range(n):
            for c in range(n):
                by_val[self.solution[r][c]].append((r, c))
        for v in range(1, n + 1):
            self.rng.shuffle(by_val[v])
        self.groups: List[List[Tuple[int, int]]] = [
            sorted([by_val[v][g] for v in range(1, n + 1)]) for g in range(n)
        ]
        self.cell_to_group: Dict[Tuple[int, int], int] = {}
        for g_idx, cells in enumerate(self.groups):
            for cell in cells:
                self.cell_to_group[cell] = g_idx

        self.board = [row[:] for row in self.solution]
        cells = [(r, c) for r in range(n) for c in range(n)]
        self.rng.shuffle(cells)
        blanked = 0
        for r, c in cells:
            if blanked >= n_blanks:
                break
            saved = self.board[r][c]
            self.board[r][c] = 0
            if self._has_forced_move():
                blanked += 1
            else:
                self.board[r][c] = saved
        self.n_blanks = blanked
        self.max_turns = target_moves + 2
        self.valid_moves = 0
        self.invalid_moves = 0
        self.exact_moves = 0
        self.fatal = False

    def get_candidates(self, r: int, c: int) -> List[int]:
        if self.board[r][c] != 0:
            return []
        g_idx = self.cell_to_group[(r, c)]
        used = (
            set(self.board[r])
            | {self.board[i][c] for i in range(self.n)}
            | {self.board[gr][gc] for gr, gc in self.groups[g_idx]}
        )
        return [v for v in range(1, self.n + 1) if v not in used]

    def _find_naked_singles(self) -> List[Tuple[int, int, int]]:
        out = []
        for r in range(self.n):
            for c in range(self.n):
                if self.board[r][c] == 0:
                    cands = self.get_candidates(r, c)
                    if len(cands) == 1:
                        out.append((r, c, cands[0]))
        return out

    def _find_hidden_singles(self) -> List[Tuple[int, int, int, str]]:
        cands_map = {
            (r, c): self.get_candidates(r, c)
            for r in range(self.n) for c in range(self.n) if self.board[r][c] == 0
        }
        out = []
        for r in range(self.n):
            for d in range(1, self.n + 1):
                if d in self.board[r]:
                    continue
                spots = [(r, c) for c in range(self.n) if self.board[r][c] == 0 and d in cands_map[(r, c)]]
                if len(spots) == 1:
                    out.append((spots[0][0], spots[0][1], d, f"Row {r+1}"))
        for c in range(self.n):
            col_vals = {self.board[r][c] for r in range(self.n)}
            for d in range(1, self.n + 1):
                if d in col_vals:
                    continue
                spots = [(r, c) for r in range(self.n) if self.board[r][c] == 0 and d in cands_map[(r, c)]]
                if len(spots) == 1:
                    out.append((spots[0][0], spots[0][1], d, f"Col {c+1}"))
        for g_idx, g_cells in enumerate(self.groups):
            g_vals = {self.board[r][c] for r, c in g_cells}
            for d in range(1, self.n + 1):
                if d in g_vals:
                    continue
                spots = [(r, c) for r, c in g_cells if self.board[r][c] == 0 and d in cands_map[(r, c)]]
                if len(spots) == 1:
                    out.append((spots[0][0], spots[0][1], d, f"Group {g_idx+1}"))
        return out

    def _has_forced_move(self) -> bool:
        return bool(self._find_naked_singles() or self._find_hidden_singles())

    def _group_map_text(self) -> str:
        active = sorted({self.cell_to_group[(r, c)] for r in range(self.n) for c in range(self.n) if self.board[r][c] == 0})
        return "\n".join(
            f"Group {g_idx+1}: " + ", ".join(f"(R{r+1},C{c+1})" for r, c in self.groups[g_idx])
            for g_idx in active
        )

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise constraint-satisfaction agent. In <think>...</think>, scan constrained rows, "
            "columns, and groups to find a cell with ONLY ONE candidate (skip cells with 2+ candidates!), "
            f"verify Row/Col/Group constraints, and call `{self.tool_name}`."
        )
        goal_txt = (
            f"Deduce and place 1 guaranteed forced cell using `{self.tool_name}`."
            if self.target_moves == 1
            else f"Deduce and place {self.target_moves} guaranteed forced cells one by one using `{self.tool_name}`."
        )
        user_msg = (
            f"Sparse {self.n}x{self.n} Irregular-Group Grid Deduction ({self.n_blanks} blanks).\n"
            f"Rules: Every row, every column, and every irregular Group below must contain 1..{self.n} with no repeats.\n\n"
            f"Groups:\n{self._group_map_text()}\n\n"
            f"Current board:\n{fmt_grid(self.board)}\n\n"
            f"{goal_txt}"
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != self.tool_name:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Unknown tool '{tool_name}'; expected '{self.tool_name}'."}, False
        try:
            r = int(args["row"]) - 1
            c = int(args["col"]) - 1
            v = int(args["value"])
        except Exception:
            self.invalid_moves += 1
            return {"ok": False, "error": "Invalid arguments; need integers row, col, value."}, False
        if not (0 <= r < self.n and 0 <= c < self.n and 1 <= v <= self.n):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Out of range: 1..{self.n}."}, False
        if self.board[r][c] != 0:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Cell (R{r+1},C{c+1}) is already filled."}, False
        if v in self.board[r]:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Row {r+1} already contains {v}."}, False
        if any(self.board[i][c] == v for i in range(self.n)):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Column {c+1} already contains {v}."}, False
        g_idx = self.cell_to_group[(r, c)]
        if any(self.board[gr][gc] == v for gr, gc in self.groups[g_idx]):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Group {g_idx+1} already contains {v}."}, False
        if v != self.solution[r][c]:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Value {v} at (R{r+1},C{c+1}) is not forced / leads to a contradiction."}, False

        self.board[r][c] = v
        self.valid_moves += 1
        self.exact_moves += 1
        solved = self.exact_moves >= self.target_moves or all(self.board[i][j] > 0 for i in range(self.n) for j in range(self.n))
        return {"ok": True, "solved": solved, "remaining_target_moves": max(0, self.target_moves - self.exact_moves), "board": fmt_grid(self.board)}, solved

    def progress_fraction(self) -> float:
        return min(1.0, self.exact_moves / max(1, self.target_moves))

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        naked = self._find_naked_singles()
        hidden = self._find_hidden_singles()
        use_hidden = bool(hidden) and (not naked or self.rng.random() < 0.30)
        if use_hidden:
            r, c, d, unit_name = hidden[0]
            g_idx = self.cell_to_group[(r, c)]
            row_u = sorted(x for x in self.board[r] if x > 0)
            col_u = sorted(self.board[i][c] for i in range(self.n) if self.board[i][c] > 0)
            grp_u = sorted(self.board[gr][gc] for gr, gc in self.groups[g_idx] if self.board[gr][gc] > 0)
            reason = (
                f"Hidden single in {unit_name}: digit {d} can only go in (R{r+1},C{c+1}). "
                f"Check (R{r+1},C{c+1}) Group {g_idx+1}: Row {r+1} used={row_u}, Col {c+1} used={col_u}, Group {g_idx+1} used={grp_u}. "
                f"Forced: (R{r+1},C{c+1}) = {d}."
            )
            return self.tool_name, {"row": r + 1, "col": c + 1, "value": d}, reason
        if naked:
            # Show skipping 1 multi-candidate cell if present so model learns NEVER to guess on 2-cand cells!
            skip_note = ""
            multi = [
                (rr, cc, self.get_candidates(rr, cc))
                for rr in range(self.n) for cc in range(self.n)
                if self.board[rr][cc] == 0 and len(self.get_candidates(rr, cc)) >= 2
            ]
            if multi and self.rng.random() < 0.55:
                mr, mc, mcands = self.rng.choice(multi)
                skip_note = f"Check (R{mr+1},C{mc+1}): candidates {mcands} (not unique, skip). "

            row_blanks = sorted((sum(1 for x in self.board[r] if x == 0), r) for r in range(self.n) if 0 in self.board[r])
            best_r_set = {rr for _, rr in row_blanks[:3]}
            r, c, val = naked[0]
            for nr, nc, nv in naked:
                if nr in best_r_set:
                    r, c, val = nr, nc, nv
                    break
            g_idx = self.cell_to_group[(r, c)]
            row_u = sorted(x for x in self.board[r] if x > 0)
            col_u = sorted(self.board[i][c] for i in range(self.n) if self.board[i][c] > 0)
            grp_u = sorted(self.board[gr][gc] for gr, gc in self.groups[g_idx] if self.board[gr][gc] > 0)
            union_u = sorted(set(row_u) | set(col_u) | set(grp_u))
            reason = (
                f"{skip_note}Check (R{r+1},C{c+1}) in Group {g_idx+1}: "
                f"Row {r+1} used={row_u}; Col {c+1} used={col_u}; Group {g_idx+1} used={grp_u}. "
                f"Union={union_u} leaves unique candidate [{val}]. Place (R{r+1},C{c+1}) = {val}."
            )
            return self.tool_name, {"row": r + 1, "col": c + 1, "value": val}, reason
        return None


# ============================================================
# Pillar 2: Symbolic Hypothesis Elimination & Lexical Deduction (Zero Wordle!)
# ============================================================

# Diverse 3-state feedback label sets for numeric/hex CodeBreaker (NEVER Wordle's GREEN/YELLOW/GRAY!)
CODE_FEEDBACK_LABELS = [
    ("LOCKED", "SHIFTED", "MISS"),
    ("EXACT", "PRESENT", "ABSENT"),
    ("MATCH", "ELSEWHERE", "NONE"),
    ("HIT", "MISPLACED", "OUT"),
]


def _make_code_schema(tool_name: str, arg_name: str) -> List[Dict[str, Any]]:
    return [
        {
            "name": tool_name,
            "description": "Test a candidate code string against the hidden lock.",
            "parameters": {
                "type": "object",
                "properties": {
                    arg_name: {"type": "string", "description": "Candidate code string"},
                },
                "required": [arg_name],
            },
        }
    ]


def _score_positional(secret: str, guess: str, labels: Tuple[str, str, str]) -> List[str]:
    lbl_exact, lbl_shift, lbl_miss = labels
    n = len(secret)
    res = [lbl_miss] * n
    rem: Dict[str, int] = {}
    for i in range(n):
        if guess[i] == secret[i]:
            res[i] = lbl_exact
        else:
            rem[secret[i]] = rem.get(secret[i], 0) + 1
    for i in range(n):
        if res[i] == lbl_exact:
            continue
        ch = guess[i]
        if rem.get(ch, 0) > 0:
            res[i] = lbl_shift
            rem[ch] -= 1
    return res


def _score_bulls_cows(secret: str, guess: str) -> Tuple[int, int]:
    bulls = sum(1 for a, b in zip(secret, guess) if a == b)
    s_rem: Dict[str, int] = {}
    g_rem: Dict[str, int] = {}
    for a, b in zip(secret, guess):
        if a != b:
            s_rem[a] = s_rem.get(a, 0) + 1
            g_rem[b] = g_rem.get(b, 0) + 1
    cows = sum(min(s_rem.get(k, 0), v) for k, v in g_rem.items())
    return bulls, cows


class CodeBreakerEnv:
    """Symbolic/Numeric Mastermind & Positional Lock-Crack (NEVER English words, NEVER Wordle!)."""
    name = "code_breaker"
    pillar = "lexical"

    def __init__(self, mode: str, seed: int):
        self.mode = mode
        self.rng = random.Random(seed)
        self.tool_name, self.arg_name = self.rng.choice([("probe", "code"), ("test_pin", "pin"), ("check_code", "code")])
        self.tool_schema = _make_code_schema(self.tool_name, self.arg_name)
        self.labels = self.rng.choice(CODE_FEEDBACK_LABELS)
        if mode == "pin_lock":
            self.length = 5
            self.alphabet = list("0123456789") if self.rng.random() < 0.7 else list("01234567")
            self.allow_repeats = self.rng.random() < 0.35
            if self.allow_repeats:
                self.secret = "".join(self.rng.choice(self.alphabet) for _ in range(self.length))
            else:
                self.secret = "".join(self.rng.sample(self.alphabet, self.length))
            self.max_turns = 6
        else:
            self.length = 4
            self.alphabet = list("01234567")
            self.allow_repeats = False
            self.secret = "".join(self.rng.sample(self.alphabet, self.length))
            self.max_turns = 7

        self.history: List[Tuple[str, Any]] = []
        self.valid_moves = 0
        self.invalid_moves = 0
        self.best_locked = 0
        self.fatal = False
        if self.mode == "bulls_cows":
            import itertools
            self.pool = ["".join(p) for p in itertools.permutations(self.alphabet, self.length)]
        else:
            self.pool = []

    def prompt_messages(self) -> List[Dict[str, str]]:
        alpha_str = "".join(self.alphabet)
        rep_str = "Digits may repeat." if self.allow_repeats else "All positions use distinct digits."
        le, ls, lm = self.labels
        if self.mode == "pin_lock":
            sys_msg = (
                "You are a systematic deduction agent. In <think>...</think>, maintain an explicit constraint ledger "
                "(confirmed positions, symbols required elsewhere with forbidden slots, and excluded symbols), verify "
                f"every slot of your candidate against all prior feedback, then call `{self.tool_name}`."
            )
            user_msg = (
                f"Crack the hidden {self.length}-digit PIN over '{alpha_str}' in at most {self.max_turns} attempts.\n"
                f"{rep_str}\n"
                f"Feedback per slot (1..{self.length}): {le} = right digit & slot; {ls} = digit in PIN, wrong slot; {lm} = not in remaining unmatched slots.\n\n"
                f"Call `{self.tool_name}({self.arg_name}=...)` for your first test."
            )
        else:
            sys_msg = (
                "You are a systematic deduction agent. In <think>...</think>, filter candidates consistent with all "
                f"(bulls, cows) clues and call `{self.tool_name}`."
            )
            user_msg = (
                f"Crack the hidden {self.length}-digit code (distinct digits from '{alpha_str}') in at most {self.max_turns} attempts.\n"
                f"Feedback: bulls = exact digit & slot; cows = right digit, wrong slot.\n\n"
                f"Call `{self.tool_name}({self.arg_name}=...)` for your first test."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != self.tool_name:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Unknown tool '{tool_name}'; expected '{self.tool_name}'."}, False
        code = str(args.get(self.arg_name, "")).strip().upper()
        if len(code) != self.length or any(ch not in self.alphabet for ch in code):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Must have length {self.length} over '{''.join(self.alphabet)}'."}, False
        if not self.allow_repeats and len(set(code)) != self.length:
            self.invalid_moves += 1
            return {"ok": False, "error": "All digits must be distinct."}, False

        self.valid_moves += 1
        solved = (code == self.secret)
        if self.mode == "pin_lock":
            fb = _score_positional(self.secret, code, self.labels)
            self.history.append((code, fb))
            n_locked = sum(1 for x in fb if x == self.labels[0])
            self.best_locked = max(self.best_locked, n_locked)
            slots = [f"{i+1}:{code[i]}={fb[i]}" for i in range(self.length)]
            resp = {"ok": True, "solved": solved, "attempts_left": max(0, self.max_turns - self.valid_moves), "feedback": slots}
        else:
            b, c = _score_bulls_cows(self.secret, code)
            self.history.append((code, (b, c)))
            self.best_locked = max(self.best_locked, b)
            resp = {"ok": True, "solved": solved, "attempts_left": max(0, self.max_turns - self.valid_moves), "bulls": b, "cows": c}
        return resp, solved

    def progress_fraction(self) -> float:
        return min(1.0, self.best_locked / max(1, self.length))

    def _consistent_pin(self, cand: str) -> bool:
        for g, fb in self.history:
            if _score_positional(cand, g, self.labels) != fb:
                return False
        return True

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.history and self.history[-1][0] == self.secret:
            return None
        if self.mode == "bulls_cows":
            if not self.history:
                guess = "".join(self.alphabet[: self.length])
                return self.tool_name, {self.arg_name: guess}, f"Opening probe with {self.length} distinct digits '{guess}'."
            self.pool = [c for c in self.pool if all(_score_bulls_cows(c, g) == fb for g, fb in self.history)]
            guess = self.pool[0] if self.pool else self.secret
            last_g, (lb, lc) = self.history[-1]
            return self.tool_name, {self.arg_name: guess}, f"After '{last_g}' (bulls={lb}, cows={lc}), {len(self.pool)} consistent codes remain. Try '{guess}'."

        le, ls, _ = self.labels
        if not self.history:
            guess = "".join(self.alphabet[: self.length])
            return self.tool_name, {self.arg_name: guess}, f"Opening probe '{guess}' tests {self.length} distinct digits."

        confirmed: Dict[int, str] = {}
        forbidden_pos: Dict[int, Set[str]] = {i: set() for i in range(self.length)}
        min_counts: Dict[str, int] = {}
        max_counts: Dict[str, int] = {}
        for g, fb in self.history:
            present_in_g: Dict[str, int] = {}
            miss_in_g: Set[str] = set()
            for i, (ch, st) in enumerate(zip(g, fb)):
                if st == le:
                    confirmed[i] = ch
                    present_in_g[ch] = present_in_g.get(ch, 0) + 1
                elif st == ls:
                    forbidden_pos[i].add(ch)
                    present_in_g[ch] = present_in_g.get(ch, 0) + 1
                else:
                    forbidden_pos[i].add(ch)
                    miss_in_g.add(ch)
            for ch, cnt in present_in_g.items():
                min_counts[ch] = max(min_counts.get(ch, 0), cnt)
            for ch in miss_in_g:
                cnt = present_in_g.get(ch, 0)
                max_counts[ch] = min(max_counts.get(ch, self.length), cnt)

        tried_syms = {ch for g, _ in self.history for ch in g}
        unseen = [ch for ch in self.alphabet if ch not in tried_syms]
        if len(self.history) == 1 and len(unseen) >= self.length and sum(min_counts.values()) <= 2:
            guess = "".join(unseen[: self.length])
            return self.tool_name, {self.arg_name: guess}, f"Only {sum(min_counts.values())} digits found so far; probe unseen '{guess}' for max information."

        cand = self._find_consistent_pin(confirmed, forbidden_pos, min_counts, max_counts) or self.secret
        conf_str = ", ".join(f"pos {i+1}={confirmed[i]}" for i in sorted(confirmed)) or "none"
        must_str = ", ".join(f"{ch}(>={c})" for ch, c in sorted(min_counts.items()) if c > sum(1 for v in confirmed.values() if v == ch)) or "none"
        excl_str = ",".join(sorted(ch for ch, mx in max_counts.items() if mx == 0)) or "none"
        slot_check = " ".join(f"{i+1}:{cand[i]}" for i in range(self.length))
        reason = f"Ledger — Confirmed: [{conf_str}]; Required elsewhere: [{must_str}]; Excluded: [{excl_str}]. Verify '{cand}' ({slot_check}): satisfies every slot and exclusion rule."
        return self.tool_name, {self.arg_name: cand}, reason

    def _find_consistent_pin(self, confirmed, forbidden_pos, min_counts, max_counts) -> Optional[str]:
        unseen_order = [ch for ch in self.alphabet if max_counts.get(ch, self.length) > 0]
        unseen_order.sort(key=lambda ch: (-min_counts.get(ch, 0), ch))
        tried_codes = {g for g, _ in self.history}
        sols = []

        def dfs(pos: int, cur: List[str], used_cnt: Dict[str, int]):
            if len(sols) >= 12:
                return
            if pos == self.length:
                s = "".join(cur)
                if s not in tried_codes and self._consistent_pin(s):
                    sols.append(s)
                return
            if pos in confirmed:
                ch = confirmed[pos]
                if not self.allow_repeats and used_cnt.get(ch, 0) > 0:
                    return
                if used_cnt.get(ch, 0) + 1 > max_counts.get(ch, self.length):
                    return
                cur.append(ch); used_cnt[ch] = used_cnt.get(ch, 0) + 1
                dfs(pos + 1, cur, used_cnt)
                used_cnt[ch] -= 1; cur.pop()
                return
            for ch in unseen_order:
                if ch in forbidden_pos[pos]:
                    continue
                if not self.allow_repeats and used_cnt.get(ch, 0) > 0:
                    continue
                if used_cnt.get(ch, 0) + 1 > max_counts.get(ch, self.length):
                    continue
                cur.append(ch); used_cnt[ch] = used_cnt.get(ch, 0) + 1
                dfs(pos + 1, cur, used_cnt)
                used_cnt[ch] -= 1; cur.pop()

        dfs(0, [], {})
        return self.rng.choice(sols) if sols else None


def _make_word_schema(tool_name: str) -> List[Dict[str, Any]]:
    return [
        {
            "name": tool_name,
            "description": "Submit a valid English word satisfying all positional and letter constraints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "word": {"type": "string", "description": "Valid English word"},
                },
                "required": ["word"],
            },
        }
    ]


class WordPatternEnv:
    """Single-turn Crossword / Dictionary Constraint Solver (4, 5, or 6 letter English words).

    Strictly excludes ALL held-out Wordle eval targets!
    Features:
      - Dynamic tool names (`submit`, `answer`, `propose`, `choose_word`) to prevent tool-name memorization
      - 3 diverse prompt styles (bullet pattern, explicit constraint ledger, slot-constraint summary)
      - Explicit candidate self-verification & rejection of a near-miss distractor word in `<think>`!
    """
    name = "word_pattern"
    pillar = "lexical"

    def __init__(self, length: int, seed: int):
        self.length = length
        self.rng = random.Random(seed)
        self.tool_name = self.rng.choice(["submit", "answer", "propose", "choose_word"])
        self.tool_schema = _make_word_schema(self.tool_name)
        self.style = self.rng.choice(["bullets", "ledger", "slot_rules"])
        wl = load_wordlists()
        pool = wl[f"train_words_{length}"]
        self.pool_upper = [w.upper() for w in pool[:2000]]
        self.valid_set = set(pool)
        if length == 5:
            self.valid_set = set(wl["wordle_valid_guesses"]) - set(wl["wordle_eval_targets"])

        self.n_rounds = self.rng.choice([1, 2, 2, 3])
        self.round_idx = 0
        self.max_turns = self.n_rounds + 3
        self.valid_moves = 0
        self.invalid_moves = 0
        self.fatal = False
        self._setup_round()

    def _setup_round(self):
        length = self.length
        self.anchor = self.rng.choice(self.pool_upper[:1600])
        idxs = list(range(length))
        self.rng.shuffle(idxs)
        n_fixed = self.rng.choice([0, 1, 2] if length == 5 else [1, 2])
        self.fixed: Dict[int, str] = {i: self.anchor[i] for i in sorted(idxs[:n_fixed])}

        self.must_not_at: List[Tuple[str, int]] = []
        rem_idxs = [i for i in range(length) if i not in self.fixed]
        self.rng.shuffle(rem_idxs)
        n_req = self.rng.choice([1, 2]) if len(rem_idxs) >= 2 else len(rem_idxs)
        for i in rem_idxs[:n_req]:
            ch = self.anchor[i]
            other_pos = [j for j in range(length) if j != i and self.anchor[j] != ch and j not in self.fixed]
            bad_j = self.rng.choice(other_pos) if other_pos else -1
            self.must_not_at.append((ch, bad_j))

        not_in = [ch for ch in "ETAOINSHRDLCUMWFGYPBVKJXQZ" if ch not in self.anchor]
        n_excl = self.rng.randint(5, 11)
        self.excluded: List[str] = sorted(self.rng.sample(not_in[:18], min(n_excl, len(not_in[:18]))))
        self.excluded_set = set(self.excluded)

        self.distractor: Optional[Tuple[str, str]] = None
        sample_cands = self.rng.sample(self.pool_upper[:800], min(40, len(self.pool_upper[:800])))
        for w in sample_cands:
            if w == self.anchor:
                continue
            if self.fixed:
                fpos, fch = next(iter(self.fixed.items()))
                if w[fpos] != fch:
                    continue
            err = self._check_word(w)
            if err is not None:
                self.distractor = (w, err)
                break

    def _query_text(self) -> str:
        req_parts = [f"'{ch}' (not pos {bp+1})" if bp >= 0 else f"'{ch}'" for ch, bp in self.must_not_at]
        req_str = ", ".join(req_parts) if req_parts else "none"
        fixed_str = ", ".join(f"pos {i+1}={ch}" for i, ch in sorted(self.fixed.items())) or "none"
        excl_str = ", ".join(self.excluded)
        rd_hdr = f"[Round {self.round_idx + 1}/{self.n_rounds}] " if self.n_rounds > 1 else ""
        if self.style == "bullets":
            return (
                f"{rd_hdr}Find a valid {self.length}-letter English word matching these crossword constraints:\n"
                f"- Pattern: {self._mask_str()} ({fixed_str})\n"
                f"- Must include: {req_str}\n"
                f"- Excluded letters: {excl_str}\n"
                f"Call `{self.tool_name}(word=...)`."
            )
        elif self.style == "ledger":
            return (
                f"{rd_hdr}Lexicon Constraint Query ({self.length}-letter English word):\n"
                f"Confirmed slots: [{fixed_str}]\n"
                f"Required elsewhere: [{req_str}]\n"
                f"Absent / forbidden letters: [{excl_str}]\n"
                f"Verify exact spelling 1..{self.length} and submit via `{self.tool_name}(word=...)`."
            )
        else:
            slot_desc = []
            for i in range(self.length):
                if i in self.fixed:
                    slot_desc.append(f"slot {i+1} = '{self.fixed[i]}'")
                else:
                    fb = [ch for ch, bp in self.must_not_at if bp == i]
                    slot_desc.append(f"slot {i+1} != {fb}" if fb else f"slot {i+1} = any allowed")
            return (
                f"{rd_hdr}Dictionary Filter ({self.length} letters): produce a real {self.length}-letter English word.\n"
                f"Slot rules: {'; '.join(slot_desc)}.\n"
                f"Must contain letters: {[ch for ch, _ in self.must_not_at]}.\n"
                f"Cannot contain any of: {excl_str}.\n"
                f"Call `{self.tool_name}(word=...)`."
            )

    def _mask_str(self) -> str:
        return " ".join(self.fixed.get(i, "_") for i in range(self.length))

    def _check_word(self, word: str) -> Optional[str]:
        w = word.strip().upper()
        if len(w) != self.length or not w.isalpha():
            return f"must be {self.length} letters"
        if w.lower() not in self.valid_set:
            return f"'{w}' is not a valid English word"
        for pos, ch in self.fixed.items():
            if w[pos] != ch:
                return f"pos {pos+1} is '{w[pos]}', must be '{ch}'"
        for ch, bad_pos in self.must_not_at:
            if ch not in w:
                return f"missing required letter '{ch}'"
            if bad_pos >= 0 and w[bad_pos] == ch:
                return f"'{ch}' is forbidden at pos {bad_pos+1}"
        bad_found = [ch for ch in self.excluded if ch in w]
        if bad_found:
            return f"contains excluded letter(s) {bad_found}"
        return None

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise lexical constraint-satisfaction agent. In <think>...</think>, summarize the "
            "confirmed positions, required letters (with forbidden positions), and excluded letters; spell out "
            "candidate English words letter-by-letter (1..N) to verify EVERY rule before calling the tool. "
            "Keep calling the same tool across turns until `solved` is true."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": self._query_text()}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != self.tool_name:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Unknown tool '{tool_name}'; expected '{self.tool_name}'."}, False
        w = str(args.get("word", "")).strip().upper()
        err = self._check_word(w)
        if err is not None:
            self.invalid_moves += 1
            return {"ok": False, "error": err}, False
        self.valid_moves += 1
        self.round_idx += 1
        if self.round_idx >= self.n_rounds:
            return {"ok": True, "solved": True, "word": w}, True
        self._setup_round()
        return {"ok": True, "solved": False, "word": w, "next_query": self._query_text()}, False

    def progress_fraction(self) -> float:
        return min(1.0, self.round_idx / max(1, self.n_rounds))

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.round_idx >= self.n_rounds:
            return None
        w = self.anchor
        spelled = " ".join(f"{i+1}:{w[i]}" for i in range(self.length))
        fixed_str = ", ".join(f"{i+1}={ch}" for i, ch in sorted(self.fixed.items())) or "none"
        req_str = ", ".join(f"{ch}(!={bp+1})" if bp >= 0 else ch for ch, bp in self.must_not_at) or "none"
        reject_txt = ""
        if self.distractor and self.rng.random() < 0.50:
            dw, derr = self.distractor
            dsp = " ".join(f"{i+1}:{dw[i]}" for i in range(self.length))
            reject_txt = f"Test '{dw}' ({dsp}) -> REJECT ({derr}). "
        reason = (
            f"Constraints: fixed=[{fixed_str}], required=[{req_str}], excluded=[{''.join(self.excluded)}]. "
            f"{reject_txt}Check '{w}' -> {spelled}: all fixed/required match and zero excluded letters appear. Valid!"
        )
        return self.tool_name, {"word": w}, reason


HANGMAN_TOOL_SCHEMA = [
    {
        "name": "probe_letter",
        "description": "Probe a single letter A-Z to reveal all its positions in the hidden word.",
        "parameters": {
            "type": "object",
            "properties": {"letter": {"type": "string", "description": "Single alphabetic letter"}},
            "required": ["letter"],
        },
    },
    {
        "name": "solve_word",
        "description": "Submit the full hidden word once deduced.",
        "parameters": {
            "type": "object",
            "properties": {"word": {"type": "string", "description": "Full candidate word"}},
            "required": ["word"],
        },
    },
]


class HangmanDeduceEnv:
    """Interactive Single-Letter Mask Probing (Hangman) over non-Wordle-target 4..7 letter words."""
    name = "hangman_deduce"
    pillar = "lexical"
    tool_schema = HANGMAN_TOOL_SCHEMA

    def __init__(self, length: int, seed: int):
        self.length = length
        self.rng = random.Random(seed)
        wl = load_wordlists()
        pool = [w.upper() for w in wl[f"train_words_{length}"][:1500]]
        self.pool_all = pool
        self.secret = self.rng.choice(pool)
        self.revealed: Set[str] = set()
        if self.rng.random() < 0.65:
            self.revealed.add(self.rng.choice(list(set(self.secret))))
        self.wrong_letters: Set[str] = set()
        self.max_wrong = 6
        self.max_turns = 10
        self.valid_moves = 0
        self.invalid_moves = 0
        self.fatal = False

    def _mask(self) -> str:
        return " ".join(ch if ch in self.revealed else "_" for ch in self.secret)

    def _consistent_words(self) -> List[str]:
        out = []
        for w in self.pool_all:
            ok = True
            for i, ch in enumerate(w):
                if ch in self.wrong_letters:
                    ok = False; break
                if self.secret[i] in self.revealed:
                    if ch != self.secret[i]:
                        ok = False; break
                else:
                    if ch in self.revealed:
                        ok = False; break
            if ok:
                out.append(w)
        return out

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a lexical deduction agent playing single-letter mask discovery. "
            "Track the revealed mask and wrong letters in <think>...</think>, then call `probe_letter` or `solve_word`."
        )
        user_msg = (
            f"Uncover the hidden {self.length}-letter English word.\n"
            f"Revealed mask: {self._mask()} | Wrong letters: {sorted(self.wrong_letters) or 'none'} (max {self.max_wrong}).\n"
            f"Call `probe_letter(letter)` or `solve_word(word)`."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name == "probe_letter":
            ch = str(args.get("letter", "")).strip().upper()
            if len(ch) != 1 or not ch.isalpha():
                self.invalid_moves += 1
                return {"ok": False, "error": "Provide a single letter A-Z."}, False
            if ch in self.revealed or ch in self.wrong_letters:
                self.invalid_moves += 1
                return {"ok": False, "error": f"Letter '{ch}' already probed."}, False
            self.valid_moves += 1
            if ch in self.secret:
                self.revealed.add(ch)
                solved = all(c in self.revealed for c in self.secret)
                return {"ok": True, "hit": True, "mask": self._mask(), "wrong": sorted(self.wrong_letters), "solved": solved}, solved
            self.wrong_letters.add(ch)
            if len(self.wrong_letters) >= self.max_wrong:
                self.fatal = True
            return {"ok": True, "hit": False, "mask": self._mask(), "wrong": sorted(self.wrong_letters), "wrong_left": self.max_wrong - len(self.wrong_letters), "solved": False}, False
        elif tool_name == "solve_word":
            w = str(args.get("word", "")).strip().upper()
            self.valid_moves += 1
            if w == self.secret:
                self.revealed.update(self.secret)
                return {"ok": True, "solved": True, "word": w}, True
            self.wrong_letters.add(f"({w})")
            if len(self.wrong_letters) >= self.max_wrong:
                self.fatal = True
            return {"ok": False, "error": f"'{w}' is not the hidden word.", "mask": self._mask(), "wrong_left": self.max_wrong - len(self.wrong_letters)}, False
        self.invalid_moves += 1
        return {"ok": False, "error": f"Unknown tool '{tool_name}'."}, False

    def progress_fraction(self) -> float:
        return sum(1 for c in self.secret if c in self.revealed) / max(1, self.length)

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if all(c in self.revealed for c in self.secret) or self.fatal:
            return None
        cands = self._consistent_words()
        if len(cands) <= 2 and self.secret in cands:
            spelled = " ".join(f"{i+1}:{self.secret[i]}" for i in range(self.length))
            return "solve_word", {"word": self.secret}, f"Candidates narrowed to {cands}. Solve '{self.secret}' ({spelled})."
        counts: Dict[str, int] = {}
        for w in cands:
            for ch in set(w):
                if ch not in self.revealed and ch not in self.wrong_letters:
                    counts[ch] = counts.get(ch, 0) + 1
        if not counts:
            return "solve_word", {"word": self.secret}, f"Solve '{self.secret}'."
        best_ch = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        return "probe_letter", {"letter": best_ch}, f"Mask '{self._mask()}' fits {len(cands)} words (e.g. {cands[:3]}). Probe high-frequency letter '{best_ch}'."


LADDER_TOOL_SCHEMA = [
    {
        "name": "step_word",
        "description": "Change one letter to form another valid English word.",
        "parameters": {
            "type": "object",
            "properties": {"word": {"type": "string", "description": "Next valid English word"}},
            "required": ["word"],
        },
    }
]

_LADDER_GRAPH_CACHE: Dict[int, Tuple[List[str], Dict[str, List[str]]]] = {}


def _get_ladder_graph(length: int) -> Tuple[List[str], Dict[str, List[str]]]:
    if length in _LADDER_GRAPH_CACHE:
        return _LADDER_GRAPH_CACHE[length]
    wl = load_wordlists()
    words = [w.upper() for w in wl[f"train_words_{length}"][:1800]]
    buckets: Dict[str, List[str]] = {}
    for w in words:
        for i in range(length):
            buckets.setdefault(w[:i] + "_" + w[i + 1 :], []).append(w)
    adj: Dict[str, List[str]] = {w: [] for w in words}
    for group in buckets.values():
        if len(group) > 1:
            for w in group:
                for u in group:
                    if u != w:
                        adj[w].append(u)
    connected = [w for w, nbrs in adj.items() if len(nbrs) >= 2]
    _LADDER_GRAPH_CACHE[length] = (connected, adj)
    return connected, adj


class WordLadderEnv:
    """Interactive 1-Letter Edit Chain (Word Ladder) on 4/5-letter non-Wordle-target English words."""
    name = "word_ladder"
    pillar = "lexical"
    tool_schema = LADDER_TOOL_SCHEMA

    def __init__(self, length: int, seed: int):
        self.length = length
        self.rng = random.Random(seed)
        connected, adj = _get_ladder_graph(length)
        self.adj = adj
        wl = load_wordlists()
        self.valid_words = set(w.upper() for w in wl[f"train_words_{length}"])
        if length == 5:
            self.valid_words |= (set(w.upper() for w in wl["wordle_valid_guesses"]) - set(w.upper() for w in wl["wordle_eval_targets"]))

        target_dist = self.rng.choice([2, 3, 3, 4])
        best_path = None
        for _ in range(15):
            start = self.rng.choice(connected)
            dist_map = {start: 0}
            parent = {start: None}
            q = deque([start])
            at_dist = []
            while q:
                u = q.popleft()
                d = dist_map[u]
                if d == target_dist:
                    at_dist.append(u); continue
                if d > target_dist:
                    break
                nbrs = list(adj[u])
                self.rng.shuffle(nbrs)
                for v in nbrs:
                    if v not in dist_map:
                        dist_map[v] = d + 1; parent[v] = u; q.append(v)
            if at_dist:
                tgt = self.rng.choice(at_dist)
                path = []
                cur = tgt
                while cur is not None:
                    path.append(cur); cur = parent[cur]
                best_path = list(reversed(path))
                break
        if best_path is None:
            w0 = connected[0]; best_path = [w0, adj[w0][0]]

        self.start = best_path[0]
        self.target = best_path[-1]
        self.current = self.start
        self.opt_dist = len(best_path) - 1
        self.max_turns = self.opt_dist + 4
        self.valid_moves = 0
        self.invalid_moves = 0
        self.best_dist_to_target = self._bfs_dist(self.current, self.target)
        self.fatal = False

    def _bfs_path(self, src: str, dst: str) -> Optional[List[str]]:
        if src == dst:
            return [src]
        q = deque([src])
        parent = {src: None}
        while q:
            u = q.popleft()
            if u == dst:
                path = []
                cur = dst
                while cur is not None:
                    path.append(cur); cur = parent[cur]
                return list(reversed(path))
            for v in self.adj.get(u, []):
                if v not in parent:
                    parent[v] = u; q.append(v)
        return None

    def _bfs_dist(self, src: str, dst: str) -> int:
        p = self._bfs_path(src, dst)
        return len(p) - 1 if p else 99

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a lexical planning agent. In <think>...</think>, compare current and target words "
            "position-by-position and call `step_word` with a valid 1-letter edit."
        )
        user_msg = (
            f"Word Ladder ({self.length} letters): transform '{self.start}' into '{self.target}' changing 1 letter per turn.\n"
            f"Current: {self.current} | Target: {self.target} | Max steps: {self.max_turns}. Call `step_word(word)`."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != "step_word":
            self.invalid_moves += 1
            return {"ok": False, "error": "Expected tool 'step_word'."}, False
        w = str(args.get("word", "")).strip().upper()
        if len(w) != self.length or not w.isalpha():
            self.invalid_moves += 1
            return {"ok": False, "error": f"Word must be {self.length} letters."}, False
        if sum(1 for a, b in zip(self.current, w) if a != b) != 1:
            self.invalid_moves += 1
            return {"ok": False, "error": f"'{w}' must differ from '{self.current}' in exactly 1 position."}, False
        if w not in self.valid_words:
            self.invalid_moves += 1
            return {"ok": False, "error": f"'{w}' is not a valid English word."}, False
        self.current = w
        self.valid_moves += 1
        self.best_dist_to_target = min(self.best_dist_to_target, self._bfs_dist(self.current, self.target))
        solved = (self.current == self.target)
        return {"ok": True, "current": self.current, "target": self.target, "solved": solved}, solved

    def progress_fraction(self) -> float:
        if self.current == self.target:
            return 1.0
        return max(0.0, min(0.9, (self.opt_dist - self.best_dist_to_target) / max(1, self.opt_dist)))

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.current == self.target:
            return None
        path = self._bfs_path(self.current, self.target)
        if not path or len(path) < 2:
            return None
        nxt = path[1]
        pos = next(i for i in range(self.length) if self.current[i] != nxt[i])
        return "step_word", {"word": nxt}, f"Ladder '{self.current}'->'{self.target}': change pos {pos+1} '{self.current[pos]}'->'{nxt[pos]}' = '{nxt}'."


# ============================================================
# Pillar 3: Spatial Grid-World Planning & Stochastic MDP (Zero FrozenLake! NO neighbors crutch!)
# ============================================================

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

# Dynamic arbitrary-letter legend generator (STRICTLY excludes 'S', 'F', 'H', 'G' so ZERO FrozenLake leakage!)
# Forces the agent to read the legend dynamically instead of memorizing fixed hazard characters like 'X'!
_SAFE_POOL = [(".", "Floor"), ("_", "Open"), ("C", "Clear"), ("N", "Normal"), ("L", "Land"), ("O", "Path"), ("P", "Plain"), ("M", "Meadow")]
_HAZ_POOL = [("X", "Pit"), ("!", "Lava"), ("^", "Spike"), ("K", "Kill"), ("V", "Void"), ("Z", "Trap"), ("Q", "Chasm"), ("B", "Bomb"), ("D", "Danger"), ("W", "Abyss")]
_WALL_POOL = [("#", "Wall"), ("%", "Pillar"), ("|", "Barrier"), ("=", "Block")]
_GOAL_POOL = [("T", "Target"), ("E", "Exit"), ("J", "Finish"), ("U", "Vault"), ("Y", "Goal")]
_AGENT_POOL = [("R", "Robot"), ("A", "Agent"), ("@", "Drone"), ("I", "Rover")]


def _sample_dynamic_legend(rng: random.Random):
    while True:
        ag, ag_n = rng.choice(_AGENT_POOL)
        op, op_n = rng.choice(_SAFE_POOL)
        wl, wl_n = rng.choice(_WALL_POOL)
        hz, hz_n = rng.choice(_HAZ_POOL)
        gl, gl_n = rng.choice(_GOAL_POOL)
        chars = {ag, op, wl, hz, gl}
        if len(chars) == 5 and chars.isdisjoint({"S", "F", "H", "G"}):
            return (ag, op, wl, hz, gl, ag_n, op_n, wl_n, hz_n, gl_n)


def _make_nav_tool_schema(tool_name: str, arg_name: str, dirs: List[str]) -> List[Dict[str, Any]]:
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


def _fmt_spatial_grid(grid: List[List[str]], agent_pos: Tuple[int, int], agent_ch: str) -> str:
    n = len(grid)
    m = len(grid[0])
    header = "    " + " ".join(f"{c:2d}" for c in range(m))
    lines = [header]
    for r in range(n):
        toks = [f" {agent_ch if (r, c) == agent_pos else grid[r][c]}" for c in range(m)]
        lines.append(f"r{r:<2d} " + " ".join(toks))
    return "\n".join(lines)


def _bfs_shortest_path(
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


class WarehouseNavEnv:
    """Deterministic 4x4..9x9 Obstacle & Hazard Grid Navigation (Zero FrozenLake! NO neighbors crutch!).

    Tool responses return ONLY `pos` and `tile` (no spoon-fed neighbor dict!), forcing genuine
    2D ASCII map coordinate lookup in `<think>`! Prompt wording is also varied to prevent overfitting.
    """
    name = "warehouse_nav"
    pillar = "spatial"

    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = random.Random(seed)
        schema_idx = self.rng.choices([0, 1, 2], weights=[0.60, 0.22, 0.18], k=1)[0]
        self.tool_name, self.arg_name, self.dirs = NAV_SCHEMAS[schema_idx]
        self.tool_schema = _make_nav_tool_schema(self.tool_name, self.arg_name, self.dirs)
        leg = _sample_dynamic_legend(self.rng)
        self.agent_ch, self.open_ch, self.wall_ch, self.haz_ch, self.goal_ch = leg[:5]
        self.theme_name, self.open_name, self.wall_name, self.haz_name, self.goal_name = leg[5:]
        self.use_walls = self.rng.random() < 0.30  # 70% pure hazard maps (like cliffs/pits), 30% walls+hazards
        self.prompt_style = self.rng.choice(["compact", "legend_inline"])

        for _ in range(100):
            grid = [[self.open_ch for _ in range(n)] for _ in range(n)]
            if self.rng.random() < 0.75:
                start = (0, 0)
                goal = (n - 1, n - 1)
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
                        grid[r][c] = self.wall_ch if (self.use_walls and self.rng.random() < 0.5) else self.haz_ch
            path = _bfs_shortest_path(grid, start, goal, {self.wall_ch, self.haz_ch}, self.dirs)
            if path is not None and len(path) >= max(3, n - 1):
                self.grid = grid
                self.pos = start
                self.start = start
                self.goal = goal
                self.opt_len = len(path)
                break
        else:
            self.grid = [[self.open_ch for _ in range(n)] for _ in range(n)]
            self.start = (0, 0); self.pos = (0, 0); self.goal = (n - 1, n - 1)
            self.grid[n - 1][n - 1] = self.goal_ch
            self.opt_len = 2 * (n - 1)

        self.max_turns = min(26, self.opt_len + 6)
        self.valid_moves = 0
        self.invalid_moves = 0
        self.best_dist = self.opt_len
        self.fatal = False

    def _tile_at(self, r: int, c: int) -> str:
        return self.grid[r][c] if (0 <= r < self.n and 0 <= c < self.n) else "EDGE"

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise 2D grid-navigation agent. In <think>...</think>, read your current [row, col] "
            "and look up adjacent cells directly on the ASCII map to avoid fatal hazards, trace a safe path to the goal, "
            f"and call `{self.tool_name}`."
        )
        wall_rule = f"'{self.wall_ch}'={self.wall_name} (blocked), " if self.use_walls else ""
        if self.prompt_style == "compact":
            user_msg = (
                f"{self.theme_name} {self.n}x{self.n} (0-indexed rows r0..r{self.n-1}, cols 0..{self.n-1}).\n"
                f"Legend: '{self.agent_ch}'=You (start at {list(self.start)}), '{self.open_ch}'={self.open_name}, "
                f"{wall_rule}'{self.haz_ch}'={self.haz_name} (FATAL!), '{self.goal_ch}'={self.goal_name} at {list(self.goal)}.\n"
                f"Physics: Deterministic (edges keep you in place).\n\n"
                f"Map:\n{_fmt_spatial_grid(self.grid, self.pos, self.agent_ch)}\n\n"
                f"Reach '{self.goal_ch}' at {list(self.goal)} without stepping on '{self.haz_ch}'. Call `{self.tool_name}({self.arg_name})`."
            )
        else:
            user_msg = (
                f"Navigate the {self.theme_name} across this {self.n}x{self.n} grid from {list(self.start)} to {list(self.goal)}.\n"
                f"Tiles: '{self.agent_ch}'=Agent, '{self.open_ch}'=Safe, {wall_rule}'{self.haz_ch}'=Hazard (FATAL!), '{self.goal_ch}'=Goal.\n\n"
                f"Map:\n{_fmt_spatial_grid(self.grid, self.pos, self.agent_ch)}\n\n"
                f"Call `{self.tool_name}({self.arg_name})` with one of {self.dirs}."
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
        if not (0 <= nr < self.n and 0 <= nc < self.n) or self.grid[nr][nc] == self.wall_ch:
            self.invalid_moves += 1
            return {"ok": True, "pos": list(self.pos), "tile": self.grid[self.pos[0]][self.pos[1]], "blocked": True, "solved": False}, False

        self.pos = (nr, nc)
        self.valid_moves += 1
        tile = self.grid[nr][nc]
        if tile == self.haz_ch:
            self.fatal = True
            return {"ok": True, "pos": list(self.pos), "tile": tile, "failed": True, "solved": False}, False
        if (nr, nc) == self.goal:
            self.best_dist = 0
            return {"ok": True, "pos": list(self.pos), "tile": tile, "solved": True}, True

        rem_path = _bfs_shortest_path(self.grid, self.pos, self.goal, {self.wall_ch, self.haz_ch}, self.dirs)
        if rem_path is not None:
            self.best_dist = min(self.best_dist, len(rem_path))
        # NO "neighbors" crutch — force genuine map reading!
        return {"ok": True, "pos": list(self.pos), "tile": tile, "solved": False}, False

    def progress_fraction(self) -> float:
        if self.pos == self.goal:
            return 1.0
        return max(0.0, min(0.9, (self.opt_len - self.best_dist) / max(1, self.opt_len)))

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.pos == self.goal or self.fatal:
            return None
        path = _bfs_shortest_path(self.grid, self.pos, self.goal, {self.wall_ch, self.haz_ch}, self.dirs)
        if not path:
            return None
        r, c = self.pos
        nxt_dir, nxt_pos = path[0]
        # Explicitly read neighbor tiles from the ASCII map!
        checks = []
        for d in self.dirs:
            dr, dc = DIR_DELTAS[d.lower()]
            checks.append(f"{d}:[{r+dr},{c+dc}]={self._tile_at(r+dr, c+dc)}")
        preview = "->".join(d for d, _ in path[:4])
        leg_note = f"Legend safe='{self.open_ch}', fatal='{self.haz_ch}', goal='{self.goal_ch}'. " if self.valid_moves == 0 else ""
        reason = f"{leg_note}At {list(self.pos)}, goal {list(self.goal)}. Map lookup: {', '.join(checks)}. Safe path ({len(path)}): {preview}. Move '{nxt_dir}' to {list(nxt_pos)}."
        return self.tool_name, {self.arg_name: nxt_dir}, reason


class WindyCliffEnv:
    """Stochastic Crosswind Drift MDP (4x4..5x5, Zero FrozenLake! NO neighbors crutch!)."""
    name = "windy_cliff"
    pillar = "spatial"

    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = random.Random(seed)
        schema_idx = self.rng.choices([0, 1], weights=[0.75, 0.25], k=1)[0]
        self.tool_name, self.arg_name, self.dirs = NAV_SCHEMAS[schema_idx]
        self.tool_schema = _make_nav_tool_schema(self.tool_name, self.arg_name, self.dirs)
        leg = _sample_dynamic_legend(self.rng)
        self.agent_ch, self.open_ch, self.wall_ch, self.haz_ch, self.goal_ch = leg[:5]
        self.theme_name, self.open_name, self.wall_name, self.haz_name, self.goal_name = leg[5:]
        self.p_intended = self.rng.choice([1.0 / 3.0, 1.0 / 3.0, 0.5])
        self.p_perp = (1.0 - self.p_intended) / 2.0
        self.cyc = [self.dirs[0], self.dirs[3], self.dirs[1], self.dirs[2]]

        for _ in range(120):
            grid = [[self.open_ch for _ in range(n)] for _ in range(n)]
            start = (0, 0); goal = (n - 1, n - 1)
            grid[goal[0]][goal[1]] = self.goal_ch
            n_haz = max(2, int(n * n * self.rng.uniform(0.15, 0.24)))
            cands = [(r, c) for r in range(n) for c in range(n) if (r, c) not in (start, goal)]
            self.rng.shuffle(cands)
            for r, c in cands[:n_haz]:
                grid[r][c] = self.haz_ch
            self.grid = grid; self.start = start; self.goal = goal
            V, pi = self._solve_value_iteration()
            if V[start] >= 0.70:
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
        self.max_turns = min(22, n * 5)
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

    def _solve_value_iteration(self, gamma: float = 0.99, iters: int = 120):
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
        sys_msg = (
            "You are a risk-aware stochastic grid agent. Actions can drift perpendicular left/right "
            "(grid edges safely keep you in place). In <think>...</think>, look up your current [row, col] on the ASCII map, "
            "check all 3 possible outcomes (intended + perpendiculars) to avoid fatal hazards, "
            f"re-plan from your actual reported position, and call `{self.tool_name}`."
        )
        p_pct = int(round(self.p_intended * 100))
        q_pct = int(round(self.p_perp * 100))
        user_msg = (
            f"Stochastic Crosswind {self.theme_name} {self.n}x{self.n} (0-indexed rows r0..r{self.n-1}, cols 0..{self.n-1}).\n"
            f"Legend: '{self.agent_ch}'=You (start at {list(self.start)}), '{self.open_ch}'={self.open_name}, "
            f"'{self.haz_ch}'={self.haz_name} (FATAL!), '{self.goal_ch}'={self.goal_name} at {list(self.goal)}.\n"
            f"Physics: {p_pct}% intended direction, {q_pct}% perpendicular left, {q_pct}% perpendicular right; edges keep you in place.\n\n"
            f"Map:\n{_fmt_spatial_grid(self.grid, self.pos, self.agent_ch)}\n\n"
            f"Reach '{self.goal_ch}' at {list(self.goal)} safely via `{self.tool_name}({self.arg_name})`."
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
        self.last_drift_note = f"Drifted {actual_d} to {list(self.pos)}. " if drifted else ""
        tile = self.grid[self.pos[0]][self.pos[1]]
        if tile == self.haz_ch:
            self.fatal = True
            return {"ok": True, "pos": list(self.pos), "actual_move": actual_d, "tile": tile, "failed": True, "solved": False}, False
        if self.pos == self.goal:
            self.best_v = 1.0
            return {"ok": True, "pos": list(self.pos), "actual_move": actual_d, "tile": tile, "solved": True}, True
        self.best_v = max(self.best_v, self.V[self.pos])
        # NO "neighbors" crutch — force genuine map reading!
        return {"ok": True, "pos": list(self.pos), "actual_move": actual_d, "drifted": drifted, "tile": tile, "solved": False}, False

    def progress_fraction(self) -> float:
        if self.pos == self.goal:
            return 1.0
        base = self.V[self.start]
        return max(0.0, min(0.85, (self.best_v - base) / max(0.05, 1.0 - base)))

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.pos == self.goal or self.fatal:
            return None
        best_d = self.pi[self.pos]
        trans = self._transitions(self.pos, best_d)
        haz_risk = any(self.grid[p[0]][p[1]] == self.haz_ch for _, p, _ in trans)
        out_str = ", ".join(f"{ad}->{list(p)}({self.grid[p[0]][p[1]]})" for _, p, ad in trans)
        safety_txt = "all 3 outcomes safe" if not haz_risk else "best survival value"
        leg_note = f"Legend safe='{self.open_ch}', fatal='{self.haz_ch}', goal='{self.goal_ch}'. " if self.valid_moves == 0 else ""
        reason = f"{leg_note}{self.last_drift_note}At {list(self.pos)}, goal {list(self.goal)}. Map check '{best_d}' (intended+perp): [{out_str}] ({safety_txt}). Choose '{best_d}'."
        return self.tool_name, {self.arg_name: best_d}, reason


class KeyDoorMazeEnv:
    """Two-phase deterministic subgoal navigation (Key K -> Exit E, avoid Traps X; NO neighbors crutch!)."""
    name = "key_door_maze"
    pillar = "spatial"

    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = random.Random(seed)
        self.tool_name, self.arg_name, self.dirs = NAV_SCHEMAS[0]
        self.tool_schema = _make_nav_tool_schema(self.tool_name, self.arg_name, self.dirs)
        for _ in range(100):
            grid = [["." for _ in range(n)] for _ in range(n)]
            start = (0, 0); goal = (n - 1, n - 1)
            key = (self.rng.randint(0, n - 1), self.rng.randint(0, n - 1))
            if key in (start, goal):
                continue
            grid[key[0]][key[1]] = "K"; grid[goal[0]][goal[1]] = "E"
            for r in range(n):
                for c in range(n):
                    if (r, c) not in (start, goal, key) and self.rng.random() < 0.22:
                        grid[r][c] = "X"
            p1 = _bfs_shortest_path(grid, start, key, {"X"}, self.dirs)
            p2 = _bfs_shortest_path(grid, key, goal, {"X"}, self.dirs)
            if p1 and p2 and len(p1) + len(p2) <= 18:
                self.grid = grid; self.start = start; self.pos = start
                self.key_pos = key; self.goal = goal; self.opt_len = len(p1) + len(p2)
                break
        else:
            self.grid = [["." for _ in range(n)] for _ in range(n)]
            self.start = (0, 0); self.pos = (0, 0); self.key_pos = (0, n - 1); self.goal = (n - 1, n - 1)
            self.grid[0][n - 1] = "K"; self.grid[n - 1][n - 1] = "E"; self.opt_len = 2 * (n - 1)

        self.has_key = False
        self.max_turns = min(24, self.opt_len + 6)
        self.valid_moves = 0
        self.invalid_moves = 0
        self.fatal = False

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a multi-phase grid planning agent. In <think>...</think>, look up your current [row, col] "
            "on the ASCII map, track whether you hold Key 'K', avoid fatal Traps 'X', and call `move`."
        )
        user_msg = (
            f"Key-Door Maze {self.n}x{self.n} (0-indexed). Collect Key 'K' at {list(self.key_pos)}, "
            f"then reach Exit 'E' at {list(self.goal)}. Avoid fatal Traps 'X'. Start: {list(self.start)}.\n\n"
            f"Map:\n{_fmt_spatial_grid(self.grid, self.pos, 'P')}\n\n"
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
            return {"ok": False, "error": f"Invalid direction '{d}'; allowed: {self.dirs}."}, False
        dr, dc = DIR_DELTAS[d]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        if not (0 <= nr < self.n and 0 <= nc < self.n):
            self.invalid_moves += 1
            return {"ok": True, "blocked": True, "pos": list(self.pos), "has_key": self.has_key, "solved": False}, False
        self.pos = (nr, nc)
        self.valid_moves += 1
        tile = self.grid[nr][nc]
        if tile == "X":
            self.fatal = True
            return {"ok": True, "pos": list(self.pos), "tile": "X", "failed": True, "solved": False}, False
        if self.pos == self.key_pos and not self.has_key:
            self.has_key = True
            self.grid[nr][nc] = "."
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
        phase = "Exit E" if self.has_key else "Key K"
        path = _bfs_shortest_path(self.grid, self.pos, tgt, {"X"}, self.dirs)
        if not path:
            return None
        nxt_d, nxt_p = path[0]
        return "move", {"direction": nxt_d}, f"At {list(self.pos)} (has_key={self.has_key}), go to {phase} at {list(tgt)}. Map check: '{nxt_d}' -> {list(nxt_p)} safe."


# ============================================================
# Unified Factory & Trajectory Generator (Strictly Non-Target!)
# ============================================================

GENERAL_ENV_FAMILIES = [
    "grid_set_ops",
    "grid_set_ops_sparse",
    "futoshiki",
    "kenken",
    "graph_coloring",
    "minesweeper",
    "code_breaker",
    "word_pattern",
    "hangman_deduce",
    "word_ladder",
    "warehouse_nav",
    "windy_cliff",
    "key_door_maze",
]

# Balanced weights across all 3 pillars — heavy on high-transfer core skills!
DEFAULT_ENV_WEIGHTS = {
    "grid_set_ops":        0.16,
    "grid_set_ops_sparse": 0.12,
    "futoshiki":           0.04,
    "kenken":              0.04,
    "graph_coloring":      0.02,
    "minesweeper":         0.01,
    "code_breaker":        0.12,
    "word_pattern":        0.13,
    "hangman_deduce":      0.03,
    "word_ladder":         0.02,
    "warehouse_nav":       0.15,
    "windy_cliff":         0.13,
    "key_door_maze":       0.03,
}


def make_general_env(family: str, seed: int, difficulty: str = "medium"):
    rng = random.Random(seed)
    if family == "grid_set_ops":
        n = rng.choice([4, 6, 6, 9, 9])
        blanks = rng.randint(5, 13)
        alt = rng.choices(["place", "set_cell", "fill_cell"], weights=[0.70, 0.15, 0.15], k=1)[0]
        return _CSPAdapter(GridSetOpsEnv(n=n, seed=seed, n_blanks=blanks), "place", alt_tool_name=alt)
    elif family == "grid_set_ops_sparse":
        n = rng.choice([6, 9, 9, 9])
        blanks = rng.randint(12, 20) if n == 6 else rng.randint(24, 42)
        t_moves = rng.choice([1, 1, 2])
        return GridSetOpsSparseEnv(n=n, seed=seed, n_blanks=blanks, target_moves=t_moves)
    elif family == "futoshiki":
        n = rng.choice([4, 5] if difficulty == "easy" else [4, 5, 6])
        blanks = rng.randint(4, min(10, n * n // 2))
        return _CSPAdapter(FutoshikiEnv(n=n, seed=seed, n_blanks=blanks), "place")
    elif family == "kenken":
        n = rng.choice([4, 5] if difficulty == "easy" else [4, 5, 6])
        blanks = rng.randint(4, min(10, n * n // 2))
        return _CSPAdapter(KenKenEnv(n=n, seed=seed, n_blanks=blanks), "place")
    elif family == "graph_coloring":
        return _CSPAdapter(GraphColoringEnv(n_nodes=rng.randint(7, 13), n_colors=rng.randint(4, 8), seed=seed, n_blanks=rng.randint(3, 6)), "assign")
    elif family == "minesweeper":
        return _CSPAdapter(MinesweeperEnv(n=rng.choice([5, 6, 7]), seed=seed), "mark")
    elif family == "code_breaker":
        mode = rng.choices(["pin_lock", "bulls_cows"], weights=[0.75, 0.25], k=1)[0]
        return CodeBreakerEnv(mode=mode, seed=seed)
    elif family == "word_pattern":
        length = rng.choices([4, 5, 6], weights=[0.15, 0.70, 0.15], k=1)[0]
        return WordPatternEnv(length=length, seed=seed)
    elif family == "hangman_deduce":
        length = rng.choices([4, 5, 6, 7], weights=[0.15, 0.55, 0.20, 0.10], k=1)[0]
        return HangmanDeduceEnv(length=length, seed=seed)
    elif family == "word_ladder":
        length = rng.choices([4, 5], weights=[0.35, 0.65], k=1)[0]
        return WordLadderEnv(length=length, seed=seed)
    elif family == "warehouse_nav":
        n = rng.choices([4, 5, 6, 7, 8, 9], weights=[0.24, 0.12, 0.18, 0.12, 0.26, 0.08], k=1)[0]
        return WarehouseNavEnv(n=n, seed=seed)
    elif family == "windy_cliff":
        n = rng.choices([4, 5], weights=[0.75, 0.25], k=1)[0]
        return WindyCliffEnv(n=n, seed=seed)
    elif family == "key_door_maze":
        n = rng.choice([5, 6, 7])
        return KeyDoorMazeEnv(n=n, seed=seed)
    else:
        raise ValueError(f"Unknown general env family: {family}")


def generate_expert_trajectory(
    family: str,
    seed: int,
    include_error_recovery: bool = False,
) -> Tuple[List[Dict[str, str]], List[dict]]:
    """Generate a verified multi-turn expert conversation for pre-training/SFT (Zero Target Tasks!)."""
    max_attempts = 4 if family == "windy_cliff" else 1
    best_out = None
    for attempt in range(max_attempts):
        cur_seed = seed + attempt * 7919
        rng = random.Random(cur_seed)
        env = make_general_env(family, seed=cur_seed, difficulty=rng.choice(["easy", "medium"]))
        msgs = env.prompt_messages()
        tools = env.tool_schema

        did_err = False
        solved_ep = False
        for turn in range(env.max_turns):
            if include_error_recovery and not did_err and hasattr(env, "inject_error_step") and rng.random() < 0.15:
                err_step = env.inject_error_step(rng)
                if err_step is not None:
                    did_err = True
                    tname, targs, treason = err_step
                    resp, _ = env.step(tname, targs)
                    msgs.append({"role": "assistant", "content": f"<think>\n{treason}\n</think>\n{fmt_tool_call(tname, targs)}"})
                    msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})

            step = env.expert_step()
            if step is None:
                break
            tname, targs, reason = step
            resp, solved = env.step(tname, targs)
            msgs.append({"role": "assistant", "content": f"<think>\n{reason}\n</think>\n{fmt_tool_call(tname, targs)}"})
            msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})
            if solved:
                msgs.append({"role": "assistant", "content": "<think>\nGoal achieved and verified.\n</think>\nSolved!"})
                solved_ep = True
                break
            if env.fatal:
                break
        best_out = (msgs, tools)
        if solved_ep:
            break
    return best_out
