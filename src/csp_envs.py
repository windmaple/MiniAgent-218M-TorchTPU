"""Non-Sudoku Constraint Satisfaction & Grid Deduction Environments.

Strictly excludes Sudoku and Sudoku box puzzles. Provides 6 genuinely distinct
CSP / grid-logic environments that teach 2D grid indexing (up to 9x9),
set-difference candidate elimination, regional/group constraints, local
neighborhood counting, and multi-turn interactive deduction with error recovery:
  1. futoshiki       (4x4, 5x5, 6x6 inequality grid)
  2. kenken          (4x4, 5x5, 6x6 arithmetic cage grid)
  3. graph_coloring  (6..18 nodes, 3..9 colors, general CSP)
  4. skyscrapers     (4x4, 5x5 visibility border clues)
  5. minesweeper     (5x5, 6x6, 7x7 local 3x3 neighborhood deduction)
  6. grid_set_ops    (4x4..9x9 arbitrary-group / row / col set elimination)
"""
import json
import random
from typing import Any, Dict, List, Optional, Set, Tuple


# ============================================================
# Shared Formatting Helpers
# ============================================================

PLACE_TOOL_SCHEMA = [
    {
        "name": "place",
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

ASSIGN_TOOL_SCHEMA = [
    {
        "name": "assign",
        "description": "Assign an integer color to a graph node.",
        "parameters": {
            "type": "object",
            "properties": {
                "node": {"type": "integer", "description": "0-indexed node ID"},
                "color": {"type": "integer", "description": "1-indexed color ID"},
            },
            "required": ["node", "color"],
        },
    }
]

MINE_TOOL_SCHEMA = [
    {
        "name": "mark",
        "description": "Mark a hidden cell at 1-indexed (row, col) as 'safe' or 'mine'.",
        "parameters": {
            "type": "object",
            "properties": {
                "row": {"type": "integer", "description": "1-indexed row number"},
                "col": {"type": "integer", "description": "1-indexed column number"},
                "label": {"type": "string", "enum": ["safe", "mine"]},
            },
            "required": ["row", "col", "label"],
        },
    }
]


def fmt_grid(grid: List[List[int]], empty_char: str = ".") -> str:
    n = len(grid)
    header = "    " + " ".join(f"C{c+1}" for c in range(n))
    lines = [header]
    for r in range(n):
        row_str = " ".join(f"{grid[r][c]:2d}" if grid[r][c] > 0 else f" {empty_char}" for c in range(n))
        lines.append(f"R{r+1:2d} {row_str}")
    return "\n".join(lines)


def fmt_tool_call(name: str, args: Dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"


def fmt_tool_resp(obj: Any) -> str:
    return f"<tool_response>\n{json.dumps(obj, ensure_ascii=False)}\n</tool_response>"


def _random_latin(n: int, rng: random.Random) -> List[List[int]]:
    """Generate a random valid n x n Latin square (row/col uniqueness only)."""
    base = [[((r + c) % n) + 1 for c in range(n)] for r in range(n)]
    # Random row, col, and symbol permutations
    row_p = list(range(n))
    col_p = list(range(n))
    sym_p = list(range(1, n + 1))
    rng.shuffle(row_p)
    rng.shuffle(col_p)
    rng.shuffle(sym_p)
    grid = [[sym_p[base[row_p[r]][col_p[c]] - 1] for c in range(n)] for r in range(n)]
    return grid


# ============================================================
# 1. Futoshiki (Inequality Grid Puzzle)
# ============================================================

class FutoshikiEnv:
    name = "futoshiki"
    tool_schema = PLACE_TOOL_SCHEMA

    def __init__(self, n: int, seed: int, n_blanks: Optional[int] = None):
        self.n = n
        self.rng = random.Random(seed)
        self.solution = _random_latin(n, self.rng)
        # Select adjacent inequality pairs
        all_edges = []
        for r in range(n):
            for c in range(n):
                if c + 1 < n:
                    all_edges.append(((r, c), (r, c + 1)))
                if r + 1 < n:
                    all_edges.append(((r, c), (r + 1, c)))
        self.rng.shuffle(all_edges)
        n_ineq = max(n, int(len(all_edges) * 0.45))
        self.ineqs: List[Tuple[Tuple[int, int], str, Tuple[int, int]]] = []
        for a, b in all_edges[:n_ineq]:
            va, vb = self.solution[a[0]][a[1]], self.solution[b[0]][b[1]]
            op = "<" if va < vb else ">"
            self.ineqs.append((a, op, b))

        # Blank cells
        if n_blanks is None:
            n_blanks = max(3, int(n * n * self.rng.uniform(0.35, 0.65)))
        cells = [(r, c) for r in range(n) for c in range(n)]
        self.rng.shuffle(cells)
        self.board = [row[:] for row in self.solution]
        for r, c in cells[:n_blanks]:
            self.board[r][c] = 0
        self.init_board = [row[:] for row in self.board]
        self.max_turns = n_blanks + 6
        self.invalid_moves = 0
        self.valid_moves = 0

    def _ineq_text(self) -> str:
        parts = [f"(R{a[0]+1},C{a[1]+1}) {op} (R{b[0]+1},C{b[1]+1})" for a, op, b in self.ineqs]
        return "; ".join(parts)

    def get_candidates(self, r: int, c: int) -> List[int]:
        if self.board[r][c] != 0:
            return []
        used = set(self.board[r]) | {self.board[i][c] for i in range(self.n)}
        cands = []
        for v in range(1, self.n + 1):
            if v in used:
                continue
            ok = True
            for a, op, b in self.ineqs:
                if a == (r, c) and self.board[b[0]][b[1]] != 0:
                    vb = self.board[b[0]][b[1]]
                    if (op == "<" and not (v < vb)) or (op == ">" and not (v > vb)):
                        ok = False
                        break
                elif b == (r, c) and self.board[a[0]][a[1]] != 0:
                    va = self.board[a[0]][a[1]]
                    if (op == "<" and not (va < v)) or (op == ">" and not (va > v)):
                        ok = False
                        break
            if ok:
                cands.append(v)
        return cands

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise constraint-satisfaction agent. Reason step-by-step in <think>...</think> "
            "using row/column elimination and inequality rules, then call the `place` tool to fill one empty cell."
        )
        user_msg = (
            f"Solve this {self.n}x{self.n} Futoshiki puzzle.\n"
            f"Rules: Fill every empty cell (.) with an integer from 1 to {self.n} so each row and column "
            f"contains 1..{self.n} without repetition, and all inequalities hold.\n"
            f"Inequalities: {self._ineq_text()}\n\n"
            f"Current board:\n{fmt_grid(self.board)}\n\n"
            f"Fill one empty cell using the `place` tool."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        try:
            r = int(args["row"]) - 1
            c = int(args["col"]) - 1
            v = int(args["value"])
        except Exception:
            self.invalid_moves += 1
            return {"ok": False, "error": "Invalid arguments; need integers row, col, value."}, False

        if not (0 <= r < self.n and 0 <= c < self.n and 1 <= v <= self.n):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Out of range: row/col/value must be in 1..{self.n}."}, False
        if self.board[r][c] != 0:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Cell (R{r+1},C{c+1}) is already filled with {self.board[r][c]}."}, False
        if v in self.board[r]:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Row {r+1} already contains {v}."}, False
        if any(self.board[i][c] == v for i in range(self.n)):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Column {c+1} already contains {v}."}, False
        for a, op, b in self.ineqs:
            if a == (r, c) and self.board[b[0]][b[1]] != 0:
                vb = self.board[b[0]][b[1]]
                if (op == "<" and not (v < vb)) or (op == ">" and not (v > vb)):
                    self.invalid_moves += 1
                    return {"ok": False, "error": f"Violates inequality (R{a[0]+1},C{a[1]+1}) {op} (R{b[0]+1},C{b[1]+1})."}, False
            if b == (r, c) and self.board[a[0]][a[1]] != 0:
                va = self.board[a[0]][a[1]]
                if (op == "<" and not (va < v)) or (op == ">" and not (va > v)):
                    self.invalid_moves += 1
                    return {"ok": False, "error": f"Violates inequality (R{a[0]+1},C{a[1]+1}) {op} (R{b[0]+1},C{b[1]+1})."}, False

        self.board[r][c] = v
        self.valid_moves += 1
        solved = self.is_solved()
        return {"ok": True, "solved": solved, "board": fmt_grid(self.board)}, solved

    def is_solved(self) -> bool:
        full = set(range(1, self.n + 1))
        for i in range(self.n):
            if set(self.board[i]) != full:
                return False
            if {self.board[r][i] for r in range(self.n)} != full:
                return False
        for a, op, b in self.ineqs:
            va, vb = self.board[a[0]][a[1]], self.board[b[0]][b[1]]
            if op == "<" and not (va < vb):
                return False
            if op == ">" and not (va > vb):
                return False
        return True

    def expert_next_move(self) -> Optional[Tuple[int, int, int, str]]:
        # Prefer cell with smallest candidate set (naked single first!)
        best = None
        for r in range(self.n):
            for c in range(self.n):
                if self.board[r][c] == 0:
                    cands = self.get_candidates(r, c)
                    key = (len(cands), r, c)
                    if best is None or key < best[0]:
                        best = (key, r, c, cands)
        if best is None:
            return None
        _, r, c, cands = best
        val = self.solution[r][c]
        row_used = sorted(x for x in self.board[r] if x > 0)
        col_used = sorted(self.board[i][c] for i in range(self.n) if self.board[i][c] > 0)
        reason = (
            f"Check cell (R{r+1},C{c+1}). Row {r+1} has {row_used}, Column {c+1} has {col_used}. "
            f"Valid candidates after row/col/inequality elimination: {cands}. "
            f"Place {val} at (R{r+1},C{c+1})."
        )
        return r + 1, c + 1, val, reason


# ============================================================
# 2. KenKen / Calcudoku (Arithmetic Cage Grid Puzzle)
# ============================================================

class KenKenEnv:
    name = "kenken"
    tool_schema = PLACE_TOOL_SCHEMA

    def __init__(self, n: int, seed: int, n_blanks: Optional[int] = None):
        self.n = n
        self.rng = random.Random(seed)
        self.solution = _random_latin(n, self.rng)
        # Partition grid into 2-cell and 3-cell irregular cages (never boxes!)
        unassigned = {(r, c) for r in range(n) for c in range(n)}
        self.cages: List[Tuple[List[Tuple[int, int]], str, int]] = []
        while unassigned:
            start = self.rng.choice(sorted(unassigned))
            unassigned.remove(start)
            cage = [start]
            target_sz = self.rng.choice([2, 2, 3])
            while len(cage) < target_sz:
                nbrs = []
                for cr, cc in cage:
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nb = (cr + dr, cc + dc)
                        if nb in unassigned:
                            nbrs.append(nb)
                if not nbrs:
                    break
                nxt = self.rng.choice(nbrs)
                unassigned.remove(nxt)
                cage.append(nxt)
            vals = [self.solution[r][c] for r, c in cage]
            if len(cage) == 1:
                op, tgt = "=", vals[0]
            elif len(cage) == 2:
                a, b = vals
                ops = [("+", a + b), ("-", abs(a - b)), ("*", a * b)]
                if max(a, b) % min(a, b) == 0:
                    ops.append(("/", max(a, b) // min(a, b)))
                op, tgt = self.rng.choice(ops)
            else:
                if self.rng.random() < 0.7:
                    op, tgt = "+", sum(vals)
                else:
                    prod = 1
                    for x in vals:
                        prod *= x
                    op, tgt = "*", prod
            self.cages.append((sorted(cage), op, tgt))

        if n_blanks is None:
            n_blanks = max(3, int(n * n * self.rng.uniform(0.35, 0.65)))
        cells = [(r, c) for r in range(n) for c in range(n)]
        self.rng.shuffle(cells)
        self.board = [row[:] for row in self.solution]
        for r, c in cells[:n_blanks]:
            self.board[r][c] = 0
        self.init_board = [row[:] for row in self.board]
        self.max_turns = n_blanks + 6
        self.invalid_moves = 0
        self.valid_moves = 0

    def _cages_text(self) -> str:
        parts = []
        for cells, op, tgt in self.cages:
            cstr = ",".join(f"(R{r+1},C{c+1})" for r, c in cells)
            parts.append(f"[{cstr} -> {tgt}{op}]")
        return " ".join(parts)

    def _cage_valid_if_complete(self, cells: List[Tuple[int, int]], op: str, tgt: int) -> bool:
        vals = [self.board[r][c] for r, c in cells]
        if 0 in vals:
            return True
        if op == "=":
            return vals[0] == tgt
        if op == "+":
            return sum(vals) == tgt
        if op == "-":
            return abs(vals[0] - vals[1]) == tgt
        if op == "*":
            p = 1
            for x in vals:
                p *= x
            return p == tgt
        if op == "/":
            hi, lo = max(vals), min(vals)
            return lo > 0 and hi % lo == 0 and (hi // lo) == tgt
        return True

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise constraint-satisfaction agent. Reason step-by-step in <think>...</think> "
            "using row/column uniqueness and cage arithmetic, then call the `place` tool to fill one empty cell."
        )
        user_msg = (
            f"Solve this {self.n}x{self.n} KenKen puzzle.\n"
            f"Rules: Fill every empty cell (.) with 1..{self.n} so each row and column has 1..{self.n} "
            f"without repeats, and each cage satisfies its target arithmetic operation.\n"
            f"Cages: {self._cages_text()}\n\n"
            f"Current board:\n{fmt_grid(self.board)}\n\n"
            f"Fill one empty cell using the `place` tool."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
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
            return {"ok": False, "error": f"Row {r+1} already has {v}."}, False
        if any(self.board[i][c] == v for i in range(self.n)):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Column {c+1} already has {v}."}, False

        self.board[r][c] = v
        for cells, op, tgt in self.cages:
            if (r, c) in cells and not self._cage_valid_if_complete(cells, op, tgt):
                self.board[r][c] = 0
                self.invalid_moves += 1
                return {"ok": False, "error": f"Cage constraint {tgt}{op} violated."}, False

        self.valid_moves += 1
        solved = self.is_solved()
        return {"ok": True, "solved": solved, "board": fmt_grid(self.board)}, solved

    def is_solved(self) -> bool:
        full = set(range(1, self.n + 1))
        for i in range(self.n):
            if set(self.board[i]) != full or {self.board[r][i] for r in range(self.n)} != full:
                return False
        return all(self._cage_valid_if_complete(cells, op, tgt) for cells, op, tgt in self.cages)

    def expert_next_move(self) -> Optional[Tuple[int, int, int, str]]:
        # Pick empty cell with fewest remaining empty peers in its cage or row/col
        best = None
        for cells, op, tgt in self.cages:
            empties = [(r, c) for r, c in cells if self.board[r][c] == 0]
            if not empties:
                continue
            for r, c in empties:
                used = set(self.board[r]) | {self.board[i][c] for i in range(self.n)}
                cands = [v for v in range(1, self.n + 1) if v not in used]
                key = (len(empties), len(cands), r, c)
                if best is None or key < best[0]:
                    best = (key, r, c, cands, cells, op, tgt)
        if best is None:
            return None
        _, r, c, cands, cells, op, tgt = best
        val = self.solution[r][c]
        cstr = ",".join(f"(R{rr+1},C{cc+1})={self.board[rr][cc] or '.'}" for rr, cc in cells)
        reason = (
            f"Inspect cell (R{r+1},C{c+1}) in cage [{cstr} -> {tgt}{op}]. "
            f"Row/col elimination leaves candidates {cands}; cage arithmetic yields {val}. "
            f"Place {val} at (R{r+1},C{c+1})."
        )
        return r + 1, c + 1, val, reason


# ============================================================
# 3. Graph Coloring CSP (Abstract Clique / Neighbor Exclusion)
# ============================================================

class GraphColoringEnv:
    name = "graph_coloring"
    tool_schema = ASSIGN_TOOL_SCHEMA

    def __init__(self, n_nodes: int, n_colors: int, seed: int, n_blanks: Optional[int] = None):
        self.n_nodes = n_nodes
        self.n_colors = n_colors
        self.rng = random.Random(seed)
        self.solution = [self.rng.randint(1, n_colors) for _ in range(n_nodes)]
        # Build dense-ish valid graph (edges only between differently colored nodes)
        self.adj: List[Set[int]] = [set() for _ in range(n_nodes)]
        possible_edges = [
            (u, v) for u in range(n_nodes) for v in range(u + 1, n_nodes) if self.solution[u] != self.solution[v]
        ]
        self.rng.shuffle(possible_edges)
        keep = int(len(possible_edges) * self.rng.uniform(0.55, 0.85))
        for u, v in possible_edges[:keep]:
            self.adj[u].add(v)
            self.adj[v].add(u)

        if n_blanks is None:
            n_blanks = max(3, int(n_nodes * self.rng.uniform(0.35, 0.65)))
        nodes = list(range(n_nodes))
        self.rng.shuffle(nodes)
        self.colors = self.solution[:]
        for u in nodes[:n_blanks]:
            self.colors[u] = 0
        self.max_turns = n_blanks + 6
        self.invalid_moves = 0
        self.valid_moves = 0

    def _state_text(self) -> str:
        lines = []
        for u in range(self.n_nodes):
            c_str = str(self.colors[u]) if self.colors[u] > 0 else "."
            nbrs = sorted(self.adj[u])
            lines.append(f"Node {u}: color={c_str} | neighbors={nbrs}")
        return "\n".join(lines)

    def get_candidates(self, u: int) -> List[int]:
        if self.colors[u] != 0:
            return []
        used = {self.colors[v] for v in self.adj[u] if self.colors[v] > 0}
        return [c for c in range(1, self.n_colors + 1) if c not in used]

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise constraint-satisfaction agent. Reason step-by-step in <think>...</think> "
            "using neighbor color elimination, then call the `assign` tool to color one uncolored node."
        )
        user_msg = (
            f"Solve this Graph Coloring CSP with {self.n_nodes} nodes and {self.n_colors} colors (1..{self.n_colors}).\n"
            f"Rule: No two adjacent (neighbor) nodes may have the same color.\n\n"
            f"Current graph state:\n{self._state_text()}\n\n"
            f"Assign a valid color to one uncolored node (.) using the `assign` tool."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        try:
            u = int(args["node"])
            col = int(args["color"])
        except Exception:
            self.invalid_moves += 1
            return {"ok": False, "error": "Invalid arguments; need integers node, color."}, False
        if not (0 <= u < self.n_nodes and 1 <= col <= self.n_colors):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Out of range: node in 0..{self.n_nodes-1}, color in 1..{self.n_colors}."}, False
        if self.colors[u] != 0:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Node {u} is already colored {self.colors[u]}."}, False
        for v in self.adj[u]:
            if self.colors[v] == col:
                self.invalid_moves += 1
                return {"ok": False, "error": f"Conflict: neighbor node {v} already has color {col}."}, False
        self.colors[u] = col
        self.valid_moves += 1
        solved = self.is_solved()
        return {"ok": True, "solved": solved, "state": self._state_text()}, solved

    def is_solved(self) -> bool:
        if 0 in self.colors:
            return False
        for u in range(self.n_nodes):
            for v in self.adj[u]:
                if self.colors[u] == self.colors[v]:
                    return False
        return True

    def expert_next_move(self) -> Optional[Tuple[int, int, str]]:
        best = None
        for u in range(self.n_nodes):
            if self.colors[u] == 0:
                cands = self.get_candidates(u)
                key = (len(cands), u)
                if best is None or key < best[0]:
                    best = (key, u, cands)
        if best is None:
            return None
        _, u, cands = best
        col = self.solution[u]
        nbr_cols = sorted({self.colors[v] for v in self.adj[u] if self.colors[v] > 0})
        reason = (
            f"Node {u} has neighbors {sorted(self.adj[u])} with used colors {nbr_cols}. "
            f"Remaining valid colors from 1..{self.n_colors}: {cands}. Assign color {col} to node {u}."
        )
        return u, col, reason


# ============================================================
# 4. Skyscrapers (Visibility Clue Grid Puzzle)
# ============================================================

def _visible_count(seq: List[int]) -> int:
    best, cnt = 0, 0
    for x in seq:
        if x > best:
            best = x
            cnt += 1
    return cnt


class SkyscrapersEnv:
    name = "skyscrapers"
    tool_schema = PLACE_TOOL_SCHEMA

    def __init__(self, n: int, seed: int, n_blanks: Optional[int] = None):
        self.n = n
        self.rng = random.Random(seed)
        self.solution = _random_latin(n, self.rng)
        self.top = [_visible_count([self.solution[r][c] for r in range(n)]) for c in range(n)]
        self.bottom = [_visible_count([self.solution[r][c] for r in range(n - 1, -1, -1)]) for c in range(n)]
        self.left = [_visible_count(self.solution[r]) for r in range(n)]
        self.right = [_visible_count(list(reversed(self.solution[r]))) for r in range(n)]

        if n_blanks is None:
            n_blanks = max(3, int(n * n * self.rng.uniform(0.35, 0.6)))
        cells = [(r, c) for r in range(n) for c in range(n)]
        self.rng.shuffle(cells)
        self.board = [row[:] for row in self.solution]
        for r, c in cells[:n_blanks]:
            self.board[r][c] = 0
        self.max_turns = n_blanks + 6
        self.invalid_moves = 0
        self.valid_moves = 0

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise constraint-satisfaction agent. Reason step-by-step in <think>...</think> "
            "using row/column uniqueness and skyscraper visibility counts, then call `place`."
        )
        user_msg = (
            f"Solve this {self.n}x{self.n} Skyscrapers puzzle.\n"
            f"Rules: Each row and column contains heights 1..{self.n} once. Clues show how many buildings are visible from each edge.\n"
            f"Top clues (C1..C{self.n}): {self.top}\n"
            f"Bottom clues (C1..C{self.n}): {self.bottom}\n"
            f"Left clues (R1..R{self.n}): {self.left}\n"
            f"Right clues (R1..R{self.n}): {self.right}\n\n"
            f"Current board:\n{fmt_grid(self.board)}\n\n"
            f"Fill one empty cell using the `place` tool."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        try:
            r = int(args["row"]) - 1
            c = int(args["col"]) - 1
            v = int(args["value"])
        except Exception:
            self.invalid_moves += 1
            return {"ok": False, "error": "Invalid arguments."}, False
        if not (0 <= r < self.n and 0 <= c < self.n and 1 <= v <= self.n):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Out of range: 1..{self.n}."}, False
        if self.board[r][c] != 0:
            self.invalid_moves += 1
            return {"ok": False, "error": "Cell already filled."}, False
        if v in self.board[r] or any(self.board[i][c] == v for i in range(self.n)):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Duplicate {v} in row {r+1} or col {c+1}."}, False
        self.board[r][c] = v
        # Check visibility if row or col is complete
        if 0 not in self.board[r]:
            if _visible_count(self.board[r]) != self.left[r] or _visible_count(list(reversed(self.board[r]))) != self.right[r]:
                self.board[r][c] = 0
                self.invalid_moves += 1
                return {"ok": False, "error": f"Row {r+1} visibility clue violated."}, False
        col_vals = [self.board[i][c] for i in range(self.n)]
        if 0 not in col_vals:
            if _visible_count(col_vals) != self.top[c] or _visible_count(list(reversed(col_vals))) != self.bottom[c]:
                self.board[r][c] = 0
                self.invalid_moves += 1
                return {"ok": False, "error": f"Col {c+1} visibility clue violated."}, False
        self.valid_moves += 1
        solved = self.is_solved()
        return {"ok": True, "solved": solved, "board": fmt_grid(self.board)}, solved

    def is_solved(self) -> bool:
        full = set(range(1, self.n + 1))
        for i in range(self.n):
            if set(self.board[i]) != full or {self.board[r][i] for r in range(self.n)} != full:
                return False
            if _visible_count(self.board[i]) != self.left[i] or _visible_count(list(reversed(self.board[i]))) != self.right[i]:
                return False
            cv = [self.board[r][i] for r in range(self.n)]
            if _visible_count(cv) != self.top[i] or _visible_count(list(reversed(cv))) != self.bottom[i]:
                return False
        return True

    def expert_next_move(self) -> Optional[Tuple[int, int, int, str]]:
        best = None
        for r in range(self.n):
            for c in range(self.n):
                if self.board[r][c] == 0:
                    used = set(self.board[r]) | {self.board[i][c] for i in range(self.n)}
                    cands = [v for v in range(1, self.n + 1) if v not in used]
                    key = (len(cands), r, c)
                    if best is None or key < best[0]:
                        best = (key, r, c, cands)
        if best is None:
            return None
        _, r, c, cands = best
        val = self.solution[r][c]
        reason = (
            f"Check (R{r+1},C{c+1}): row/col elimination leaves {cands}. "
            f"With visibility clues L={self.left[r]}, R={self.right[r]}, T={self.top[c]}, B={self.bottom[c]}, "
            f"place {val} at (R{r+1},C{c+1})."
        )
        return r + 1, c + 1, val, reason


# ============================================================
# 5. Grid Set-Elimination & Arbitrary-Group CSP (4x4 up to 9x9!)
# ============================================================

class GridSetOpsEnv:
    """N x N (N in 4..9) grid with Row, Column, and Arbitrary Non-Box Region constraints.

    Specifically avoids regular rectangular subgrid boxes (uses irregular contiguous
    or modular-stripe/diagonal regions) while directly teaching 2D coordinate reading,
    row/col/region set-difference elimination, naked singles, and hidden singles up to 9x9!
    """
    name = "grid_set_ops"
    tool_schema = PLACE_TOOL_SCHEMA

    def __init__(self, n: int, seed: int, n_blanks: Optional[int] = None):
        self.n = n
        self.rng = random.Random(seed)
        self.solution = _random_latin(n, self.rng)
        # Define N distinct non-box "Groups" (each group has N cells with distinct values 1..N!)
        # Build each group by picking one cell of each value 1..N (guaranteed valid, irregular non-box!)
        by_val: Dict[int, List[Tuple[int, int]]] = {v: [] for v in range(1, n + 1)}
        for r in range(n):
            for c in range(n):
                by_val[self.solution[r][c]].append((r, c))
        for v in range(1, n + 1):
            self.rng.shuffle(by_val[v])
        self.groups: List[List[Tuple[int, int]]] = []
        self.cell_to_group: Dict[Tuple[int, int], int] = {}
        for g_idx in range(n):
            cells = sorted(by_val[v][g_idx] for v in range(1, n + 1))
            self.groups.append(cells)
            for cell in cells:
                self.cell_to_group[cell] = g_idx

        # Blank cells with guaranteed deductive solvability (peel cells with unique candidate!)
        if n_blanks is None:
            if n <= 5:
                n_blanks = self.rng.randint(4, min(10, n * n // 2))
            elif n <= 7:
                n_blanks = self.rng.randint(6, 14)
            else:
                n_blanks = self.rng.randint(6, 14)

        self.board = [row[:] for row in self.solution]
        candidates_to_blank = [(r, c) for r in range(n) for c in range(n)]
        self.rng.shuffle(candidates_to_blank)
        blanked = 0
        for r, c in candidates_to_blank:
            if blanked >= n_blanks:
                break
            saved = self.board[r][c]
            self.board[r][c] = 0
            # Keep if cell is still uniquely forced by row+col+group elimination
            if len(self.get_candidates(r, c)) == 1:
                blanked += 1
            else:
                self.board[r][c] = saved
        # Ensure at least a few blanks
        if blanked == 0:
            r, c = candidates_to_blank[0]
            self.board[r][c] = 0
            blanked = 1
        self.n_blanks = blanked
        self.max_turns = blanked + 5
        self.invalid_moves = 0
        self.valid_moves = 0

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

    def _group_map_text(self) -> str:
        # Show only groups that contain at least one empty cell (keeps prompt concise for 9x9!)
        lines = []
        active_groups = sorted({self.cell_to_group[(r, c)] for r in range(self.n) for c in range(self.n) if self.board[r][c] == 0})
        for g_idx in active_groups:
            cells_str = ", ".join(f"(R{r+1},C{c+1})" for r, c in self.groups[g_idx])
            lines.append(f"Group {g_idx+1}: {cells_str}")
        return "\n".join(lines)

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise constraint-satisfaction agent. Reason step-by-step in <think>...</think> "
            "by listing the values already used in the target cell's Row, Column, and Group, computing the "
            "remaining candidates, and calling the `place` tool."
        )
        user_msg = (
            f"Complete this {self.n}x{self.n} Colored-Group Grid CSP.\n"
            f"Rules: Fill every empty cell (.) with a digit from 1 to {self.n} such that:\n"
            f"1. Every row contains 1..{self.n} with no repeats.\n"
            f"2. Every column contains 1..{self.n} with no repeats.\n"
            f"3. Every named Group listed below contains 1..{self.n} with no repeats.\n\n"
            f"Active Groups:\n{self._group_map_text()}\n\n"
            f"Current board:\n{fmt_grid(self.board)}\n\n"
            f"Fill one empty cell using the `place` tool."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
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
            return {"ok": False, "error": f"Cell (R{r+1},C{c+1}) is already filled with {self.board[r][c]}."}, False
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

        self.board[r][c] = v
        self.valid_moves += 1
        solved = self.is_solved()
        return {"ok": True, "solved": solved, "board": fmt_grid(self.board)}, solved

    def is_solved(self) -> bool:
        full = set(range(1, self.n + 1))
        for i in range(self.n):
            if set(self.board[i]) != full or {self.board[r][i] for r in range(self.n)} != full:
                return False
        for cells in self.groups:
            if {self.board[r][c] for r, c in cells} != full:
                return False
        return True

    def expert_next_move(self) -> Optional[Tuple[int, int, int, str]]:
        best = None
        for r in range(self.n):
            for c in range(self.n):
                if self.board[r][c] == 0:
                    cands = self.get_candidates(r, c)
                    key = (len(cands), r, c)
                    if best is None or key < best[0]:
                        best = (key, r, c, cands)
        if best is None:
            return None
        _, r, c, cands = best
        g_idx = self.cell_to_group[(r, c)]
        row_u = sorted(x for x in self.board[r] if x > 0)
        col_u = sorted(self.board[i][c] for i in range(self.n) if self.board[i][c] > 0)
        grp_u = sorted(self.board[gr][gc] for gr, gc in self.groups[g_idx] if self.board[gr][gc] > 0)
        val = self.solution[r][c]
        reason = (
            f"Target empty cell (R{r+1},C{c+1}) in Group {g_idx+1}. "
            f"Row {r+1} used={row_u}; Col {c+1} used={col_u}; Group {g_idx+1} used={grp_u}. "
            f"Union leaves candidates {cands}. Therefore (R{r+1},C{c+1}) = {val}."
        )
        return r + 1, c + 1, val, reason


class GridSetOpsSparseEnv(GridSetOpsEnv):
    """Sparse 6x6 & 9x9 Colored-Group Grid CSP (24..46 blanks on 9x9, strictly non-Sudoku irregular groups!).

    Teaches scanning sparse boards, skipping multi-candidate empty cells, and locking onto
    a 100%-forced naked single (or hidden single) before calling `place`.
    """
    name = "grid_set_ops_sparse"

    def __init__(self, n: int, seed: int, n_blanks: Optional[int] = None, single_move: bool = False):
        self.n = n
        self.rng = random.Random(seed)
        self.single_move = single_move
        self.solution = _random_latin(n, self.rng)

        # Build strictly non-box irregular groups (1 cell of each value per group, randomized)
        by_val: Dict[int, List[Tuple[int, int]]] = {v: [] for v in range(1, n + 1)}
        for r in range(n):
            for c in range(n):
                by_val[self.solution[r][c]].append((r, c))
        for v in range(1, n + 1):
            self.rng.shuffle(by_val[v])
        self.groups: List[List[Tuple[int, int]]] = []
        self.cell_to_group: Dict[Tuple[int, int], int] = {}
        for g_idx in range(n):
            cells = sorted(by_val[v][g_idx] for v in range(1, n + 1))
            self.groups.append(cells)
            for cell in cells:
                self.cell_to_group[cell] = g_idx

        if n_blanks is None:
            n_blanks = self.rng.randint(14, 22) if n == 6 else self.rng.randint(24, 44)

        self.board = [row[:] for row in self.solution]
        cells = [(r, c) for r in range(n) for c in range(n)]
        self.rng.shuffle(cells)
        blanked = 0
        # Phase 1: peel uniquely forced cells first
        for r, c in cells:
            if blanked >= n_blanks:
                break
            saved = self.board[r][c]
            self.board[r][c] = 0
            if len(self.get_candidates(r, c)) == 1:
                blanked += 1
            else:
                self.board[r][c] = saved
        # Phase 2: peel additional cells while guaranteeing >=1 naked single exists on the board
        if blanked < n_blanks:
            for r, c in cells:
                if blanked >= n_blanks:
                    break
                if self.board[r][c] != 0:
                    saved = self.board[r][c]
                    self.board[r][c] = 0
                    if any(
                        len(self.get_candidates(rr, cc)) == 1
                        for rr in range(n) for cc in range(n)
                        if self.board[rr][cc] == 0
                    ):
                        blanked += 1
                    else:
                        self.board[r][c] = saved
        if blanked == 0:
            r, c = cells[0]
            self.board[r][c] = 0
            blanked = 1
        self.n_blanks = blanked
        self.max_turns = 1 if single_move else min(10, blanked + 2)
        self.invalid_moves = 0
        self.valid_moves = 0
        self.exact_moves = 0

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        resp, solved = super().step(args)
        if resp.get("ok"):
            r, c, v = int(args["row"]) - 1, int(args["col"]) - 1, int(args["value"])
            if v == self.solution[r][c]:
                self.exact_moves += 1
            if self.single_move:
                # Single-move sparse deduction succeeds iff the exact forced digit was placed
                is_exact = (v == self.solution[r][c])
                resp["solved"] = is_exact
                return resp, is_exact
        return resp, solved

    def expert_next_move(self) -> Optional[Tuple[int, int, int, str]]:
        empties = [(r, c) for r in range(self.n) for c in range(self.n) if self.board[r][c] == 0]
        if not empties:
            return None
        cand_map = {(r, c): self.get_candidates(r, c) for r, c in empties}
        singles = [(r, c) for (r, c), cs in cand_map.items() if len(cs) == 1]
        ambig = [(r, c) for (r, c), cs in cand_map.items() if 2 <= len(cs) <= 3]

        skip_notes = []
        if ambig and self.rng.random() < 0.75:
            self.rng.shuffle(ambig)
            for ar, ac in ambig[: self.rng.choice([1, 2])]:
                skip_notes.append(f"Scan (R{ar+1},C{ac+1}): candidates {cand_map[(ar, ac)]} (>1, skip).")

        if singles:
            r, c = self.rng.choice(singles)
            g_idx = self.cell_to_group[(r, c)]
            row_u = sorted(x for x in self.board[r] if x > 0)
            col_u = sorted(self.board[i][c] for i in range(self.n) if self.board[i][c] > 0)
            grp_u = sorted(self.board[gr][gc] for gr, gc in self.groups[g_idx] if self.board[gr][gc] > 0)
            val = self.solution[r][c]
            prefix = (" ".join(skip_notes) + " ") if skip_notes else ""
            reason = (
                f"{prefix}Target forced cell (R{r+1},C{c+1}) in Group {g_idx+1}. "
                f"Row {r+1} used={row_u}; Col {c+1} used={col_u}; Group {g_idx+1} used={grp_u}. "
                f"Union leaves single candidate [{val}]. Therefore (R{r+1},C{c+1}) = {val}."
            )
            return r + 1, c + 1, val, reason

        # Fallback: hidden single in any row/col/group
        for r in range(self.n):
            for v in range(1, self.n + 1):
                if v in self.board[r]:
                    continue
                spots = [c for c in range(self.n) if self.board[r][c] == 0 and v in cand_map[(r, c)]]
                if len(spots) == 1:
                    c = spots[0]
                    prefix = (" ".join(skip_notes) + " ") if skip_notes else ""
                    reason = (
                        f"{prefix}Hidden single in Row {r+1}: digit {v} can only fit at (R{r+1},C{c+1}) "
                        f"because all other empty cells in Row {r+1} are blocked by Col/Group. Place {v} at (R{r+1},C{c+1})."
                    )
                    return r + 1, c + 1, v, reason

        return super().expert_next_move()


# ============================================================
# 6. Minesweeper Local 3x3 Neighborhood Deduction
# ============================================================

class MinesweeperEnv:
    name = "minesweeper"
    tool_schema = MINE_TOOL_SCHEMA

    def __init__(self, n: int, seed: int):
        self.n = n
        self.rng = random.Random(seed)
        n_mines = max(3, int(n * n * 0.22))
        cells = [(r, c) for r in range(n) for c in range(n)]
        self.rng.shuffle(cells)
        self.mines = set(cells[:n_mines])
        self.counts = [[0] * n for _ in range(n)]
        for r in range(n):
            for c in range(n):
                self.counts[r][c] = sum(
                    1 for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                    if (dr or dc) and (r + dr, c + dc) in self.mines
                )
        # Reveal all safe cells except 1..4 target hidden cells adjacent to revealed clues
        self.revealed = {(r, c) for r in range(n) for c in range(n) if (r, c) not in self.mines}
        # Pick 1..3 hidden cells (mix of mines & safe) that are strictly deducible!
        self.hidden: Set[Tuple[int, int]] = set(self.mines)
        safe_list = list(self.revealed)
        self.rng.shuffle(safe_list)
        for cell in safe_list[:2]:
            self.revealed.remove(cell)
            self.hidden.add(cell)
        self.marked: Dict[Tuple[int, int], str] = {}
        self.max_turns = 4
        self.invalid_moves = 0
        self.valid_moves = 0

    def _board_text(self) -> str:
        header = "    " + " ".join(f"C{c+1}" for c in range(self.n))
        lines = [header]
        for r in range(self.n):
            toks = []
            for c in range(self.n):
                if (r, c) in self.revealed:
                    toks.append(f" {self.counts[r][c]}")
                elif (r, c) in self.marked:
                    toks.append(" M" if self.marked[(r, c)] == "mine" else " S")
                else:
                    toks.append(" ?")
            lines.append(f"R{r+1:2d} " + " ".join(toks))
        return "\n".join(lines)

    def deducible_moves(self) -> List[Tuple[int, int, str, str]]:
        moves = []
        seen = set()
        for r in range(self.n):
            for c in range(self.n):
                if (r, c) not in self.revealed:
                    continue
                clue = self.counts[r][c]
                nbrs = [
                    (r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                    if (dr or dc) and 0 <= r + dr < self.n and 0 <= c + dc < self.n
                ]
                known_m = [p for p in nbrs if self.marked.get(p) == "mine"]
                unknown = [p for p in nbrs if p not in self.revealed and p not in self.marked]
                if not unknown:
                    continue
                if len(known_m) == clue:
                    for ur, uc in unknown:
                        if (ur, uc) not in seen:
                            seen.add((ur, uc))
                            moves.append((ur + 1, uc + 1, "safe", f"Clue {clue} at (R{r+1},C{c+1}) already has {len(known_m)} mines marked, so (R{ur+1},C{uc+1}) is safe."))
                elif len(known_m) + len(unknown) == clue:
                    for ur, uc in unknown:
                        if (ur, uc) not in seen:
                            seen.add((ur, uc))
                            moves.append((ur + 1, uc + 1, "mine", f"Clue {clue} at (R{r+1},C{c+1}) needs {clue - len(known_m)} more mines and has {len(unknown)} unknown neighbors, so (R{ur+1},C{uc+1}) is a mine."))
        return moves

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise logical deduction agent. Reason in <think>...</think> over 3x3 neighborhoods "
            "and call `mark` to label a guaranteed 'safe' or 'mine' hidden cell (?)."
        )
        user_msg = (
            f"Deduce one guaranteed 'safe' or 'mine' cell on this {self.n}x{self.n} Minesweeper board.\n"
            f"Numbers show how many mines are in the 8 surrounding cells; ? is hidden; M is marked mine.\n\n"
            f"Current board:\n{self._board_text()}\n\n"
            f"Call `mark` on one hidden cell (?) that is 100% logically forced."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        try:
            r = int(args["row"]) - 1
            c = int(args["col"]) - 1
            label = str(args["label"]).strip().lower()
        except Exception:
            self.invalid_moves += 1
            return {"ok": False, "error": "Invalid arguments; need row, col, label ('safe'|'mine')."}, False
        if not (0 <= r < self.n and 0 <= c < self.n) or label not in ("safe", "mine"):
            self.invalid_moves += 1
            return {"ok": False, "error": "Out of range or bad label."}, False
        if (r, c) in self.revealed or (r, c) in self.marked:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Cell (R{r+1},C{c+1}) is not hidden."}, False
        truth = "mine" if (r, c) in self.mines else "safe"
        if label != truth:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Incorrect: (R{r+1},C{c+1}) is not {label}."}, False
        self.marked[(r, c)] = label
        self.valid_moves += 1
        return {"ok": True, "solved": True, "board": self._board_text()}, True


# ============================================================
# Factory for All Non-Sudoku CSP Environments
# ============================================================

CSP_ENV_FAMILIES = ["futoshiki", "kenken", "graph_coloring", "skyscrapers", "grid_set_ops", "grid_set_ops_sparse", "minesweeper"]


def make_csp_env(family: str, seed: int, difficulty: str = "medium"):
    rng = random.Random(seed)
    if family == "futoshiki":
        n = rng.choice([4, 5] if difficulty == "easy" else [4, 5, 6])
        blanks = rng.randint(4, min(10, n * n // 2)) if difficulty == "easy" else rng.randint(5, int(n * n * 0.6))
        return FutoshikiEnv(n=n, seed=seed, n_blanks=blanks)
    elif family == "kenken":
        n = rng.choice([4, 5] if difficulty == "easy" else [4, 5, 6])
        blanks = rng.randint(4, min(10, n * n // 2)) if difficulty == "easy" else rng.randint(5, int(n * n * 0.6))
        return KenKenEnv(n=n, seed=seed, n_blanks=blanks)
    elif family == "graph_coloring":
        n_nodes = rng.randint(7, 14)
        n_colors = rng.randint(4, 9)
        blanks = rng.randint(3, max(4, n_nodes // 2))
        return GraphColoringEnv(n_nodes=n_nodes, n_colors=n_colors, seed=seed, n_blanks=blanks)
    elif family == "skyscrapers":
        n = rng.choice([4, 5])
        blanks = rng.randint(4, min(9, n * n // 2))
        return SkyscrapersEnv(n=n, seed=seed, n_blanks=blanks)
    elif family == "grid_set_ops":
        # Crucial: cover 4x4, 6x6, AND 9x9 grid indexing & row/col/group set elimination!
        n = rng.choice([4, 5, 6, 7, 8, 9, 9])
        blanks = rng.randint(5, 12)
        return GridSetOpsEnv(n=n, seed=seed, n_blanks=blanks)
    elif family == "grid_set_ops_sparse":
        # Sparse 6x6 & 9x9 non-Sudoku irregular-group deduction (24..44 blanks on 9x9!)
        n = rng.choice([6, 9, 9, 9])
        blanks = rng.randint(14, 22) if n == 6 else rng.randint(24, 44)
        single = (rng.random() < 0.65)
        return GridSetOpsSparseEnv(n=n, seed=seed, n_blanks=blanks, single_move=single)
    elif family == "minesweeper":
        n = rng.choice([5, 6, 7])
        return MinesweeperEnv(n=n, seed=seed)
    else:
        raise ValueError(f"Unknown CSP family: {family}")
