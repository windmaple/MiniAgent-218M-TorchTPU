"""Strictly Non-Wordle Lexical, Spelling, and Deductive Code-Breaking Environments.

Zero Wordle leakage:
  - Strictly forbids 'wordle', 'green', 'yellow', 'gray', 'grey' in all prompts,
    <think> traces, and tool responses.
  - Strictly excludes all 300 held-out `wordle_eval_targets` from being the target
    word in ANY training environment.
  - Never plays 5-letter English Wordle:
      * Positional-feedback word deduction runs ONLY on 4-, 6-, and 7-letter words.
      * 5-slot (1..5) positional-feedback deduction runs ONLY on non-word codes.
      * 5-letter English words (strictly disjoint from eval targets) appear ONLY
        in non-Wordle lexical pattern search, word ladders, hangman, and spelling tasks.

Provides 7 distinct non-Wordle lexical/deductive environments:
  1. slot_feedback_deduce_467 (4/6/7-letter English multi-turn slot-feedback deduction)
  2. clue_ledger_filter       (midgame 2-clue ledger synthesis on 4/6/7 words & 5-slot codes)
  3. mastermind_code_5        (5-slot non-word code-breaking with duplicate-aware feedback)
  4. lexical_constraint_search(1-2 turn 4/5/6/7-letter English word constraint retrieval)
  5. word_ladder_edit         (4/5/6-letter 1-char substitution paths)
  6. hangman_multi_probe      (4/5/6/7-letter multi-turn letter-probing deduction)
  7. spelling_index_verify    (character-level uppercase spelling & constraint verification)
"""
from collections import Counter, deque
import json
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from word_lists import load_wordlists


# Open-vocabulary non-Wordle feedback tag pools (strictly excluding GREEN, YELLOW, GRAY, GREY, WORDLE).
# Combinatorial sampling generates >350,000 distinct 3-tuples so the model CANNOT memorize fixed tags
# and MUST copy (exact, moved, absent) verbatim from the prompt rules.
_COLOR_TAGS = [
    "RED", "BLUE", "ORANGE", "PURPLE", "CYAN", "MAGENTA", "PINK", "WHITE", "BLACK",
    "SILVER", "GOLD", "AMBER", "TEAL", "INDIGO", "VIOLET", "CORAL", "IVORY", "BRONZE",
    "CRIMSON", "AZURE", "LIME", "MINT", "NAVY", "OLIVE", "PEACH", "PLUM", "RUBY",
    "SAGE", "TAN", "MAROON", "SCARLET", "OCHRE", "EMERALD", "JADE", "COBALT", "LILAC",
    "BEIGE", "KHAKI", "COPPER", "ONYX", "PEARL", "EBONY", "CHARCOAL", "ASH", "SNOW",
    "RUST", "AQUA", "CHERRY", "ROSE", "SKY", "BERRY", "MAUVE",
]

_STATUS_TAGS = [
    "HIT", "MOVE", "MISS", "EXACT", "SHIFT", "NONE", "LOCK", "SWAP", "DROP",
    "MATCH", "NEAR", "OUT", "BULL", "COW", "BLANK", "TRUE", "ELSE", "ZERO",
    "PLUS", "TILDE", "DOT", "SPOT", "FIND", "VOID", "KEEP", "TURN", "SKIP",
    "MARK", "DRIFT", "OFF", "CORE", "SIDE", "NULL", "RIGHT", "WRONG_POS", "ABSENT",
    "FULL", "PART", "EMPTY", "GOOD", "CLOSE", "BAD", "YES", "MAYBE", "NO",
    "PERFECT", "PRESENT", "MISSING", "FIXED", "MOVED", "GONE", "SOLID", "LOOSE",
    "DEAD", "WIN", "WARM", "COLD", "HIGH", "MID", "LOW", "PASS", "WARN", "FAIL",
    "OK", "DIFF", "STAR", "RING", "DASH", "CHECK", "ARROW", "CROSS",
]


def sample_random_tags(rng: random.Random) -> Tuple[str, str, str]:
    """Sample a fresh non-Wordle (exact, moved, absent) tag triplet."""
    r = rng.random()
    if r < 0.60:
        t = tuple(rng.sample(_COLOR_TAGS, 3))
    elif r < 0.90:
        t = tuple(rng.sample(_STATUS_TAGS, 3))
    else:
        pool = _COLOR_TAGS + _STATUS_TAGS
        t = tuple(rng.sample(pool, 3))
    for x in t:
        assert x not in _BANNED_WORDS, f"Banned tag leaked: {x}"
    return t  # type: ignore[return-value]


TOOL_VARIANTS = [
    ("guess", "word"),
    ("guess", "word"),
    ("guess", "word"),
    ("probe", "word"),
    ("submit", "word"),
    ("try_word", "entry"),
]

# Non-word code tools NEVER use ("guess", "word") so guess(word=...) exclusively maps to English words!
CODE_TOOL_VARIANTS = [
    ("guess_code", "code"),
    ("probe_code", "code"),
    ("submit_code", "code"),
    ("try_pin", "pin"),
]

_WORD_CACHE: Dict[str, Any] = {}


_BANNED_WORDS = {"WORDLE", "GREEN", "YELLOW", "GRAY", "GREY"}


def _get_lexicon() -> Dict[str, Any]:
    if _WORD_CACHE:
        return _WORD_CACHE
    wl = load_wordlists()
    eval_set = {w.upper() for w in wl["wordle_eval_targets"]}
    excl = eval_set | _BANNED_WORDS
    w4 = [w.upper() for w in wl["train_words_4"] if w.upper() not in excl]
    w5 = [w.upper() for w in wl["train_words_5"] if w.upper() not in excl]
    w6 = [w.upper() for w in wl["train_words_6"] if w.upper() not in excl]
    w7 = [w.upper() for w in wl["train_words_7"] if w.upper() not in excl]
    valid5_non_eval = sorted({w.upper() for w in wl["wordle_valid_guesses"]} - excl)
    assert eval_set.isdisjoint(set(w5))
    assert eval_set.isdisjoint(set(valid5_non_eval))
    _WORD_CACHE.update({
        "eval_set": eval_set,
        "w4": w4,
        "w5": w5,
        "w6": w6,
        "w7": w7,
        "set4": set(w4),
        "set5": set(valid5_non_eval),
        "set6": set(w6),
        "set7": set(w7),
        "valid5_non_eval": valid5_non_eval,
    })
    return _WORD_CACHE


def fmt_tool_call(name: str, args: Dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"


def fmt_tool_resp(obj: Any) -> str:
    return f"<tool_response>\n{json.dumps(obj, ensure_ascii=False)}\n</tool_response>"


def score_slots(secret: str, guess: str, tags: Tuple[str, str, str]) -> List[str]:
    """Duplicate-aware exact/misplaced/absent positional scoring with arbitrary tags."""
    t_ex, t_mv, t_ab = tags
    L = len(secret)
    res = [t_ab] * L
    rem: Dict[str, int] = {}
    for i in range(L):
        if guess[i] == secret[i]:
            res[i] = t_ex
        else:
            rem[secret[i]] = rem.get(secret[i], 0) + 1
    for i in range(L):
        if res[i] == t_ex:
            continue
        ch = guess[i]
        if rem.get(ch, 0) > 0:
            res[i] = t_mv
            rem[ch] -= 1
    return res


def is_consistent(cand: str, history: List[Tuple[str, List[str]]], tags: Tuple[str, str, str]) -> bool:
    for g, fb in history:
        if score_slots(cand, g, tags) != fb:
            return False
    return True


def summarize_ledger(history: List[Tuple[str, List[str]]], tags: Tuple[str, str, str], L: int) -> Tuple[Dict[int, str], Dict[str, Set[int]], Set[str]]:
    """Build explicit (fixed_pos, must_have_not_at, banned) constraint ledger from history."""
    t_ex, t_mv, t_ab = tags
    fixed: Dict[int, str] = {}
    req_not_at: Dict[str, Set[int]] = {}
    ever_present: Set[str] = set()
    raw_absent: Set[str] = set()
    for g, fb in history:
        for i, (ch, tag) in enumerate(zip(g, fb)):
            if tag == t_ex:
                fixed[i + 1] = ch
                ever_present.add(ch)
            elif tag == t_mv:
                req_not_at.setdefault(ch, set()).add(i + 1)
                ever_present.add(ch)
            else:
                raw_absent.add(ch)
    banned = raw_absent - ever_present
    return fixed, req_not_at, banned


def fmt_ledger(fixed: Dict[int, str], req_not_at: Dict[str, Set[int]], banned: Set[str]) -> str:
    fx = ",".join(f"{k}:{v}" for k, v in sorted(fixed.items())) if fixed else "none"
    rq = ",".join(f"{ch}!{''.join(str(p) for p in sorted(ps))}" for ch, ps in sorted(req_not_at.items())) if req_not_at else "none"
    bn = "".join(sorted(banned)) if banned else "none"
    return f"fixed=[{fx}] req=[{rq}] banned=[{bn}]"


def spell_word(w: str) -> str:
    return " ".join(f"{i+1}:{ch}" for i, ch in enumerate(w))


def _make_word_schema(tool_name: str, arg_name: str, desc: str) -> List[Dict[str, Any]]:
    return [
        {
            "name": tool_name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {arg_name: {"type": "string", "description": "Uppercase alphabetic entry"}},
                "required": [arg_name],
            },
        }
    ]


def _pick_best_candidate(
    pool: List[str],
    history: List[Tuple[str, List[str]]],
    tags: Tuple[str, str, str],
    rng: random.Random,
) -> Tuple[str, List[str]]:
    """Filter pool to consistent candidates and choose a high-information-gain guess."""
    consistent = [w for w in pool if is_consistent(w, history, tags)]
    if not consistent:
        return rng.choice(pool), []
    if len(consistent) <= 2:
        return consistent[0], consistent
    # Fast letter-frequency score across remaining consistent candidates (encourages distinct high-entropy letters)
    freq = Counter(ch for w in consistent[:250] for ch in set(w))
    sample = consistent if len(consistent) <= 80 else rng.sample(consistent, 80)
    best_w = max(sample, key=lambda w: (sum(freq[ch] for ch in set(w)), len(set(w))))
    return best_w, consistent


def _shuffle_resp(rng: random.Random, base: Dict[str, Any], trailing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    items = list(base.items()) + (list(trailing.items()) if trailing else [])
    if rng.random() < 0.40:
        rng.shuffle(items)
    return dict(items)


# ============================================================
# 1. Multi-Turn Slot-Feedback Word Deduction (4, 6, 7-letter ONLY — NEVER 5-letter!)
# ============================================================

class SlotFeedbackDeduce467Env:
    name = "slot_feedback_deduce_467"

    def __init__(self, seed: int, length: Optional[int] = None, midgame: bool = False):
        self.rng = random.Random(seed)
        lex = _get_lexicon()
        self.L = length if length in (4, 6, 7) else self.rng.choices([4, 6, 7], weights=[0.40, 0.35, 0.25], k=1)[0]
        self.pool: List[str] = lex[f"w{self.L}"]
        self.valid_set: Set[str] = lex[f"set{self.L}"]
        self.tags = sample_random_tags(self.rng)
        self.tool_name, self.arg_name = self.rng.choice(TOOL_VARIANTS)
        self.tool_schema = _make_word_schema(
            self.tool_name, self.arg_name, f"Submit a valid {self.L}-letter English word."
        )
        self.secret = self.rng.choice(self.pool[: min(1600, len(self.pool))])
        self.max_guesses = 6 if self.L == 4 else 7
        self.max_turns = self.max_guesses
        self.history: List[Tuple[str, List[str]]] = []
        self.valid_moves = 0
        self.invalid_moves = 0
        self.consistent_moves = 0
        self.guesses_used = 0
        self.solved = False
        self.midgame = midgame
        self.prompt_style = self.rng.choice(["rules_inline", "compact", "structured"])

        if midgame:
            openers = [w for w in self.pool[:400] if len(set(w)) == self.L and w != self.secret]
            if len(openers) >= 2:
                op1 = self.rng.choice(openers)
                used_ch = set(op1)
                op2_cands = [w for w in openers if len(set(w) & used_ch) <= 1 and w != self.secret]
                op2 = self.rng.choice(op2_cands) if op2_cands else self.rng.choice([w for w in openers if w != op1])
                for op in (op1, op2):
                    self.history.append((op, score_slots(self.secret, op, self.tags)))
                    self.guesses_used += 1

    def _fmt_hist(self) -> str:
        lines = []
        for idx, (g, fb) in enumerate(self.history, 1):
            slots = " ".join(f"{i+1}:{g[i]}={fb[i]}" for i in range(self.L))
            lines.append(f"Guess {idx}: {g} -> [{slots}]")
        return "\n".join(lines) if lines else "None yet."

    def prompt_messages(self) -> List[Dict[str, str]]:
        t_ex, t_mv, t_ab = self.tags
        sys_msg = (
            "You are a sharp lexical deduction agent. In <think>...</think>, copy the 3 feedback tags from the Rules, "
            "maintain an explicit constraint ledger (fixed positions, required letters & forbidden slots, banned letters), "
            f"spell out your candidate {self.L}-letter English word letter-by-letter (1..{self.L}) to verify every constraint, "
            f"and call `{self.tool_name}({self.arg_name}=...)`."
        )
        rem = self.max_guesses - self.guesses_used
        rules = (
            f"Rules: {t_ex} = right letter & position; {t_mv} = letter in word, wrong position; "
            f"{t_ab} = letter not in word (respecting duplicates)."
        )
        if self.midgame:
            user_msg = (
                f"Solve this {self.L}-letter secret-word puzzle in the remaining {rem} guesses.\n"
                f"{rules}\n\n"
                f"Previous guesses & feedback:\n{self._fmt_hist()}\n\n"
                f"Call `{self.tool_name}({self.arg_name})` with a valid {self.L}-letter English word."
            )
        else:
            user_msg = (
                f"Play and solve this {self.L}-letter secret-word puzzle in at most {self.max_guesses} guesses.\n"
                f"Each entry must be a valid {self.L}-letter English word. Feedback per slot (1..{self.L}): "
                f"{t_ex} = right letter & spot; {t_mv} = letter in word, wrong spot; {t_ab} = not in word.\n\n"
                f"Submit your first entry using `{self.tool_name}({self.arg_name})`."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != self.tool_name:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Expected tool '{self.tool_name}'."}, False
        w = str(args.get(self.arg_name, "")).strip().upper()
        if len(w) != self.L or not w.isalpha():
            self.invalid_moves += 1
            return {"ok": False, "error": f"Entry must be a {self.L}-letter alphabetic word."}, False
        if w not in self.valid_set:
            self.invalid_moves += 1
            return {"ok": False, "error": f"'{w}' is not a valid {self.L}-letter English word."}, False
        if is_consistent(w, self.history, self.tags):
            self.consistent_moves += 1
        self.valid_moves += 1
        self.guesses_used += 1
        fb = score_slots(self.secret, w, self.tags)
        self.history.append((w, fb))
        self.solved = (w == self.secret)
        slots = [f"{i+1}:{w[i]}={fb[i]}" for i in range(self.L)]
        resp = _shuffle_resp(
            self.rng,
            {"ok": True, "word": w, "feedback": slots, "guesses_left": max(0, self.max_guesses - self.guesses_used), "solved": self.solved},
        )
        return resp, self.solved

    def progress_fraction(self) -> float:
        if self.solved:
            return 1.0
        fixed, req, _ = summarize_ledger(self.history, self.tags, self.L)
        return min(0.85, (len(fixed) + 0.4 * len(req)) / self.L)

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.solved or self.guesses_used >= self.max_guesses:
            return None
        t_ex, t_mv, t_ab = self.tags
        if not self.history:
            openers = [w for w in self.pool[:300] if len(set(w)) == self.L]
            w = self.rng.choice(openers) if openers else self.pool[0]
            reason = (
                f"Word(len={self.L}), Tags(exact='{t_ex}', moved='{t_mv}', absent='{t_ab}'), solved=false. "
                f"Turn 1 opener with {self.L} distinct common English letters: {spell_word(w)}. Pick '{w}'."
            )
            return self.tool_name, {self.arg_name: w}, reason

        fixed, req, banned = summarize_ledger(self.history, self.tags, self.L)
        cand, consistent = _pick_best_candidate(self.pool, self.history, self.tags, self.rng)
        # Occasionally show 1 brief rejected distractor to teach explicit constraint filtering!
        rej_note = ""
        if banned and self.rng.random() < 0.28:
            bad_w = next((w for w in self.pool[:120] if w != cand and any(c in banned for c in w)), None)
            if bad_w:
                bad_ch = next(c for c in bad_w if c in banned)
                rej_note = f"Reject {bad_w} (contains banned '{bad_ch}'). "
        reason = (
            f"Word(len={self.L}), Tags(exact='{t_ex}', moved='{t_mv}', absent='{t_ab}'), solved=false. "
            f"Ledger: {fmt_ledger(fixed, req, banned)} (cands~{len(consistent)}). "
            f"{rej_note}Verify {cand}: {spell_word(cand)} -> fixed/req/banned all OK. Pick '{cand}'."
        )
        return self.tool_name, {self.arg_name: cand}, reason


# ============================================================
# 2. 5-Slot Non-Word Mastermind Code-Breaking (1..5 slots, NOT English words!)
# ============================================================

class MastermindCode5Env:
    """Multi-length (4/5/6/7-slot) deductive code-breaking over non-word symbol/digit codes.

    Uses dedicated *_code/try_pin tools (NEVER guess(word=...)) and varied lengths {4,5,6,7}
    so non-word code-breaking never collides with 5-letter English word deduction.
    """
    name = "mastermind_code_5"

    def __init__(self, seed: int, midgame: bool = False):
        self.rng = random.Random(seed)
        self.L = self.rng.choice([4, 5, 6, 7])
        mode_alph = self.rng.choices(["digits", "letters_common", "letters_rand"], weights=[0.25, 0.40, 0.35], k=1)[0]
        if mode_alph == "digits":
            self.alphabet = list("0123456789")
        elif mode_alph == "letters_common":
            self.alphabet = sorted(self.rng.sample(list("AEIOURSTLNCDPMHGBF"), 10))
        else:
            self.alphabet = sorted(self.rng.sample(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), 10))
        self.tags = sample_random_tags(self.rng)
        self.tool_name, self.arg_name = self.rng.choice(CODE_TOOL_VARIANTS)
        self.tool_schema = _make_word_schema(
            self.tool_name, self.arg_name, f"Submit a {self.L}-character code from alphabet {''.join(self.alphabet)}."
        )
        lex = _get_lexicon()
        excl = lex["eval_set"] | _BANNED_WORDS
        # Sample L-char non-word code (30% with a duplicate char to train exact duplicate scoring!)
        for _ in range(50):
            if self.rng.random() < 0.30:
                chars = [self.rng.choice(self.alphabet) for _ in range(self.L)]
            else:
                chars = self.rng.sample(self.alphabet, self.L)
            sec = "".join(chars)
            if sec not in excl and sec not in lex["set5"]:
                self.secret = sec
                break
        else:
            self.secret = "".join(self.alphabet[: self.L])
        self.max_guesses = 7
        self.max_turns = 7
        self.history: List[Tuple[str, List[str]]] = []
        self.valid_moves = 0
        self.invalid_moves = 0
        self.consistent_moves = 0
        self.guesses_used = 0
        self.solved = False
        self.midgame = midgame
        # Pre-generate candidate pool of 320 random codes + secret for fast expert search
        self.cand_pool = [self.secret] + [
            "".join(self.rng.choice(self.alphabet) for _ in range(self.L)) for _ in range(320)
        ]

        if midgame:
            op1 = "".join(self.alphabet[: self.L])
            op2 = "".join(self.alphabet[-self.L :])
            for op in (op1, op2):
                if op != self.secret:
                    self.history.append((op, score_slots(self.secret, op, self.tags)))
                    self.guesses_used += 1

    def _fmt_hist(self) -> str:
        lines = []
        for idx, (g, fb) in enumerate(self.history, 1):
            slots = " ".join(f"{i+1}:{g[i]}={fb[i]}" for i in range(self.L))
            lines.append(f"Guess {idx}: {g} -> [{slots}]")
        return "\n".join(lines) if lines else "None yet."

    def prompt_messages(self) -> List[Dict[str, str]]:
        t_ex, t_mv, t_ab = self.tags
        alph = "".join(self.alphabet)
        sys_msg = (
            f"You are a precise {self.L}-slot deductive code-breaker. In <think>...</think>, copy the 3 feedback tags, "
            "track fixed slots, required misplaced symbols, and banned symbols across all turns, "
            f"verify every slot 1..{self.L} of your candidate code, and call `{self.tool_name}({self.arg_name}=...)`."
        )
        rem = self.max_guesses - self.guesses_used
        rules = (
            f"Rules: Non-word code from Alphabet={alph} (length {self.L}). {t_ex} = right symbol & position; "
            f"{t_mv} = symbol in code, wrong position; {t_ab} = symbol not in code (respecting duplicates)."
        )
        if self.midgame:
            user_msg = (
                f"Crack this {self.L}-slot non-word code in the remaining {rem} guesses.\n{rules}\n\n"
                f"Previous guesses & feedback:\n{self._fmt_hist()}\n\n"
                f"Call `{self.tool_name}({self.arg_name})` with a valid {self.L}-character code from {alph}."
            )
        else:
            user_msg = (
                f"Crack this {self.L}-slot secret code in at most {self.max_guesses} guesses.\n{rules}\n\n"
                f"Submit your first {self.L}-character code using `{self.tool_name}({self.arg_name})`."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != self.tool_name:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Expected tool '{self.tool_name}'."}, False
        w = str(args.get(self.arg_name, "")).strip().upper()
        if len(w) != self.L or any(ch not in self.alphabet for ch in w):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Code must be {self.L} chars from {''.join(self.alphabet)}."}, False
        if is_consistent(w, self.history, self.tags):
            self.consistent_moves += 1
        self.valid_moves += 1
        self.guesses_used += 1
        fb = score_slots(self.secret, w, self.tags)
        self.history.append((w, fb))
        self.solved = (w == self.secret)
        slots = [f"{i+1}:{w[i]}={fb[i]}" for i in range(self.L)]
        resp = _shuffle_resp(
            self.rng,
            {"ok": True, "code": w, "feedback": slots, "guesses_left": max(0, self.max_guesses - self.guesses_used), "solved": self.solved},
        )
        return resp, self.solved

    def progress_fraction(self) -> float:
        if self.solved:
            return 1.0
        fixed, req, _ = summarize_ledger(self.history, self.tags, self.L)
        return min(0.85, (len(fixed) + 0.4 * len(req)) / float(self.L))

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.solved or self.guesses_used >= self.max_guesses:
            return None
        t_ex, t_mv, t_ab = self.tags
        if not self.history:
            w = "".join(self.alphabet[: self.L])
            reason = (
                f"Code(len={self.L}), Tags(exact='{t_ex}', moved='{t_mv}', absent='{t_ab}'), solved=false. "
                f"Turn 1 probe covering {self.L} distinct code symbols: {spell_word(w)}. Pick '{w}'."
            )
            return self.tool_name, {self.arg_name: w}, reason
        if len(self.history) == 1 and not self.midgame:
            w = "".join(self.alphabet[-self.L :])
            fixed, req, banned = summarize_ledger(self.history, self.tags, self.L)
            reason = (
                f"Code(len={self.L}), Tags(exact='{t_ex}', moved='{t_mv}', absent='{t_ab}'), solved=false. "
                f"Ledger: {fmt_ledger(fixed, req, banned)}. Probe remaining code symbols: {spell_word(w)}. Pick '{w}'."
            )
            return self.tool_name, {self.arg_name: w}, reason

        fixed, req, banned = summarize_ledger(self.history, self.tags, self.L)
        consistent = [c for c in self.cand_pool if is_consistent(c, self.history, self.tags)]
        if not consistent:
            consistent = [self.secret]
        cand = consistent[0] if len(consistent) <= 2 else self.rng.choice(consistent)
        reason = (
            f"Code(len={self.L}), Tags(exact='{t_ex}', moved='{t_mv}', absent='{t_ab}'), solved=false. "
            f"Ledger: {fmt_ledger(fixed, req, banned)}. "
            f"Verify {cand}: {spell_word(cand)} -> all {self.L} slots consistent. Pick '{cand}'."
        )
        return self.tool_name, {self.arg_name: cand}, reason


# ============================================================
# 3. Clue-Ledger Midgame Filter (80% 4/6/7-letter English words, 20% 4/5/6/7-slot codes)
# ============================================================

class ClueLedgerFilterEnv:
    name = "clue_ledger_filter"

    def __init__(self, seed: int):
        rng = random.Random(seed)
        if rng.random() < 0.20:
            self._inner = MastermindCode5Env(seed=seed + 77, midgame=True)
        else:
            self._inner = SlotFeedbackDeduce467Env(seed=seed + 77, midgame=True)
        self.tool_schema = self._inner.tool_schema
        self.max_turns = self._inner.max_turns

    def __getattr__(self, item):
        return getattr(self._inner, item)


# ============================================================
# 4. Lexical Constraint Search (1-2 turn English word retrieval, 4/5/6/7-letter, disjoint from eval targets!)
# ============================================================

class LexicalConstraintSearchEnv:
    """Pure English lexical constraint-satisfaction search (NOT Wordle!).

    Given explicit positional locks, required misplaced letters, and forbidden letters,
    retrieves a valid 4/5/6/7-letter English word (60% 5-letter from train_words_5,
    strictly disjoint from wordle_eval_targets!), spells it out 1..L, and self-verifies.
    """
    name = "lexical_constraint_search"

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        lex = _get_lexicon()
        self.L = self.rng.choices([4, 5, 6, 7], weights=[0.12, 0.62, 0.16, 0.10], k=1)[0]
        self.pool: List[str] = lex[f"w{self.L}"]
        self.valid_set: Set[str] = lex[f"set{self.L}"]
        self.tool_name, self.arg_name = self.rng.choice(TOOL_VARIANTS)
        self.tool_schema = _make_word_schema(
            self.tool_name, self.arg_name, f"Submit a valid {self.L}-letter English word matching all constraints."
        )
        self.target = self.rng.choice(self.pool)
        # Subtypes: 15% high-entropy opener coverage (no constraints), 25% zero-fixed (req+banned only), 60% mixed fixed+req+banned
        r_sub = self.rng.random()
        self.opener_mode = r_sub < 0.15
        if self.opener_mode:
            openers = [w for w in self.pool[:400] if len(set(w)) == self.L]
            if openers:
                self.target = self.rng.choice(openers)
            self.fixed = {}
            self.req_not_at = {}
            self.banned = set()
        else:
            idxs = list(range(self.L))
            self.rng.shuffle(idxs)
            if r_sub < 0.40:
                n_fixed = 0
                n_req = self.rng.choice([1, 2, 2])
            else:
                n_fixed = self.rng.choice([1, 2, 2, 3]) if self.L >= 5 else self.rng.choice([1, 2])
                n_req = self.rng.choice([0, 1, 1, 2])
            self.fixed = {i + 1: self.target[i] for i in idxs[:n_fixed]}

            rem_idxs = [i for i in idxs[n_fixed:]]
            self.req_not_at = {}
            for i in rem_idxs[:n_req]:
                ch = self.target[i]
                wrong_slots = [p + 1 for p in range(self.L) if self.target[p] != ch]
                if wrong_slots:
                    self.req_not_at.setdefault(ch, set()).add(self.rng.choice(wrong_slots))

            # Sample 5..11 common absent letters NOT in self.target
            common = [c for c in "ETAOINSHRDLCUMWFGYPBVK" if c not in self.target]
            self.rng.shuffle(common)
            self.banned = set(common[: self.rng.randint(5, min(11, len(common)))])

        self.max_turns = 2
        self.valid_moves = 0
        self.invalid_moves = 0
        self.consistent_moves = 0
        self.solved = False

    def _matches(self, w: str) -> bool:
        if len(w) != self.L or w not in self.valid_set:
            return False
        if self.opener_mode:
            return len(set(w)) == self.L
        for pos1, ch in self.fixed.items():
            if w[pos1 - 1] != ch:
                return False
        for ch, bad_slots in self.req_not_at.items():
            if ch not in w:
                return False
            for p1 in bad_slots:
                if w[p1 - 1] == ch:
                    return False
        if any(ch in self.banned for ch in w):
            return False
        return True

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise English lexical-constraint solver. In <think>...</think>, maintain an explicit constraint ledger "
            "(fixed slots, required letters & forbidden positions, banned letters), spell out your candidate word letter-by-letter "
            f"(1..{self.L}) to verify zero violations, and call `{self.tool_name}({self.arg_name}=...)`."
        )
        if self.opener_mode:
            user_msg = (
                f"Pick a valid {self.L}-letter English word with {self.L} distinct common letters (high letter-coverage opener).\n"
                f"Submit your word using `{self.tool_name}({self.arg_name})`."
            )
            return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        fx_s = ", ".join(f"slot {k}='{v}'" for k, v in sorted(self.fixed.items())) or "none"
        rq_s = ", ".join(
            f"contains '{ch}' (NOT at slot {sorted(ps)})" for ch, ps in sorted(self.req_not_at.items())
        ) or "none"
        bn_s = ", ".join(sorted(self.banned)) or "none"
        user_msg = (
            f"Find ANY valid {self.L}-letter English word satisfying all lexical constraints:\n"
            f"- Fixed positions (1-indexed 1..{self.L}): {fx_s}\n"
            f"- Required misplaced letters: {rq_s}\n"
            f"- Banned letters (must NOT appear): {{{bn_s}}}\n\n"
            f"Call `{self.tool_name}({self.arg_name})` with a verified {self.L}-letter English word."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != self.tool_name:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Expected tool '{self.tool_name}'."}, False
        w = str(args.get(self.arg_name, "")).strip().upper()
        if len(w) != self.L or not w.isalpha():
            self.invalid_moves += 1
            return {"ok": False, "error": f"Must be a {self.L}-letter alphabetic word."}, False
        if w not in self.valid_set:
            self.invalid_moves += 1
            return {"ok": False, "error": f"'{w}' is not a valid {self.L}-letter English word."}, False
        self.valid_moves += 1
        if self._matches(w):
            self.consistent_moves += 1
            self.solved = True
            return {"ok": True, "word": w, "verified": True, "solved": True}, True
        # Give specific violation feedback for turn-2 recovery
        errs = []
        for pos1, ch in self.fixed.items():
            if w[pos1 - 1] != ch:
                errs.append(f"slot {pos1} is '{w[pos1-1]}' != '{ch}'")
        for ch, bad_slots in self.req_not_at.items():
            if ch not in w:
                errs.append(f"missing required '{ch}'")
            elif any(w[p1 - 1] == ch for p1 in bad_slots):
                errs.append(f"'{ch}' placed in forbidden slot")
        bad_used = sorted(set(w) & self.banned)
        if bad_used:
            errs.append(f"uses banned {bad_used}")
        return {"ok": True, "word": w, "violations": errs, "solved": False}, False

    def progress_fraction(self) -> float:
        return 1.0 if self.solved else 0.0

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.solved:
            return None
        w = self.target
        if self.opener_mode:
            reason = (
                f"Word(len={self.L}), solved=false. "
                f"Turn 1 opener with {self.L} distinct common English letters: {spell_word(w)}. Pick '{w}'."
            )
            return self.tool_name, {self.arg_name: w}, reason
        # 30% of time show 1 realistic near-miss rejection in <think>
        rej_note = ""
        if self.banned and self.rng.random() < 0.30:
            near = next(
                (
                    c for c in self.pool[:250]
                    if c != w and (not self.fixed or all(c[p - 1] == ch for p, ch in list(self.fixed.items())[:1])) and any(x in self.banned for x in c)
                ),
                None,
            )
            if near:
                bad_c = next(x for x in near if x in self.banned)
                rej_note = f"Reject {near} ({spell_word(near)}, contains banned '{bad_c}'). "
        reason = (
            f"Word(len={self.L}), solved=false. "
            f"Ledger: {fmt_ledger(self.fixed, self.req_not_at, self.banned)}. "
            f"{rej_note}Verify {w}: {spell_word(w)} -> fixed/req/banned all OK. Pick '{w}'."
        )
        return self.tool_name, {self.arg_name: w}, reason


# ============================================================
# 5. Word Ladder Edit (4/5/6-letter single-letter edits, disjoint from eval targets!)
# ============================================================

class WordLadderEditEnv:
    name = "word_ladder_edit"

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        lex = _get_lexicon()
        self.L = self.rng.choices([4, 5, 6], weights=[0.25, 0.55, 0.20], k=1)[0]
        self.pool: List[str] = lex[f"w{self.L}"]
        self.valid_set: Set[str] = lex[f"set{self.L}"]
        self.tool_name, self.arg_name = "step_word", "word"
        self.tool_schema = _make_word_schema(
            self.tool_name, self.arg_name, f"Submit the next {self.L}-letter word differing by exactly 1 letter."
        )
        # Build a guaranteed 2..3-step ladder via BFS on a small subset
        start = self.rng.choice(self.pool[:1200])
        path = self._find_ladder(start, target_len=self.rng.choice([2, 3]))
        self.start = path[0]
        self.goal = path[-1]
        self.cur = self.start
        self.opt_path = path[1:]
        self.max_turns = len(self.opt_path) + 2
        self.valid_moves = 0
        self.invalid_moves = 0
        self.consistent_moves = 0
        self.solved = False

    def _neighbors(self, w: str) -> List[str]:
        out = []
        for i in range(self.L):
            for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                if c != w[i]:
                    nw = w[:i] + c + w[i + 1 :]
                    if nw in self.valid_set:
                        out.append(nw)
        return out

    def _find_ladder(self, start: str, target_len: int) -> List[str]:
        for _ in range(15):
            cur_p = [start]
            seen = {start}
            for _s in range(target_len):
                nbs = [w for w in self._neighbors(cur_p[-1]) if w not in seen]
                if not nbs:
                    break
                nxt = self.rng.choice(nbs)
                cur_p.append(nxt); seen.add(nxt)
            if len(cur_p) >= 2 and cur_p[-1] != start:
                return cur_p
            start = self.rng.choice(self.pool[:1200])
        return [start, start]

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise English word-ladder solver. Change exactly ONE letter per step into another valid "
            f"{self.L}-letter English word. In <think>...</think>, spell current and candidate words 1..{self.L} "
            "to confirm exactly 1 letter differs, and call `step_word(word=...)`."
        )
        user_msg = (
            f"Transform {self.start} ({spell_word(self.start)}) into {self.goal} ({spell_word(self.goal)}) "
            f"by changing exactly 1 letter at a time into valid {self.L}-letter English words.\n"
            f"Call `step_word(word)`."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name != self.tool_name:
            self.invalid_moves += 1
            return {"ok": False, "error": "Expected tool 'step_word'."}, False
        w = str(args.get("word", "")).strip().upper()
        if len(w) != self.L or w not in self.valid_set:
            self.invalid_moves += 1
            return {"ok": False, "error": f"'{w}' is not a valid {self.L}-letter English word."}, False
        diffs = sum(a != b for a, b in zip(self.cur, w))
        if diffs != 1:
            self.invalid_moves += 1
            return {"ok": False, "error": f"'{w}' differs from '{self.cur}' in {diffs} letters (must be 1)."}, False
        self.valid_moves += 1
        self.consistent_moves += 1
        self.cur = w
        self.solved = (w == self.goal)
        return {"ok": True, "current": self.cur, "goal": self.goal, "solved": self.solved}, self.solved

    def progress_fraction(self) -> float:
        if self.solved:
            return 1.0
        same = sum(a == b for a, b in zip(self.cur, self.goal))
        return min(0.85, same / self.L)

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.solved or not self.opt_path:
            return None
        nxt = self.opt_path.pop(0)
        diff_pos = next((i + 1 for i in range(self.L) if self.cur[i] != nxt[i]), 1)
        reason = (
            f"Word ladder {self.cur}->{self.goal} (solved=false). "
            f"Current: {spell_word(self.cur)}. Change slot {diff_pos} ('{self.cur[diff_pos-1]}'->'{nxt[diff_pos-1]}'): "
            f"{spell_word(nxt)} (valid, 1-letter edit). Pick '{nxt}'."
        )
        return self.tool_name, {"word": nxt}, reason


# ============================================================
# 6. Hangman Multi-Probe (4/5/6/7-letter English deduction, disjoint from eval targets!)
# ============================================================

class HangmanMultiProbeEnv:
    name = "hangman_multi_probe"

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        lex = _get_lexicon()
        self.L = self.rng.choices([4, 5, 6, 7], weights=[0.15, 0.45, 0.25, 0.15], k=1)[0]
        self.pool: List[str] = lex[f"w{self.L}"]
        self.valid_set: Set[str] = lex[f"set{self.L}"]
        self.secret = self.rng.choice(self.pool[:1500])
        self.revealed: Set[str] = set()
        self.missed: Set[str] = set()
        # Reveal 1..2 initial letters so episodes stay compact (3..5 turns)
        init_chars = self.rng.sample(sorted(set(self.secret)), k=min(2, len(set(self.secret)) - 1))
        self.revealed.update(init_chars)
        self.tool_schema = [
            {
                "name": "probe_letter",
                "description": "Test a single uppercase letter A-Z.",
                "parameters": {"type": "object", "properties": {"letter": {"type": "string"}}, "required": ["letter"]},
            },
            {
                "name": "solve_word",
                "description": f"Submit the complete {self.L}-letter English word.",
                "parameters": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]},
            },
        ]
        self.max_turns = 6
        self.valid_moves = 0
        self.invalid_moves = 0
        self.consistent_moves = 0
        self.solved = False

    def _mask_str(self) -> str:
        return " ".join(f"{i+1}:{ch if ch in self.revealed else '_'}" for i, ch in enumerate(self.secret))

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a sharp Hangman deduction agent. In <think>...</think>, inspect the revealed pattern and missed letters, "
            "either probe a high-information unguessed letter with `probe_letter(letter=...)` or submit the verified "
            f"{self.L}-letter word with `solve_word(word=...)`."
        )
        user_msg = (
            f"Deduce the hidden {self.L}-letter English word.\n"
            f"Pattern: [{self._mask_str()}]\n"
            f"Missed letters: {sorted(self.missed)}\n\n"
            f"Call `probe_letter(letter)` or `solve_word(word)`."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def _consistent_pool(self) -> List[str]:
        out = []
        for w in self.pool:
            if any(c in self.missed for c in w):
                continue
            ok = True
            for i, ch in enumerate(w):
                if self.secret[i] in self.revealed:
                    if ch != self.secret[i]:
                        ok = False; break
                else:
                    if ch in self.revealed:
                        ok = False; break
            if ok:
                out.append(w)
        return out

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if tool_name == "probe_letter":
            ch = str(args.get("letter", "")).strip().upper()
            if len(ch) != 1 or not ch.isalpha():
                self.invalid_moves += 1
                return {"ok": False, "error": "Provide a single letter A-Z."}, False
            self.valid_moves += 1
            if ch not in self.revealed and ch not in self.missed:
                self.consistent_moves += 1
            if ch in self.secret:
                self.revealed.add(ch)
                hit = True
            else:
                self.missed.add(ch)
                hit = False
            self.solved = all(c in self.revealed for c in self.secret)
            return {"ok": True, "letter": ch, "in_word": hit, "pattern": self._mask_str(), "missed": sorted(self.missed), "solved": self.solved}, self.solved
        elif tool_name == "solve_word":
            w = str(args.get("word", "")).strip().upper()
            if len(w) != self.L or w not in self.valid_set:
                self.invalid_moves += 1
                return {"ok": False, "error": f"'{w}' is not a valid {self.L}-letter English word."}, False
            self.valid_moves += 1
            if not any(c in self.missed for c in w):
                self.consistent_moves += 1
            self.solved = (w == self.secret)
            return {"ok": True, "word": w, "solved": self.solved}, self.solved
        self.invalid_moves += 1
        return {"ok": False, "error": f"Unknown tool '{tool_name}'."}, False

    def progress_fraction(self) -> float:
        if self.solved:
            return 1.0
        return min(0.85, sum(c in self.revealed for c in self.secret) / self.L)

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.solved:
            return None
        cands = self._consistent_pool()
        if len(cands) <= 2 or all(c in self.revealed for c in self.secret):
            w = self.secret if self.secret in cands else cands[0]
            reason = (
                f"Hangman len={self.L}, pattern=[{self._mask_str()}], missed={sorted(self.missed)} (cands={len(cands)}). "
                f"Verify {w}: {spell_word(w)} -> exact match. Submit '{w}'."
            )
            return "solve_word", {"word": w}, reason
        freq = Counter(ch for w in cands[:200] for ch in set(w) if ch not in self.revealed and ch not in self.missed)
        ch = freq.most_common(1)[0][0] if freq else next(c for c in self.secret if c not in self.revealed)
        reason = (
            f"Hangman len={self.L}, pattern=[{self._mask_str()}], missed={sorted(self.missed)} (cands={len(cands)}). "
            f"Highest-split unguessed letter is '{ch}'. Probe '{ch}'."
        )
        return "probe_letter", {"letter": ch}, reason


# ============================================================
# 7. Spelling & Character-Index Verification (Pure English Literacy, Disjoint from Eval Targets!)
# ============================================================

class SpellingIndexVerifyEnv:
    """1-turn uppercase spelling, positional indexing, and letter-filter verification across ~14k words."""
    name = "spelling_index_verify"

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        lex = _get_lexicon()
        self.mode = self.rng.choice(["pick_valid", "pos_letter"])
        self.L = self.rng.choices([4, 5, 6, 7], weights=[0.10, 0.70, 0.12, 0.08], k=1)[0]
        pool = lex["valid5_non_eval"] if self.L == 5 else lex[f"w{self.L}"]
        self.word = self.rng.choice(pool)
        self.max_turns = 1
        self.valid_moves = 0
        self.invalid_moves = 0
        self.consistent_moves = 0
        self.solved = False

        if self.mode == "pos_letter":
            self.q_pos = self.rng.randint(1, self.L)
            self.answer = self.word[self.q_pos - 1]
            self.tool_schema = [
                {
                    "name": "answer_letter",
                    "description": "Return the exact uppercase letter at the requested 1-indexed position.",
                    "parameters": {"type": "object", "properties": {"letter": {"type": "string"}}, "required": ["letter"]},
                }
            ]
        else:
            # Give 4 candidate words where exactly 1 satisfies a stated positional + exclusion rule!
            self.q_pos = self.rng.randint(1, self.L)
            self.req_ch = self.word[self.q_pos - 1]
            self.ban_ch = self.rng.choice([c for c in "ETAOINSHRDL" if c not in self.word])
            distractors = []
            for _ in range(80):
                d = self.rng.choice(pool)
                if d != self.word and (d[self.q_pos - 1] != self.req_ch or self.ban_ch in d):
                    distractors.append(d)
                if len(distractors) == 3:
                    break
            self.options = [self.word] + distractors
            self.rng.shuffle(self.options)
            self.answer = self.word
            self.tool_schema = _make_word_schema("select_word", "word", "Select the candidate word satisfying the rule.")

    def prompt_messages(self) -> List[Dict[str, str]]:
        if self.mode == "pos_letter":
            sys_msg = (
                "You are a precise character-level spelling verifier. In <think>...</think>, spell the word "
                f"letter-by-letter (1..{self.L}), read the requested slot, and call `answer_letter(letter=...)`."
            )
            user_msg = f"Spell the {self.L}-letter English word '{self.word}' and return letter #{self.q_pos} (1-indexed) using `answer_letter`."
        else:
            sys_msg = (
                "You are a precise lexical filter. In <think>...</think>, spell each candidate word letter-by-letter "
                f"(1..{self.L}), reject any word violating the rule, and call `select_word(word=...)`."
            )
            user_msg = (
                f"Candidates ({self.L} letters): {', '.join(self.options)}.\n"
                f"Rule: slot {self.q_pos} must be '{self.req_ch}' AND letter '{self.ban_ch}' is banned.\n"
                f"Call `select_word(word)` with the matching word."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if self.mode == "pos_letter":
            val = str(args.get("letter", "")).strip().upper()
            self.valid_moves += 1
            self.solved = (tool_name == "answer_letter" and val == self.answer)
            if self.solved:
                self.consistent_moves += 1
            return {"ok": True, "letter": val, "solved": self.solved}, self.solved
        val = str(args.get("word", "")).strip().upper()
        self.valid_moves += 1
        self.solved = (tool_name == "select_word" and val == self.answer)
        if self.solved:
            self.consistent_moves += 1
        return {"ok": True, "word": val, "solved": self.solved}, self.solved

    def progress_fraction(self) -> float:
        return 1.0 if self.solved else 0.0

    def expert_step(self) -> Optional[Tuple[str, Dict[str, Any], str]]:
        if self.solved:
            return None
        if self.mode == "pos_letter":
            reason = f"Spell {self.word}: {spell_word(self.word)}. Slot {self.q_pos} is '{self.answer}'."
            return "answer_letter", {"letter": self.answer}, reason
        checks = []
        for opt in self.options:
            if opt == self.answer:
                checks.append(f"{opt}({spell_word(opt)})->OK")
            elif opt[self.q_pos - 1] != self.req_ch:
                checks.append(f"{opt}[{self.q_pos}={opt[self.q_pos-1]}!= '{self.req_ch}']->NO")
            else:
                checks.append(f"{opt}[has '{self.ban_ch}']->NO")
        reason = f"Filter slot {self.q_pos}='{self.req_ch}', ban '{self.ban_ch}': {'; '.join(checks)}. Pick '{self.answer}'."
        return "select_word", {"word": self.answer}, reason


# ============================================================
# Unified Factory & Trajectory Generator (Strictly Zero Wordle!)
# ============================================================

LEXICAL_ENV_FAMILIES = [
    "slot_feedback_deduce_467",
    "clue_ledger_filter",
    "mastermind_code_5",
    "lexical_constraint_search",
    "word_ladder_edit",
    "hangman_multi_probe",
    "spelling_index_verify",
]


def make_lexical_env(family: str, seed: int):
    if family == "slot_feedback_deduce_467":
        return SlotFeedbackDeduce467Env(seed=seed)
    elif family == "clue_ledger_filter":
        return ClueLedgerFilterEnv(seed=seed)
    elif family == "mastermind_code_5":
        return MastermindCode5Env(seed=seed)
    elif family == "lexical_constraint_search":
        return LexicalConstraintSearchEnv(seed=seed)
    elif family == "word_ladder_edit":
        return WordLadderEditEnv(seed=seed)
    elif family == "hangman_multi_probe":
        return HangmanMultiProbeEnv(seed=seed)
    elif family == "spelling_index_verify":
        return SpellingIndexVerifyEnv(seed=seed)
    else:
        raise ValueError(f"Unknown lexical family: {family}")


def generate_lexical_trajectory(
    family: str,
    seed: int,
    include_error_recovery: bool = False,
) -> Tuple[List[Dict[str, str]], List[dict]]:
    rng = random.Random(seed)
    env = make_lexical_env(family, seed=seed)
    msgs = env.prompt_messages()
    tools = env.tool_schema

    did_err = False
    for _ in range(env.max_turns):
        exp = env.expert_step()
        if exp is None:
            break
        tname, targs, reason = exp
        if include_error_recovery and not did_err and family in ("lexical_constraint_search", "slot_feedback_deduce_467") and rng.random() < 0.25:
            did_err = True
            bad_w = "QXJZV"[: getattr(env, "L", 5)]
            msgs.append({"role": "assistant", "content": f"<think>\nTrying quick candidate '{bad_w}'.\n</think>\n{fmt_tool_call(tname, {list(targs.keys())[0]: bad_w})}"})
            resp, _ = env.step(tname, {list(targs.keys())[0]: bad_w})
            msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})
            continue

        asst = f"<think>\n{reason}\n</think>\n{fmt_tool_call(tname, targs)}"
        msgs.append({"role": "assistant", "content": asst})
        resp, solved = env.step(tname, targs)
        msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})
        if solved:
            msgs.append({"role": "assistant", "content": "<think>\nVerified solved=true.\n</think>\nSolved!"})
            break

    return msgs, tools
