"""Clean English wordlists with strict train/eval isolation for Wordle zero-shot evaluation.

Builds and caches `~/data/general_agent/wordlists.json` from `wordfreq` + NLTK `wordnet` + `words`.
Guarantees:
  - `wordle_eval_targets`: 300 common everyday 5-letter English words (NEVER used as targets in any
    synthetic training environment: word_pattern, hangman_deduce, or word_ladder).
  - `wordle_valid_guesses`: ~12,600 valid 5-letter English words (for fair Wordle evaluation of
    both MiniAgent and Gemma 4 E2B-it).
  - `train_words_{4,5,6,7}`: common 4..7-letter English words strictly disjoint from `wordle_eval_targets`.
"""
import json
import os
import random
from typing import Dict, List, Set

DEFAULT_CACHE_PATH = os.environ.get(
    "WORDLE_WORDLISTS_PATH", os.path.expanduser("~/data/wordle_218m/wordlists.json")
)

_WORDLIST_SINGLETON: Dict[str, List[str]] = {}


def _build_wordlists(cache_path: str = DEFAULT_CACHE_PATH) -> Dict[str, List[str]]:
    import nltk
    from nltk.corpus import wordnet as wn
    from nltk.corpus import words as nw
    from wordfreq import top_n_list

    for corp in ("wordnet", "words"):
        try:
            nltk.data.find(f"corpora/{corp}")
        except LookupError:
            nltk.download(corp, quiet=True)

    # Pure lowercase ASCII non-proper-noun WordNet lemmas by length
    wn_by_len: Dict[int, Set[str]] = {L: set() for L in (4, 5, 6, 7)}
    for syn in wn.all_synsets():
        if syn.instance_hypernyms():
            continue
        for lemma in syn.lemmas():
            w = lemma.name()
            L = len(w)
            if L in wn_by_len and w.isalpha() and w.isascii() and w.islower():
                wn_by_len[L].add(w)

    top_words = top_n_list("en", 80000)
    common_by_len: Dict[int, List[str]] = {L: [] for L in (4, 5, 6, 7)}
    wf5_set: Set[str] = set()
    for w in top_words:
        L = len(w)
        if L in common_by_len and w.isalpha() and w.isascii() and w.islower():
            if L == 5:
                wf5_set.add(w)
            if w in wn_by_len[L]:
                common_by_len[L].append(w)

    # Valid 5-letter guess dictionary (~12.6k words + standard Wordle openers)
    nw5 = {
        w.lower()
        for w in nw.words()
        if len(w) == 5 and w.isalpha() and w.isascii() and w.islower()
    }
    standard_openers = {
        "salet", "reast", "crate", "trace", "slate", "crane", "slant", "carte",
        "carle", "slane", "adieu", "audio", "roate", "soare", "stare", "raise",
        "irate", "arose", "tares", "orate", "lares", "rales", "tales", "snare",
    }
    valid5 = sorted(wf5_set | wn_by_len[5] | nw5 | standard_openers)

    # Select 300 clean everyday 5-letter Wordle eval targets from top 1500 common 5-letter words
    # (prefer non-trivial singular/base words, matching NYT Wordle answer distribution)
    pool5 = [
        w for w in common_by_len[5][:1800]
        if not (w.endswith("s") and not w.endswith(("ss", "us", "is")))
    ]
    rng = random.Random(20260405)
    pool5_shuffled = list(pool5[:1200])
    rng.shuffle(pool5_shuffled)
    wordle_eval_targets = sorted(pool5_shuffled[:300])
    eval_target_set = set(wordle_eval_targets)

    # Strictly remove all Wordle eval targets from training 5-letter words!
    train_words_5 = [w for w in common_by_len[5] if w not in eval_target_set]
    assert eval_target_set.isdisjoint(set(train_words_5)), "Contamination detected!"

    data = {
        "wordle_eval_targets": wordle_eval_targets,
        "wordle_valid_guesses": valid5,
        "train_words_4": common_by_len[4][:2500],
        "train_words_5": train_words_5[:2500],
        "train_words_6": common_by_len[6][:3000],
        "train_words_7": common_by_len[7][:2500],
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, cache_path)
    return data


def load_wordlists(cache_path: str = DEFAULT_CACHE_PATH) -> Dict[str, List[str]]:
    global _WORDLIST_SINGLETON
    if _WORDLIST_SINGLETON:
        return _WORDLIST_SINGLETON
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            _WORDLIST_SINGLETON = json.load(f)
    else:
        _WORDLIST_SINGLETON = _build_wordlists(cache_path)
    assert set(_WORDLIST_SINGLETON["wordle_eval_targets"]).isdisjoint(
        set(_WORDLIST_SINGLETON["train_words_5"])
    )
    return _WORDLIST_SINGLETON


if __name__ == "__main__":
    wl = load_wordlists()
    for k, v in wl.items():
        print(f"{k:22s}: {len(v):6d}  sample={v[:8]}")
