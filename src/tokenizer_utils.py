"""Gemma 3 tokenizer loader (built-in HF AutoTokenizer) and chat/tool-call formatting helpers.

Uses `transformers.AutoTokenizer.from_pretrained("unsloth/gemma-3-270m-it")` directly so the exact
same built-in tokenizer object works across data prep, MaxText, and Tunix `VanillaRollout`/`Sampler`.
"""
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from transformers import AutoTokenizer

GEMMA3_TOKENIZER_ID = "unsloth/gemma-3-270m-it"
GEMMA3_VOCAB_SIZE = 262_144

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant capable of step-by-step reasoning and tool use."
)

IM_START_TOKEN = "<start_of_turn>"
IM_END_TOKEN = "<end_of_turn>"
EOT_TOKEN = "<eos>"


def load_gemma3_tokenizer(model_id: str = GEMMA3_TOKENIZER_ID):
    """Load the official Gemma 3 270M tokenizer via Transformers `AutoTokenizer`."""
    tok = AutoTokenizer.from_pretrained(model_id)
    assert tok.pad_token_id == 0 and tok.convert_tokens_to_ids(EOT_TOKEN) == 1, (
        f"Unexpected Gemma 3 special token IDs from {model_id}"
    )
    return tok


def sanitize_token_ids(ids: List[int], unk_id: int = 3) -> List[int]:
    """Clamp any multimodal-only ID (>= 262,144) to unk_id for the text-only 270M vocab."""
    if any(t >= GEMMA3_VOCAB_SIZE for t in ids):
        return [t if t < GEMMA3_VOCAB_SIZE else unk_id for t in ids]
    return ids


def encode_text(tok, text: str) -> List[int]:
    """Encode a string without adding BOS/EOS and clamp IDs to the 262,144 text vocab."""
    return sanitize_token_ids(tok.encode(text, add_special_tokens=False), tok.unk_token_id)


def format_system_prompt(
    tools: Optional[List[Dict[str, Any]]] = None,
    custom_system: Optional[str] = None,
) -> str:
    base = custom_system.strip() if custom_system else DEFAULT_SYSTEM_PROMPT
    if not tools:
        return base
    tools_json = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
    return (
        f"{base}\n\n"
        f"Available tools:\n<tools>\n{tools_json}\n</tools>\n\n"
        "When calling a tool, emit a JSON object inside <tool_call></tool_call> tags:\n"
        '<tool_call>\n{"name": "tool_name", "arguments": {"arg": "value"}}\n</tool_call>\n'
        "If no available tool can help or required parameters are missing, reply directly without calling a tool."
    )


def format_chat(
    messages: List[Dict[str, str]],
    tools: Optional[List[Dict[str, Any]]] = None,
    add_generation_prompt: bool = False,
) -> str:
    """Format multi-turn chat messages with Gemma 3 `<start_of_turn>` / `<end_of_turn>` tags."""
    parts = []
    has_system = len(messages) > 0 and messages[0].get("role") == "system"
    if not has_system:
        sys_text = format_system_prompt(tools=tools)
        parts.append(f"{IM_START_TOKEN}system\n{sys_text}{IM_END_TOKEN}\n")
    for m in messages:
        role = m["role"]
        content = m["content"]
        if role == "system" and tools and "<tools>" not in content:
            content = format_system_prompt(tools=tools, custom_system=content)
        parts.append(f"{IM_START_TOKEN}{role}\n{content}{IM_END_TOKEN}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START_TOKEN}assistant\n")
    return "".join(parts)


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def tokenize_chat_with_assistant_mask(
    tok,
    messages: List[Dict[str, str]],
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[int], List[bool]]:
    """Tokenize chat messages and return `(token_ids, is_assistant_mask)`."""
    im_start = tok.convert_tokens_to_ids(IM_START_TOKEN)
    im_end = tok.convert_tokens_to_ids(IM_END_TOKEN)
    nl_ids = encode_text(tok, "\n")

    ep_ids: List[int] = []
    ep_mask: List[bool] = []
    sys_added = False
    for m in messages:
        role, content = m["role"], m["content"]
        if role == "system" and tools and not sys_added:
            sys_added = True
            content = format_system_prompt(tools=tools, custom_system=content)
        header_ids = [im_start] + encode_text(tok, f"{role}\n")
        body_ids = encode_text(tok, content)
        tail_ids = [im_end] + nl_ids
        is_asst = role == "assistant"
        ep_ids.extend(header_ids)
        ep_mask.extend([False] * len(header_ids))
        ep_ids.extend(body_ids)
        ep_mask.extend([is_asst] * len(body_ids))
        ep_ids.extend(tail_ids)
        ep_mask.extend([is_asst] * len(tail_ids))
    return ep_ids, ep_mask


def parse_tool_calls(text: str) -> Tuple[List[Dict[str, Any]], int]:
    """Return `(parsed_calls, num_malformed)` from `<tool_call>...</tool_call>` blocks."""
    calls: List[Dict[str, Any]] = []
    malformed = 0
    for raw in TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(raw.strip())
            items = obj if isinstance(obj, list) else [obj]
            for item in items:
                if not isinstance(item, dict) or "name" not in item:
                    malformed += 1
                    continue
                args = item.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    calls.append({"name": str(item["name"]), "arguments": args})
                else:
                    malformed += 1
        except Exception:
            malformed += 1
    return calls, malformed
