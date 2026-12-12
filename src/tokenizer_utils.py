import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant capable of step-by-step reasoning and tool use."
)

TOOL_SYSTEM_TEMPLATE = """You are a helpful AI assistant capable of step-by-step reasoning and tool use.

Available tools:
<tools>
{tools_json}
</tools>

When calling a tool, emit a JSON object inside <tool_call></tool_call> tags:
<tool_call>
{{"name": "tool_name", "arguments": {{"arg": "value"}}}}
</tool_call>
If no available tool can help or required parameters are missing, reply directly without calling a tool."""


class MiniAgentTokenizer:
    """Official Gemma 3 270M SentencePiece BPE tokenizer (vocab_size=262,144)."""

    PAD_TOKEN = "<pad>"
    EOT_TOKEN = "<eos>"
    BOS_TOKEN = "<bos>"
    UNK_TOKEN = "<unk>"
    IM_START_TOKEN = "<start_of_turn>"
    IM_END_TOKEN = "<end_of_turn>"
    MODEL_VOCAB_SIZE = 262144

    def __init__(self, tok_dir: str = os.path.expanduser("~/data/sudoku_gemma3_270m/tokenizer")):
        os.makedirs(tok_dir, exist_ok=True)
        local_tok = os.path.join(tok_dir, "tokenizer.json")
        if not os.path.exists(local_tok):
            dl = hf_hub_download("unsloth/gemma-3-270m-it", "tokenizer.json")
            with open(dl, "rb") as src, open(local_tok, "wb") as dst:
                dst.write(src.read())
        self.tok = Tokenizer.from_file(local_tok)
        self.vocab_size = self.MODEL_VOCAB_SIZE
        self.pad_id = self.tok.token_to_id(self.PAD_TOKEN)
        self.eot_id = self.tok.token_to_id(self.EOT_TOKEN)
        self.bos_id = self.tok.token_to_id(self.BOS_TOKEN)
        self.unk_id = self.tok.token_to_id(self.UNK_TOKEN)
        self.im_start_id = self.tok.token_to_id(self.IM_START_TOKEN)
        self.im_end_id = self.tok.token_to_id(self.IM_END_TOKEN)
        assert (
            self.pad_id == 0
            and self.eot_id == 1
            and self.bos_id == 2
            and self.unk_id == 3
            and self.im_start_id == 105
            and self.im_end_id == 106
        ), (
            f"Unexpected Gemma 3 special IDs: pad={self.pad_id}, eos={self.eot_id}, "
            f"bos={self.bos_id}, unk={self.unk_id}, start={self.im_start_id}, end={self.im_end_id}"
        )

    def _sanitize_ids(self, ids: List[int]) -> List[int]:
        vmax = self.vocab_size
        # Guard against multimodal-only token id 262144 (<image_soft_token>) outside text vocab [0, 262143]
        if any(t >= vmax for t in ids):
            return [t if t < vmax else self.unk_id for t in ids]
        return ids

    def encode(self, text: str) -> List[int]:
        return self._sanitize_ids(self.tok.encode(text, add_special_tokens=False).ids)

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        return [self._sanitize_ids(e.ids) for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)

    @staticmethod
    def format_system_prompt(tools: Optional[List[Dict[str, Any]]] = None, custom_system: Optional[str] = None) -> str:
        base = custom_system.strip() if custom_system else DEFAULT_SYSTEM_PROMPT
        if tools:
            tools_json = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
            return (
                f"{base}\n\n"
                f"Available tools:\n<tools>\n{tools_json}\n</tools>\n\n"
                "When calling a tool, emit a JSON object inside <tool_call></tool_call> tags:\n"
                "<tool_call>\n{\"name\": \"tool_name\", \"arguments\": {\"arg\": \"value\"}}\n</tool_call>\n"
                "If no available tool can help or required parameters are missing, reply directly without calling a tool."
            )
        return base

    def format_chat(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = False,
    ) -> str:
        parts = []
        has_system = len(messages) > 0 and messages[0].get("role") == "system"
        if not has_system:
            sys_text = self.format_system_prompt(tools=tools)
            parts.append(f"{self.IM_START_TOKEN}system\n{sys_text}{self.IM_END_TOKEN}\n")
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role == "system" and tools and "<tools>" not in content:
                content = self.format_system_prompt(tools=tools, custom_system=content)
            parts.append(f"{self.IM_START_TOKEN}{role}\n{content}{self.IM_END_TOKEN}\n")
        if add_generation_prompt:
            parts.append(f"{self.IM_START_TOKEN}assistant\n")
        return "".join(parts)

    def encode_sft_example(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_len: int = 2048,
    ) -> Tuple[List[int], List[int]]:
        """Encode conversation into (input_ids, loss_mask) with loss_mask=1 ONLY on assistant turns."""
        ids: List[int] = []
        mask: List[int] = []

        has_system = len(messages) > 0 and messages[0].get("role") == "system"
        full_msgs = list(messages)
        if not has_system:
            full_msgs = [{"role": "system", "content": self.format_system_prompt(tools=tools)}] + full_msgs
        elif tools and "<tools>" not in full_msgs[0]["content"]:
            full_msgs[0] = {"role": "system", "content": self.format_system_prompt(tools=tools, custom_system=full_msgs[0]["content"])}

        nl_ids = self.encode("\n")

        for m in full_msgs:
            role = m["role"]
            content = m["content"]
            header_ids = [self.im_start_id] + self.encode(f"{role}\n")
            content_ids = self.encode(content)
            end_ids = [self.im_end_id] + nl_ids

            if role == "assistant":
                ids.extend(header_ids)
                mask.extend([0] * len(header_ids))
                ids.extend(content_ids)
                mask.extend([1] * len(content_ids))
                ids.append(self.im_end_id)
                mask.append(1)
                ids.extend(nl_ids)
                mask.extend([0] * len(nl_ids))
            else:
                turn_ids = header_ids + content_ids + end_ids
                ids.extend(turn_ids)
                mask.extend([0] * len(turn_ids))

            if len(ids) >= max_len:
                break

        return ids[:max_len], mask[:max_len]


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def parse_tool_calls(text: str) -> Tuple[List[Dict[str, Any]], int]:
    """Return (parsed_calls, num_malformed). Each call has {name, arguments}."""
    matches = TOOL_CALL_RE.findall(text)
    calls = []
    malformed = 0
    for raw in matches:
        raw = raw.strip()
        try:
            obj = json.loads(raw)
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict) and "name" in item:
                        args = item.get("arguments", {})
                        if isinstance(args, str):
                            args = json.loads(args)
                        if isinstance(args, dict):
                            calls.append({"name": str(item["name"]), "arguments": args})
                        else:
                            malformed += 1
                    else:
                        malformed += 1
            elif isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    calls.append({"name": str(obj["name"]), "arguments": args})
                else:
                    malformed += 1
            else:
                malformed += 1
        except Exception:
            malformed += 1
    return calls, malformed


def extract_think_and_response(text: str) -> Tuple[Optional[str], str]:
    m = THINK_RE.search(text)
    if m:
        think = m.group(1).strip()
        rest = (text[: m.start()] + text[m.end() :]).strip()
        return think, rest
    return None, text.strip()
