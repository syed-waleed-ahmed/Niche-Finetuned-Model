"""Shared prompt construction.

Training and inference MUST build prompts identically, otherwise the model sees a
different format at serving time than it was trained on. Keeping this logic in one
module guarantees they stay aligned. We rely on the tokenizer's native chat
template (``apply_chat_template``) so the base model's instruction-following
alignment is preserved instead of inventing a bespoke prompt format.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:  # avoid importing transformers at module load
    from transformers import PreTrainedTokenizerBase

SYSTEM_PROMPT = (
    "You are a senior Python engineer specialized in the FastAPI web framework. "
    "Answer questions concisely and correctly, and include minimal runnable code "
    "examples where they help. If a question is outside FastAPI, say so briefly."
)

CONTEXT_HEADER = "Context:"

# The role markers of the chat templates this project has shipped: ChatML (Qwen2.5,
# the current base) and Zephyr style (TinyLlama, the earlier releases). A model that
# does not emit end-of-sequence after its answer runs on into an invented next turn
# ("<|user|> Can you also ..."), so serving engines stop generating at any of them.
# None occurs in a real answer, so listing both families is safe for either model.
STOP_SEQUENCES: tuple[str, ...] = (
    "<|im_end|>",
    "<|im_start|>",
    "<|user|>",
    "<|system|>",
    "<|assistant|>",
)


# How these chat templates write a control token: <|im_start|>, <|endoftext|>, ...
_CONTROL_TOKEN = re.compile(r"<\|([^\s<>|]+)\|>")


def neutralize_markers(text: str) -> str:
    """Make control tokens in ``text`` ordinary text: ``<|im_end|>`` -> ``<| im_end |>``.

    The template is applied to the messages first and tokenized afterwards, and by then a
    marker that somebody typed is the same token as one of the template. It would end the
    user's turn and could open a second system turn.
    """
    return _CONTROL_TOKEN.sub(r"<| \1 |>", text)


def format_user_content(question: str, context: str | None = None) -> str:
    """Render a user turn, optionally followed by a context block.

    This is the single definition of how context (a code snippet from the dataset's
    ``input`` field, or retrieved documentation) is attached to a question. Control
    tokens in either are neutralized.
    """
    content = question.strip()
    if context and context.strip():
        content = f"{content}\n\n{CONTEXT_HEADER}\n{context.strip()}"
    return neutralize_markers(content)


def build_messages(question: str, context: str | None = None) -> list[dict[str, str]]:
    """Build the chat-format message list shared by training and inference.

    Args:
        question: The user's FastAPI question (maps to the dataset ``instruction``).
        context: Optional extra context (maps to the dataset ``input``).

    Returns:
        A list of ``{"role": ..., "content": ...}`` messages ready for
        ``tokenizer.apply_chat_template``.
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_content(question, context)},
    ]


def without_oldest_turn(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """``messages`` without the oldest user message and the replies to it.

    A leading system message is kept. The result is the same list if only one user
    message is left.
    """
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(users) < 2:
        return list(messages)
    return [*messages[: users[0]], *messages[users[1] :]]


def normalize_chat(
    messages: Sequence[Mapping[str, str]],
    *,
    max_turns: int,
    max_chars: int | None = None,
    context: str | None = None,
) -> list[dict[str, str]]:
    """Turn a client-supplied conversation into the trained format.

    * The service's own system prompt is always used; client system messages are
      dropped, since the model was trained with exactly one system prompt. Control
      tokens in the turns are neutralized, so that none can open another system turn.
    * Only the most recent ``max_turns`` user/assistant messages are kept, and of
      these the oldest are left out while all together exceed ``max_chars``. The last
      user message is always kept.
    * Optional context (for example retrieved documentation) is attached to the
      final user message in the same layout used for training examples.

    Raises:
        ValueError: if the conversation does not end with a user message.
    """
    turns = [
        {"role": m["role"], "content": neutralize_markers(str(m.get("content") or ""))}
        for m in messages
        if m.get("role") in ("user", "assistant")
    ][-max_turns:]
    # A trimmed window must not start with an assistant reply.
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    if not turns or turns[-1]["role"] != "user":
        raise ValueError("The conversation must end with a user message")
    while max_chars is not None and sum(len(t["content"]) for t in turns) > max_chars:
        shorter = without_oldest_turn(turns)
        if len(shorter) == len(turns):
            break
        turns = shorter
    turns[-1] = {"role": "user", "content": format_user_content(turns[-1]["content"], context)}
    return [{"role": "system", "content": SYSTEM_PROMPT}, *turns]


def encode_chat(
    tokenizer: PreTrainedTokenizerBase,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
) -> list[int]:
    """Tokenize a chat message list into a flat list of token ids.

    Normalizes across transformers versions: newer releases return a
    ``BatchEncoding`` from ``apply_chat_template(tokenize=True)`` (a ``UserDict``,
    which is a ``Mapping`` but *not* a ``dict`` subclass), while older ones return a
    plain ``list[int]``. Returning a plain list keeps the downstream masking logic
    simple and version-independent.
    """
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=add_generation_prompt,
        tokenize=True,
    )
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    # Collapse a possible batch dimension ([[...]] -> [...]) for a single conversation.
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    # mypy 2.5 cannot narrow the union above; at runtime ids is a flat id list.
    return list(cast("Iterable[int]", ids))
