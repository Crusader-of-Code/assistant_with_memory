#added later


#added first
import requests
import json
import os
import re
from typing import List, Dict, Any

# =========================
# CONFIG
# =========================

API_URL = "default to local host"  # text-generation-webui OpenAI-compatible endpoint
MODEL_NAME = "model_name_here"  # just a label; TGW usually expects this field

# How many recent turns to keep in short-term memory
MAX_HISTORY_TURNS = 40

# Long-term memory store
MEMORY_FILE = "Put your own file" #i'm not including this

# Maximum number of long-term memories to keep
MAX_MEMORY_ITEMS = 2000


# =========================
# BASIC IO FOR MEMORY FILE
# =========================

def load_long_term_memory() -> List[Dict[str, Any]]:
    if not os.path.exists(MEMORY_FILE):
        return []
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []

    # Backwards compatibility: old format was [{"user": "...", "assistant": "..."}]
    normalized = []
    for item in data:
        if "text" in item:
            normalized.append(item)
        elif "user" in item and "assistant" in item:
            text = f"User said: {item['user']}\nAssistant replied: {item['assistant']}"
            normalized.append({
                "text": text,
                "source": "legacy",
                "tags": ["legacy"],
                "importance": 0.3,
            })
        else:
            # unknown structure, skip
            continue
    return normalized


def save_long_term_memory(memories: List[Dict[str, Any]]) -> None:
    # Trim to max size
    if len(memories) > MAX_MEMORY_ITEMS:
        memories[:] = memories[-MAX_MEMORY_ITEMS:]
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memories, f, ensure_ascii=False, indent=2)


# =========================
# MEMORY EXTRACTION LOGIC
# =========================

# Some simple stopwords for relevance scoring
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for", "at",
    "is", "are", "am", "i", "you", "it", "that", "this", "with", "as", "my",
    "me", "your", "we", "they", "be", "was", "were", "have", "has", "do", "did",
    "so", "if", "not", "just", "like"
}


def normalize_text(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS]


def extract_candidate_memories(user_text: str, assistant_text: str) -> List[Dict[str, Any]]:
    """
    Very simple heuristic-based memory extractor.

    We look for:
      - "remember that ..." → explicit user request
      - identity statements ("my name is", "call me")
      - preferences ("i like", "i love", "my favorite", "i hate")
      - work/study ("i work as", "my job", "i study", "i'm a <role>")
    """
    memories: List[Dict[str, Any]] = []
    u = user_text.strip()
    a = assistant_text.strip()

    lower = u.lower()

    # Explicit "remember" command
    m = re.search(r"remember that (.+)", lower)
    if m:
        remembered = u[m.start(1):].strip()
        if remembered:
            memories.append({
                "text": f"User asked me to remember: {remembered}",
                "source": "user_explicit",
                "tags": ["explicit_memory"],
                "importance": 0.95,
            })

    # Name / identity
    name_patterns = [
        r"my name is ([^\.!\n]+)",
        r"call me ([^\.!\n]+)",
        r"you can call me ([^\.!\n]+)",
    ]
    for pat in name_patterns:
        m = re.search(pat, lower)
        if m:
            name_part = u[m.start(1):m.end(1)].strip()
            memories.append({
                "text": f"The user's name or preferred name is: {name_part}",
                "source": "identity",
                "tags": ["identity"],
                "importance": 0.9,
            })

    # Preferences
    pref_patterns = [
        r"i like ([^\.!\n]+)",
        r"i love ([^\.!\n]+)",
        r"my favorite ([^\.!\n]+)",
        r"i hate ([^\.!\n]+)",
        r"i enjoy ([^\.!\n]+)",
    ]
    for pat in pref_patterns:
        m = re.search(pat, lower)
        if m:
            pref_text = u[m.start(1):m.end(1)].strip()
            memories.append({
                "text": f"The user has a preference: {u[m.start():m.end()].strip()}",
                "source": "preference",
                "tags": ["preference"],
                "importance": 0.8,
            })

    # Job / role / study
    role_patterns = [
        r"i work as ([^\.!\n]+)",
        r"my job is ([^\.!\n]+)",
        r"i am a ([^\.!\n]+)",
        r"i'm a ([^\.!\n]+)",
        r"i study ([^\.!\n]+)",
    ]
    for pat in role_patterns:
        m = re.search(pat, lower)
        if m:
            role = u[m.start(1):m.end(1)].strip()
            memories.append({
                "text": f"The user's role/job/study info: {u[m.start():m.end()].strip()}",
                "source": "background",
                "tags": ["background"],
                "importance": 0.75,
            })

    # Optional: if the assistant states something summarizing the user, we can store that too
    # (light heuristic)
    if "you said" in a.lower() or "earlier you mentioned" in a.lower():
        memories.append({
            "text": f"Assistant summary from conversation: {a}",
            "source": "summary",
            "tags": ["summary"],
            "importance": 0.6,
        })

    return memories


def add_memories(memories: List[Dict[str, Any]],
                 new_memories: List[Dict[str, Any]]) -> None:
    """
    Append new memory entries with simple deduplication.
    """
    existing_texts = {m["text"] for m in memories}
    for m in new_memories:
        if m["text"] not in existing_texts:
            memories.append(m)
            existing_texts.add(m["text"])
    # Trim handled by save_long_term_memory()


# =========================
# MEMORY RETRIEVAL LOGIC
# =========================

def select_relevant_memories(memories: List[Dict[str, Any]],
                             query: str,
                             max_items: int = 5) -> List[Dict[str, Any]]:
    """
    Very simple relevance scoring:
      - tokenize query and memory text
      - score = (# of overlapping tokens) * importance
      - return top-k
    """
    if not memories or not query.strip():
        return []

    q_tokens = set(normalize_text(query))
    if not q_tokens:
        return []

    scored: List[tuple[float, Dict[str, Any]]] = []

    for m in memories:
        m_text = m.get("text", "")
        m_tokens = set(normalize_text(m_text))
        overlap = len(q_tokens.intersection(m_tokens))
        if overlap == 0:
            continue
        importance = float(m.get("importance", 0.5))
        score = overlap * (0.5 + importance)
        scored.append((score, m))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored[:max_items]]


# =========================
# PROMPT BUILDING
# =========================

def build_messages(system_prompt: str,
                   history: List[Dict[str, str]],
                   user_input: str,
                   long_term_memories: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Build the messages array for the OpenAI chat API.
    Now we:
      - Add system prompt
      - Add a "memory" system message with only relevant memories
      - Add short-term history
      - Add new user message
    """
    messages: List[Dict[str, str]] = []

    # System prompt
    messages.append({
        "role": "system",
        "content": system_prompt
    })

    # Select relevant memories for this turn
    relevant_memories = select_relevant_memories(long_term_memories, user_input, max_items=5)

    if relevant_memories:
        mem_text_parts = []
        for m in relevant_memories:
            tags = ", ".join(m.get("tags", []))
            mem_text_parts.append(f"- ({tags}) {m['text']}")
        memory_block = (
            "Here are some past facts about the user or conversation that may be helpful. "
            "Use them as background knowledge, but do not repeat them verbatim unless relevant:\n\n"
            + "\n".join(mem_text_parts)
        )

        messages.append({
            "role": "system",
            "content": memory_block
        })

    # Short-term history (chat so far)
    for turn in history[-MAX_HISTORY_TURNS:]:
        messages.append({
            "role": "user",
            "content": turn["user"]
        })
        messages.append({
            "role": "assistant",
            "content": turn["assistant"]
        })

    # New user message
    messages.append({
        "role": "user",
        "content": user_input
    })

    return messages


# =========================
# CALL LOCAL MODEL
# =========================

def call_local_model(messages: List[Dict[str, str]]) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 512,
        "temperature": 0.7,
        "top_p": 0.9,
        "stream": False
    }

    resp = requests.post(API_URL, json=payload, timeout=600)
    resp.raise_for_status()
    data = resp.json()

    # OpenAI-compatible format
    return data["choices"][0]["message"]["content"]


# =========================
# MAIN CHAT LOOP
# =========================

def main():
    print("Local Assistant with Improved Memory Logic")
    print("Type 'exit' or 'quit' to stop.\n")

    system_prompt = (
        "You are a helpful, local AI assistant running on the user's PC. "
        "You have access only to the current conversation and a small list of past facts "
        "about the user. Use those facts to stay consistent and remember their preferences, "
        "but do not hallucinate details that were never stated."
    )

    # Short-term history (in RAM only)
    short_history: List[Dict[str, str]] = []

    # Long-term memory (saved to disk)
    long_term_memories = load_long_term_memory()

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        # Build messages for this turn
        messages = build_messages(system_prompt, short_history, user_input, long_term_memories)

        print("Assistant: ", end="", flush=True)

        try:
            reply = call_local_model(messages)
        except Exception as e:
            print(f"\n[Error calling local model: {e}]")
            continue

        print(reply)

        # Update short-term memory
        short_history.append({"user": user_input, "assistant": reply})

        # Extract and store long-term memories
        new_memories = extract_candidate_memories(user_input, reply)
        if new_memories:
            add_memories(long_term_memories, new_memories)
            save_long_term_memory(long_term_memories)


if __name__ == "__main__":
    main()