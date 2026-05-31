#!/usr/bin/env python3
"""GISA evaluation with Mimo-v2.5-pro via Anthropic Messages API.

Tools: Serper (search) + Jina Reader (visit)
"""

import json
import os
import time
import requests
from pathlib import Path

# === Config ===
MIFY_BASE_URL = "http://model.mify.ai.srv/anthropic/v1/messages"
MIFY_API_KEY = os.environ.get("MIFY_API_KEY", "")
MODEL = "xiaomi/mimo-v2.5-pro"

SERPER_API_KEY = os.environ.get("SERPER_API_KEY", "")
JINA_API_KEY = os.environ.get("JINA_API_KEY", "")

MAX_STEPS = 15  # max tool-use rounds per question
EVAL_NUM = 3    # how many questions to run
DATA_DIR = Path(__file__).parent / "data" / "gisa"
OUTPUT_FILE = Path(__file__).parent / "results" / "gisa_mimo_v2.5_pro.jsonl"

# === Tool definitions (Anthropic format) ===
TOOLS = [
    {
        "name": "search",
        "description": "Search the web using Google. Returns a list of search results with titles, snippets, and URLs. You may need to search multiple times with different queries to gather all needed information.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                }
            },
            "required": ["query"]
        }
    }
]

# === Tool implementations ===
def tool_search(query: str) -> str:
    """Call Serper API."""
    resp = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
        json={"q": query, "num": 10},
        timeout=30,
    )
    if resp.status_code != 200:
        return f"Search error: {resp.status_code} {resp.text[:200]}"
    
    data = resp.json()
    results = []
    for item in data.get("organic", [])[:8]:
        results.append(f"- [{item.get('title','')}]({item.get('link','')})\n  {item.get('snippet','')}")
    
    if data.get("knowledgeGraph"):
        kg = data["knowledgeGraph"]
        results.insert(0, f"Knowledge Graph: {kg.get('title','')} - {kg.get('description','')}")
    
    return "\n\n".join(results) if results else "No results found."


def tool_visit(url: str, goal: str) -> str:
    """Call Jina Reader API."""
    try:
        resp = requests.get(
            f"https://r.jina.ai/{url}",
            headers={
                "Authorization": f"Bearer {JINA_API_KEY}",
                "Accept": "text/plain",
            },
            timeout=60,
        )
        if resp.status_code != 200:
            return f"Visit error: {resp.status_code}"
        
        content = resp.text
        # Truncate if too long (keep first 15k chars)
        if len(content) > 15000:
            content = content[:15000] + "\n\n[... truncated ...]"
        return content
    except Exception as e:
        return f"Visit failed: {e}"


def execute_tool(name: str, inputs: dict) -> str:
    if name == "search":
        return tool_search(inputs.get("query", ""))
    elif name == "visit":
        url = inputs.get("url", "")
        if not url:
            return "Error: visit tool is not available. Use search tool only."
        return tool_visit(url, inputs.get("goal", ""))
    else:
        return f"Error: tool '{name}' does not exist. Available tools: search. Please use search to find information, then provide your final answer."


# === Agent loop ===
SYSTEM_PROMPT = """You are a research assistant. Your task is to answer questions by searching the web and collecting structured information.

You only have ONE tool available: "search" (web search via Google). You do NOT have a "visit" or "open" tool. Do not attempt to call any tool other than "search".

IMPORTANT: Your final answer MUST be in TSV (tab-separated values) format inside a ```tsv code block. The first row should be column headers. Each subsequent row should contain the data, separated by tabs.

Example output format:
```tsv
column1\tcolumn2\tcolumn3
value1\tvalue2\tvalue3
```

Strategy:
1. Search multiple times with different queries to gather all needed data
2. Once you have enough information from search snippets, compile your final TSV answer
3. Do NOT keep searching forever — after 8-10 searches, compile your best answer with what you have"""


def run_agent(question: str) -> tuple[str, list, dict]:
    """Run one agent loop. Returns (final_response, messages, stats)."""
    messages = [{"role": "user", "content": question}]
    stats = {"search_calls": 0, "visit_calls": 0, "api_calls": 0, "input_tokens": 0, "output_tokens": 0}
    
    for step in range(MAX_STEPS):
        # If near the end, stop offering tools to force final answer
        if step >= MAX_STEPS - 2:
            payload = {
                "model": MODEL,
                "messages": messages,
                "system": SYSTEM_PROMPT + "\n\nYou have used almost all your search steps. You MUST now provide your final answer in TSV format based on what you have gathered. Do NOT call any more tools.",
                "max_tokens": 4096,
            }
        else:
            payload = {
                "model": MODEL,
                "messages": messages,
                "system": SYSTEM_PROMPT,
                "max_tokens": 4096,
                "tools": TOOLS,
            }
        
        resp = requests.post(
            MIFY_BASE_URL,
            headers={
                "x-api-key": MIFY_API_KEY,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=120,
        )
        stats["api_calls"] += 1
        
        if resp.status_code != 200:
            return f"API error: {resp.status_code} {resp.text[:300]}", messages, stats
        
        result = resp.json()
        usage = result.get("usage", {})
        stats["input_tokens"] += usage.get("input_tokens", 0)
        stats["output_tokens"] += usage.get("output_tokens", 0)
        stop_reason = result.get("stop_reason", "")
        content = result.get("content", [])
        
        # Add assistant message
        messages.append({"role": "assistant", "content": content})
        
        # If end_turn or stop, extract final text
        if stop_reason != "tool_use":
            # Extract text blocks
            final_text = ""
            for block in content:
                if block.get("type") == "text":
                    final_text += block.get("text", "")
            return final_text, messages, stats
        
        # Process tool calls
        tool_results = []
        for block in content:
            if block.get("type") == "tool_use":
                tool_name = block["name"]
                tool_input = block["input"]
                tool_id = block["id"]
                
                print(f"    step {step+1}: {tool_name}({json.dumps(tool_input, ensure_ascii=False)[:80]})")
                
                if tool_name == "search":
                    stats["search_calls"] += 1
                elif tool_name == "visit":
                    stats["visit_calls"] += 1
                
                result_text = execute_tool(tool_name, tool_input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": result_text,
                })
        
        messages.append({"role": "user", "content": tool_results})
        time.sleep(0.5)  # rate limit courtesy
    
    return "Max steps reached without final answer.", messages, stats


# === Main ===
def main():
    # Load questions
    eval_path = DATA_DIR / "eval.jsonl"
    questions = []
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    
    questions = questions[:EVAL_NUM]
    print(f"Running GISA evaluation: {len(questions)} questions with {MODEL}")
    print(f"Tools: search (Serper) + visit (Jina)")
    print(f"Max steps per question: {MAX_STEPS}")
    print("=" * 60)
    
    # Ensure output dir
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    # Load existing results for resume
    done_ids = set()
    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, "r") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done_ids.add(row["id"])
    
    total_stats = {"search_calls": 0, "visit_calls": 0, "api_calls": 0, "input_tokens": 0, "output_tokens": 0}
    
    for i, item in enumerate(questions):
        qid = item["id"]
        if qid in done_ids:
            print(f"[{i+1}/{len(questions)}] id={qid} — already done, skipping")
            continue
        
        print(f"\n[{i+1}/{len(questions)}] id={qid}")
        print(f"  Q: {item['question'][:100]}...")
        
        try:
            response, messages, stats = run_agent(item["question"])
        except Exception as e:
            response = f"ERROR: {e}"
            stats = {"search_calls": 0, "visit_calls": 0, "api_calls": 0}
        
        # Accumulate stats
        for k in total_stats:
            total_stats[k] += stats.get(k, 0)
        
        # Save result
        result_row = {
            "id": qid,
            "question": item["question"],
            "response": response,
            "stats": stats,
        }
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(result_row, ensure_ascii=False) + "\n")
        
        print(f"  Stats: {stats}")
        print(f"  Response length: {len(response)} chars")
    
    print("\n" + "=" * 60)
    print(f"Done! Total API stats: {total_stats}")
    print(f"  Serper calls used: {total_stats['search_calls']} / 2500 monthly")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
