"""无头 Claude 子代理封装：禁用工具（--tools ""）+ 纯文本 JSON 输出，安全且可高并发。"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


def extract_json_object(text: str) -> dict:
    txt = text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z0-9]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        pass
    # 定位最外层花括号
    start = txt.find("{")
    if start < 0:
        raise ValueError(f"输出中未找到 JSON 对象: {txt[:200]}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(txt)):
        ch = txt[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(txt[start : i + 1])
    raise ValueError(f"JSON 对象括号未闭合: {txt[:200]}")


def call_llm_structured(prompt: str, model_cls: type[T], timeout_sec: int = 300, retries: int = 2) -> tuple[T, dict]:
    schema_hint = json.dumps(model_cls.model_json_schema(), ensure_ascii=False)
    full_prompt = (
        prompt
        + "\n\n【输出格式强制要求】\n只输出一个符合下面 JSON Schema 的 JSON 对象。"
        + "不要输出 markdown 代码块、不要输出任何解释文字或前后缀。\nJSON Schema:\n"
        + schema_hint
    )
    env = dict(os.environ)
    for k in ("CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_ENTRYPOINT"):
        env.pop(k, None)

    cmd = [
        "claude", "-p", full_prompt,
        "--output-format", "json",
        "--tools", "",
        "--no-session-persistence",
        "--bare",
    ]
    last_err = ""
    total_usage = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "attempts": 0, "elapsed_sec": 0.0}

    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout_sec)
            elapsed = time.time() - t0
            total_usage["elapsed_sec"] += elapsed
            total_usage["attempts"] += 1
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")]
            if not lines:
                last_err = f"rc={proc.returncode}, stdout为空或异常: {proc.stdout[-300:]} stderr={proc.stderr[-200:]}"
                continue
            wrapper = json.loads(lines[-1])
            total_usage["input_tokens"] += int(wrapper.get("usage", {}).get("input_tokens", 0) or 0)
            total_usage["output_tokens"] += int(wrapper.get("usage", {}).get("output_tokens", 0) or 0)
            total_usage["cost_usd"] += float(wrapper.get("total_cost_usd", 0.0) or 0.0)
            if wrapper.get("is_error"):
                last_err = f"claude is_error=True subtype={wrapper.get('subtype')}"
                continue
            result_text = wrapper.get("result", "")
            data = extract_json_object(result_text)
            obj = model_cls.model_validate(data)
            total_usage["elapsed_sec"] = round(total_usage["elapsed_sec"], 2)
            total_usage["cost_usd"] = round(total_usage["cost_usd"], 5)
            return obj, total_usage
        except (subprocess.TimeoutExpired, json.JSONDecodeError, ValidationError, ValueError) as e:
            total_usage["elapsed_sec"] = round(total_usage["elapsed_sec"] + (time.time() - t0), 2)
            last_err = f"{type(e).__name__}: {str(e)[:300]}"

    raise RuntimeError(f"子代理调用失败（{model_cls.__name__}）: {last_err}")
