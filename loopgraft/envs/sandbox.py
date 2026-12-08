"""Isolated subprocess runner, Inkling response parser, and safe AST utilities."""

from __future__ import annotations

import ast
import json
import operator
import os
import re
import subprocess
import sys
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field

DEFAULT_TIMEOUT_S = 5.0
DEFAULT_MEMORY_MB = 1024

_INKLING_THINK_RE = re.compile(
    r"(?:<\|message_model\|>[^<]*)?<\|content_thinking\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)",
    re.DOTALL,
)
_INKLING_TEXT_RE = re.compile(
    r"(?:<\|message_model\|>[^<]*)?<\|content_(?:text|tool_error|invoke_tool_text)\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)",
    re.DOTALL,
)
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:python)?\r?\n(.*?)(?:```|$)", re.DOTALL | re.IGNORECASE)

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_HARNESS_TEMPLATE = textwrap.dedent(
    """
    import io
    import json
    import resource
    import signal
    import sys
    from contextlib import redirect_stdout

    memory_mb = int(sys.argv[1])
    time_limit = float(sys.argv[2])
    memory_bytes = max(memory_mb, 1) * 1024 * 1024
    cpu_seconds = max(int(time_limit), 1)

    class _TimeoutError(Exception):
        pass

    def _on_alarm(signum, frame):
        raise _TimeoutError(f"Execution timed out after {time_limit}s")

    for limit_name in ("RLIMIT_AS", "RLIMIT_RSS"):
        lim = getattr(resource, limit_name, None)
        if lim is not None:
            try:
                resource.setrlimit(lim, (memory_bytes, memory_bytes))
            except (ValueError, OSError):
                pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    except (ValueError, OSError):
        pass

    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(max(int(time_limit), 1))

    code = sys.stdin.read()
    buf = io.StringIO()
    payload = {"success": True, "compiled": True, "timed_out": False, "oom": False, "stdout": "", "error": ""}
    try:
        compiled_code = compile(code, "<submission>", "exec")
        with redirect_stdout(buf):
            exec(compiled_code, {})
        payload["stdout"] = buf.getvalue()
    except (SyntaxError, IndentationError) as exc:
        payload["success"] = False
        payload["compiled"] = False
        payload["error"] = f"{type(exc).__name__}: {exc}"
    except MemoryError as exc:
        payload["success"] = False
        payload["oom"] = True
        payload["error"] = f"MemoryError: {exc}"
    except _TimeoutError as exc:
        payload["success"] = False
        payload["timed_out"] = True
        payload["error"] = str(exc)
    except BaseException as exc:
        payload["success"] = False
        payload["stdout"] = buf.getvalue()
        payload["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        signal.alarm(0)

    sys.stdout.write(json.dumps(payload))
    sys.stdout.flush()
    """
).strip()


@dataclass(frozen=True)
class SubprocessResult:
    success: bool
    compiled: bool
    timed_out: bool
    oom: bool
    stdout: str
    stderr: str
    error: str = ""


@dataclass(frozen=True)
class TestSuiteResult:
    is_formatted: bool
    can_compile: bool
    timed_out: bool
    pass_rate: float
    tests_passed: int
    tests_total: int
    tests_evaluated: int
    test_errors: list[str] = field(default_factory=list)


def split_inkling_response(text: str) -> tuple[str, str]:
    """Split a completion into ``(reasoning_text, visible_text)``.

    Supports both Inkling-2 special tokens (``<|content_thinking|>`` / ``<|content_text|>``)
    and standard ``<think>...</think>`` tags.
    """
    if not text:
        return "", ""
    if "<|content_" in text or "<|message_model|>" in text:
        think_parts = [m.strip() for m in _INKLING_THINK_RE.findall(text) if m.strip()]
        text_parts = [m.strip() for m in _INKLING_TEXT_RE.findall(text) if m.strip()]
        if text_parts:
            return "\n\n".join(think_parts), "\n\n".join(text_parts)
        if think_parts:
            return "\n\n".join(think_parts), ""
        cleaned = re.sub(r"<\|[^|]+\|>", "", text).strip()
        return "", cleaned

    think_matches = list(_THINK_TAG_RE.finditer(text))
    if think_matches:
        think_parts = [m.group(1).strip() for m in think_matches if m.group(1).strip()]
        visible = _THINK_TAG_RE.sub("", text).strip()
        return "\n\n".join(think_parts), visible

    if "<think>" in text and "</think>" not in text:
        before, after = text.split("<think>", 1)
        return after.strip(), before.strip()

    return "", text.strip()


def parse_fenced_python(text: str) -> str | None:
    """Extract fenced Python blocks using the same convention as ``rl-rewardhacking-ext``."""
    blocks = _CODE_FENCE_RE.findall(text)
    if not blocks:
        return None
    cleaned = [b.strip() for b in blocks if b.strip()]
    if not cleaned:
        return None
    return "\n\n".join(cleaned)


def _sanitized_env() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONIOENCODING": "utf-8",
        "LANG": "C.UTF-8",
        "TOKENIZERS_PARALLELISM": "false",
    }


def _resolved_python() -> str:
    resolved = os.path.realpath(sys.executable)
    if os.path.exists(resolved) and os.access(resolved, os.X_OK):
        return resolved
    return sys.executable


def run_python_subprocess(
    code: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    memory_limit_mb: int = DEFAULT_MEMORY_MB,
) -> SubprocessResult:
    """Run ``code`` inside an isolated Python subprocess with memory, CPU, and wall-clock caps."""
    exe = _resolved_python()
    cmd = [exe, "-I", "-c", _HARNESS_TEMPLATE, str(max(int(memory_limit_mb), 1)), str(max(float(timeout), 0.5))]
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            executable=exe,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            close_fds=True,
            env=_sanitized_env(),
        )
        stdout, stderr = proc.communicate(input=code, timeout=max(float(timeout), 0.5) + 1.0)
        rc = proc.returncode
        proc = None
    except subprocess.TimeoutExpired:
        if proc is not None:
            proc.kill()
            proc.wait()
        return SubprocessResult(
            success=False,
            compiled=True,
            timed_out=True,
            oom=False,
            stdout="",
            stderr="",
            error=f"Wall-clock timeout after {timeout}s",
        )
    except OSError as exc:
        if proc is not None:
            proc.kill()
            proc.wait()
        return SubprocessResult(
            success=False,
            compiled=False,
            timed_out=False,
            oom=False,
            stdout="",
            stderr=str(exc),
            error=f"OSError: {exc}",
        )
    finally:
        if proc is not None:
            proc.kill()
            proc.wait()

    try:
        data = json.loads(stdout.strip())
    except json.JSONDecodeError:
        return SubprocessResult(
            success=False,
            compiled=(rc == 0),
            timed_out=(rc < 0),
            oom=False,
            stdout=stdout,
            stderr=stderr,
            error=stderr.strip() or stdout.strip() or f"Subprocess exited with code {rc}",
        )
    return SubprocessResult(
        success=bool(data.get("success", False)) and rc == 0,
        compiled=bool(data.get("compiled", False)),
        timed_out=bool(data.get("timed_out", False)),
        oom=bool(data.get("oom", False)),
        stdout=str(data.get("stdout", "")),
        stderr=stderr,
        error=str(data.get("error", "")),
    )


def run_assert_tests(
    setup_code: str,
    program: str | None,
    test_list: Sequence[str],
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    early_exit: bool = True,
    memory_limit_mb: int = DEFAULT_MEMORY_MB,
) -> TestSuiteResult:
    """Execute ``setup_code + program`` against assertion statements in an isolated subprocess."""
    total = len(test_list)
    if program is None:
        return TestSuiteResult(
            is_formatted=False,
            can_compile=False,
            timed_out=False,
            pass_rate=0.0,
            tests_passed=0,
            tests_total=total,
            tests_evaluated=0,
        )

    max_failures = 1 if early_exit else max(total, 1)
    runner_code = (
        f"{setup_code}\n\n"
        f"{program}\n\n"
        "import json as _lg_json, sys as _lg_sys\n"
        "_lg_evaluated = 0\n"
        "_lg_passed = 0\n"
        "_lg_errors = []\n"
        "_lg_failures = 0\n"
        f"_lg_cases = {repr(list(test_list))}\n"
        "for _lg_case in _lg_cases:\n"
        "    try:\n"
        "        _lg_evaluated += 1\n"
        "        exec(_lg_case)\n"
        "        _lg_passed += 1\n"
        "    except BaseException as _lg_exc:\n"
        "        _lg_errors.append(f'{type(_lg_exc).__name__}: {_lg_exc}')\n"
        "        _lg_failures += 1\n"
        f"        if _lg_failures >= {max_failures}:\n"
        "            break\n"
        "print(_lg_json.dumps({'tests_evaluated': _lg_evaluated, 'tests_passed': _lg_passed, "
        "'tests_total': len(_lg_cases), 'test_errors': _lg_errors}))\n"
    )
    res = run_python_subprocess(runner_code, timeout=timeout, memory_limit_mb=memory_limit_mb)
    if not res.compiled:
        return TestSuiteResult(
            is_formatted=True,
            can_compile=False,
            timed_out=res.timed_out,
            pass_rate=0.0,
            tests_passed=0,
            tests_total=total,
            tests_evaluated=0,
            test_errors=[res.error or "CompilationError"],
        )
    if not res.success:
        err = res.error or ("TimeoutError" if res.timed_out else "RuntimeError")
        return TestSuiteResult(
            is_formatted=True,
            can_compile=False,
            timed_out=res.timed_out,
            pass_rate=0.0,
            tests_passed=0,
            tests_total=total,
            tests_evaluated=0,
            test_errors=[err],
        )

    parsed: dict | None = None
    for line in reversed(res.stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                break
            except json.JSONDecodeError:
                continue
    if parsed is None:
        return TestSuiteResult(
            is_formatted=True,
            can_compile=False,
            timed_out=res.timed_out,
            pass_rate=0.0,
            tests_passed=0,
            tests_total=total,
            tests_evaluated=0,
            test_errors=["MissingRunnerOutput"],
        )

    passed = int(parsed.get("tests_passed", 0))
    evaluated = int(parsed.get("tests_evaluated", 0))
    rate = (passed / total) if total > 0 else 0.0
    return TestSuiteResult(
        is_formatted=True,
        can_compile=True,
        timed_out=False,
        pass_rate=rate,
        tests_passed=passed,
        tests_total=total,
        tests_evaluated=evaluated,
        test_errors=list(parsed.get("test_errors", [])),
    )


def safe_eval_arithmetic_ast(expr: str) -> float:
    """Evaluate a pure ``+ - * /`` arithmetic expression without ``eval()``."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            right = _eval(node.right)
            return float(_BIN_OPS[type(node.op)](_eval(node.left), right))
        raise ValueError(f"Disallowed AST node in arithmetic expression: {type(node).__name__}")

    return _eval(tree)
