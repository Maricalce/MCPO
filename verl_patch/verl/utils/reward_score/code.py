import __future__

import ast
import copy
import faulthandler
import io
import json
import multiprocessing
import re
import sys
import time
import traceback
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import MutableMapping
from typing import Optional

import numpy as np

INCORRECT_FORMAT = "Incorrect format"
TIMEOUT = "Time out"
ERROR_PREFIX = "Error: "
OUTER_ERROR_PREFIX = "ERROR: "
MAX_ADDITIONAL_MEMORY_BYTES = 1024 * 1024 * 1024  # 1GB
DEFAULT_TIMEOUT = 1
TIMEOUT_SCALER = 1.0
FORMAT_PENALTY = False

FILENAME = "Solution.py"
TESTS_FILENAME = "Tests.py"
CONTEXT_FILENAME = "Context.py"
DEBUG_BUFFER_NAME = "__debug_buffer__"
DEBUG_PRINT_NAME = "debug_print"

# Names in the execution namespace for which we prevent accidental overwriting by user code
# This does not prevent malicious code from overwriting these names.
PROTECTED_GLOBAL_NAMES = {DEBUG_PRINT_NAME, DEBUG_BUFFER_NAME}

# Best-effort import to support setting memory limits on POSIX systems.
try:
    import resource as _resource  # type: ignore
except Exception:  # pragma: no cover - platform may not provide resource
    _resource = None  # type: ignore


def set_memory_limits(maximum_memory_bytes: Optional[int]) -> None:
    """
    Apply OS-level memory limits to the current process, if supported.

    This uses RLIMIT_AS (address space) as the primary cap, and attempts
    RLIMIT_DATA and RLIMIT_RSS where available. It is a best-effort guard
    to prevent out-of-memory conditions from crashing the host.
    """
    if maximum_memory_bytes is None or maximum_memory_bytes <= 0 or _resource is None:
        return

    try:
        # Cap total address space; this is the most reliable on Linux.
        if hasattr(_resource, "RLIMIT_AS"):
            _resource.setrlimit(_resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        # Also try to cap data segment and resident set size when available.
        for limit_name in ("RLIMIT_DATA", "RLIMIT_RSS"):
            if hasattr(_resource, limit_name):
                limit_const = getattr(_resource, limit_name)
                try:
                    _resource.setrlimit(limit_const, (maximum_memory_bytes, maximum_memory_bytes))
                except Exception:
                    # Not all platforms allow setting these limits; ignore failures.
                    print("Failed to set memory limits")
                    pass
    except Exception:
        print("Failed to set memory limits")
        pass


def _build_restricted_builtins():
    """
    Create a minimal, safer builtins set for executing user code.

    - Removes file system, process, and reflection primitives
    - Restricts imports to a small allowlist
    """
    import builtins as _builtins  # local import to avoid leaking into user ns

    allowed_names = {
        "abs": _builtins.abs,
        "all": _builtins.all,
        "any": _builtins.any,
        "bool": _builtins.bool,
        "bytes": _builtins.bytes,
        "callable": _builtins.callable,
        "chr": _builtins.chr,
        "divmod": _builtins.divmod,
        "dict": _builtins.dict,
        "enumerate": _builtins.enumerate,
        "filter": _builtins.filter,
        "float": _builtins.float,
        "format": _builtins.format,
        "frozenset": _builtins.frozenset,
        "hash": _builtins.hash,
        "hex": _builtins.hex,
        "int": _builtins.int,
        "isinstance": _builtins.isinstance,
        "issubclass": _builtins.issubclass,
        "iter": _builtins.iter,
        "len": _builtins.len,
        "list": _builtins.list,
        "map": _builtins.map,
        "max": _builtins.max,
        "min": _builtins.min,
        "next": _builtins.next,
        "object": _builtins.object,
        "ord": _builtins.ord,
        "pow": _builtins.pow,
        "print": _builtins.print,
        "range": _builtins.range,
        "repr": _builtins.repr,
        "reversed": _builtins.reversed,
        "round": _builtins.round,
        "set": _builtins.set,
        "slice": _builtins.slice,
        "sorted": _builtins.sorted,
        "str": _builtins.str,
        "sum": _builtins.sum,
        "tuple": _builtins.tuple,
        "zip": _builtins.zip,
        "input": _builtins.input,
        "ArithmeticError": _builtins.ArithmeticError,
        "AssertionError": _builtins.AssertionError,
        "Exception": _builtins.Exception,
        "IndexError": _builtins.IndexError,
        "KeyError": _builtins.KeyError,
        "RuntimeError": _builtins.RuntimeError,
        "StopIteration": _builtins.StopIteration,
        "TypeError": _builtins.TypeError,
        "ValueError": _builtins.ValueError,
        "ZeroDivisionError": _builtins.ZeroDivisionError,
    }

    allowed_modules = {
        "math",
        "cmath",
        "itertools",
        "functools",
        "operator",
        "statistics",
        "random",
        "collections",
        "heapq",
        "bisect",
        "array",
        "string",
        "re",
        "typing",
        "json",
        "io",
        "fractions",
        "decimal",
        "dataclasses",
        "datetime",
        "time",
        "sys",
        "sortedcontainers",
        "numpy",
        "_strptime",
        "base64",
        "binascii",
        "calendar",
    }

    real_import = _builtins.__import__

    def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):  # type: ignore[override]
        root = name.split(".")[0]
        if root not in allowed_modules:
            raise ImportError(f"Import of module '{name}' is not allowed")
        return real_import(name, globals, locals, fromlist, level)

    # Shadow risky builtins
    allowed_names["open"] = None  # deny file I/O
    allowed_names["__import__"] = restricted_import

    # Allow class creation (required for 'class' statements)
    allowed_names["__build_class__"] = _builtins.__build_class__

    return allowed_names


def _capture_stderr(namespace):
    old_stderr = sys.stderr
    sys.stderr = namespace[DEBUG_BUFFER_NAME]
    return old_stderr


def _create_sandbox_namespace(extra_globals=None):
    """Return a fresh globals dict with restricted builtins for exec/eval."""
    ns = {"__builtins__": _build_restricted_builtins()}

    # Provide a dedicated debug print facility that is captured separately from stdout
    _debug_buffer = io.StringIO()

    def debug_print(*args, **kwargs):  # type: ignore[override]
        sep = kwargs.get("sep", " ")
        end = kwargs.get("end", "\n")
        try:
            text = sep.join(str(a) for a in args) + end
        except Exception:
            # Fallback stringify to be extra safe
            text = " ".join(["<unprintable>"] * len(args)) + end
        _debug_buffer.write(text)

    ns[DEBUG_PRINT_NAME] = debug_print
    ns[DEBUG_BUFFER_NAME] = _debug_buffer

    # Auto-import common typing aliases to reduce boilerplate in user code
    try:
        import typing as _typing
        _common_typing_names = (
            "Any",
            "Optional",
            "Union",
            "List",
            "Dict",
            "Set",
            "Tuple",
            "Callable",
            "Iterable",
            "Iterator",
            "Sequence",
            "Mapping",
            "MutableMapping",
            "MutableSequence",
            "MutableSet",
            "DefaultDict",
            "Deque",
            "FrozenSet",
            "Type",
            "TypeVar",
            "Generic",
            "Literal",
            "TypedDict",
            "NoReturn",
            "overload",
        )
        for _name in _common_typing_names:
            if hasattr(_typing, _name):
                ns[_name] = getattr(_typing, _name)
    except Exception:
        pass

    # Code-R1 mixes contest programs with LeetCode-style snippets whose
    # starter code assumes these names are supplied by the judge harness.
    class TreeNode:
        def __init__(self, val=0, left=None, right=None):
            self.val = val
            self.left = left
            self.right = right

    class ListNode:
        def __init__(self, val=0, next=None):
            self.val = val
            self.next = next

    def tree_node(values):
        values = list(values or [])
        if not values or values[0] is None:
            return None
        root = TreeNode(values[0])
        queue = deque([root])
        index = 1
        while queue and index < len(values):
            node = queue.popleft()
            if index < len(values) and values[index] is not None:
                node.left = TreeNode(values[index])
                queue.append(node.left)
            index += 1
            if index < len(values) and values[index] is not None:
                node.right = TreeNode(values[index])
                queue.append(node.right)
            index += 1
        return root

    def list_node(values):
        dummy = ListNode()
        tail = dummy
        for value in values or []:
            tail.next = ListNode(value)
            tail = tail.next
        return dummy.next

    def is_same_tree(left, right):
        if left is None or right is None:
            return left is right
        return (
            left.val == right.val
            and is_same_tree(left.left, right.left)
            and is_same_tree(left.right, right.right)
        )

    def is_same_list(left, right):
        while left is not None and right is not None:
            if left.val != right.val:
                return False
            left, right = left.next, right.next
        return left is None and right is None

    try:
        from itertools import pairwise
    except ImportError:  # pragma: no cover - Python 3.9 fallback
        def pairwise(values):
            iterator = iter(values)
            previous = next(iterator, None)
            for current in iterator:
                yield previous, current
                previous = current

    from heapq import heapify, heappop, heappush, heappushpop, heapreplace
    from math import ceil, comb, factorial, floor, gcd, isqrt, lcm, prod, sqrt

    ns.update(
        {
            "Counter": Counter,
            "OrderedDict": OrderedDict,
            "defaultdict": defaultdict,
            "deque": deque,
            "TreeNode": TreeNode,
            "ListNode": ListNode,
            "tree_node": tree_node,
            "list_node": list_node,
            "is_same_tree": is_same_tree,
            "is_same_list": is_same_list,
            "pairwise": pairwise,
            "ceil": ceil,
            "comb": comb,
            "factorial": factorial,
            "floor": floor,
            "gcd": gcd,
            "isqrt": isqrt,
            "lcm": lcm,
            "prod": prod,
            "sqrt": sqrt,
            "heapify": heapify,
            "heappop": heappop,
            "heappush": heappush,
            "heappushpop": heappushpop,
            "heapreplace": heapreplace,
            "inf": float("inf"),
        }
    )
    # Ensure __name__ exists to avoid NameError during module-level guards in functional tests
    if "__name__" not in ns:
        ns["__name__"] = "__not_main__"
    if extra_globals:
        ns.update(extra_globals)
    return ns


def _exec_with_isolated_locals(code_obj, globals_ns):
    """
    Execute code while preserving normal exec semantics (globals == locals)
    so that names defined during exec are visible to functions created and
    invoked within the same exec. Protected globals (e.g., debug hooks) are
    shielded from writes and served from preserved values within the block.
    """
    # Minimal locals proxy: forwards to globals, blocks writes/deletes to protected names
    class _GuardedLocals(MutableMapping):
        def __init__(self, backing):
            self._b = backing
        def __getitem__(self, key):
            return self._b[key]
        def __setitem__(self, key, value):
            if key in PROTECTED_GLOBAL_NAMES:
                return
            self._b[key] = value
        def __delitem__(self, key):
            if key in PROTECTED_GLOBAL_NAMES:
                return
            del self._b[key]
        def __iter__(self):
            return iter(self._b)
        def __len__(self):
            return len(self._b)

    exec(code_obj, globals_ns, _GuardedLocals(globals_ns))


def _to_safe_jsonable(value):
    """
    Convert a Python value into a JSON-serializable structure consisting only of
    primitives (None, bool, int, float, str) and containers (list, dict).
    Raises TypeError when encountering unsupported types to prevent equality
    spoofing via custom objects.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_safe_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_safe_jsonable(v) for k, v in value.items()}
    raise TypeError(f"Non-serializable result type: {type(value).__name__}")


def reliability_guard():
    """
    This disables various destructive functions and prevents the generated code
    from interfering with the test (e.g. fork bomb, killing other processes,
    removing filesystem files, etc.)

    WARNING
    This function is NOT a security sandbox. Untrusted code, including, model-
    generated code, should not be blindly executed outside of one. See the
    Codex paper for more information about OpenAI's code sandbox, and proceed
    with caution.
    """

    faulthandler.disable()

    # Suppress noisy SyntaxWarning (e.g., invalid escape sequences in user regex strings)
    try:
        import warnings as _warnings
        _warnings.filterwarnings("ignore", category=SyntaxWarning)
    except Exception:
        pass

    import builtins

    set_memory_limits(MAX_ADDITIONAL_MEMORY_BYTES)

    builtins.exit = None
    builtins.quit = None
    builtins.open = None

    import os

    os.environ["OMP_NUM_THREADS"] = "1"

    os.kill = None
    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.fork = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.fchdir = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None

    import shutil

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None

    import subprocess

    subprocess.Popen = None  # type: ignore

    import sys

    sys.modules["ipdb"] = None
    sys.modules["joblib"] = None
    sys.modules["resource"] = None
    sys.modules["psutil"] = None
    sys.modules["tkinter"] = None
    sys.modules["inspect"] = None
    sys.modules["ctypes"] = None
    sys.modules["threading"] = None
    sys.modules["multiprocessing"] = None
    sys.modules["socket"] = None
    sys.modules["ssl"] = None
    sys.modules["urllib"] = None
    sys.modules["requests"] = None

    try:
        # Remove frame introspection which enables test data exfiltration
        sys._getframe = None  # type: ignore[attr-defined]
    except Exception:
        pass


def _short_trace(e, limit=3):
    """Return a compact traceback focused on the user's solution.

    We intentionally filter out frames that originate from this harness file
    so that the user only sees locations within their submitted code
    ("Solution.py"). If no solution frames are present (e.g., argument errors
    raised at the call site), we only show the error message.
    """
    frames = traceback.extract_tb(e.__traceback__)
    solution_frames = [
        f for f in frames
        if isinstance(getattr(f, "filename", None), str)
        and f.filename == FILENAME
    ]
    tail = solution_frames[-limit:] if solution_frames else []
    lines = [f"{type(e).__name__}: {e}"]
    for f in tail:
        if f.line:
            lines.append(f"  {f.line}")
        lines.append(f"Line {f.lineno} in {f.name} ({FILENAME})")
    return "\n".join(lines)


def run_test_func(completion, test_input, test_output, fn_name, namespace=None):
    namespace = _create_sandbox_namespace() if namespace is None else namespace
    # compile with postponed annotations (equivalent to: from __future__ import annotations)
    code_obj = compile(
        completion,
        FILENAME,
        "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    _exec_with_isolated_locals(code_obj, namespace)

    def _infer_func_name(src, explicit_name):
        try:
            tree = ast.parse(src)
            if explicit_name:
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef) and node.name == explicit_name:
                        return explicit_name
            for node in tree.body:  # fall back to first function definition
                if isinstance(node, ast.FunctionDef):
                    return node.name
        except Exception:
            pass
        return None

    if fn_name != "" and fn_name in namespace and callable(namespace[fn_name]):
        func_name = fn_name
    else:
        func_name = _infer_func_name(completion, fn_name)
        if func_name not in namespace or not callable(namespace.get(func_name, None)):
            func_name = completion.split("(")[0].split()[-1]

    output = io.StringIO()
    sys.stdout = output
    old_stderr = _capture_stderr(namespace)

    try:
        if isinstance(test_input, dict):
            result_output = namespace[func_name](**test_input)
        else:
            test_input_args = [json.loads(x) for x in test_input.split()]
            result_output = namespace[func_name](*test_input_args)

        # Enforce structural, JSON-like equality; reject custom objects
        try:
            lhs = _to_safe_jsonable(result_output)
            rhs = _to_safe_jsonable(json.loads(test_output))
            lhs_dump = json.dumps(lhs, sort_keys=True, separators=(",", ":"))
            rhs_dump = json.dumps(rhs, sort_keys=True, separators=(",", ":"))
            if lhs_dump != rhs_dump:
                return False, result_output
            return True, result_output
        except Exception as ser_err:
            error_msg = f"{ERROR_PREFIX}{ser_err}"
            return False, error_msg

    except BaseException as e:
        error_msg = f"{ERROR_PREFIX}{_short_trace(e)}"
        return False, error_msg

    finally:
        sys.stdout = sys.__stdout__
        sys.stderr = old_stderr


def run_test_std(completion, test_input, test_output, namespace=None):
    namespace = _create_sandbox_namespace() if namespace is None else namespace
    output = io.StringIO()
    old_stdout, old_stdin = sys.stdout, sys.stdin
    old_stderr = _capture_stderr(namespace)
    try:
        sys.stdout = output
        sys.stdin = io.StringIO(test_input)
        code_obj = compile('__name__ = "__main__"\n' + completion, FILENAME, "exec")
        _exec_with_isolated_locals(code_obj, namespace)
        out = output.getvalue().strip().replace("\n", " ").replace("\r", "")
        expected = test_output.strip().replace("\n", " ").replace("\r", "")
        return out == expected, output.getvalue().strip()
    except BaseException as e:
        return False, f"{ERROR_PREFIX}{_short_trace(e)}"
    finally:
        sys.stdout = old_stdout
        sys.stdin = old_stdin
        sys.stderr = old_stderr


def run_test_code(completion, test_input, namespace=None):
    namespace = _create_sandbox_namespace() if namespace is None else namespace
    namespace["__name__"] = "__main__"
    code_obj = compile(completion, FILENAME, "exec")
    _exec_with_isolated_locals(code_obj, namespace)

    old_stderr = _capture_stderr(namespace)
    try:
        test_code_obj = compile(test_input, TESTS_FILENAME, "exec")
        _exec_with_isolated_locals(test_code_obj, namespace)
        return True, "All tests pass"
    except BaseException as e:
        return False, f"{ERROR_PREFIX}{_short_trace(e)}"
    finally:
        sys.stderr = old_stderr


def run_tests_for_one_example(test_cases, completion, send_conn, sparse_rewards, test_idx):
    """Run a single test case (test_idx) for one completion"""

    # Be robust to missing metadata keys: default to functional tests with no explicit fn_name.
    test_type = test_cases.get("testtype", "functional")
    fn_name = test_cases.get("fn_name", "")

    # context can be None when LCB/public_test_cases has "context": null
    context = test_cases.get("context") or ""
    globals = _create_sandbox_namespace()
    if context.strip() != "":
        code_obj = compile(context, CONTEXT_FILENAME, "exec")
        _exec_with_isolated_locals(code_obj, globals)

    reliability_guard()
    old_stderr = _capture_stderr(globals)

    time_elapsed = float("inf")
    test_input = test_cases["inputs"][test_idx]
    test_output = test_cases["outputs"][test_idx]
    output_value = ""
    test_debug = ""

    try:
        # OUTER block
        time_start = time.time()
        try:
            # INNER block (actual test code execution)
            if test_type == "functional":
                passed, output_value = run_test_func(
                    completion, copy.deepcopy(test_input), copy.deepcopy(test_output), fn_name, globals
                )
            elif test_type == "stdin":
                test_output = test_output.strip()
                if test_output.endswith("-"):
                    test_output = test_output[: test_output.rfind("-")].rstrip()  # Remove '-' if present and trailing
                passed, output_value = run_test_std(
                    completion, copy.deepcopy(test_input), copy.deepcopy(test_output), globals
                )
            elif test_type == "code":
                passed, output_value = run_test_code(completion, copy.deepcopy(test_input), globals)
            else:
                raise ValueError(f"Invalid test type: {test_type}")

        except BaseException as e:
            passed = False
            output_value = f"{ERROR_PREFIX}{_short_trace(e)}"

        finally:
            time_elapsed = time.time() - time_start

        if DEBUG_BUFFER_NAME in globals:
            test_debug = globals[DEBUG_BUFFER_NAME].getvalue()

        record = {
            "test_idx": test_idx,
            "input": test_input,
            "expected": test_output,
            "actual": output_value,
            "passed": passed,
            "debug": test_debug,
            "time": time_elapsed,
        }

        try:
            send_conn.send(record)
        except Exception:
            print(f"[{test_idx}] SEND ERROR: {type(e).__name__}: {e}\n")

        # End INNER block

    except BaseException as outer_e:
        # Error in OUTER block
        print(f"[{test_idx}] OUTER EXCEPTION: {type(outer_e).__name__}: {outer_e}\n")

        record = {
            "test_idx": test_idx,
            "input": test_input,
            "expected": test_output,
            "actual": f"{OUTER_ERROR_PREFIX}{_short_trace(outer_e)}",
            "passed": False,
            "debug": "",
            "time": float("inf"),
        }
        send_conn.send(record)

    finally:
        sys.stderr = old_stderr
        send_conn.close()


def extract_code(response):
    """
    Extract python code from a model response.

    This function is intentionally robust for CRL/Code-style prompts where:
    - The model may output code without markdown fences
    - The model may wrap code in <answer>...</answer>
    - The model may output multiple fenced blocks (we want the most likely final answer)
    """

    def _last_answer_section(text: str) -> str:
        # Keep behavior aligned with coder1: prefer the last <answer>...</answer> if present.
        matches = list(re.finditer(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE))
        if matches:
            return matches[-1].group(1).strip()
        return text

    def _iter_fenced_blocks(text: str):
        # Support ```python\n...\n``` and ```\n...\n```; be permissive with whitespace.
        pattern = re.compile(r"```(?:\s*(\w+))?\s*\n(.*?)```", flags=re.DOTALL)
        for m in pattern.finditer(text):
            lang = (m.group(1) or "").strip().lower()
            code = (m.group(2) or "").strip("\n")
            yield {"lang": lang, "code": code, "start": m.start()}

    def _try_compile(src: str) -> bool:
        try:
            compile(src, FILENAME, "exec")
            return True
        except Exception:
            return False

    def _defined_top_level_functions(src: str) -> set[str]:
        try:
            tree = ast.parse(src)
        except Exception:
            return set()
        return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}

    def _extract_plain_python(text: str) -> Optional[str]:
        # If there's no fence, we still try to salvage plain python code.
        s = text.strip()
        if not s:
            return None
        if _try_compile(s):
            return s

        # Heuristic: drop leading non-code lines and retry from a likely code boundary.
        # LCB-style answers are often full scripts that may start with shebang/comments/docstrings.
        lines = s.splitlines()
        start_pat = re.compile(
            r"^\s*(?:"
            r"#!"
            r"|#"
            r"|\"\"\"|'''"
            r"|from\b|import\b"
            r"|def\b|class\b"
            r"|if\s+__name__\s*=="
            r")"
        )
        candidate_starts = [i for i, line in enumerate(lines) if start_pat.match(line)]
        # Always also try from the first import/def/class if present (more precise than comment/shebang).
        for i, line in enumerate(lines):
            if re.match(r"^\s*(from|import|def|class)\b", line):
                if i not in candidate_starts:
                    candidate_starts.insert(0, i)
                break

        # Try a few candidate cut points (avoid O(n^2) worst-case on very long outputs).
        for start_idx in candidate_starts[:50]:
            cand = "\n".join(lines[start_idx:]).strip()
            if cand and _try_compile(cand):
                return cand
        return None

    text = response or ""
    answer_text = _last_answer_section(text)

    # Prefer fenced blocks inside <answer> if present; otherwise search full response.
    blocks = list(_iter_fenced_blocks(answer_text))
    if not blocks:
        blocks = list(_iter_fenced_blocks(text))

    if blocks:
        # Choose a block that is most likely the final runnable solution.
        # Priority: compiles > python-lang > contains at least one def > later blocks.
        scored = []
        for b in blocks:
            # Do NOT strip leading spaces: they may be meaningful (e.g., body-only completions).
            code = (b["code"] or "").strip("\n")
            compiles = _try_compile(code)
            lang_is_py = b["lang"] in ("py", "python", "")
            has_def = bool(_defined_top_level_functions(code))
            scored.append(((1 if compiles else 0, 1 if lang_is_py else 0, 1 if has_def else 0, b["start"]), code))
        scored.sort(key=lambda x: x[0])
        return scored[-1][1]

    # No fences: attempt to interpret response as plain python.
    return _extract_plain_python(answer_text) or _extract_plain_python(text)


def _infer_expected_entry_point(test_cases: dict, extra_info: Optional[dict]) -> Optional[str]:
    """
    Infer the expected entry point (function or class name).

    Order:
    1) test_cases["fn_name"] if present (LCB-style functional tests)
    2) starter signature in extra_info["prompt"] (CRL/Code): def fn(...) or class X:
    3) reference solution in extra_info["reference"] (CRL/Code)
    4) static analysis of CRL functional script (code test): called but not defined
    """
    fn = (test_cases or {}).get("fn_name") or ""
    fn = fn.strip() if isinstance(fn, str) else ""
    if fn:
        return fn

    extra_info = extra_info or {}
    prompt = str(extra_info.get("prompt") or "")
    reference = str(extra_info.get("reference") or "")

    def _find_def_name(text: str) -> Optional[str]:
        m = re.search(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", text, flags=re.MULTILINE)
        return m.group(1) if m else None

    def _find_class_name(text: str) -> Optional[str]:
        m = re.search(r"^\s*class\s+([A-Za-z_]\w*)\s*[:\(]", text, flags=re.MULTILINE)
        return m.group(1) if m else None

    fn = _find_def_name(prompt) or _find_def_name(reference)
    if fn:
        return fn
    fn = _find_class_name(prompt) or _find_class_name(reference)
    if fn:
        return fn

    # If this is a "code" test, inputs are full python scripts (e.g., CRL ground_truth["functional"]).
    if (test_cases or {}).get("testtype") == "code":
        try:
            script = (test_cases.get("inputs") or [None])[0]
        except Exception:
            script = None
        if isinstance(script, str) and script.strip():
            try:
                tree = ast.parse(script)
                defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
                call_counts: dict[str, int] = {}
                for n in ast.walk(tree):
                    if isinstance(n, ast.Call):
                        f = n.func
                        if isinstance(f, ast.Name):
                            name = f.id
                            call_counts[name] = call_counts.get(name, 0) + 1
                        elif isinstance(f, ast.Attribute):
                            # e.g. Solution().reachableNodes -> get Solution
                            if isinstance(f.value, ast.Name):
                                name = f.value.id
                                call_counts[name] = call_counts.get(name, 0) + 1
                candidates = [
                    (cnt, name)
                    for name, cnt in call_counts.items()
                    if name not in defined and not name.startswith("_")
                ]
                if candidates:
                    candidates.sort()
                    return candidates[-1][1]
            except Exception:
                pass

    return None


def _infer_signature_line(extra_info: Optional[dict], fn_name: str) -> Optional[str]:
    """Try to find an explicit `def fn_name(...):` line from prompt/reference."""
    extra_info = extra_info or {}
    texts = [
        str(extra_info.get("prompt") or ""),
        str(extra_info.get("reference") or ""),
    ]
    for t in texts:
        m = re.search(rf"^\s*(def\s+{re.escape(fn_name)}\s*\(.*\)\s*:)\s*$", t, flags=re.MULTILINE)
        if m:
            return m.group(1)
    return None


def _indent_as_function_body(body_src: str, indent: str = "    ") -> str:
    lines = (body_src or "").splitlines()
    # Strip common leading indentation (best-effort) to support "body-only" code blocks.
    non_empty = [ln for ln in lines if ln.strip()]
    if non_empty:
        prefix_lens = []
        for ln in non_empty:
            m = re.match(r"^([ \t]+)", ln)
            prefix_lens.append(len(m.group(1)) if m else 0)
        strip_len = min(prefix_lens) if prefix_lens else 0
    else:
        strip_len = 0
    stripped = [ln[strip_len:] if len(ln) >= strip_len else ln for ln in lines]
    # Ensure at least a pass statement if body is empty after stripping
    if not any(ln.strip() for ln in stripped):
        stripped = ["pass"]
    return "\n".join((indent + ln) if ln.strip() else "" for ln in stripped).rstrip() + "\n"


def _normalize_completion_for_entry_point(
    completion_src: str,
    expected_fn: Optional[str],
    extra_info: Optional[dict],
) -> str:
    """
    Make the extracted completion runnable against CRL/Code functional scripts:
    - If completion already defines expected fn/class, return as-is.
    - If expected is a function but completion defines one with different name, add alias.
    - If completion has only function body (no def), wrap with starter signature.
    - Do NOT wrap when expected is a class (e.g. Solution) and completion defines it.
    """
    if not expected_fn:
        return completion_src

    src = (completion_src or "").strip("\n")
    if not src:
        return completion_src

    try:
        tree = ast.parse(src)
        defined_funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        defined_classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    except Exception:
        defined_funcs = []
        defined_classes = []

    if expected_fn in defined_funcs or expected_fn in defined_classes:
        return completion_src

    if len(defined_classes) > 0 and expected_fn not in defined_classes:
        # Completion defines classes but not the expected one; don't wrap (could be LCB class-style)
        return completion_src

    if len(defined_funcs) == 1 and expected_fn not in defined_funcs:
        other = defined_funcs[0]
        return completion_src.rstrip() + f"\n\n{expected_fn} = {other}\n"

    if len(defined_funcs) == 0 and len(defined_classes) == 0:
        sig = _infer_signature_line(extra_info, expected_fn) or f"def {expected_fn}(*args, **kwargs):"
        wrapped = sig.strip() + "\n" + _indent_as_function_body(src)
        return wrapped

    return completion_src


def run_tests(test_cases: dict, solution, sparse_rewards, max_test_cases, extra_info: Optional[dict] = None):
    # ========== 提前做 test_cases 类型转换，供 _infer_expected_entry_point 使用 ==========
    # 支持 LCB 等格式：ground_truth 为 list，每项 {"input", "output", "testtype?", ...}
    if isinstance(test_cases, list):
        first = test_cases[0] if (len(test_cases) > 0 and isinstance(test_cases[0], dict)) else {}
        # LCB: input/output 表示 stdin/stdout，无 testtype 时默认 "stdin"
        explicit_testtype = first.get("testtype") or first.get("test_type")
        if not explicit_testtype and "input" in first and "output" in first:
            explicit_testtype = "stdin"
        test_cases = {
            "inputs": [case.get("input") if isinstance(case, dict) else case for case in test_cases],
            "outputs": [case.get("output") if isinstance(case, dict) else None for case in test_cases],
            "testtype": explicit_testtype or "functional",
            "fn_name": first.get("fn_name") or "",
            "time_limit": first.get("time_limit", DEFAULT_TIMEOUT) or DEFAULT_TIMEOUT,
            "context": first.get("context") or "",  # LCB can have "context": null
        }
    elif not isinstance(test_cases, dict):
        raise ValueError(f"test_cases must be dict or list, got {type(test_cases)}")

    test_type = test_cases.get("testtype", "functional")
    expected_fn = _infer_expected_entry_point(test_cases, extra_info) if test_type in ("code", "functional") else None
    completion = extract_code(solution)
    if completion is None:
        return [{
            "test_idx": 0,
            "input": None,
            "expected": None,
            "actual": INCORRECT_FORMAT,
            "passed": False,
            "debug": "",
            "time": float("inf"),
        }]
    # Only normalize for code/functional tests (alias/wrap by entry point); stdin tests need raw script
    if test_type in ("code", "functional") and expected_fn:
        completion = _normalize_completion_for_entry_point(completion, expected_fn, extra_info)

    # 原逻辑：计算测试用例数量
    num_test_cases = min(max_test_cases, len(test_cases["inputs"])) if max_test_cases else len(test_cases["inputs"])

    # 兼容没有显式 time_limit 字段的情况（如 CRL/Code 的 functional 测试）
    timeout_raw = test_cases.get("time_limit", DEFAULT_TIMEOUT)
    try:
        timeout_per_test_case = float(timeout_raw) if timeout_raw is not None else DEFAULT_TIMEOUT
    except Exception:
        timeout_per_test_case = DEFAULT_TIMEOUT

    records = []
    process_data = []

    for test_idx in range(num_test_cases):
        parent_conn, child_conn = multiprocessing.Pipe(duplex=False)
        p = multiprocessing.Process(target=run_tests_for_one_example, args=(test_cases, completion, child_conn, sparse_rewards, test_idx))
        p.start()
        child_conn.close()  # Close in parent to avoid resource leaks
        process_data.append({"process": p, "parent_conn": parent_conn})

    start_time = time.time()
    for test_idx, data in enumerate(process_data):
        p = data["process"]
        parent_conn = data["parent_conn"]

        # timeout for a single test; since all tests have started in parallel, we need to calculate the remaining time for each test
        timeout_this_test = max(0, timeout_per_test_case * TIMEOUT_SCALER + 1 - (time.time() - start_time))
        if parent_conn.poll(timeout_this_test):
            try:
                # receive the result from the child process
                result = parent_conn.recv()
            except Exception as e:
                # any other error (eg process died without sending a result)
                result = {
                    "test_idx": test_idx,
                    "input": test_cases["inputs"][test_idx],
                    "expected": test_cases["outputs"][test_idx],
                    "actual": f"Process Error: {_short_trace(e)}",
                    "passed": False,
                    "debug": "",
                    "time": float("inf"),
                }
        else:
            # process timed out
            result = {
                "test_idx": test_idx,
                "input": test_cases["inputs"][test_idx],
                "expected": test_cases["outputs"][test_idx],
                "actual": TIMEOUT,
                "passed": False,
                "debug": "",
                "time": float("inf"),
            }

        records.append(result)

        # clean-up process
        p.join(timeout=0)
        if p.is_alive():
            p.kill()
            p.join()

    assert len(records) == num_test_cases
    return records

def compute_score(solution: str, ground_truth: str, extra_info=None, sparse_rewards=False, max_test_cases=None):
    extra_info = extra_info or {}
    split = extra_info.get("split", "train")
    was_truncated = extra_info.get("truncated", False)

    if split == "test":
        sparse_rewards = True

    try:
        test_cases = json.loads(ground_truth)
    except Exception:
        print("Error when reading tests: " + ground_truth[:1000])
        return {
            "score": 0.0,
            "acc": 0.0,
            "pred": "",
            "incorrect_format": 0,
            "error_in_test_cases": 1,
            "timed_out": 0,
            "truncated": 1 if was_truncated else 0,
            "truncated_and_missing_answer": 1 if was_truncated else 0,
        }

    # Support CRL/Code mixed ground_truth formats:
    # 1) {"functional": "..."} - TACO/LCB style: full test script, wrap as single "code" test
    # 2) {"inputs": [...], "outputs": [...]} - stdin/stdout style: set testtype="stdin"
    if isinstance(test_cases, dict):
        if "functional" in test_cases and "inputs" not in test_cases:
            functional_code = test_cases["functional"]
            test_cases = {
                "inputs": [functional_code],
                "outputs": [None],
                "testtype": "code",
                "fn_name": "",
                "time_limit": DEFAULT_TIMEOUT,
                "context": "",
            }
        elif "inputs" in test_cases and "outputs" in test_cases:
            # stdin/stdout pairs: ensure testtype is "stdin" (default "functional" would
            # wrongly treat stdin string as space-separated JSON args for run_test_func)
            test_cases = dict(test_cases)
            if not test_cases.get("testtype"):
                test_cases["testtype"] = "stdin"
            test_cases.setdefault("fn_name", "")
            test_cases.setdefault("time_limit", DEFAULT_TIMEOUT)
            test_cases.setdefault("context", "")

    records = run_tests(
        test_cases=test_cases,
        solution=solution,
        sparse_rewards=sparse_rewards,
        max_test_cases=max_test_cases if split != "test" else None,
        extra_info=extra_info,
    )

    correct_answers = [1.0 if r["passed"] else 0.0 for r in records]
    predictions = str([r["actual"] for r in records])[-5000:]
    accuracy = np.mean(correct_answers)

    if sparse_rewards:
        reward = 1.0 if accuracy == 1.0 else 0.0
    else:
        reward = accuracy

    incorrect_format = (len(records) == 1) and (not records[0]["passed"]) and (records[0]["actual"] == INCORRECT_FORMAT)
    error_in_test_cases = any([((not r["passed"]) and isinstance(r["actual"], str) and ERROR_PREFIX in r["actual"]) for r in records])
    timed_out = np.mean([1.0 if (not r["passed"]) and (r["actual"] == TIMEOUT) else 0.0 for r in records])
    if FORMAT_PENALTY and split == "train" and incorrect_format and (not was_truncated):
        reward -= 0.5

    return {
        "score": reward,
        "acc": accuracy,
        "pred": predictions,
        "incorrect_format": 1 if incorrect_format else 0,
        "error_in_test_cases": 1 if error_in_test_cases else 0,
        "timed_out": 1 if timed_out else 0,
        "truncated": 1 if was_truncated else 0,
        "truncated_and_missing_answer": 1 if incorrect_format and was_truncated else 0,
    }
