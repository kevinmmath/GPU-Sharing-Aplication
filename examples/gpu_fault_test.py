"""
examples/gpu_fault_test.py
─────────────────────────────────────────────────────────────────────────────
GPU Fault Testing Suite — Python + PyTorch

Simulates common GPU / PyTorch failure scenarios and verifies that each one
is caught gracefully.  The program prints a custom fault message, the Python
exception type, and the actual error text for every test case, then
**continues execution** without crashing.

Tested faults
─────────────
  1. CUDA Out of Memory    — allocate an impossibly large GPU tensor
  2. Syntax Error          — exec() invalid Python code at runtime
  3. Type Error            — perform illegal datatype operations on tensors
  4. Name Error            — reference an undefined variable
  5. Runtime Error         — trigger a PyTorch shape / device mismatch

Usage
─────
  python examples/gpu_fault_test.py
"""

import sys
import os
import io

# Force UTF-8 output so Windows consoles don't choke on special characters
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── make project root importable so `fake_cuda` resolves ──────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn

# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

# Counters to track pass / fail across the entire suite
_passed = 0
_failed = 0


def run_fault_test(test_id: int, title: str, fault_message: str, test_fn):
    """
    Execute *test_fn* inside a try/except block.

    Prints
    ------
    • Custom fault message   — what we *expected* to go wrong
    • Python exception type  — e.g. RuntimeError, TypeError
    • Actual error message   — the string Python / PyTorch produced

    The program never crashes; every exception is caught here.
    """
    global _passed, _failed

    banner = f"  TEST {test_id}: {title}"
    print("\n" + "═" * 64)
    print(banner)
    print("═" * 64)

    try:
        test_fn()
        # If we reach here the fault was NOT raised — unexpected.
        print(f"  ⚠  No exception raised (expected one).")
        _failed += 1
    except Exception as exc:
        # ── Print the three required items ────────────────────────────────
        print(f"  🔴 Fault message   : {fault_message}")
        print(f"  🔴 Exception type  : {type(exc).__name__}")
        print(f"  🔴 Error details   : {exc}")
        _passed += 1

    # Confirm the program is still alive
    print("  ✅ Program continues after fault.\n")


# ══════════════════════════════════════════════════════════════════════════════
#  FAULT DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

# --------------------------------------------------------------------------- #
# 1. CUDA Out of Memory
#    Attempt to allocate a tensor so large that no GPU (or CPU fallback)
#    could satisfy the request.  On a CUDA-enabled machine this raises
#    torch.cuda.OutOfMemoryError; on CPU-only builds it raises RuntimeError
#    because of the invalid device request, or a MemoryError / RuntimeError
#    from the sheer allocation size.
# --------------------------------------------------------------------------- #
def test_cuda_oom():
    if torch.cuda.is_available():
        # ~1 PB — guaranteed to exceed any GPU's VRAM
        _ = torch.empty(1024, 1024, 1024, 1024, device="cuda")
    else:
        # No CUDA device present — requesting "cuda" itself will fail,
        # which is a valid OOM-category fault for this test environment.
        _ = torch.empty(1024, 1024, 1024, 1024, device="cuda")


# --------------------------------------------------------------------------- #
# 2. Syntax Error
#    Use exec() to dynamically evaluate a string that contains invalid
#    Python syntax.  This raises SyntaxError at parse time inside exec().
# --------------------------------------------------------------------------- #
def test_syntax_error():
    # The string below is intentionally malformed Python (missing colon
    # after the if-condition).
    exec("if True print('this will never run')")


# --------------------------------------------------------------------------- #
# 3. Type Error
#    Attempt to add a PyTorch tensor to a Python string.  Tensors do not
#    define __add__ for str operands, so Python raises TypeError.
# --------------------------------------------------------------------------- #
def test_type_error():
    tensor = torch.tensor([1.0, 2.0, 3.0])
    # Illegal operation: cannot add a tensor and a string
    _ = tensor + "invalid_string"


# --------------------------------------------------------------------------- #
# 4. Name Error
#    Reference a variable that was never defined in this scope.
#    Python raises NameError at runtime when the name lookup fails.
# --------------------------------------------------------------------------- #
def test_name_error():
    # 'undefined_gpu_tensor' has never been assigned anywhere
    print(undefined_gpu_tensor)  # noqa: F821


# --------------------------------------------------------------------------- #
# 5. Runtime Error
#    Trigger a PyTorch runtime error by performing a matrix multiplication
#    on two tensors whose inner dimensions do not match.
#    PyTorch validates shapes eagerly and raises RuntimeError.
# --------------------------------------------------------------------------- #
def test_runtime_error():
    a = torch.randn(3, 4)  # shape (3, 4)
    b = torch.randn(5, 6)  # shape (5, 6) — inner dims 4 ≠ 5
    # Matrix multiply requires a.shape[1] == b.shape[0]; this will fail.
    _ = torch.mm(a, b)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — run every fault test sequentially
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "▓" * 64)
    print("  GPU FAULT TESTING SUITE — Python + PyTorch")
    print("  PyTorch version : " + torch.__version__)
    print("  CUDA available  : " + str(torch.cuda.is_available()))
    print("▓" * 64)

    # ── Execute each fault simulation ─────────────────────────────────────
    run_fault_test(
        1,
        "CUDA Out of Memory",
        "Attempted to allocate an extremely large GPU tensor (1 PB) "
        "— exceeds available VRAM.",
        test_cuda_oom,
    )

    run_fault_test(
        2,
        "Syntax Error",
        "Dynamically executed invalid Python code via exec() "
        "— missing colon after if-condition.",
        test_syntax_error,
    )

    run_fault_test(
        3,
        "Type Error",
        "Performed an invalid datatype operation — tried to add a "
        "PyTorch tensor to a Python string.",
        test_type_error,
    )

    run_fault_test(
        4,
        "Name Error",
        "Accessed an undefined variable 'undefined_gpu_tensor' "
        "— name was never assigned.",
        test_name_error,
    )

    run_fault_test(
        5,
        "Runtime Error",
        "Triggered a PyTorch shape mismatch — matrix multiply with "
        "incompatible inner dimensions (4 ≠ 5).",
        test_runtime_error,
    )

    # ── Summary ───────────────────────────────────────────────────────────
    total = _passed + _failed
    print("\n" + "▓" * 64)
    print("  SUITE COMPLETE")
    print(f"  Tests run      : {total}")
    print(f"  Faults caught  : {_passed}")
    print(f"  Unexpected     : {_failed}")
    print("▓" * 64 + "\n")

    if _failed:
        print("  ⚠  Some tests did NOT raise the expected exception.")
    else:
        print("  ✅ All faults were caught — program never crashed!")

    print()


if __name__ == "__main__":
    main()
