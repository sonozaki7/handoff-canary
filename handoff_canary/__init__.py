"""handoff-canary: a known-answer check for working-memory (KV cache) handoffs between language models."""
from .engine import Engine, load, cache_bytes, case_forms
from .canary import Canary, Probe, CheckResult, record_canary, plant, check, calibrate_min_pass, default_min_pass

__version__ = "0.2.0"
__all__ = ["Engine", "load", "cache_bytes", "case_forms", "Canary", "Probe", "CheckResult", "record_canary", "plant", "check",
           "calibrate_min_pass", "default_min_pass"]
