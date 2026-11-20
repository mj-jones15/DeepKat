import os
import torch

# Random seed
SEED = 2026

# Time signature and grid
TIME_SIGNATURE = (4, 4)
STEPS_PER_BAR = 8
TOTAL_BARS = 8
TOTAL_STEPS = STEPS_PER_BAR * TOTAL_BARS  # 64 steps (8th notes)
STEP_QUARTER_LENGTH = 0.5  # 8th note = 0.5 quarter lengths in music21

# Generation budget. A completion is 525 Qwen tokens (+1 EOS): spaces and newlines are
# separate tokens next to the 49 added music tokens. 540 leaves a small margin.
MAX_COMPLETION_TOKENS = 540

# Voice ranges (inclusive MIDI pitches)
# S: C4 (60) to A5 (81)
# A: F3 (53) to D5 (74)
# T: C3 (48) to A4 (69)
# B: C2 (36) to D4 (62)
VOICE_RANGES = {
    "S": (60, 81),
    "A": (53, 74),
    "T": (48, 69),
    "B": (36, 62),
}

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
NOTTINGHAM_DIR = os.path.join(DATA_DIR, "nottingham")
NOTTINGHAM_ABC_DIR = os.path.join(NOTTINGHAM_DIR, "ABC_cleaned")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")

# Safe MPS Configuration & PyTorch 2.15 Event Patch (guarded strictly to Apple Silicon MPS)
if torch.backends.mps.is_available() and not torch.cuda.is_available():
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    if hasattr(torch, "Event"):
        class SafeEvent:
            """
            On macOS Apple Silicon with PyTorch 2.15, torch.Event().record() inside
            transformers DeferredStopCheck throws an NSInvalidArgumentException.
            We wrap torch.Event safely at runtime strictly on MPS to avoid this crash.
            CUDA and CPU environments use standard PyTorch events.
            """
            def __init__(self, *args, **kwargs):
                pass
            def record(self, stream=None):
                pass
            def wait(self, stream=None):
                pass
            def query(self):
                return True
            def elapsed_time(self, end_event):
                return 0.0
            def synchronize(self):
                if torch.backends.mps.is_available():
                    torch.mps.synchronize()
        torch.Event = SafeEvent

def get_device() -> torch.device:
    """Device-agnostic helper: cuda if available, else mps, else cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_dtype_name() -> str:
    """bf16 on GPUs that support it (A100+); fp32 elsewhere (MPS smoke tests, V100, CPU)."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "bfloat16"
    return "float32"
