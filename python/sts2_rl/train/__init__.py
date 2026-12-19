"""Full-run PPO training CLI package."""

from .cli import build_arg_parser
from .loop import main
from .setup import load_init_weights_compatible as _load_init_weights_compatible

__all__ = [
    "_load_init_weights_compatible",
    "build_arg_parser",
    "main",
]
