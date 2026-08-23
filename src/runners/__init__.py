"""Runner registry."""

from .parallel_runner import ParallelRunner


REGISTRY = {"parallel": ParallelRunner}
