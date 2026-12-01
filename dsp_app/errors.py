"""Exceptions shared by the team."""


class ValidationError(ValueError):
    """A value or shape violates the agreed interface."""


class AudioIOError(Exception):
    """An audio file cannot be decoded or encoded as requested."""


class ModuleNotReadyError(RuntimeError):
    """A required team implementation has not been delivered yet."""
