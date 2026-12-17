"""Public exceptions that callers can catch without importing inference backends."""


class FoldJetError(Exception):
    """Base class for FoldJet lifecycle and input errors."""


class InputError(FoldJetError, ValueError):
    """An input or per-call sampling option is invalid."""


class WeightsNotFoundError(FoldJetError, FileNotFoundError):
    """A model's weights are not installed and could not be (or must not be) fetched.

    The message says what to run. It is a `FileNotFoundError`, like the error of
    `load_model(model, download=False)`, and the CLI prints it as one line.
    """


class ModelClosedError(FoldJetError, RuntimeError):
    """A closed predictor cannot execute inference."""


class ConcurrentCallError(FoldJetError, RuntimeError):
    """A predictor or trunk state is already serving another operation."""


class TrunkStateError(FoldJetError, ValueError):
    """A trunk state is closed or belongs to another predictor."""


class InputWarning(UserWarning):
    """An input is accepted but probably not what was meant.

    The CLI prints it as `Warning: ...`.
    """
