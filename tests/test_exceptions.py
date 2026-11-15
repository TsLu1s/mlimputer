import pytest

from mlimputer.utils.exceptions import (
    MLImputerError,
    DataValidationError,
    ModelNotFittedError,
    ConfigurationError,
    ImputationError,
    PreprocessingError,
    EvaluationError,
    SerializationError,
    IncompatibleDataError,
)


class TestExceptionHierarchy:
    def test_all_inherit_from_base(self):
        for exc_class in [
            DataValidationError,
            ModelNotFittedError,
            ConfigurationError,
            ImputationError,
            PreprocessingError,
            EvaluationError,
            SerializationError,
            IncompatibleDataError,
        ]:
            assert issubclass(exc_class, MLImputerError)
            assert issubclass(exc_class, Exception)

    def test_message_and_details(self):
        err = ConfigurationError("bad config", details={"key": "value"})
        assert str(err) == "bad config"
        assert err.message == "bad config"
        assert err.details == {"key": "value"}

    def test_default_details(self):
        err = MLImputerError("test")
        assert err.details == {}

    def test_can_be_raised_and_caught(self):
        with pytest.raises(ModelNotFittedError):
            raise ModelNotFittedError("not fitted")

    def test_caught_as_base(self):
        with pytest.raises(MLImputerError):
            raise SerializationError("file not found")
