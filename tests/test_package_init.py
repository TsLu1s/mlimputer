import pytest


class TestPackageImports:
    def test_import_mlimputer(self):
        import mlimputer

        assert hasattr(mlimputer, "__version__")
        assert mlimputer.__version__ == "2.1.0"

    def test_import_mlimputer_class(self):
        from mlimputer import MLimputer

        assert MLimputer is not None

    def test_import_imputation_strategy(self):
        from mlimputer import ImputationStrategy

        assert hasattr(ImputationStrategy, "RANDOM_FOREST")

    def test_import_problem_type(self):
        from mlimputer import ProblemType

        assert hasattr(ProblemType, "REGRESSION")
        assert hasattr(ProblemType, "BINARY_CLASSIFICATION")
        assert hasattr(ProblemType, "MULTICLASS_CLASSIFICATION")

    def test_import_factory(self):
        from mlimputer import ImputerFactory

        assert hasattr(ImputerFactory, "create")

    def test_import_config(self):
        from mlimputer import ImputerConfig

        assert ImputerConfig is not None

    def test_import_parameters(self):
        from mlimputer import imputer_parameters

        params = imputer_parameters()
        assert "RandomForest" in params

    def test_all_exports(self):
        import mlimputer

        for name in mlimputer.__all__:
            assert hasattr(mlimputer, name), f"{name} listed in __all__ but not importable"
