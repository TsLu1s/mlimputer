import pytest
import tempfile
import json
from pathlib import Path

from mlimputer.utils.serialization import ModelSerializer
from mlimputer.utils.exceptions import SerializationError


@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


class TestModelSerializer:
    def test_save_load_joblib(self, tmp_dir):
        obj = {"key": "value", "nums": [1, 2, 3]}
        path = tmp_dir / "test.joblib"
        ModelSerializer.save(obj, path, format="joblib")
        loaded = ModelSerializer.load(path, format="joblib")
        assert loaded == obj

    def test_save_load_pickle(self, tmp_dir):
        obj = {"key": "value"}
        path = tmp_dir / "test.pkl"
        ModelSerializer.save(obj, path, format="pickle")
        loaded = ModelSerializer.load(path, format="pickle")
        assert loaded == obj

    def test_save_load_json(self, tmp_dir):
        obj = {"key": "value", "number": 42}
        path = tmp_dir / "test.json"
        ModelSerializer.save(obj, path, format="json")
        loaded = ModelSerializer.load(path, format="json")
        assert loaded == obj

    def test_unsupported_format_save(self, tmp_dir):
        with pytest.raises(SerializationError, match="Unsupported format"):
            ModelSerializer.save({}, tmp_dir / "test.xyz", format="xyz")

    def test_unsupported_format_load(self, tmp_dir):
        # Create file first so file-not-found check passes before format check
        path = tmp_dir / "test.xyz"
        path.touch()
        with pytest.raises(SerializationError, match="Unsupported format"):
            ModelSerializer.load(path, format="xyz")

    def test_load_nonexistent_raises(self, tmp_dir):
        with pytest.raises(SerializationError, match="File not found"):
            ModelSerializer.load(tmp_dir / "no_such_file.joblib", format="joblib")

    def test_metadata_saved(self, tmp_dir):
        path = tmp_dir / "test.joblib"
        meta = {"version": "1.0", "model": "test"}
        ModelSerializer.save({"data": 1}, path, format="joblib", metadata=meta)
        meta_path = path.with_suffix(".meta.json")
        assert meta_path.exists()
        with open(meta_path) as f:
            saved_meta = json.load(f)
        assert saved_meta["version"] == "1.0"
        assert "save_timestamp" in saved_meta

    def test_load_with_metadata(self, tmp_dir):
        path = tmp_dir / "test.joblib"
        meta = {"version": "2.0"}
        ModelSerializer.save({"data": 1}, path, format="joblib", metadata=meta)
        obj, loaded_meta = ModelSerializer.load_with_metadata(path, format="joblib")
        assert obj == {"data": 1}
        assert loaded_meta["version"] == "2.0"

    def test_load_with_no_metadata(self, tmp_dir):
        path = tmp_dir / "test.joblib"
        ModelSerializer.save({"data": 1}, path, format="joblib")
        obj, loaded_meta = ModelSerializer.load_with_metadata(path, format="joblib")
        assert obj == {"data": 1}
        assert loaded_meta is None

    def test_creates_parent_dirs(self, tmp_dir):
        path = tmp_dir / "sub" / "dir" / "test.joblib"
        ModelSerializer.save({"data": 1}, path, format="joblib")
        assert path.exists()
