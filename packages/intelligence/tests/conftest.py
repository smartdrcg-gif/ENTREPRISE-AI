import importlib.util
from pathlib import Path

import pytest
from ea_predict.factory import open_gateway, open_service

# La même installation miniature que les tests d'EA-Predict.
_HELPER = Path(__file__).resolve().parents[2] / "predict" / "tests" / "conftest.py"
_spec = importlib.util.spec_from_file_location("predict_installation", _HELPER)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


@pytest.fixture(scope="session")
def installation(tmp_path_factory):
    root = tmp_path_factory.mktemp("assistant")
    return root, _module.build_installation(root)


@pytest.fixture(scope="session")
def service(installation):
    root, data = installation
    return open_service(data, root)


@pytest.fixture
def direction(service):
    return open_gateway(service, "direction", "test")
