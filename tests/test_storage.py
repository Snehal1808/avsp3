import pytest
from backend import storage


def test_observation_and_alert_persist(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history.db")
    storage.init_db()
    storage.save_observation(7, 21, 18.0, "Critical", {"sensor_1": 1.2})
    assert len(storage.load_history()) == 1
    alerts = storage.load_alerts()
    assert len(alerts) == 1
    assert alerts.iloc[0].severity == "Critical"


def test_healthy_observation_does_not_create_alert(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history.db")
    storage.init_db()
    storage.save_observation(2, 80, 80.0, "Healthy")
    assert len(storage.load_history()) == 1
    assert storage.load_alerts().empty


@pytest.mark.parametrize("rul,status", [(-1, "Critical"), (float("nan"), "Critical"), (15, "unknown")])
def test_invalid_observations_rejected(tmp_path, monkeypatch, rul, status):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "history.db")
    storage.init_db()
    with pytest.raises((ValueError, TypeError)):
        storage.save_observation(1, 1, rul, status)
