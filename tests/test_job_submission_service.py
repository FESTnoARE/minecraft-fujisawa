from types import SimpleNamespace

import numpy as np
import pytest

from regionmap.app import job_submission as service


class FakeRegion:
    def __init__(self, key="new", bounds=(0, 0, 10, 10), coords=None):
        self.key = key
        self.X0, self.Z0, self.X1, self.Z1 = bounds
        self.coords = coords or (
            np.array([-5, 2, 20, 15]),
            np.array([-5, -2, 20, 15]),
        )

    def coord_key(self):
        return self.key

    def to_block(self, lat, lon):
        return self.coords


class FakeProject:
    def __init__(self, region=None):
        self.region = region or FakeRegion()

    def to_dict(self):
        return {"name": "test", "region": {"mode": "area"}}


@pytest.fixture
def setup_builder(monkeypatch):
    project = FakeProject()
    monkeypatch.setattr(service, "build_project", lambda body, cfg: project)
    return project


def test_prepare_preview_keeps_area_and_does_not_validate_world(setup_builder):
    submission = service.prepare_job(
        {"kind": "preview", "world": "../ignored", "area": ["1", 2, 3, 4, 5]},
        SimpleNamespace(),
        None,
        lambda name: (_ for _ in ()).throw(AssertionError("world should be ignored")),
    )

    assert submission == {
        "kind": "preview",
        "world": None,
        "project": {"name": "test", "region": {"mode": "area"}},
        "area": [1, 2, 3, 4],
    }


def test_prepare_generate_rejects_different_world_region(setup_builder, monkeypatch):
    monkeypatch.setattr(service.Region, "from_dict", lambda data: FakeRegion(key="old"))
    worlds = SimpleNamespace(
        exists=lambda name: True,
        meta=lambda name: {"project": {"region": {"legacy": True}}},
    )

    with pytest.raises(service.JobSubmissionError) as error:
        service.prepare_job(
            {"kind": "generate", "world": "World"},
            SimpleNamespace(), worlds, lambda name: name,
        )

    assert error.value.status_code == 409


def test_prepare_partial_bbox_uses_world_region_and_clips_area(setup_builder, monkeypatch):
    world_region = FakeRegion(key="world", bounds=(0, 0, 10, 10))
    monkeypatch.setattr(service.Region, "from_dict", lambda data: world_region)
    worlds = SimpleNamespace(
        exists=lambda name: True,
        meta=lambda name: {"project": {"region": {"stored": True}}},
    )

    submission = service.prepare_job(
        {"kind": "generate", "world": "World", "area_bbox": [1, 2, 3, 4]},
        SimpleNamespace(), worlds, lambda name: name,
    )

    assert setup_builder.region is world_region
    assert submission["area"] == [0, 0, 10, 10]
    assert submission["world"] == "World"


def test_prepare_partial_bbox_rejects_area_outside_region(setup_builder):
    setup_builder.region.coords = (
        np.array([20, 21, 22, 23]),
        np.array([20, 21, 22, 23]),
    )

    with pytest.raises(service.JobSubmissionError) as error:
        service.prepare_job(
            {"kind": "preview", "area_bbox": [1, 2, 3, 4]},
            SimpleNamespace(), None, lambda name: name,
        )

    assert error.value.status_code == 400
