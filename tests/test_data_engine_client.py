"""
DataEngine's lazy bigquery.Client: an engine built from credentials without a
project must still list projects and datasets, and build its client only when
a method needs it. The google-cloud modules are replaced with fakes, so these
tests run without the `bigquery` extra.
"""

from types import SimpleNamespace

import pytest

from foe.data import engine as engine_mod
from foe.data.engine import DataEngine


class _FakeBigQueryClient:
    instances = []
    default_project = None  # what the "environment" resolves to

    def __init__(self, credentials=None, project=None):
        project = project or self.default_project
        if project is None:
            # What google.cloud.client raises when no project can be found.
            raise OSError(
                "Project was not passed and could not be determined from the environment.")
        self.credentials = credentials
        self.project = project
        _FakeBigQueryClient.instances.append(self)

    def list_datasets(self):
        return [SimpleNamespace(dataset_id=f"{self.project}_ds", friendly_name="")]


class _FakeProjectsClient:
    def __init__(self, credentials=None):
        self.credentials = credentials

    def search_projects(self):
        return [
            SimpleNamespace(project_id="b-proj", display_name=""),
            SimpleNamespace(project_id="a-proj", display_name="A"),
        ]


@pytest.fixture
def fake_google(monkeypatch):
    _FakeBigQueryClient.instances = []
    _FakeBigQueryClient.default_project = None
    monkeypatch.setattr(engine_mod, "_BIGQUERY_AVAILABLE", True)
    monkeypatch.setattr(engine_mod, "_bigquery", SimpleNamespace(
        Client=_FakeBigQueryClient), raising=False)
    monkeypatch.setattr(
        engine_mod, "_resourcemanager_v3", SimpleNamespace(ProjectsClient=_FakeProjectsClient), raising=False
    )
    return _FakeBigQueryClient


CREDS = object()


def test_from_credentials_without_project_builds_no_client(fake_google):
    DataEngine.from_credentials(CREDS)
    assert fake_google.instances == []


def test_list_projects_works_without_a_project(fake_google):
    engine = DataEngine.from_credentials(CREDS)
    assert engine.list_projects() == {"a-proj": "A", "b-proj": ""}
    assert fake_google.instances == []


def test_list_datasets_in_a_named_project_works_without_a_default(fake_google):
    engine = DataEngine.from_credentials(CREDS)
    assert engine.list_datasets("a-proj") == {"a-proj_ds": ""}
    # The cross-project client is a one-off; the engine's own client is still unbuilt.
    assert engine._client_obj is None


def test_client_needing_a_project_raises_a_clear_error(fake_google):
    engine = DataEngine.from_credentials(CREDS)
    with pytest.raises(RuntimeError, match="Pass project= to from_credentials"):
        engine.list_datasets()


def test_client_is_built_once_with_the_given_project(fake_google):
    engine = DataEngine.from_credentials(CREDS, project="my-proj")
    assert engine.list_datasets() == {"my-proj_ds": ""}
    assert engine.list_datasets("my-proj") == {"my-proj_ds": ""}
    assert len(fake_google.instances) == 1
    assert fake_google.instances[0].credentials is CREDS


def test_client_falls_back_to_the_environment_project(fake_google):
    fake_google.default_project = "env-proj"
    engine = DataEngine.from_credentials(CREDS)
    assert engine.list_datasets() == {"env-proj_ds": ""}


def test_from_client_uses_the_given_client(fake_google):
    client = _FakeBigQueryClient(project="c-proj")
    engine = DataEngine.from_client(client)
    assert engine._client is client
    with pytest.raises(RuntimeError, match="from_credentials"):
        engine.list_projects()
