"""Example unit tests (run by the `unit_tests` task)."""

import os

import pipeline_prefect as pp


def test_project_files_exist():
    for f in pp.PROJECT_FILES:
        assert os.path.exists(f), f"{f} is missing"


def test_flows_registered():
    assert {"all", "train", "evaluate", "code", "install"} <= set(pp.FLOWS)


def test_train_alias_points_to_train_flow():
    assert pp.FLOWS["entrainement"] is pp.FLOWS["train"]
