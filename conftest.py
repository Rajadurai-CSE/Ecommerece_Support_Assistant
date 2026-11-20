"""Workspace test options shared by both independent backend test suites."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--postgres",
        action="store_true",
        help="Run PostgreSQL integration checks on migrated, seeded local schemas",
    )
