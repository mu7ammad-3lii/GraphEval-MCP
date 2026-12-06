"""Thin Neo4j driver factory for the projection + retrieval layers."""

from __future__ import annotations

from neo4j import Driver, GraphDatabase

from src.config import Settings


def create_driver(settings: Settings, *, read_only: bool = False) -> Driver:
    """Create a Neo4j driver using either the write or read-only credentials."""
    if read_only:
        auth = (settings.neo4j_readonly_user, settings.neo4j_readonly_password.get_secret_value())
    else:
        auth = (settings.neo4j_user, settings.neo4j_password.get_secret_value())
    return GraphDatabase.driver(settings.neo4j_uri, auth=auth)
