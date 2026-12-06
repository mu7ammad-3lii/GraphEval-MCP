"""Apply `infra/neo4j/init.cypher` to a running Neo4j instance.

Splits the bootstrap file on statement terminators and executes each statement
through the admin driver. Individual failures are logged and tolerated so this
is safe to run repeatedly; use ``--strict`` to fail on the first error.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from neo4j.exceptions import Neo4jError
from src.config import get_settings
from src.ingestion.neo4j_client import create_driver

logger = logging.getLogger("grapheval.neo4j_schema")

DEFAULT_FILE = Path(__file__).resolve().parent.parent / "infra" / "neo4j" / "init.cypher"


def parse_statements(source: str) -> list[str]:
    lines = []
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        lines.append(stripped)
    statements = []
    for raw in " ".join(lines).split(";"):
        statement = raw.strip()
        if statement:
            statements.append(statement)
    return statements


def apply_schema(path: Path, *, strict: bool) -> int:
    settings = get_settings()
    driver = create_driver(settings)
    statements = parse_statements(path.read_text(encoding="utf-8"))
    failures = 0
    try:
        with driver.session(database=settings.neo4j_database) as session:
            for statement in statements:
                try:
                    session.run(statement).consume()
                except Neo4jError as exc:
                    failures += 1
                    logger.warning("statement failed: %s\n%s", statement[:80], exc)
                    if strict:
                        raise
    finally:
        driver.close()
    logger.info("applied %d statements (%d failures)", len(statements), failures)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    apply_schema(args.file, strict=args.strict)


if __name__ == "__main__":
    main()
