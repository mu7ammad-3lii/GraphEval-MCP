// GraphEval-MCP Neo4j schema bootstrap.
//
// Applied once against the `neo4j` database (see Makefile / CI). Neo4j is a
// rebuildable projection of PostgreSQL, so this file only defines uniqueness
// constraints and the least-privilege read-only user used by the retriever.

// Every projected node carries a `:Canonical` label plus a type label
// (Entity | Component | Policy | Record). Uniqueness is tenant-scoped.
CREATE CONSTRAINT canonical_tenant_id IF NOT EXISTS
FOR (n:Canonical)
REQUIRE (n.tenant_id, n.canonical_id) IS UNIQUE;

CREATE INDEX canonical_tenant_type IF NOT EXISTS
FOR (n:Canonical) ON (n.tenant_id, n.entity_type);

// Least-privilege role: retrieval may only read.
CREATE ROLE reader IF NOT EXISTS;
GRANT MATCH {*} ON GRAPH * NODE * TO reader;
GRANT MATCH {*} ON GRAPH * RELATIONSHIP * TO reader;
GRANT ACCESS ON DATABASE neo4j TO reader;

// The password is supplied via the NEO4J_READONLY_PASSWORD environment or
// overridden at provisioning time; the default matches docker-compose + .env.
CREATE USER readonly IF NOT EXISTS
SET PASSWORD 'readonly-secret'
SET PASSWORD CHANGE NOT REQUIRED;
GRANT ROLE reader TO readonly;
