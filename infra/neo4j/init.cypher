// GraphEval-MCP Neo4j schema bootstrap (v3).
//
// Applied once against the `neo4j` database (see Makefile / CI). Neo4j is a
// rebuildable projection of PostgreSQL, so this file only defines uniqueness
// constraints and the least-privilege read-only user used by the retriever.

// Every projected node carries the single `:OntologyNode` label; its type
// (Entity | Component | Policy | Record) lives in the `entity_type` property.
CREATE CONSTRAINT ontology_node_unique IF NOT EXISTS
FOR (n:OntologyNode)
REQUIRE (n.tenant_id, n.canonical_id) IS UNIQUE;

CREATE INDEX ontology_node_type IF NOT EXISTS
FOR (n:OntologyNode) ON (n.tenant_id, n.entity_type);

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
