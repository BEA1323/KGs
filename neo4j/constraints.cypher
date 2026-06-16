// Run these in Neo4j Browser BEFORE importing data
// Creates uniqueness constraints used as node IDs during import

CREATE CONSTRAINT constraint_company_id IF NOT EXISTS FOR (n:Company) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT constraint_entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT constraint_nonprofit_id IF NOT EXISTS FOR (n:Nonprofit) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT constraint_organization_id IF NOT EXISTS FOR (n:Organization) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT constraint_person_id IF NOT EXISTS FOR (n:Person) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT constraint_politicalparty_id IF NOT EXISTS FOR (n:PoliticalParty) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT constraint_school_id IF NOT EXISTS FOR (n:School) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT constraint_university_id IF NOT EXISTS FOR (n:University) REQUIRE n.id IS UNIQUE;

// Optional: indexes for common query patterns
CREATE INDEX idx_person_country    IF NOT EXISTS FOR (n:Person)  ON (n.country);
CREATE INDEX idx_person_industry   IF NOT EXISTS FOR (n:Person)  ON (n.industry);
CREATE INDEX idx_person_self_made  IF NOT EXISTS FOR (n:Person)  ON (n.self_made);
CREATE INDEX idx_company_country   IF NOT EXISTS FOR (n:Company) ON (n.country);
CREATE INDEX idx_entity_data_src   IF NOT EXISTS FOR (n:Entity)  ON (n.data_source);