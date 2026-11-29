---
name: sql-review
description: Review SQL migrations for locking, missing indexes and unsafe defaults. Use when the user shares a .sql file or asks about a migration.
allowed-tools: read_file grep
---

# SQL migration review

1. Read the migration file.
2. Flag ALTER TABLE on large tables without a lock timeout.
3. Flag new foreign keys without an index on the referencing column.
4. Flag NOT NULL columns added without a default.
5. Reply with a table: line, problem, fix.
