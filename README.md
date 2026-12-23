# Database Agent

A Python prototype for querying a PostgreSQL database using natural-language questions. It uses a local Ollama model to generate SQL, display query results, and create charts when requested.

## Files

- `query_sql.py` — query generation, execution, and plotting
- `CreateTable.py` — database schema
- `seed_data.py` — synthetic data generation
- `docker-compose.yml` — development services

## Usage

Configure the PostgreSQL connection and Ollama model using the `DB_*` and `OLLAMA_*` environment variables. The query script also requires LangChain's Ollama integration and Matplotlib in addition to the dependencies in `pyproject.toml`.

Run with a test database and a read-only database role:

```bash
python query_sql.py "Show monthly sales"
```

This is an experimental prototype, not a production-ready database service.
