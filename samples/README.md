# Sample runs (genuine live data)

Both runs used the real Gemini LLM and real Adzuna postings (`data_mode: live`), produced with `run_cli.py`.
Each folder holds:

- `brief.json` - the structured brief (the `MarketBrief` Pydantic model)
- `brief.md` - the same brief as readable Markdown
- `transcript.json` - every pause the agent made, what it showed, and the value it was resumed with

| Folder | Request | Pauses |
|---|---|---|
| `01_clear_request_data_analyst_bangalore` | "Data Analyst, Bangalore" | none for clarification (request is clear) -> plan approval only |
| `02_ambiguous_request_engineer_texas` | "Engineer, Texas" | clarifying pause (role type? which city?) -> answered "Software engineer", "Austin" -> plan approval |

Commands used:

```bash
python run_cli.py "Data Analyst, Bangalore" --approve --save samples/01_clear_request_data_analyst_bangalore
python run_cli.py "Engineer, Texas" --answers "Software engineer" "Austin" "Mid-level" --approve \
    --save samples/02_ambiguous_request_engineer_texas
```

(`--answers` supplies the clarification answers non-interactively, in order; unused answers are ignored.
`--approve` approves the proposed search plan unchanged.)

Data sources, cache status and retrieval times are listed in each brief's *Run notes*. Job postings change daily,
so re-running gives different numbers.
