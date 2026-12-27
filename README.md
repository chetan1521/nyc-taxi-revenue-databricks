# Revenue Multi-Agent Squad on Databricks

Three AI agents produce a monthly revenue report from public NYC taxi data, using PySpark, Delta Lake and LangGraph.
The agents propose; ordinary code decides. If the data has changed in a way that can't be handled safely, the pipeline
**refuses to publish** and says why, instead of reporting a wrong number.

```mermaid
flowchart LR
    A[Taxi file in a volume] --> B[(Raw Delta table<br/>pinned version)]
    B --> P[Profiler agent<br/>what changed?]
    P -->|safe| U[Builder agent<br/>writes Spark SQL]
    P -->|unsafe| R[Refuse and explain]
    U --> V[Verifier agent<br/>recomputes independently]
    V -->|all checks pass| O[(Published Delta table)]
    V -->|a check fails| G{Attempts left?}
    G -->|yes, with feedback| U
    G -->|no| R
```

## The agents

| Agent | Job | What it can't see |
|---|---|---|
| **Profiler** | Compares the new file with a known good month: columns, types, codes, averages, duplicates, dates | The report |
| **Builder** | Writes one Spark SQL query for revenue by pickup zone and payment type | The raw table, the verifier's queries and numbers |
| **Verifier** | Recomputes the totals with its own queries and runs 15 data checks | The builder's SQL and reasoning |

A model is used for three things: judging a data change, writing the SQL, and a final review of the summary figures.
It can make a decision stricter, never looser. For example, a model may suggest that `fare_amt` is the renamed
`fare_amount`, but the mapping is accepted only if the name, type, missing-value rate and average are close enough.

## The harness around them

- **SQL guard** (`squad/harness/sql_guard.py`): every agent query is parsed. Only a single `SELECT` over that agent's own
  views and a list of allowed functions can run. Other tables, file paths, `secret()`, `ai_query()` and user functions are blocked.
- **Resume after a stop**: the state after every step is a row in `pipeline_steps`. Run it again and it continues there.
- **Pinned input**: each run reads one Delta version. If the rows change during the run, it refuses.
- **Limits**: 3 build attempts, 15 model calls, 120,000 tokens and 30 minutes per run (`config/limits.yaml`).
- **Publish gate**: checks again that every check ran, that the verdict is for the exact stored output, and that nothing changed.
- **Full trace**: every query, prompt, reply, check and decision is a row in `pipeline_trace`.

## Run it on Databricks Free Edition

1. In Databricks, choose **Workspace > Create > Git folder** and paste this repository's URL.
2. Open `notebooks/01_setup` and choose **Run all**. Free Edition limits internet access, so if the download is blocked,
   the cell names two public files to download in your browser and upload to the volume.
3. Run `notebooks/02_run_squad` with `model` set to `mock`. This checks the pipeline without a model.
4. Open **Serving** in the sidebar, copy the name of a chat model endpoint into the `model` box and run it again.
5. Run `notebooks/03_tests`: first `quick`, then `all`.

To schedule it, create a job with `01_setup` followed by `02_run_squad`, or use the included bundle: `databricks bundle deploy`.

Tables, in `workspace.nyc_taxi` unless you change it: `revenue_by_zone_payment` (published results), `revenue_evidence`,
`refusals`, `pipeline_runs`, `pipeline_steps`, `pipeline_trace`, `eval_results`.

## Results

**On Databricks Free Edition (serverless), 27 December 2026**

| Test | Result |
|---|---|
| January 2024 | 2,964,606 trips, $63,771,490.42 published |
| 3 data scenarios: no change, renamed column, dollars switching to cents | 3 of 3 handled correctly |
| 3 deliberately wrong builders | 3 of 3 caught by the verifier |

**On local Spark 4.0 and Delta Lake 4.0**

| Test | Result |
|---|---|
| January 2024 | 2,964,606 trips, $63,771,490.42 published |
| January 2025, compared against the January 2024 baseline | 3,475,204 trips, $69,648,640.38 published |
| 13 data scenarios on the January 2024 file | 13 of 13 handled correctly: 5 published, 8 refused |
| 10 deliberately wrong builders | 10 of 10 caught by the verifier |

Both monthly totals match, to the cent, the earlier DuckDB implementation of the same report.

**With real models on Amazon Bedrock**

The same three-agent design was first built on DuckDB and tested with 10 models, including Claude, GPT, Llama, Mistral,
Qwen and Amazon Nova. Each model ran 8 cases end to end: two real months and six changed-data scenarios.

| Test | Result |
|---|---|
| Wrong numbers published | **0 in 80 runs** |
| Models that handled all 8 cases correctly | 4 of 10: Amazon Nova Lite, GPT-6 Luna, Claude Haiku 5.5, Claude Sonnet 5.5 |
| Mistakes by the other 6 models | All were refusals of good data, never a wrong number |
| Lowest cost with every case correct | $0.00026 per run (Amazon Nova Lite) |

The Spark and Databricks runs above use the built-in mock model, so anyone can repeat them for free and get the same result.

Testing also found a real gap, now fixed: when the tips column was removed and an unrelated tolls column with a similar
average appeared, the pipeline accepted it as a rename. A renamed column must now have a similar name as well.

## Run the tests on your own machine

Needs Python 3.10+ and Java 17 or 21. Linux and macOS work as is; Windows also needs Hadoop's `winutils`.

```bash
pip install -r requirements-dev.txt
pytest tests/test_units.py tests/test_sql_guard.py   # seconds, no Spark
pytest                                               # everything, on local Spark and Delta
```

## Project layout

```
config/      revenue definition, thresholds and limits
baselines/   profile of the known good month (January 2024)
squad/       agents, drift rules, harness, model client, Delta storage, LangGraph flow
evals/       changed-data scenarios and deliberately wrong builders
notebooks/   setup, run, tests
tests/       unit and end-to-end tests
databricks.yml   job definition (Databricks Asset Bundle)
```

## Known limits

- Revenue means `fare_amount + tip_amount`. Tips are recorded for card payments only, so cash revenue is understated.
- The baseline is a single month, so normal seasonal change is judged only by wide thresholds.
- The checks catch the kinds of change listed in `evals/scenarios.py`. A small change inside the thresholds, such as fares
  rising 20% for the wrong reason, would pass.
- A renamed column with a very different name (such as `gratuity` for `tip_amount`) is refused and needs a person to decide.
- The job runs the month you give it; it doesn't yet work out the latest month by itself.

Data: [NYC Taxi and Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
