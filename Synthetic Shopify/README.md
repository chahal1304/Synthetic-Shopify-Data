# Synthetic D2C Apparel Commerce Dataset

This project builds an internal canonical synthetic commerce dataset for an Indian D2C apparel brand. It is not a Shopify API serialization layer.

## Phase Status

Phases 1 through 6 are implemented:

- `config.py`: seed, date range, currency, scale knobs, festival/salary calendars, segment and geo-tier parameter tables.
- `models.py`: plain dataclasses for the canonical entities.
- `world/`: deterministic customer, catalog, location, inventory, and collection builders.
- `engine/demand.py`: deterministic daily demand multipliers.
- `engine/purchase.py`: lightweight purchase occasions and basket selection.
- `engine/order_builder.py`: canonical orders, line items, and discount applications.
- `engine/post_order.py`: transactions, fulfillments, refunds, lifecycle outcomes, and inventory updates.
- `engine/patterns.py`: in-memory causal ground truth and planted-pattern metadata.
- `outputs.py`: Parquet/CSV export, product costs, ground truth, data dictionary, and output validation.
- `generate.py`: Phase 6 dataset generation and acceptance report.
- `validate.py`: Phase 6 structural and serialization validation.

Later phases are intentionally not implemented yet.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Phase 6 Checkpoint

```bash
python3 generate.py
python3 validate.py
python3 -m unittest discover -s tests
```

The checkpoint generates the world layer, daily demand multipliers, purchase occasions, canonical order lifecycle records, causal/pattern ground truth, and disk outputs under `out/`. It does not generate Shopify payloads, dlt loads, or marketing/MMM tables.

Parquet output requires a local Parquet engine such as `pyarrow`, which is already listed in `pyproject.toml`.

Optional CSV inspection exports can be enabled with:

```bash
EXPORT_CSV=true python3 generate.py
```
