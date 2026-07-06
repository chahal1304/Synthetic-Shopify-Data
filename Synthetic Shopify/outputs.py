"""Phase 6 disk output and serialization validation."""

from __future__ import annotations

import json
import shutil
from dataclasses import fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING, get_args, get_origin

import pandas as pd

import config
from engine.patterns import CausalGroundTruthRecord
from models import (
    Checkout,
    Collection,
    Customer,
    DiscountApplication,
    DiscountCode,
    Fulfillment,
    InventoryRecord,
    LineItem,
    Location,
    Order,
    Product,
    Refund,
    Transaction,
    Variant,
)

if TYPE_CHECKING:
    from generate import Phase5Data


CANONICAL_TABLES = {
    "customers": Customer,
    "products": Product,
    "variants": Variant,
    "inventory_records": InventoryRecord,
    "locations": Location,
    "collections": Collection,
    "checkouts": Checkout,
    "orders": Order,
    "line_items": LineItem,
    "discount_applications": DiscountApplication,
    "transactions": Transaction,
    "fulfillments": Fulfillment,
    "refunds": Refund,
    "discount_codes": DiscountCode,
}

MONEY_FIELDS = {
    "base_price_paise",
    "compare_at_price_paise",
    "cogs_paise",
    "subtotal_paise",
    "discount_total_paise",
    "prepaid_discount_paise",
    "tax_total_paise",
    "shipping_total_paise",
    "total_paise",
    "cod_fee_paise",
    "unit_price_paise",
    "discount_allocated_paise",
    "tax_allocated_paise",
    "amount_deducted_paise",
    "amount_paise",
    "refund_amount_paise",
    "opening_stock",
    "current_available",
    "reorder_point",
    "value",
}


def export_phase6_outputs(phase5: Phase5Data, output_dir: Path | str = config.OUTPUT_DIR) -> dict[str, Any]:
    _require_parquet_engine()
    output_path = Path(output_dir)
    canonical_path = output_path / "canonical"
    if canonical_path.exists():
        shutil.rmtree(canonical_path)
    canonical_path.mkdir(parents=True, exist_ok=True)

    table_rows = _canonical_rows(phase5)
    exported_files: list[str] = []
    row_counts: dict[str, int] = {}
    for table_name, rows in table_rows.items():
        frame = pd.DataFrame(rows, columns=_field_names(CANONICAL_TABLES[table_name]))
        parquet_path = canonical_path / f"{table_name}.parquet"
        frame.to_parquet(parquet_path, index=False)
        exported_files.append(str(parquet_path))
        row_counts[table_name] = len(frame)
        if config.EXPORT_CSV:
            csv_path = canonical_path / f"{table_name}.csv"
            frame.to_csv(csv_path, index=False)
            exported_files.append(str(csv_path))

    causal_frame = pd.DataFrame(
        [_row_from_dataclass(record) for record in phase5.causal_ground_truth],
        columns=_field_names(CausalGroundTruthRecord),
    )
    _apply_nullable_ints(causal_frame, ["order_id", "recency_days", "acquisition_product_id"])
    causal_path = output_path / "causal_ground_truth.parquet"
    causal_frame.to_parquet(causal_path, index=False)
    exported_files.append(str(causal_path))

    ground_truth_path = output_path / "ground_truth.json"
    ground_truth_path.write_text(
        json.dumps(phase5.ground_truth, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )
    exported_files.append(str(ground_truth_path))

    product_costs_path = output_path / "product_costs.csv"
    product_costs = pd.DataFrame(_product_cost_rows(phase5))
    product_costs.to_csv(product_costs_path, index=False)
    exported_files.append(str(product_costs_path))

    data_dictionary_path = output_path / "data_dictionary.md"
    data_dictionary_path.write_text(_data_dictionary_markdown(), encoding="utf-8")
    exported_files.append(str(data_dictionary_path))

    return {
        "output_dir": str(output_path),
        "canonical_dir": str(canonical_path),
        "exported_files": exported_files,
        "row_counts": row_counts,
        "causal_ground_truth_rows": len(causal_frame),
        "total_dataset_size_bytes": _directory_size(output_path),
    }


def validate_phase6_outputs(phase5: Phase5Data, manifest: dict[str, Any]) -> list[str]:
    _require_parquet_engine()
    errors: list[str] = []
    canonical_path = Path(manifest["canonical_dir"])
    expected_rows = _canonical_rows(phase5)
    frames: dict[str, pd.DataFrame] = {}

    for table_name, model_cls in CANONICAL_TABLES.items():
        parquet_path = canonical_path / f"{table_name}.parquet"
        if not parquet_path.exists():
            errors.append(f"missing {parquet_path}")
            continue
        try:
            frame = pd.read_parquet(parquet_path)
        except Exception as exc:
            errors.append(f"could not read {parquet_path}: {exc}")
            continue
        frames[table_name] = frame
        expected_columns = _field_names(model_cls)
        if list(frame.columns) != expected_columns:
            errors.append(f"{table_name} schema does not match dataclass fields")
        if len(frame) != len(expected_rows[table_name]):
            errors.append(f"{table_name} row count mismatch")

    errors.extend(_validate_serialized_foreign_keys(frames))
    errors.extend(_validate_serialized_money_fields(frames))
    errors.extend(_validate_serialized_timestamps(frames))
    errors.extend(_validate_ground_truth_file(phase5, Path(manifest["output_dir"]) / "ground_truth.json"))
    errors.extend(
        _validate_causal_file(
            phase5,
            Path(manifest["output_dir"]) / "causal_ground_truth.parquet",
        )
    )
    errors.extend(
        _validate_data_dictionary(
            Path(manifest["output_dir"]) / "data_dictionary.md",
            [*CANONICAL_TABLES.keys(), "causal_ground_truth", "product_costs"],
        )
    )
    return errors


def _canonical_rows(phase5: Phase5Data) -> dict[str, list[dict[str, Any]]]:
    return {
        "customers": [_row_from_dataclass(customer) for customer in phase5.world.customers],
        "products": [_row_from_dataclass(product) for product in phase5.world.products],
        "variants": [_row_from_dataclass(variant) for variant in phase5.world.variants],
        "inventory_records": [_row_from_dataclass(record) for record in phase5.world.inventory_records],
        "locations": [_row_from_dataclass(location) for location in phase5.world.locations],
        "collections": [_row_from_dataclass(collection) for collection in phase5.world.collections],
        "checkouts": [],
        "orders": [_order_row(order) for order in phase5.orders],
        "line_items": [_row_from_dataclass(line_item) for line_item in phase5.line_items],
        "discount_applications": [
            _row_from_dataclass(discount_application)
            for discount_application in phase5.discount_applications
        ],
        "transactions": [_row_from_dataclass(transaction) for transaction in phase5.transactions],
        "fulfillments": [_row_from_dataclass(fulfillment) for fulfillment in phase5.fulfillments],
        "refunds": [_row_from_dataclass(refund) for refund in phase5.refunds],
        "discount_codes": [],
    }


def _row_from_dataclass(instance: Any) -> dict[str, Any]:
    row = {}
    for field in fields(instance):
        row[field.name] = _serialize_value(getattr(instance, field.name))
    return row


def _order_row(order: Order) -> dict[str, Any]:
    row = _row_from_dataclass(order)
    row["line_items"] = json.dumps([line_item.id for line_item in order.line_items])
    row["discount_applications"] = json.dumps(
        [
            {
                "discount_code_id": item.discount_code_id,
                "amount_deducted_paise": item.amount_deducted_paise,
            }
            for item in order.discount_applications
        ],
        default=_json_default,
    )
    return row


def _serialize_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value
    if is_dataclass(value):
        return json.dumps(_row_from_dataclass(value), default=_json_default)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, default=_json_default)
    return value


def _field_names(model_cls: type) -> list[str]:
    return [field.name for field in fields(model_cls)]


def _product_cost_rows(phase5: Phase5Data) -> list[dict[str, Any]]:
    rows = []
    for variant in phase5.world.variants:
        shipping_cost = 3_500 + variant.weight_grams * 8
        estimated_rto_cost = shipping_cost * 2 + 2_500
        exception_tag = "missing_sku" if not variant.sku else "standard"
        if variant.cogs_paise > variant.base_price_paise * 0.48:
            exception_tag = "high_cogs"
        rows.append(
            {
                "variant_id": variant.id,
                "sku": variant.sku,
                "cogs_paise": variant.cogs_paise,
                "shipping_cost_paise": int(shipping_cost),
                "estimated_rto_cost_paise": int(estimated_rto_cost),
                "exception_tag": exception_tag,
                "updated_at": config.HISTORY_END,
            }
        )
    return rows


def _data_dictionary_markdown() -> str:
    sections = [
        "# Synthetic D2C Apparel Commerce Data Dictionary",
        "",
        "These are canonical internal field names for a synthetic Indian D2C apparel commerce dataset. They are not Shopify API field names and should not be treated as REST or GraphQL wire-format fields.",
        "",
    ]
    for table_name, model_cls in CANONICAL_TABLES.items():
        sections.extend(_table_dictionary(table_name, model_cls))
    sections.extend(_causal_dictionary())
    sections.extend(_product_cost_dictionary())
    return "\n".join(sections)


def _table_dictionary(table_name: str, model_cls: type) -> list[str]:
    lines = [f"## {table_name}", "", "| field name | data type | description | nullable | units | allowed values | relationships | notes |", "|---|---|---|---|---|---|---|---|"]
    for field in fields(model_cls):
        lines.append(
            "| {name} | {dtype} | {description} | {nullable} | {units} | {allowed} | {relationships} | {notes} |".format(
                name=field.name,
                dtype=_type_name(field.type),
                description=_description(table_name, field.name),
                nullable="yes" if _is_nullable(field.type) else "no",
                units="paise" if field.name in MONEY_FIELDS else "",
                allowed=_allowed_values(field.type),
                relationships=_relationship(table_name, field.name),
                notes=_notes(table_name, field.name),
            )
        )
    lines.append("")
    return lines


def _causal_dictionary() -> list[str]:
    lines = ["## causal_ground_truth", "", "| field name | data type | description | nullable | units | allowed values | relationships | notes |", "|---|---|---|---|---|---|---|---|"]
    for field in fields(CausalGroundTruthRecord):
        lines.append(
            f"| {field.name} | {_type_name(field.type)} | {_description('causal_ground_truth', field.name)} | {'yes' if _is_nullable(field.type) else 'no'} | {'paise' if field.name in {'prior_spend_paise', 'basket_value_paise'} else ''} | {_allowed_values(field.type)} | {_relationship('causal_ground_truth', field.name)} | {_notes('causal_ground_truth', field.name)} |"
        )
    lines.append("")
    return lines


def _product_cost_dictionary() -> list[str]:
    fields_info = [
        ("variant_id", "int", "Variant identifier.", "no", "", "", "variants.id", ""),
        ("sku", "str | None", "Variant SKU.", "yes", "", "", "variants.sku", ""),
        ("cogs_paise", "int", "Cost of goods sold per unit.", "no", "paise", "", "variants.cogs_paise", ""),
        ("shipping_cost_paise", "int", "Estimated outbound shipping cost per unit.", "no", "paise", "", "", ""),
        ("estimated_rto_cost_paise", "int", "Estimated RTO handling cost per unit.", "no", "paise", "", "", ""),
        ("exception_tag", "str", "Costing exception label.", "no", "", "standard, missing_sku, high_cogs", "", ""),
        ("updated_at", "datetime", "Cost row update timestamp.", "no", "", "", "", "Timezone-aware Asia/Kolkata timestamp."),
    ]
    lines = ["## product_costs", "", "| field name | data type | description | nullable | units | allowed values | relationships | notes |", "|---|---|---|---|---|---|---|---|"]
    for row in fields_info:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return lines


def _description(table_name: str, field_name: str) -> str:
    descriptions = {
        "id": "Primary identifier within the table.",
        "created_at": "Timezone-aware creation timestamp.",
        "customer_id": "Customer identifier for registered orders or checkouts.",
        "product_id": "Product identifier.",
        "variant_id": "Variant identifier.",
        "location_id": "Fulfillment location identifier.",
        "order_id": "Order identifier.",
        "line_items": "Nested line-item references serialized as JSON for table portability.",
        "discount_applications": "Nested order discount applications serialized as JSON.",
        "refund_line_items": "Refunded line-item tuples serialized as JSON.",
        "replenishment_log": "Inventory replenishment events serialized as JSON.",
        "returned_and_restocked_log": "Returned stock events serialized as JSON.",
        "shrinkage_log": "Shrinkage events serialized as JSON.",
        "manual_adjustment_log": "Manual inventory adjustments serialized as JSON.",
        "stockout_windows": "Stockout windows serialized as JSON.",
    }
    return descriptions.get(field_name, f"{field_name.replace('_', ' ').capitalize()} for {table_name}.")


def _relationship(table_name: str, field_name: str) -> str:
    relationships = {
        "customer_id": "customers.id",
        "product_id": "products.id",
        "variant_id": "variants.id",
        "location_id": "locations.id",
        "order_id": "orders.id",
        "line_item_ids": "line_items.id",
        "resulting_order_id": "orders.id",
        "discount_code_id": "discount_codes.id",
        "duplicate_of_customer_id": "customers.id",
        "predecessor_product_id": "products.id",
        "acquisition_product_id": "products.id",
        "member_product_ids": "products.id",
    }
    return relationships.get(field_name, "")


def _notes(table_name: str, field_name: str) -> str:
    if field_name.endswith("_paise"):
        return "Integer money amount. Never float."
    if field_name in {"created_at", "launch_date", "starts_at", "ends_at", "processed_at", "shipped_at", "delivered_at", "updated_at"}:
        return "Timezone-aware Asia/Kolkata timestamp."
    if table_name in {"checkouts", "discount_codes"}:
        return "Exported as an empty canonical table in Phase 6."
    if table_name == "causal_ground_truth" and field_name == "order_id":
        return "Nullable; null means the modeled observed outcome did not convert."
    return ""


def _type_name(annotation: Any) -> str:
    return str(annotation).replace("typing.", "").replace("models.", "")


def _is_nullable(annotation: Any) -> bool:
    return "NoneType" in str(annotation) or "None" in str(annotation)


def _allowed_values(annotation: Any) -> str:
    if get_origin(annotation) is not None:
        args = get_args(annotation)
        literal_values = [arg for arg in args if isinstance(arg, str)]
        if literal_values:
            return ", ".join(literal_values)
    text = str(annotation)
    if "Literal" in text:
        return text
    return ""


def _apply_nullable_ints(frame: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if column in frame:
            frame[column] = frame[column].astype("Int64")


def _validate_serialized_foreign_keys(frames: dict[str, pd.DataFrame]) -> list[str]:
    errors: list[str] = []
    if "variants" in frames and "products" in frames:
        product_ids = set(frames["products"]["id"].tolist())
        missing = set(frames["variants"]["product_id"].tolist()) - product_ids
        if missing:
            errors.append("serialized variants contain missing product_id references")
    if "orders" in frames and "customers" in frames:
        customer_ids = set(frames["customers"]["id"].tolist())
        order_customer_ids = set(frames["orders"]["customer_id"].dropna().tolist())
        if order_customer_ids - customer_ids:
            errors.append("serialized orders contain missing customer_id references")
    if "line_items" in frames and "variants" in frames:
        variant_ids = set(frames["variants"]["id"].tolist())
        if set(frames["line_items"]["variant_id"].tolist()) - variant_ids:
            errors.append("serialized line_items contain missing variant_id references")
    return errors


def _validate_serialized_money_fields(frames: dict[str, pd.DataFrame]) -> list[str]:
    errors: list[str] = []
    for table_name, frame in frames.items():
        for column in frame.columns:
            if column in MONEY_FIELDS and not pd.api.types.is_integer_dtype(frame[column].dtype):
                if not frame[column].isna().all():
                    errors.append(f"{table_name}.{column} is not serialized as integer")
    return errors


def _validate_serialized_timestamps(frames: dict[str, pd.DataFrame]) -> list[str]:
    errors: list[str] = []
    for table_name, frame in frames.items():
        for column in frame.columns:
            if column.endswith("_at") or column in {"launch_date", "created_at"}:
                if column in frame and len(frame) > 0 and pd.api.types.is_datetime64_any_dtype(frame[column]):
                    sample = frame[column].dropna()
                    if len(sample) and getattr(sample.iloc[0], "tzinfo", None) is None:
                        errors.append(f"{table_name}.{column} lost timezone info")
    return errors


def _validate_ground_truth_file(phase5: Phase5Data, path: Path) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return ["ground_truth.json is missing"]
    ground_truth = json.loads(path.read_text(encoding="utf-8"))
    product_ids = {product.id for product in phase5.world.products}
    variant_ids = {variant.id for variant in phase5.world.variants}
    customer_ids = {customer.id for customer in phase5.world.customers}
    for pattern in ground_truth.get("planted_patterns", []):
        entity_type = pattern["entity_type"]
        ids = pattern["affected_ids"]
        if entity_type in {"product", "product_pair"} and any(item not in product_ids for item in ids):
            errors.append(f"ground truth pattern {pattern['pattern_name']} has bad product id")
        if entity_type == "variant" and any(item not in variant_ids for item in ids):
            errors.append(f"ground truth pattern {pattern['pattern_name']} has bad variant id")
        if entity_type == "customer" and any(item not in customer_ids for item in ids):
            errors.append(f"ground truth pattern {pattern['pattern_name']} has bad customer id")
    return errors


def _validate_causal_file(phase5: Phase5Data, path: Path) -> list[str]:
    if not path.exists():
        return ["causal_ground_truth.parquet is missing"]
    frame = pd.read_parquet(path)
    errors = []
    if len(frame) != len(phase5.causal_ground_truth):
        errors.append("causal_ground_truth row count mismatch")
    if "order_id" in frame:
        non_conversions_with_order = frame[(frame["observed_outcome"] == 0) & frame["order_id"].notna()]
        if len(non_conversions_with_order):
            errors.append("causal_ground_truth has order_id for non-conversions")
    return errors


def _validate_data_dictionary(path: Path, table_names: list[str]) -> list[str]:
    if not path.exists():
        return ["data_dictionary.md is missing"]
    text = path.read_text(encoding="utf-8")
    errors = []
    for table_name in table_names:
        if f"## {table_name}" not in text:
            errors.append(f"data dictionary missing table {table_name}")
    for table_name, model_cls in CANONICAL_TABLES.items():
        for field_name in _field_names(model_cls):
            if f"| {field_name} |" not in text:
                errors.append(f"data dictionary missing field {table_name}.{field_name}")
    return errors


def _directory_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _require_parquet_engine() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        try:
            import fastparquet  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Phase 6 requires a Parquet engine. Install the declared dependency `pyarrow` "
                "or install `fastparquet`, then rerun `python3 generate.py`."
            ) from exc
