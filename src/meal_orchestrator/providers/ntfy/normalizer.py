from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from datetime import date
from typing import Any

from meal_orchestrator.domain import (
    CanonicalDay,
    CanonicalMeal,
    CanonicalMenu,
    MealVariant,
    Nutrition,
    PurchasedMeal,
)
from meal_orchestrator.providers import MenuUnavailableError

# Maps ntfy meal_name.key values to canonical meal type strings used in config.
_MEAL_TYPE_KEY_MAP: dict[str, str] = {
    "BREAKFAST": "breakfast",
    "SECOND-BREAKFAST": "second_breakfast",
    "LUNCH": "lunch",
    "TEA": "tea",
    "DINNER": "dinner",
    "SNACK": "snack",
}


def normalize_ntfy_week(
    raw_days: list[dict[str, Any]],
    provider_id: str,
    week_start: date,
    week_end: date,
    user_id: str,
    purchased_meals: list[PurchasedMeal],
    expected_variants_per_meal: Callable[[str], int | None] = lambda _meal_type: None,
) -> CanonicalMenu:
    """Transform a list of raw ntfy daily payloads into a CanonicalMenu.

    Each entry in raw_days is the output of NtfyClient.fetch_week_raw() for one
    date: {"date": ..., "offer_id": ..., "results": [...], "includes": {...}}.
    """
    days: list[CanonicalDay] = []

    for raw_day in raw_days:
        day_date = date.fromisoformat(raw_day["date"])
        if day_date < week_start or day_date > week_end:
            continue

        # Errors raised per day carry no date of their own; add it here so
        # every message says which day's data was the problem.
        try:
            canonical_meals = _normalize_day(raw_day, purchased_meals, expected_variants_per_meal)
        except MenuUnavailableError as exc:
            raise MenuUnavailableError(f"ntfy: {day_date.isoformat()}: {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"ntfy: {day_date.isoformat()}: {exc}") from exc
        if canonical_meals:
            days.append(CanonicalDay(date=day_date, meals=canonical_meals))

    return CanonicalMenu(
        provider=provider_id,
        week_start=week_start,
        week_end=week_end,
        user_id=user_id,
        days=days,
    )


def _normalize_day(
    raw_day: dict[str, Any],
    purchased_meals: list[PurchasedMeal],
    expected_variants_per_meal: Callable[[str], int | None],
) -> list[CanonicalMeal]:
    includes = raw_day.get("includes") or {}
    results = raw_day.get("results") or []

    if not isinstance(results, list):
        raise ValueError("day payload 'results' must be a list")

    meal_type_map = _build_meal_type_map(includes)
    product_map = _build_product_map(includes)

    # Group products by (canonical_type, configurable_product_id). Every
    # result row carries a configurable_product_id identifying the logical
    # dish its simple_product (a specific size) belongs to, so this reliably
    # groups all size variants of the same dish together — including cases
    # where the provider publishes a size under a mismatched/mistranslated
    # dish name (a known data-quality issue), which name-based grouping would
    # incorrectly split into separate dishes.
    groups: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    for row in results:
        mt_id = row.get("diet_variant_meal_type_id")
        prod_id = row.get("simple_product_id")
        configurable_id = row.get("configurable_product_id")
        if mt_id is None or prod_id is None or configurable_id is None:
            continue

        canonical_type = meal_type_map.get(mt_id)
        if canonical_type is None:
            continue

        product = product_map.get(prod_id)
        if product is None:
            raise ValueError(
                f"simple_product_id={prod_id} referenced in results but not in includes"
            )

        if not product.get("name"):
            raise ValueError(f"simple_product_id={prod_id} has no name")
        groups[canonical_type][configurable_id].append(product)

    # For each purchased meal, pick the matching size variant of every dish.
    # Fewer (or no) dishes than expected are handled for every provider alike,
    # on the canonical menu (see workflow.check_dish_counts).
    # Misgrouped data (too many dishes, or two dishes merged into one) is
    # checked for every purchased meal before any size is picked, so it fails
    # the day as bad data rather than looking like a size that isn't
    # published yet — whichever meal the missing size is in.
    for pm in purchased_meals:
        dishes = groups.get(pm.type)
        if not dishes:
            continue
        expected = expected_variants_per_meal(pm.type)
        if expected is not None and len(dishes) > expected:
            raise ValueError(
                f"expected {expected} dishes for meal type {pm.type!r}, got {len(dishes)}"
            )
        for size_variants in dishes.values():
            _ensure_one_product_per_size(size_variants)

    canonical_meals: list[CanonicalMeal] = []
    for pm in purchased_meals:
        dishes = groups.get(pm.type)
        if not dishes:
            continue
        variants: list[MealVariant] = [
            _to_meal_variant(_pick_size(size_variants, pm.size), str(configurable_id))
            for configurable_id, size_variants in dishes.items()
        ]
        canonical_meals.append(CanonicalMeal(type=pm.type, variants=variants))

    return canonical_meals


def _build_meal_type_map(includes: dict[str, Any]) -> dict[int, str]:
    """Return {meal_type_id: canonical_type} for known ntfy meal type keys."""
    result: dict[int, str] = {}
    for mt in includes.get("diet_variant_meal_types") or []:
        mt_id = mt.get("id")
        key = (mt.get("meal_name") or {}).get("key")
        if mt_id is None or key is None:
            continue
        canonical = _MEAL_TYPE_KEY_MAP.get(key)
        if canonical is not None:
            result[mt_id] = canonical
    return result


def _build_product_map(includes: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Return {product_id: product_dict}."""
    return {p["id"]: p for p in (includes.get("simple_products") or []) if "id" in p}


def _ensure_one_product_per_size(size_variants: list[dict[str, Any]]) -> None:
    """Fail if a dish has two different products in the same size.

    A dish (configurable_product_id) has one product per size; the same
    product may repeat across result rows (one per diet variant). Two
    different products in one size means two dishes were grouped as one, and
    picking a size would silently drop one of them.
    """
    product_ids_by_size: dict[str, set[Any]] = defaultdict(set)
    for variant in size_variants:
        size_tag = variant.get("size_tag")
        size = size_tag.get("value") if size_tag else None
        product_ids_by_size[size or "?"].add(variant.get("id"))
    for size, product_ids in product_ids_by_size.items():
        if len(product_ids) > 1:
            raise ValueError(
                f"dish groups {len(product_ids)} different products in size {size!r} "
                f"(ids {sorted(product_ids, key=str)}); two dishes may have been merged"
            )


def _pick_size(
    size_variants: list[dict[str, Any]],
    target_size: str,
) -> dict[str, Any]:
    """Return the variant matching target_size exactly.

    Raises MenuUnavailableError if the purchased size is not yet published for
    this dish — treated as expected menu unavailability rather than a hard
    failure, since providers may publish some sizes before others. Because
    dishes are grouped by configurable_product_id before this is called, all
    size variants of the same logical dish are in the same group regardless
    of naming, so a missing size here reliably means "not published yet."
    """
    available: list[str] = []
    names: set[str] = set()
    for variant in size_variants:
        size_tag = variant.get("size_tag")
        size = size_tag.get("value") if size_tag else None
        if size == target_size:
            return variant
        available.append(size or "?")
        names.add(variant.get("name", ""))
    raise MenuUnavailableError(
        f"dish {sorted(names)!r} has no size {target_size!r} yet; "
        f"available: {sorted(set(available))}"
    )


def _to_meal_variant(product: dict[str, Any], provider_meal_id: str) -> MealVariant:
    name = product.get("name")
    if not name:
        raise ValueError(f"product id={product.get('id')} has no name")

    composition = _normalize_whitespace(product.get("composition") or "")

    return MealVariant(
        name=name,
        composition=composition,
        provider_meal_id=provider_meal_id,
        weight_g=_weight_or_none(product),
        nutrition=Nutrition(
            protein_g=_float_or_none(product, "protein"),
            fat_g=_float_or_none(product, "fat"),
            saturated_fat_g=_float_or_none(product, "saturated_fat"),
            carbs_g=_float_or_none(product, "carb"),
            sugar_g=_float_or_none(product, "sugar"),
            fiber_g=_float_or_none(product, "fiber"),
            salt_g=_float_or_none(product, "salt"),
        ),
    )


def _weight_or_none(product: dict[str, Any]) -> float | None:
    # Weight only feeds the optional salt-per-100 g value, so an unusable one
    # just leaves that out rather than failing the week.
    weight = product.get("weight")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        return None
    return float(weight)


def _float_or_none(product: dict[str, Any], key: str) -> float | None:
    value = product.get(key)
    if value is None:
        return None
    if not isinstance(value, (int, float)):
        raise ValueError(
            f"expected numeric nutrition value, got "
            f"{type(value).__name__}: {value!r}"
        )
    return float(value)


def _normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()
