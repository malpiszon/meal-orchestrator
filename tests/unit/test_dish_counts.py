from __future__ import annotations

from datetime import date

import pytest

from meal_orchestrator.batch_coordinator import BatchUsageTotals, _build_batch_summary_message
from meal_orchestrator.delivery.discord import COLOR_ERROR, COLOR_SUCCESS, COLOR_WARNING
from meal_orchestrator.domain import (
    CanonicalDay,
    CanonicalMeal,
    CanonicalMenu,
    MealVariant,
    WorkflowResult,
    WorkflowStatus,
)
from meal_orchestrator.ops_notifications import _build_message
from meal_orchestrator.providers import ProviderNormalizationError
from meal_orchestrator.workflow import check_dish_counts

_EXPECTED = {"breakfast": 3, "lunch": 3, "snack": 2}


def _expected(meal_type: str) -> int | None:
    return _EXPECTED.get(meal_type)


def _meal(meal_type: str, count: int) -> CanonicalMeal:
    return CanonicalMeal(
        type=meal_type,
        variants=[
            MealVariant(name=f"Dish {i}", composition="", provider_meal_id=str(i))
            for i in range(count)
        ],
    )


def _menu(*days: tuple[date, list[CanonicalMeal]]) -> CanonicalMenu:
    return CanonicalMenu(
        provider="example_provider",
        week_start=date(2026, 12, 21),
        week_end=date(2026, 12, 25),
        user_id="example",
        days=[CanonicalDay(date=day_date, meals=meals) for day_date, meals in days],
    )


_CHRISTMAS_EVE = date(2026, 12, 24)


class TestCheckDishCounts:
    def test_full_menu_has_no_notes(self) -> None:
        menu = _menu((_CHRISTMAS_EVE, [_meal("breakfast", 3), _meal("snack", 2)]))

        assert check_dish_counts(menu, _expected) == ()

    def test_every_meal_short_alike_is_one_merged_line(self) -> None:
        menu = _menu((_CHRISTMAS_EVE, [_meal("breakfast", 2), _meal("lunch", 2)]))

        assert check_dish_counts(menu, _expected) == ("24.12: 2 options per meal instead of 3",)

    def test_single_option_is_singular(self) -> None:
        menu = _menu((_CHRISTMAS_EVE, [_meal("breakfast", 1), _meal("lunch", 1)]))

        assert check_dish_counts(menu, _expected) == ("24.12: 1 option per meal instead of 3",)

    def test_some_meals_short_lists_only_those(self) -> None:
        menu = _menu(
            (_CHRISTMAS_EVE, [_meal("breakfast", 2), _meal("lunch", 3), _meal("snack", 1)])
        )

        assert check_dish_counts(menu, _expected) == ("24.12: breakfast 2/3, snack 1/2",)

    def test_one_line_per_short_day(self) -> None:
        menu = _menu(
            (date(2026, 12, 23), [_meal("breakfast", 3)]),
            (_CHRISTMAS_EVE, [_meal("breakfast", 2)]),
            (date(2026, 12, 25), [_meal("breakfast", 1)]),
        )

        assert check_dish_counts(menu, _expected) == (
            "24.12: 2 options per meal instead of 3",
            "25.12: 1 option per meal instead of 3",
        )

    def test_more_dishes_than_expected_fails_with_date(self) -> None:
        menu = _menu((_CHRISTMAS_EVE, [_meal("breakfast", 4)]))

        with pytest.raises(
            ProviderNormalizationError,
            match=r"^2026-12-24: expected 3 dishes for meal type 'breakfast', got 4$",
        ):
            check_dish_counts(menu, _expected)

    def test_meal_types_without_expectation_are_not_checked(self) -> None:
        menu = _menu((_CHRISTMAS_EVE, [_meal("dinner", 7), _meal("breakfast", 2)]))

        # dinner has no expected count, so breakfast alone decides the merge.
        assert check_dish_counts(menu, _expected) == ("24.12: 2 options per meal instead of 3",)


class TestOpsMessages:
    def test_completed_message_lists_menu_notes_as_warning(self) -> None:
        result = WorkflowResult(
            user_id="example",
            status=WorkflowStatus.COMPLETED,
            model="test-model",
            menu_notes=("24.12: 2 options per meal instead of 3",),
        )

        message = _build_message("OPS_WEBHOOK", "example", "run-1", result, "test-model")

        assert (
            "Menu may be incomplete (fewer dishes than usual): "
            "24.12: 2 options per meal instead of 3." in message.description
        )
        assert message.color == COLOR_WARNING

    def test_completed_message_without_notes_stays_success(self) -> None:
        result = WorkflowResult(
            user_id="example", status=WorkflowStatus.COMPLETED, model="test-model"
        )

        message = _build_message("OPS_WEBHOOK", "example", "run-1", result, "test-model")

        assert "Menu may be incomplete" not in message.description
        assert message.color == COLOR_SUCCESS

    @pytest.mark.parametrize(
        ("failed", "color"), [(False, COLOR_WARNING), (True, COLOR_ERROR)]
    )
    def test_batch_summary_lists_menu_notes_per_user(self, failed: bool, color: int) -> None:
        results = {
            "example": WorkflowResult(
                user_id="example",
                status=WorkflowStatus.COMPLETED,
                menu_notes=("24.12: 1 option per meal instead of 3",),
            ),
            "example2": WorkflowResult(
                user_id="example2",
                status=WorkflowStatus.FAILED if failed else WorkflowStatus.COMPLETED,
            ),
        }
        usage = BatchUsageTotals(None, None, None, 1.0)

        message = _build_batch_summary_message("OPS_WEBHOOK", "run-1", results, usage)

        assert (
            "example: Menu may be incomplete (fewer dishes than usual): "
            "24.12: 1 option per meal instead of 3." in message.description
        )
        assert "example2:" not in message.description
        assert message.color == color

    def test_batch_summary_stays_within_discord_limit_keeping_totals(self) -> None:
        notes = tuple(f"{day}.12: 1 option per meal instead of 3" for day in range(21, 26))
        results = {
            f"example{i}": WorkflowResult(
                user_id=f"example{i}", status=WorkflowStatus.COMPLETED, menu_notes=notes
            )
            for i in range(30)
        }
        results.update(
            {
                f"failed-example-{i:04d}": WorkflowResult(
                    user_id=f"failed-example-{i:04d}", status=WorkflowStatus.FAILED
                )
                for i in range(300)
            }
        )
        usage = BatchUsageTotals(None, None, None, 1.0)

        message = _build_batch_summary_message("OPS_WEBHOOK", "run-1", results, usage)

        assert len(message.description) <= 4096
        assert (
            "30 completed (30 with menus that may be incomplete), 300 failed"
            in message.description
        )
        assert "Total cost" in message.description
