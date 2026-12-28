from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from meal_orchestrator.domain.llm_output import WeekAssessment


@dataclass(frozen=True)
class PurchasedMeal:
    type: str
    size: str


@dataclass(frozen=True)
class RunContext:
    run_id: str
    week_start: date
    week_end: date
    dry_run: bool
    provider_id: str
    llm_model: str | None = None


@dataclass(frozen=True)
class ProviderMenuRequest:
    week_start: date
    week_end: date
    provider_offering_id: int | str
    user_id: str
    purchased_meals: list[PurchasedMeal]


@dataclass(frozen=True)
class Nutrition:
    protein_g: float | None = None
    fat_g: float | None = None
    saturated_fat_g: float | None = None
    carbs_g: float | None = None
    sugar_g: float | None = None
    fiber_g: float | None = None
    salt_g: float | None = None

    def to_compact_dict(self) -> dict[str, float]:
        return {key: value for key, value in self.__dict__.items() if value is not None}


@dataclass(frozen=True)
class MealVariant:
    name: str
    composition: str
    # Dish-level id that stays the same across weeks and sizes. Kept out of
    # to_compact_dict() so the LLM prompt is unchanged; mo-web keys on it.
    provider_meal_id: str
    nutrition: Nutrition = field(default_factory=Nutrition)
    # Portion weight, used only to derive salt per 100 g for the LLM prompt
    # (so salty but small portions can be flagged too).
    weight_g: float | None = None

    def to_compact_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "composition": self.composition,
        }
        nutrition = self.nutrition.to_compact_dict()
        if nutrition:
            payload["nutrition"] = nutrition
        if (
            self.nutrition.salt_g is not None
            and self.weight_g is not None
            and math.isfinite(self.weight_g)
            and self.weight_g > 0
        ):
            payload["nutrition_per_100g"] = {
                "salt_g": round(self.nutrition.salt_g * 100 / self.weight_g, 2)
            }
        return payload


@dataclass(frozen=True)
class CanonicalMeal:
    type: str
    variants: list[MealVariant]

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "variants": [variant.to_compact_dict() for variant in self.variants],
        }


@dataclass(frozen=True)
class CanonicalDay:
    date: date
    meals: list[CanonicalMeal]

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "date": self.date.isoformat(),
            "meals": [meal.to_compact_dict() for meal in self.meals],
        }


@dataclass(frozen=True)
class CanonicalMenu:
    provider: str
    week_start: date
    week_end: date
    user_id: str
    days: list[CanonicalDay]

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "week_start": self.week_start.isoformat(),
            "week_end": self.week_end.isoformat(),
            "user": {"id": self.user_id},
            "days": [day.to_compact_dict() for day in self.days],
        }


@dataclass(frozen=True)
class ProviderResult:
    menu: CanonicalMenu
    raw_response: Any = None


@dataclass(frozen=True)
class PromptPayload:
    app_prompt: str
    user_prompt: str
    menu: CanonicalMenu


@dataclass(frozen=True)
class LlmRequest:
    model: str
    payload: PromptPayload
    timeout_seconds: int
    fallback_models: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LlmResult:
    structured: WeekAssessment
    model: str
    attempt: int
    token_usage: dict[str, int] | None = None


@dataclass(frozen=True)
class EmailMessage:
    to: str
    from_address: str
    subject: str
    body: str
    html_body: str | None = None


@dataclass(frozen=True)
class DiscordMessage:
    webhook_env: str
    run_id: str
    title: str
    description: str
    color: int
    # The only user the message may notify (the description holds the mention itself);
    # None for operational messages.
    mention_user_id: str | None = None


class WorkflowStatus(StrEnum):
    COMPLETED = "completed"
    MENU_UNAVAILABLE = "menu_unavailable"
    FAILED = "failed"


@dataclass(frozen=True)
class WorkflowResult:
    user_id: str
    status: WorkflowStatus
    detail: str | None = None
    failed_step: str | None = None
    retry_count: int | None = None
    model: str | None = None
    cost: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    duration_seconds: float | None = None
    # One line per day whose menu has fewer dishes than the provider usually
    # offers (see workflow.check_dish_counts); shown in ops notifications.
    menu_notes: tuple[str, ...] = ()
