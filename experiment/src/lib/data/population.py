from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence


def verify_transformed_population(
    inputs: Sequence[Mapping[str, Any]],
    successes: Sequence[object],
    pair_errors: Sequence[Mapping[str, object]],
    *,
    pair_error_operation: str,
    pair_id_of: Callable[[object], str],
    verify_success: Callable[[Mapping[str, Any], object], None],
) -> None:
    """Require every input pair to have exactly one validated outcome."""
    expected_by_pair_id: dict[str, Mapping[str, Any]] = {}
    expected_pair_ids: list[str] = []
    for record in inputs:
        pair_id = str(record["pair_id"])
        if pair_id in expected_by_pair_id:
            raise ValueError(f"duplicate input pair ID: {pair_id}")
        expected_by_pair_id[pair_id] = record
        expected_pair_ids.append(pair_id)

    success_pair_ids: list[str] = []
    for record in successes:
        pair_id = pair_id_of(record)
        if pair_id in success_pair_ids:
            raise ValueError(f"duplicate successful pair ID: {pair_id}")
        expected = expected_by_pair_id.get(pair_id)
        if expected is None:
            raise ValueError(f"unexpected successful pair ID: {pair_id}")
        verify_success(expected, record)
        success_pair_ids.append(pair_id)

    error_pair_ids: list[str] = []
    for error in pair_errors:
        if error.get("operation") != pair_error_operation:
            raise ValueError(f"pair-level error operation must be {pair_error_operation}")
        pair_id = error.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id:
            raise ValueError("pair-level error pair_id must be a non-empty string")
        if pair_id in error_pair_ids:
            raise ValueError(f"duplicate pair-level error pair ID: {pair_id}")
        error_pair_ids.append(pair_id)

    output_pair_ids = [*success_pair_ids, *error_pair_ids]
    unexpected = sorted(set(output_pair_ids) - set(expected_pair_ids))
    if unexpected:
        raise ValueError(f"unexpected output pair IDs: {', '.join(unexpected)}")
    duplicated = sorted(set(success_pair_ids) & set(error_pair_ids))
    if duplicated:
        raise ValueError(f"duplicate output pair IDs: {', '.join(duplicated)}")
    missing = sorted(set(expected_pair_ids) - set(output_pair_ids))
    if missing:
        raise ValueError(f"missing output pair IDs: {', '.join(missing)}")
    if not error_pair_ids and success_pair_ids != expected_pair_ids:
        raise ValueError("successful output pair IDs/order/count do not match input records")
