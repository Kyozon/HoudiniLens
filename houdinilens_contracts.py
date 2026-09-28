import math
from typing import Any, Dict, Iterable, List, Optional


def success(result: Any = None, **metadata: Any) -> Dict[str, Any]:
    response = {"status": "success", "result": result if result is not None else {}}
    response.update(metadata)
    return response


def failure(
    code: str,
    message: str,
    *,
    origin: str,
    details: Any = None,
    retryable: bool = False,
    suggestion: Optional[str] = None,
) -> Dict[str, Any]:
    error = {
        "code": code,
        "message": message,
        "origin": origin,
        "retryable": bool(retryable),
    }
    if details is not None:
        error["details"] = details
    if suggestion:
        error["suggestion"] = suggestion
    return {"status": "error", "error": error}


def normalize_response(response: Any, *, origin: str) -> Dict[str, Any]:
    if not isinstance(response, dict):
        return failure(
            "invalid_response",
            "The Houdini server returned a non-object response.",
            origin=origin,
            details={"response_type": type(response).__name__},
        )

    if response.get("status") == "success":
        return success(response.get("result"), **{
            key: value
            for key, value in response.items()
            if key not in {"status", "result"}
        })

    if response.get("status") == "error":
        existing = response.get("error")
        if isinstance(existing, dict):
            normalized = dict(existing)
            normalized.setdefault("code", "houdini_error")
            normalized.setdefault("message", "Houdini reported an error.")
            normalized.setdefault("origin", origin)
            normalized.setdefault("retryable", False)
            return {"status": "error", "error": normalized, **{
                key: value for key, value in response.items()
                if key not in {"status", "error"}
            }}

        return failure(
            response.get("code", "houdini_error"),
            response.get("message", "Houdini reported an error."),
            origin=response.get("origin", origin),
            details=response.get("details"),
            retryable=response.get("retryable", False),
            suggestion=response.get("suggestion"),
        )

    return failure(
        "invalid_response",
        "The Houdini server response did not include a valid status.",
        origin=origin,
        details={"response": response},
    )


def paginate(
    items: Iterable[Any],
    *,
    offset: int = 0,
    limit: int = 100,
    maximum_limit: int = 500,
) -> Dict[str, Any]:
    if offset < 0:
        raise ValueError("offset must be zero or greater")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    limit = min(limit, maximum_limit)
    materialized = list(items)
    page = materialized[offset:offset + limit]
    next_offset = offset + len(page)
    return {
        "items": page,
        "offset": offset,
        "limit": limit,
        "total": len(materialized),
        "has_more": next_offset < len(materialized),
        "next_offset": next_offset if next_offset < len(materialized) else None,
    }


def find_non_finite_numbers(value: Any, path: str = "value") -> List[Dict[str, Any]]:
    invalid = []
    if isinstance(value, bool):
        return invalid
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            invalid.append({"path": path, "value": str(value)})
        return invalid
    if isinstance(value, dict):
        for key, child in value.items():
            invalid.extend(find_non_finite_numbers(child, f"{path}.{key}"))
        return invalid
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            invalid.extend(find_non_finite_numbers(child, f"{path}[{index}]"))
    return invalid
