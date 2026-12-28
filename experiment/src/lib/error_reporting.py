from __future__ import annotations


def exception_report(exc: Exception) -> dict[str, str]:
    report = {
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
    if exc.__cause__ is not None:
        report.update({
            "cause_type": type(exc.__cause__).__name__,
            "cause": str(exc.__cause__),
        })
    return report
