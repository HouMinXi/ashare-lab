"""TLS failure classification shared by the updater and the paper pipeline."""

from __future__ import annotations


def certificate_failure(exc: BaseException) -> bool:
    """True when the failure chain contains a certificate verification error."""
    import ssl

    seen, pending = set(), [exc]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ssl.SSLCertVerificationError):
            return True
        for value in (getattr(current, "reason", None), getattr(current, "__cause__", None),
                      getattr(current, "__context__", None), *getattr(current, "args", ())):
            if isinstance(value, BaseException):
                pending.append(value)
    return False
