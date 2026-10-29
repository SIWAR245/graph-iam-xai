"""Small, reproducible adapter around Policy Sentry's Python API.

Policy Sentry supplies the healthy identity-policy statements.  The project
still owns the IAM subset, risk injections and oracle: Policy Sentry is not a
label source and is never used to decide whether an injected account is risky.
"""

from __future__ import annotations

from importlib.metadata import version
from typing import Any

from policy_sentry.command.write_policy import write_policy_with_template


POLICY_SENTRY_VERSION = version("policy-sentry")


def _template(name: str, *, read: list[str] | None = None, write: list[str] | None = None, list_access: list[str] | None = None) -> dict[str, Any]:
    return {
        "mode": "crud",
        "name": name,
        "read": sorted(read or []),
        "write": sorted(write or []),
        "list": sorted(list_access or []),
        "tagging": [],
        "permissions-management": [],
        "wildcard-only": {
            "single-actions": [],
            "service-read": [],
            "service-write": [],
            "service-list": [],
            "service-tagging": [],
            "service-permissions-management": [],
        },
        "skip-resource-constraints": [],
        "exclude-actions": [],
        "sts": {"assume-role": [], "assume-role-with-saml": [], "assume-role-with-web-identity": []},
    }


def least_privilege_statements(
    policy_id: str,
    *,
    read: list[str] | None = None,
    write: list[str] | None = None,
    list_access: list[str] | None = None,
    require_mfa: bool = True,
) -> list[dict[str, Any]]:
    """Generate a canonical, scoped Policy Sentry policy.

    Policy Sentry does not promise that the ordering of returned JSON lists is
    a research identifier.  We therefore sort template inputs, actions,
    resources and generated statements before assigning statement IDs.  With a
    pinned Policy Sentry version this makes generated account JSON reproducible
    byte-for-byte for identical inputs.
    """
    generated = write_policy_with_template(_template(policy_id, read=read, write=write, list_access=list_access))
    canonical: list[tuple[str, list[str], list[str], str | None]] = []
    for source in generated["Statement"]:
        actions = source["Action"] if isinstance(source["Action"], list) else [source["Action"]]
        resources = source["Resource"] if isinstance(source["Resource"], list) else [source["Resource"]]
        canonical.append(
            (
                str(source["Effect"]),
                sorted(str(action) for action in actions),
                sorted(str(resource) for resource in resources),
                str(source["Sid"]) if source.get("Sid") is not None else None,
            )
        )
    canonical.sort(key=lambda item: (item[0], item[1], item[2], item[3] or ""))
    statements: list[dict[str, Any]] = []
    for index, (effect, actions, resources, source_sid) in enumerate(canonical):
        statements.append(
            {
                "id": f"{policy_id}-healthy-{index}",
                "effect": effect,
                "actions": actions,
                "resources": resources,
                "condition": {"mfa": True} if require_mfa else None,
                "provenance": {"tool": "Policy Sentry", "tool_version": POLICY_SENTRY_VERSION, "source_sid": source_sid},
            }
        )
    if not statements:
        raise RuntimeError(f"Policy Sentry returned no statements for {policy_id}")
    return statements
