"""Shared constants for the scoped IAM graph project."""

RISK_FAMILIES = (
    "wildcard_action",
    "wildcard_resource",
    "missing_condition",
    "cross_assume",
    "passrole_lambda",
)

FAMILY_TO_INDEX = {"none": 0, **{family: i + 1 for i, family in enumerate(RISK_FAMILIES)}}
INDEX_TO_FAMILY = {index: family for family, index in FAMILY_TO_INDEX.items()}

DEFAULT_ACTION = "s3:GetObject"
DEFAULT_ACCOUNT = "demo"
