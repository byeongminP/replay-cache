from __future__ import annotations

import pytest


def test_principal_rejects_invalid_identity():
    from pydantic import ValidationError

    from workbench.models import Principal

    with pytest.raises(ValidationError):
        Principal(tenant_id="alice", roles=())
    with pytest.raises(ValidationError):
        Principal(tenant_id="alice", roles=("engineering",), extra="nope")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Principal(tenant_id="unknown", roles=("engineering",))  # type: ignore[arg-type]
    assert Principal(tenant_id="alice", roles=("engineering",)).roles == ("engineering",)
