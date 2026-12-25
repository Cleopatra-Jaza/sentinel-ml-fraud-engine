from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from src.api.database import (
    AnalystFeedbackRecord,
    InferenceAuditLog,
    TenantUsageRecord,
    create_db_engine,
    create_session_factory,
    get_tenant_usage_record,
    init_db,
    persist_analyst_feedback,
    persist_inference_audit_log,
    session_scope,
    upsert_tenant_usage,
)


def test_init_db_creates_tables_and_sqlite_dir(tmp_path) -> None:
    db_path = tmp_path / "nested" / "sentinel.db"
    url = f"sqlite:///{db_path.as_posix()}"
    engine, sf = init_db(database_url=url)
    assert db_path.exists()
    # tables usable
    upsert_tenant_usage(
        sf,
        tenant_id="t1",
        billing_period="2026-12",
        total_requests=1,
        rule_fast_passes=0,
        ml_inferences=1,
        fraud_blocked_count=0,
    )
    row = get_tenant_usage_record(sf, "t1", "2026-12")
    assert row is not None
    assert row["total_requests"] == 1
    engine.dispose()


def test_tenant_usage_upsert_and_get(tmp_path) -> None:
    engine, sf = init_db(database_url=f"sqlite:///{(tmp_path/'u.db').as_posix()}")
    assert get_tenant_usage_record(sf, "missing", "2026-12") is None

    upsert_tenant_usage(
        sf,
        tenant_id="tenant_a",
        billing_period="2026-12",
        total_requests=2,
        rule_fast_passes=1,
        ml_inferences=1,
        fraud_blocked_count=0,
    )
    upsert_tenant_usage(
        sf,
        tenant_id="tenant_a",
        billing_period="2026-12",
        total_requests=5,
        rule_fast_passes=2,
        ml_inferences=3,
        fraud_blocked_count=1,
    )
    got = get_tenant_usage_record(sf, "tenant_a", "2026-12")
    assert got == {
        "tenant_id": "tenant_a",
        "billing_period": "2026-12",
        "total_requests": 5,
        "rule_fast_passes": 2,
        "ml_inferences": 3,
        "fraud_blocked_count": 1,
    }
    engine.dispose()


def test_persist_inference_audit_log(tmp_path) -> None:
    engine, sf = init_db(database_url=f"sqlite:///{(tmp_path/'a.db').as_posix()}")
    persist_inference_audit_log(
        sf,
        transaction_id="TX1",
        tenant_id="tenant_default",
        user_token="tok_abc",
        fraud_probability=0.91,
        is_fraud=True,
        risk_level="CRITICAL",
        decision_source="ML_ONNX",
        threshold_used=0.5,
        audit_hash="hash123",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    with session_scope(sf) as session:
        row = session.execute(select(InferenceAuditLog)).scalars().one()
        data = {
            "transaction_id": row.transaction_id,
            "tenant_id": row.tenant_id,
            "user_token": row.user_token,
            "is_fraud": row.is_fraud,
            "risk_level": row.risk_level,
            "audit_hash": row.audit_hash,
        }
    assert data == {
        "transaction_id": "TX1",
        "tenant_id": "tenant_default",
        "user_token": "tok_abc",
        "is_fraud": True,
        "risk_level": "CRITICAL",
        "audit_hash": "hash123",
    }
    engine.dispose()


def test_persist_analyst_feedback(tmp_path) -> None:
    engine, sf = init_db(database_url=f"sqlite:///{(tmp_path/'f.db').as_posix()}")
    persist_analyst_feedback(
        sf,
        transaction_id="TX2",
        tenant_id="tenant_default",
        actual_is_fraud=False,
        analyst_id="analyst_1",
        notes="looks legit",
        created_at=datetime(2026, 1, 2, tzinfo=UTC),
    )
    with session_scope(sf) as session:
        row = session.execute(select(AnalystFeedbackRecord)).scalars().one()
        data = {
            "transaction_id": row.transaction_id,
            "actual_is_fraud": row.actual_is_fraud,
            "analyst_id": row.analyst_id,
            "notes": row.notes,
        }
    assert data == {
        "transaction_id": "TX2",
        "actual_is_fraud": False,
        "analyst_id": "analyst_1",
        "notes": "looks legit",
    }
    engine.dispose()


def test_session_scope_rolls_back_on_error(tmp_path) -> None:
    engine, sf = init_db(database_url=f"sqlite:///{(tmp_path/'r.db').as_posix()}")
    with pytest.raises(RuntimeError), session_scope(sf) as session:
        session.add(
            TenantUsageRecord(
                tenant_id="t1",
                billing_period="2026-12",
                total_requests=1,
                rule_fast_passes=0,
                ml_inferences=1,
                fraud_blocked_count=0,
            )
        )
        raise RuntimeError("boom")
    # rolled back
    assert get_tenant_usage_record(sf, "t1", "2026-12") is None
    engine.dispose()


def test_db_helpers_noop_when_session_factory_none() -> None:
    # should not raise
    persist_inference_audit_log(
        None,
        transaction_id="TX",
        tenant_id="t",
        user_token="u",
        fraud_probability=0.1,
        is_fraud=False,
        risk_level="LOW",
        decision_source="RULE_FAST_PASS",
        threshold_used=1.0,
        audit_hash="h",
    )
    persist_analyst_feedback(
        None,
        transaction_id="TX",
        tenant_id="t",
        actual_is_fraud=False,
        analyst_id="a",
    )
    upsert_tenant_usage(
        None,
        tenant_id="t",
        billing_period="2026-12",
        total_requests=0,
        rule_fast_passes=0,
        ml_inferences=0,
        fraud_blocked_count=0,
    )
    assert get_tenant_usage_record(None, "t", "2026-12") is None


def test_create_db_engine_sqlite_memory() -> None:
    engine = create_db_engine("sqlite:///:memory:")
    sf = create_session_factory(engine)
    # usable session factory
    with session_scope(sf) as session:
        assert session is not None
    engine.dispose()
