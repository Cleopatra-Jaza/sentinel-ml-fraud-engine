from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class InferenceAuditLog(Base):
    __tablename__ = "inference_audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(128), index=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    user_token: Mapped[str] = mapped_column(String(128), index=True)
    fraud_probability: Mapped[float] = mapped_column(Float)
    is_fraud: Mapped[bool] = mapped_column(Boolean)
    risk_level: Mapped[str] = mapped_column(String(32))
    decision_source: Mapped[str] = mapped_column(String(64))
    threshold_used: Mapped[float] = mapped_column(Float)
    audit_hash: Mapped[str] = mapped_column(String(128), index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class TenantUsageRecord(Base):
    __tablename__ = "tenant_usage_records"

    tenant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    billing_period: Mapped[str] = mapped_column(String(7), primary_key=True)
    total_requests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    rule_fast_passes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    ml_inferences: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fraud_blocked_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class AnalystFeedbackRecord(Base):
    __tablename__ = "analyst_feedback_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[str] = mapped_column(String(128), index=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    actual_is_fraud: Mapped[bool] = mapped_column(Boolean)
    analyst_id: Mapped[str] = mapped_column(String(128))
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if url:
        return url
    return "sqlite:///data/processed/sentinel.db"


def _ensure_sqlite_dir(database_url: str) -> None:
    if not database_url.startswith("sqlite"):
        return
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        return
    raw_path = database_url[len(prefix):]
    if not raw_path or raw_path == ":memory:":
        return
    if raw_path.startswith("/") and len(raw_path) > 2 and raw_path[2] == ":":
        raw_path = raw_path[1:]
    db_path = Path(raw_path)
    if not db_path.is_absolute():
        db_path = Path.cwd() / db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str | None = None):
    url = database_url or get_database_url()
    _ensure_sqlite_dir(url)
    connect_args: dict[str, Any] = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(url, connect_args=connect_args, future=True)


def create_session_factory(engine):
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True, class_=Session)


def init_db(engine=None, database_url: str | None = None):
    if engine is None:
        engine = create_db_engine(database_url)
    Base.metadata.create_all(bind=engine)
    return engine, create_session_factory(engine)


@contextmanager
def session_scope(session_factory) -> Generator[Session, None, None]:
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def persist_inference_audit_log(
    session_factory,
    *,
    transaction_id: str,
    tenant_id: str,
    user_token: str,
    fraud_probability: float,
    is_fraud: bool,
    risk_level: str,
    decision_source: str,
    threshold_used: float,
    audit_hash: str,
    created_at: datetime | None = None,
) -> None:
    if session_factory is None:
        return
    with session_scope(session_factory) as session:
        session.add(
            InferenceAuditLog(
                transaction_id=transaction_id,
                tenant_id=tenant_id,
                user_token=user_token,
                fraud_probability=float(fraud_probability),
                is_fraud=bool(is_fraud),
                risk_level=risk_level,
                decision_source=decision_source,
                threshold_used=float(threshold_used),
                audit_hash=audit_hash,
                created_at=created_at or _utcnow(),
            )
        )


def get_tenant_usage_record(
    session_factory, tenant_id: str, billing_period: str
) -> dict[str, Any] | None:
    if session_factory is None:
        return None
    with session_scope(session_factory) as session:
        row = session.get(
            TenantUsageRecord, {"tenant_id": tenant_id, "billing_period": billing_period}
        )
        if row is None:
            return None
        return {
            "tenant_id": row.tenant_id,
            "billing_period": row.billing_period,
            "total_requests": row.total_requests,
            "rule_fast_passes": row.rule_fast_passes,
            "ml_inferences": row.ml_inferences,
            "fraud_blocked_count": row.fraud_blocked_count,
        }


def upsert_tenant_usage(
    session_factory,
    *,
    tenant_id: str,
    billing_period: str,
    total_requests: int,
    rule_fast_passes: int,
    ml_inferences: int,
    fraud_blocked_count: int,
) -> None:
    if session_factory is None:
        return
    with session_scope(session_factory) as session:
        row = session.get(
            TenantUsageRecord, {"tenant_id": tenant_id, "billing_period": billing_period}
        )
        if row is None:
            row = TenantUsageRecord(
                tenant_id=tenant_id,
                billing_period=billing_period,
                total_requests=int(total_requests),
                rule_fast_passes=int(rule_fast_passes),
                ml_inferences=int(ml_inferences),
                fraud_blocked_count=int(fraud_blocked_count),
            )
            session.add(row)
        else:
            row.total_requests = int(total_requests)
            row.rule_fast_passes = int(rule_fast_passes)
            row.ml_inferences = int(ml_inferences)
            row.fraud_blocked_count = int(fraud_blocked_count)


def persist_analyst_feedback(
    session_factory,
    *,
    transaction_id: str,
    tenant_id: str,
    actual_is_fraud: bool,
    analyst_id: str,
    notes: str | None = None,
    created_at: datetime | None = None,
) -> None:
    if session_factory is None:
        return
    with session_scope(session_factory) as session:
        session.add(
            AnalystFeedbackRecord(
                transaction_id=transaction_id,
                tenant_id=tenant_id,
                actual_is_fraud=bool(actual_is_fraud),
                analyst_id=analyst_id,
                notes=notes,
                created_at=created_at or _utcnow(),
            )
        )
