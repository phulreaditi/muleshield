"""Tests for time-ordered, group-aware train/val/test splitting and window consistency."""

from collections import defaultdict
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.data_generator import seed_database
from app.database import Base
from app.ml.split import build_time_group_splits
from app.models import Account, Transaction


def _make_large_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    return engine, TestingSession


def test_split_is_group_aware_disjoint_and_time_ordered() -> None:
    """Verify no ring_id or account spans splits, test is strictly after train, and windows match."""
    engine, TestingSession = _make_large_session()
    try:
        with TestingSession() as db:
            seed_database(db=db, scale="large", seed=7)
            accounts = db.query(Account).all()
            txs = db.query(Transaction).all()

        split = build_time_group_splits(accounts, txs, seed=7)

        # 1. Temporal ordering of split cutoffs
        assert split.train_as_of_cutoff < split.val_as_of < split.test_as_of
        assert all(m.as_of_time <= split.train_as_of_cutoff for m in split.meta_train)
        assert all(m.as_of_time == split.val_as_of for m in split.meta_val)
        assert all(m.as_of_time == split.test_as_of for m in split.meta_test)

        # 2. Disjoint accounts across splits
        train_ids = {m.account.id for m in split.meta_train}
        val_ids = {m.account.id for m in split.meta_val}
        test_ids = {m.account.id for m in split.meta_test}
        assert len(train_ids & val_ids) == 0
        assert len(train_ids & test_ids) == 0
        assert len(val_ids & test_ids) == 0
        assert len(train_ids) + len(val_ids) + len(test_ids) == len(accounts)

        # 3. Group-aware: no ring_id appears in more than one split
        ring_to_splits: dict[str, set[str]] = defaultdict(set)
        for m in split.meta_train + split.meta_val + split.meta_test:
            if m.ring_id is not None:
                ring_to_splits[m.ring_id].add(m.split)
        assert len(ring_to_splits) >= 80
        for ring_id, split_names in ring_to_splits.items():
            assert len(split_names) == 1, f"ring_id {ring_id} leaked across splits: {split_names}"

        # 4. At least 20 positive mule accounts in every split
        assert int(split.y_train.sum()) >= 20
        assert int(split.y_val.sum()) >= 20
        assert int(split.y_test.sum()) >= 20

        # 5. Ordinary-account window consistency (<20% relative difference)
        assert split.window_check["passed"] is True, (
            f"Ordinary window check failed: {split.window_check}"
        )
    finally:
        Base.metadata.drop_all(bind=engine)
