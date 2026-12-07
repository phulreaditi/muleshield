"""Synthetic UPI-style dataset generator for MuleShield."""

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from app.database import SessionLocal, init_db
from app.models import Account, DetectionResult, Transaction
from app.services.detection import run_detection_for_accounts

RANDOM_SEED = 42
REFERENCE_END_TIME = datetime(2026, 12, 7, 12, 0, 0)

TOTAL_ACCOUNTS = 300
MERCHANT_RATIO = 0.15
NORMAL_TRANSACTIONS_COUNT = 6000
HISTORY_DAYS = 30


@dataclass
class CaseTracker:
    """Tracks injected ground-truth groups for evaluation reporting only."""

    easy_mules: list[str]
    hard_mules: list[str]
    easy_lookalikes: list[str]
    hard_legit_unusual: list[str]


def _pick_normal_amount(rng: random.Random) -> float:
    """Generate realistic UPI amounts (mostly 50-5,000 INR, occasionally larger)."""
    if rng.random() < 0.90:
        return round(rng.uniform(50.0, 5000.0), 2)
    return round(rng.uniform(5001.0, 22000.0), 2)


def _create_accounts(rng: random.Random) -> list[Account]:
    """Create 300 accounts (~85% individual, ~15% merchant)."""
    first_names = [
        "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan",
        "Krishna", "Ishaan", "Ananya", "Diya", "Myra", "Aadhya", "Pari", "Saanvi",
        "Ira", "Kavya", "Rohan", "Neha", "Priya", "Karan", "Sneha", "Vikram",
    ]
    last_names = [
        "Sharma", "Verma", "Patel", "Reddy", "Nair", "Iyer", "Gupta", "Mehta",
        "Joshi", "Kulkarni", "Singh", "Rao", "Das", "Bose", "Malhotra", "Kapoor",
    ]
    merchant_prefixes = [
        "FreshMart", "QuickKirana", "UrbanChai", "MetroMed", "SpiceRoute",
        "DailyNeeds", "TechHub", "GreenBasket", "CityBakes", "BookNook",
    ]

    merchant_count = round(TOTAL_ACCOUNTS * MERCHANT_RATIO)
    individual_count = TOTAL_ACCOUNTS - merchant_count
    types = ["individual"] * individual_count + ["merchant"] * merchant_count
    rng.shuffle(types)

    accounts: list[Account] = []
    for idx in range(1, TOTAL_ACCOUNTS + 1):
        acc_id = f"ACC{idx:04d}"
        acc_type = types[idx - 1]
        if acc_type == "merchant":
            name = f"{rng.choice(merchant_prefixes)} #{idx}"
        else:
            name = f"{rng.choice(first_names)} {rng.choice(last_names)}"

        # Most accounts are established (10-120 days old); a small slice are < 7 days old.
        if rng.random() < 0.06:
            age_days = rng.uniform(1.0, 6.5)
        else:
            age_days = rng.uniform(10.0, 120.0)
        created_at = REFERENCE_END_TIME - timedelta(days=age_days)

        accounts.append(
            Account(
                id=acc_id,
                name=name,
                created_at=created_at.replace(microsecond=0),
                account_type=acc_type,
                is_mule=False,
            )
        )
    return accounts


def _generate_normal_transactions(
    rng: random.Random,
    accounts: list[Account],
    reserved_ids: set[str],
) -> list[Transaction]:
    """Generate ~6,000 realistic background UPI transactions over 30 days."""
    individuals = [a for a in accounts if a.account_type == "individual" and a.id not in reserved_ids]
    merchants = [a for a in accounts if a.account_type == "merchant" and a.id not in reserved_ids]
    pool = individuals + merchants

    # Merchants send far less often than they receive.
    sender_weights = [4.0 if a.account_type == "individual" else 0.5 for a in pool]
    receiver_weights = [1.0 if a.account_type == "individual" else 5.0 for a in pool]

    txs: list[Transaction] = []
    for _ in range(NORMAL_TRANSACTIONS_COUNT):
        sender = rng.choices(pool, weights=sender_weights, k=1)[0]
        receiver = rng.choices(pool, weights=receiver_weights, k=1)[0]
        while receiver.id == sender.id:
            receiver = rng.choices(pool, weights=receiver_weights, k=1)[0]

        earliest_valid = max(
            REFERENCE_END_TIME - timedelta(days=HISTORY_DAYS),
            sender.created_at + timedelta(minutes=10),
            receiver.created_at + timedelta(minutes=10),
        )
        if earliest_valid >= REFERENCE_END_TIME:
            earliest_valid = REFERENCE_END_TIME - timedelta(hours=1)

        span_seconds = max(60, int((REFERENCE_END_TIME - earliest_valid).total_seconds()))
        ts = earliest_valid + timedelta(seconds=rng.randint(0, span_seconds))

        txs.append(
            Transaction(
                sender_id=sender.id,
                receiver_id=receiver.id,
                amount=_pick_normal_amount(rng),
                timestamp=ts.replace(microsecond=0),
                status="completed",
            )
        )
    return txs


def _inject_patterns(
    rng: random.Random,
    accounts_by_id: dict[str, Account],
) -> tuple[list[Transaction], CaseTracker]:
    """Inject easy/hard mule fraud patterns and easy/hard legitimate look-alikes."""
    individuals = [a for a in accounts_by_id.values() if a.account_type == "individual"]
    merchants = [a for a in accounts_by_id.values() if a.account_type == "merchant"]

    ind_iter = iter(individuals)
    merch_iter = iter(merchants)

    def next_ind(age_days: float | None = None, name_suffix: str | None = None) -> Account:
        acc = next(ind_iter)
        if age_days is not None:
            acc.created_at = (REFERENCE_END_TIME - timedelta(days=age_days)).replace(microsecond=0)
        if name_suffix:
            acc.name = f"{acc.name} ({name_suffix})"
        return acc

    def next_merch(age_days: float | None = None, name_suffix: str | None = None) -> Account:
        acc = next(merch_iter)
        if age_days is not None:
            acc.created_at = (REFERENCE_END_TIME - timedelta(days=age_days)).replace(microsecond=0)
        if name_suffix:
            acc.name = f"{acc.name} ({name_suffix})"
        return acc

    injected: list[Transaction] = []
    easy_mules: list[str] = []
    hard_mules: list[str] = []
    easy_lookalikes: list[str] = []
    hard_legit_unusual: list[str] = []

    def add_tx(sender: Account, receiver: Account, amount: float, ts: datetime) -> None:
        injected.append(
            Transaction(
                sender_id=sender.id,
                receiver_id=receiver.id,
                amount=round(amount, 2),
                timestamp=ts.replace(microsecond=0),
                status="completed",
            )
        )

    # -------------------------------------------------------------------------
    # EASY FRAUD PATTERNS (5 instances)
    # -------------------------------------------------------------------------
    # 1. Fan-in / Fan-out Ring #1 (6 victims -> hub mule -> 2 downstream mules)
    ring1_start = REFERENCE_END_TIME - timedelta(days=2, hours=5)
    ring1_hub = next_ind(age_days=3.0)
    ring1_hub.is_mule = True
    ring1_sinks = [next_ind(age_days=4.0), next_ind(age_days=4.0)]
    for s in ring1_sinks:
        s.is_mule = True
    easy_mules.extend([ring1_hub.id, *(s.id for s in ring1_sinks)])

    total_ring1 = 0.0
    for i in range(6):
        victim = next_ind(age_days=45.0)
        amt = rng.uniform(1200.0, 2200.0)
        total_ring1 += amt
        add_tx(victim, ring1_hub, amt, ring1_start + timedelta(minutes=i * 1.2))
    fwd1 = total_ring1 * 0.94
    add_tx(ring1_hub, ring1_sinks[0], fwd1 * 0.55, ring1_start + timedelta(minutes=8))
    add_tx(ring1_hub, ring1_sinks[1], fwd1 * 0.45, ring1_start + timedelta(minutes=9))
    # Downstream mules forward onward quickly so the ring drains out
    ring1_exit = next_ind(age_days=20.0)
    add_tx(ring1_sinks[0], ring1_exit, fwd1 * 0.52, ring1_start + timedelta(minutes=11))
    add_tx(ring1_sinks[1], ring1_exit, fwd1 * 0.42, ring1_start + timedelta(minutes=12))

    # 2. Fan-in / Fan-out Ring #2 (7 victims -> hub mule -> downstream mule)
    ring2_start = REFERENCE_END_TIME - timedelta(days=4, hours=3)
    ring2_hub = next_ind(age_days=5.0)
    ring2_hub.is_mule = True
    ring2_sink = next_ind(age_days=5.5)
    ring2_sink.is_mule = True
    easy_mules.extend([ring2_hub.id, ring2_sink.id])

    total_ring2 = 0.0
    for i in range(7):
        victim = next_ind(age_days=60.0)
        amt = rng.uniform(900.0, 1800.0)
        total_ring2 += amt
        add_tx(victim, ring2_hub, amt, ring2_start + timedelta(minutes=i * 1.0))
    fwd2 = total_ring2 * 0.95
    add_tx(ring2_hub, ring2_sink, fwd2, ring2_start + timedelta(minutes=8))
    ring2_exit = next_ind(age_days=30.0)
    add_tx(ring2_sink, ring2_exit, fwd2 * 0.95, ring2_start + timedelta(minutes=11))

    # 3. Rapid Pass-through Chain #1 (4 mules, ~95% forwarded within 3 min each)
    chain1_start = REFERENCE_END_TIME - timedelta(days=1, hours=8)
    chain1_source = next_ind(age_days=50.0)
    chain1_mules = [next_ind(age_days=2.5) for _ in range(4)]
    for m in chain1_mules:
        m.is_mule = True
        easy_mules.append(m.id)
    chain1_exit = next_ind(age_days=40.0)
    amt = 24000.0
    t = chain1_start
    add_tx(chain1_source, chain1_mules[0], amt, t)
    for idx in range(len(chain1_mules) - 1):
        amt *= 0.95
        t += timedelta(minutes=3)
        add_tx(chain1_mules[idx], chain1_mules[idx + 1], amt, t)
    amt *= 0.95
    t += timedelta(minutes=3)
    add_tx(chain1_mules[-1], chain1_exit, amt, t)

    # 4. Rapid Pass-through Chain #2 (3 mules, ~96% forwarded within 2.5 min each)
    chain2_start = REFERENCE_END_TIME - timedelta(days=3, hours=10)
    chain2_source = next_ind(age_days=70.0)
    chain2_mules = [next_ind(age_days=15.0) for _ in range(3)]
    for m in chain2_mules:
        m.is_mule = True
        easy_mules.append(m.id)
    chain2_exit = next_ind(age_days=35.0)
    amt = 14000.0
    t = chain2_start
    add_tx(chain2_source, chain2_mules[0], amt, t)
    for idx in range(len(chain2_mules) - 1):
        amt *= 0.96
        t += timedelta(minutes=2, seconds=30)
        add_tx(chain2_mules[idx], chain2_mules[idx + 1], amt, t)
    amt *= 0.96
    t += timedelta(minutes=2, seconds=30)
    add_tx(chain2_mules[-1], chain2_exit, amt, t)

    # 5. Circular Flow #1 (4 accounts passing money around in a loop within ~12 min)
    circ_start = REFERENCE_END_TIME - timedelta(days=5, hours=6)
    circ_mules = [next_ind(age_days=20.0) for _ in range(4)]
    for m in circ_mules:
        m.is_mule = True
        easy_mules.append(m.id)
    circ_amt = 18000.0
    for idx in range(4):
        sender = circ_mules[idx]
        receiver = circ_mules[(idx + 1) % 4]
        add_tx(sender, receiver, circ_amt * (0.97 ** idx), circ_start + timedelta(minutes=idx * 3))

    # -------------------------------------------------------------------------
    # HARD FRAUD PATTERNS (3 evasive mule instances)
    # -------------------------------------------------------------------------
    # Hard Mule 1: Keeps 25% cut (forwards only 75%), holds 14 minutes
    hm1_start = REFERENCE_END_TIME - timedelta(days=6, hours=4)
    hm1 = next_ind(age_days=25.0)
    hm1.is_mule = True
    hard_mules.append(hm1.id)
    hm1_exit = next_ind(age_days=40.0)
    hm1_total = 0.0
    for i in range(5):
        v = next_ind(age_days=50.0)
        a = 1500.0
        hm1_total += a
        add_tx(v, hm1, a, hm1_start + timedelta(minutes=i * 8))
    add_tx(hm1, hm1_exit, hm1_total * 0.75, hm1_start + timedelta(minutes=46))

    # Hard Mule 2: Holds funds 18 minutes before forwarding 95%
    hm2_start = REFERENCE_END_TIME - timedelta(days=7, hours=2)
    hm2 = next_ind(age_days=18.0)
    hm2.is_mule = True
    hard_mules.append(hm2.id)
    hm2_src = next_ind(age_days=45.0)
    hm2_exit = next_ind(age_days=45.0)
    add_tx(hm2_src, hm2, 16000.0, hm2_start)
    add_tx(hm2, hm2_exit, 15200.0, hm2_start + timedelta(minutes=18))

    # Hard Mule 3: Splits funds slowly across 4 accounts over 30-50 minutes
    hm3_start = REFERENCE_END_TIME - timedelta(days=8, hours=7)
    hm3 = next_ind(age_days=22.0)
    hm3.is_mule = True
    hard_mules.append(hm3.id)
    hm3_src = next_ind(age_days=60.0)
    add_tx(hm3_src, hm3, 12000.0, hm3_start)
    for idx in range(4):
        sink = next_ind(age_days=30.0)
        add_tx(hm3, sink, 2500.0, hm3_start + timedelta(minutes=16 + idx * 12))

    # -------------------------------------------------------------------------
    # EASY LEGITIMATE LOOK-ALIKES (2 accounts, expected NOT flagged)
    # -------------------------------------------------------------------------
    # 1. Busy established merchant receiving from 8 distinct customers in 40 min
    busy_merch = next_merch(age_days=60.0, name_suffix="Busy Merchant")
    easy_lookalikes.append(busy_merch.id)
    bm_start = REFERENCE_END_TIME - timedelta(days=3, hours=2)
    for i in range(8):
        cust = next_ind(age_days=45.0)
        add_tx(cust, busy_merch, rng.uniform(180.0, 950.0), bm_start + timedelta(minutes=i * 5))
    supplier = next_merch(age_days=90.0)
    add_tx(busy_merch, supplier, 2200.0, bm_start + timedelta(hours=6))

    # 2. Family collection account (receiving from 6 relatives in 45 min, holding 2 days)
    family_acc = next_ind(age_days=75.0, name_suffix="Family Pool")
    easy_lookalikes.append(family_acc.id)
    fam_start = REFERENCE_END_TIME - timedelta(days=5, hours=1)
    for i in range(6):
        rel = next_ind(age_days=80.0)
        add_tx(rel, family_acc, 1500.0, fam_start + timedelta(minutes=i * 7))
    caterer = next_merch(age_days=50.0)
    add_tx(family_acc, caterer, 8500.0, fam_start + timedelta(days=2))

    # -------------------------------------------------------------------------
    # HARD LEGITIMATE-BUT-UNUSUAL ACCOUNTS (3 edge cases that may trigger FPs)
    # -------------------------------------------------------------------------
    # 1. New seasonal pop-up merchant (<7 days old) settling supplier quickly
    seasonal_merch = next_merch(age_days=3.0, name_suffix="Seasonal Pop-up")
    hard_legit_unusual.append(seasonal_merch.id)
    sm_start = REFERENCE_END_TIME - timedelta(days=1, hours=3)
    sm_total = 0.0
    for i in range(6):
        cust = next_ind(age_days=35.0)
        amt = 3800.0
        sm_total += amt
        add_tx(cust, seasonal_merch, amt, sm_start + timedelta(minutes=i * 1.2))
    wholesale = next_merch(age_days=100.0)
    add_tx(seasonal_merch, wholesale, sm_total * 0.92, sm_start + timedelta(minutes=8))

    # 2. Landlord receiving rent from 6 tenants in 8 min & immediately paying mortgage
    landlord = next_ind(age_days=90.0, name_suffix="Landlord")
    hard_legit_unusual.append(landlord.id)
    ll_start = REFERENCE_END_TIME - timedelta(days=2, hours=1)
    ll_total = 0.0
    for i in range(6):
        tenant = next_ind(age_days=60.0)
        amt = 7500.0
        ll_total += amt
        add_tx(tenant, landlord, amt, ll_start + timedelta(minutes=i * 1.1))
    housing_fin = next_merch(age_days=120.0)
    add_tx(landlord, housing_fin, ll_total * 0.95, ll_start + timedelta(minutes=8))

    # 3. New trip organizer collecting from 5 friends and paying booking right away
    trip_org = next_ind(age_days=4.0, name_suffix="Trip Organizer")
    hard_legit_unusual.append(trip_org.id)
    to_start = REFERENCE_END_TIME - timedelta(days=1, hours=6)
    for i in range(5):
        friend = next_ind(age_days=40.0)
        add_tx(friend, trip_org, 4500.0, to_start + timedelta(minutes=i * 1.0))
    travel_co = next_merch(age_days=110.0)
    add_tx(trip_org, travel_co, 21500.0, to_start + timedelta(minutes=7))

    tracker = CaseTracker(
        easy_mules=easy_mules,
        hard_mules=hard_mules,
        easy_lookalikes=easy_lookalikes,
        hard_legit_unusual=hard_legit_unusual,
    )
    return injected, tracker


def seed_database(db: Session | None = None) -> CaseTracker:
    """Clear existing rows, seed synthetic accounts/transactions, and run detection."""
    init_db()
    own_session = db is None
    session = db if db is not None else SessionLocal()

    try:
        # Clear existing data in dependency order
        session.query(DetectionResult).delete()
        session.query(Transaction).delete()
        session.query(Account).delete()
        session.commit()

        rng = random.Random(RANDOM_SEED)
        accounts = _create_accounts(rng)
        accounts_by_id = {acc.id: acc for acc in accounts}

        injected_txs, tracker = _inject_patterns(rng, accounts_by_id)
        reserved_ids = set(
            tracker.easy_mules
            + tracker.hard_mules
            + tracker.easy_lookalikes
            + tracker.hard_legit_unusual
        )
        normal_txs = _generate_normal_transactions(rng, accounts, reserved_ids)

        session.add_all(accounts)
        session.flush()
        session.add_all(normal_txs + injected_txs)
        session.commit()

        evaluated, flagged, ref_time = run_detection_for_accounts(session)
        _print_summary(session, tracker, evaluated, flagged, ref_time)
        return tracker
    finally:
        if own_session:
            session.close()


def _print_summary(
    session: Session,
    tracker: CaseTracker,
    evaluated: int,
    flagged: int,
    ref_time: datetime,
) -> None:
    """Print dataset and detection summary statistics."""
    total_accounts = session.query(Account).count()
    total_txs = session.query(Transaction).count()
    total_mules = session.query(Account).filter(Account.is_mule.is_(True)).count()

    results_by_id = {
        r.account_id: r for r in session.query(DetectionResult).all()
    }
    accounts_by_id = {
        a.id: a for a in session.query(Account).all()
    }

    easy_mule_flagged = sum(1 for aid in tracker.easy_mules if results_by_id[aid].is_flagged)
    hard_mule_flagged = sum(1 for aid in tracker.hard_mules if results_by_id[aid].is_flagged)
    easy_lookalike_flagged = sum(1 for aid in tracker.easy_lookalikes if results_by_id[aid].is_flagged)
    hard_unusual_flagged = sum(1 for aid in tracker.hard_legit_unusual if results_by_id[aid].is_flagged)

    all_non_mule_flagged = sum(
        1 for aid, res in results_by_id.items() if res.is_flagged and not accounts_by_id[aid].is_mule
    )
    all_mule_flagged = sum(
        1 for aid, res in results_by_id.items() if res.is_flagged and accounts_by_id[aid].is_mule
    )

    print("=== MuleShield Synthetic Data Seed Summary ===")
    print(f"Reference time          : {ref_time.isoformat()}")
    print(f"Accounts created        : {total_accounts}")
    print(f"Transactions created    : {total_txs}")
    print(f"Ground-truth mules      : {total_mules} (easy={len(tracker.easy_mules)}, hard={len(tracker.hard_mules)})")
    print(f"Accounts evaluated      : {evaluated}")
    print(f"Total flagged (>=60)    : {flagged}")
    print(f"True positives (mules)  : {all_mule_flagged}/{total_mules}")
    print(f"  - Easy mules flagged  : {easy_mule_flagged}/{len(tracker.easy_mules)}")
    print(f"  - Hard mules flagged  : {hard_mule_flagged}/{len(tracker.hard_mules)}")
    print(f"False positives (legit) : {all_non_mule_flagged}/{total_accounts - total_mules}")
    print(f"  - Easy look-alikes FP : {easy_lookalike_flagged}/{len(tracker.easy_lookalikes)}")
    print(f"  - Hard unusual FP     : {hard_unusual_flagged}/{len(tracker.hard_legit_unusual)}")


if __name__ == "__main__":
    seed_database()
