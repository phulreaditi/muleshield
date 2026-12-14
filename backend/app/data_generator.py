"""Synthetic UPI-style dataset generator for MuleShield (Level 1 small + Level 2 large)."""

import argparse
import random
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy.orm import Session

from app.database import SessionLocal, init_db
from app.models import Account, DetectionResult, Transaction
from app.services.detection import run_detection_for_accounts

RANDOM_SEED = 42
REFERENCE_END_TIME = datetime(2026, 12, 7, 12, 0, 0)

# Level 1 (small) constants - preserved for reproducibility
TOTAL_ACCOUNTS = 300
MERCHANT_RATIO = 0.15
NORMAL_TRANSACTIONS_COUNT = 6000
HISTORY_DAYS = 30

# Level 2 (large) constants
LARGE_TOTAL_ACCOUNTS = 3000
LARGE_NORMAL_TRANSACTIONS_COUNT = 60000
LARGE_HISTORY_DAYS = 60
LARGE_EASY_INSTANCES = 72
LARGE_HARD_INSTANCES = 33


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


# =============================================================================
# Level 1 Small Dataset Generator (seed-42 reproducible)
# =============================================================================
def _create_accounts(rng: random.Random) -> list[Account]:
    """Create 300 accounts (~85% individual, ~15% merchant) for small mode."""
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
                ring_id=None,
                eval_cohort="ordinary",
            )
        )
    return accounts


def _generate_normal_transactions(
    rng: random.Random,
    accounts: list[Account],
    reserved_ids: set[str],
) -> list[Transaction]:
    """Generate ~6,000 realistic background UPI transactions over 30 days (small mode)."""
    individuals = [a for a in accounts if a.account_type == "individual" and a.id not in reserved_ids]
    merchants = [a for a in accounts if a.account_type == "merchant" and a.id not in reserved_ids]
    pool = individuals + merchants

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
    """Inject easy/hard mule fraud patterns and easy/hard legitimate look-alikes (small mode)."""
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

    # EASY FRAUD PATTERNS (5 instances)
    ring1_start = REFERENCE_END_TIME - timedelta(days=2, hours=5)
    ring1_hub = next_ind(age_days=3.0)
    ring1_hub.is_mule = True
    ring1_hub.ring_id = "ring_small_1"
    ring1_hub.eval_cohort = "easy_mule"
    ring1_sinks = [next_ind(age_days=4.0), next_ind(age_days=4.0)]
    for s in ring1_sinks:
        s.is_mule = True
        s.ring_id = "ring_small_1"
        s.eval_cohort = "easy_mule"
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
    ring1_exit = next_ind(age_days=20.0)
    add_tx(ring1_sinks[0], ring1_exit, fwd1 * 0.52, ring1_start + timedelta(minutes=11))
    add_tx(ring1_sinks[1], ring1_exit, fwd1 * 0.42, ring1_start + timedelta(minutes=12))

    ring2_start = REFERENCE_END_TIME - timedelta(days=4, hours=3)
    ring2_hub = next_ind(age_days=5.0)
    ring2_hub.is_mule = True
    ring2_hub.ring_id = "ring_small_2"
    ring2_hub.eval_cohort = "easy_mule"
    ring2_sink = next_ind(age_days=5.5)
    ring2_sink.is_mule = True
    ring2_sink.ring_id = "ring_small_2"
    ring2_sink.eval_cohort = "easy_mule"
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

    chain1_start = REFERENCE_END_TIME - timedelta(days=1, hours=8)
    chain1_source = next_ind(age_days=50.0)
    chain1_mules = [next_ind(age_days=2.5) for _ in range(4)]
    for m in chain1_mules:
        m.is_mule = True
        m.ring_id = "ring_small_3"
        m.eval_cohort = "easy_mule"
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

    chain2_start = REFERENCE_END_TIME - timedelta(days=3, hours=10)
    chain2_source = next_ind(age_days=70.0)
    chain2_mules = [next_ind(age_days=15.0) for _ in range(3)]
    for m in chain2_mules:
        m.is_mule = True
        m.ring_id = "ring_small_4"
        m.eval_cohort = "easy_mule"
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

    circ_start = REFERENCE_END_TIME - timedelta(days=5, hours=6)
    circ_mules = [next_ind(age_days=20.0) for _ in range(4)]
    for m in circ_mules:
        m.is_mule = True
        m.ring_id = "ring_small_5"
        m.eval_cohort = "easy_mule"
        easy_mules.append(m.id)
    circ_amt = 18000.0
    for idx in range(4):
        sender = circ_mules[idx]
        receiver = circ_mules[(idx + 1) % 4]
        add_tx(sender, receiver, circ_amt * (0.97 ** idx), circ_start + timedelta(minutes=idx * 3))

    # HARD FRAUD PATTERNS (3 evasive mule instances)
    hm1_start = REFERENCE_END_TIME - timedelta(days=6, hours=4)
    hm1 = next_ind(age_days=25.0)
    hm1.is_mule = True
    hm1.ring_id = "ring_small_6"
    hm1.eval_cohort = "hard_mule"
    hard_mules.append(hm1.id)
    hm1_exit = next_ind(age_days=40.0)
    hm1_total = 0.0
    for i in range(5):
        v = next_ind(age_days=50.0)
        a = 1500.0
        hm1_total += a
        add_tx(v, hm1, a, hm1_start + timedelta(minutes=i * 8))
    add_tx(hm1, hm1_exit, hm1_total * 0.75, hm1_start + timedelta(minutes=46))

    hm2_start = REFERENCE_END_TIME - timedelta(days=7, hours=2)
    hm2 = next_ind(age_days=18.0)
    hm2.is_mule = True
    hm2.ring_id = "ring_small_7"
    hm2.eval_cohort = "hard_mule"
    hard_mules.append(hm2.id)
    hm2_src = next_ind(age_days=45.0)
    hm2_exit = next_ind(age_days=45.0)
    add_tx(hm2_src, hm2, 16000.0, hm2_start)
    add_tx(hm2, hm2_exit, 15200.0, hm2_start + timedelta(minutes=18))

    hm3_start = REFERENCE_END_TIME - timedelta(days=8, hours=7)
    hm3 = next_ind(age_days=22.0)
    hm3.is_mule = True
    hm3.ring_id = "ring_small_8"
    hm3.eval_cohort = "hard_mule"
    hard_mules.append(hm3.id)
    hm3_src = next_ind(age_days=60.0)
    add_tx(hm3_src, hm3, 12000.0, hm3_start)
    for idx in range(4):
        sink = next_ind(age_days=30.0)
        add_tx(hm3, sink, 2500.0, hm3_start + timedelta(minutes=16 + idx * 12))

    # EASY LEGITIMATE LOOK-ALIKES
    busy_merch = next_merch(age_days=60.0, name_suffix="Busy Merchant")
    busy_merch.eval_cohort = "lookalike"
    easy_lookalikes.append(busy_merch.id)
    bm_start = REFERENCE_END_TIME - timedelta(days=3, hours=2)
    for i in range(8):
        cust = next_ind(age_days=45.0)
        add_tx(cust, busy_merch, rng.uniform(180.0, 950.0), bm_start + timedelta(minutes=i * 5))
    supplier = next_merch(age_days=90.0)
    add_tx(busy_merch, supplier, 2200.0, bm_start + timedelta(hours=6))

    family_acc = next_ind(age_days=75.0, name_suffix="Family Pool")
    family_acc.eval_cohort = "lookalike"
    easy_lookalikes.append(family_acc.id)
    fam_start = REFERENCE_END_TIME - timedelta(days=5, hours=1)
    for i in range(6):
        rel = next_ind(age_days=80.0)
        add_tx(rel, family_acc, 1500.0, fam_start + timedelta(minutes=i * 7))
    caterer = next_merch(age_days=50.0)
    add_tx(family_acc, caterer, 8500.0, fam_start + timedelta(days=2))

    # HARD LEGITIMATE-BUT-UNUSUAL ACCOUNTS
    seasonal_merch = next_merch(age_days=3.0, name_suffix="Seasonal Pop-up")
    seasonal_merch.eval_cohort = "lookalike"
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

    landlord = next_ind(age_days=90.0, name_suffix="Landlord")
    landlord.eval_cohort = "lookalike"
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

    trip_org = next_ind(age_days=4.0, name_suffix="Trip Organizer")
    trip_org.eval_cohort = "lookalike"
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


# =============================================================================
# Level 2 Large Dataset Generator (~3,000 accounts, ~60,000 background txs, 60d)
# =============================================================================
def _create_large_accounts(rng: random.Random) -> list[Account]:
    """Create 3,000 accounts (~85% individual, ~15% merchant) with broad age overlap."""
    first_names = [
        "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan",
        "Krishna", "Ishaan", "Ananya", "Diya", "Myra", "Aadhya", "Pari", "Saanvi",
        "Ira", "Kavya", "Rohan", "Neha", "Priya", "Karan", "Sneha", "Vikram",
        "Nikhil", "Pooja", "Siddharth", "Tanvi", "Varun", "Meera", "Rahul", "Divya",
    ]
    last_names = [
        "Sharma", "Verma", "Patel", "Reddy", "Nair", "Iyer", "Gupta", "Mehta",
        "Joshi", "Kulkarni", "Singh", "Rao", "Das", "Bose", "Malhotra", "Kapoor",
        "Chauhan", "Bhat", "Saxena", "Menon", "Mishra", "Pandey", "Desai", "Agarwal",
    ]
    merchant_prefixes = [
        "FreshMart", "QuickKirana", "UrbanChai", "MetroMed", "SpiceRoute",
        "DailyNeeds", "TechHub", "GreenBasket", "CityBakes", "BookNook",
        "SmartRetail", "LocalBazaar", "PrimeCare", "PeakElectro", "DailyBrew",
    ]

    t_start = REFERENCE_END_TIME - timedelta(days=LARGE_HISTORY_DAYS)
    merchant_count = round(LARGE_TOTAL_ACCOUNTS * MERCHANT_RATIO)
    individual_count = LARGE_TOTAL_ACCOUNTS - merchant_count
    types = ["individual"] * individual_count + ["merchant"] * merchant_count
    rng.shuffle(types)

    accounts: list[Account] = []
    for idx in range(1, LARGE_TOTAL_ACCOUNTS + 1):
        acc_id = f"ACC{idx:04d}"
        acc_type = types[idx - 1]
        if acc_type == "merchant":
            name = f"{rng.choice(merchant_prefixes)} #{idx}"
        else:
            name = f"{rng.choice(first_names)} {rng.choice(last_names)}"

        # ~92% created before the 60-day window; ~8% created throughout the 60-day window
        # so both young (<7d) and established accounts exist across all time periods
        # without diluting early-period transaction rates.
        if rng.random() < 0.92:
            created_at = t_start - timedelta(days=rng.uniform(5.0, 120.0))
        else:
            created_at = t_start + timedelta(days=rng.uniform(-4.0, LARGE_HISTORY_DAYS - 3.0))

        accounts.append(
            Account(
                id=acc_id,
                name=name,
                created_at=created_at.replace(microsecond=0),
                account_type=acc_type,
                is_mule=False,
                ring_id=None,
                eval_cohort="ordinary",
            )
        )
    return accounts


def _inject_large_patterns(
    rng: random.Random,
    accounts: list[Account],
) -> tuple[list[Transaction], CaseTracker]:
    """Inject 105 varied mule rings (70% easy, 30% hard) and ~150 look-alikes over 60 days."""
    t_start = REFERENCE_END_TIME - timedelta(days=LARGE_HISTORY_DAYS)

    # Shuffle account pools so special roles don't correlate with ID order
    ind_pool = [a for a in accounts if a.account_type == "individual"]
    merch_pool = [a for a in accounts if a.account_type == "merchant"]
    rng.shuffle(ind_pool)
    rng.shuffle(merch_pool)

    used_special: set[str] = set()
    ind_cursor = 0
    merch_cursor = 0

    def take_ind() -> Account:
        nonlocal ind_cursor
        while ind_cursor < len(ind_pool):
            acc = ind_pool[ind_cursor]
            ind_cursor += 1
            if acc.id not in used_special:
                used_special.add(acc.id)
                return acc
        raise RuntimeError("Ran out of individual accounts for injection.")

    def take_merch() -> Account:
        nonlocal merch_cursor
        while merch_cursor < len(merch_pool):
            acc = merch_pool[merch_cursor]
            merch_cursor += 1
            if acc.id not in used_special:
                used_special.add(acc.id)
                return acc
        raise RuntimeError("Ran out of merchant accounts for injection.")

    def take_mule_account(allow_merchant_prob: float = 0.08) -> Account:
        # Allow a small realistic fraction of compromised merchant accounts among mules
        # so account_type is not a trivial shortcut.
        if rng.random() < allow_merchant_prob and merch_cursor < len(merch_pool) - 100:
            return take_merch()
        return take_ind()

    # Reserve a large pool of ordinary counterparty accounts (never flagged as special)
    ordinary_inds = [a for a in ind_pool if a.id not in used_special]
    ordinary_merchs = [a for a in merch_pool if a.id not in used_special]

    def pick_counterparty(before_ts: datetime, prefer_merchant: bool = False) -> Account:
        # Pick an existing ordinary account (not part of any mule ring or look-alike)
        candidates = ordinary_merchs if prefer_merchant else ordinary_inds
        for _ in range(30):
            cand = rng.choice(candidates)
            if cand.id not in used_special and cand.created_at + timedelta(minutes=15) <= before_ts:
                return cand
        # Fallback: pick any ordinary account and shift its creation earlier if needed
        cand = rng.choice(candidates)
        while cand.id in used_special:
            cand = rng.choice(candidates)
        if cand.created_at + timedelta(minutes=15) > before_ts:
            cand.created_at = (before_ts - timedelta(days=rng.uniform(10.0, 60.0))).replace(microsecond=0)
        return cand

    def ensure_created_before(acc: Account, ts: datetime, young_prob: float = 0.20) -> None:
        """Ensure account exists before ts, with age distribution overlapping ordinary accounts."""
        if rng.random() < young_prob:
            age_days = rng.uniform(1.5, 6.5)
            acc.created_at = (ts - timedelta(days=age_days)).replace(microsecond=0)
        elif acc.created_at + timedelta(hours=1) > ts:
            age_days = rng.uniform(10.0, 100.0)
            acc.created_at = (ts - timedelta(days=age_days)).replace(microsecond=0)

    injected: list[Transaction] = []
    easy_mules: list[str] = []
    hard_mules: list[str] = []
    easy_lookalikes: list[str] = []
    hard_legit_unusual: list[str] = []

    def add_tx(sender: Account, receiver: Account, amount: float, ts: datetime) -> None:
        if sender.id == receiver.id:
            return
        clamped_ts = min(ts, REFERENCE_END_TIME - timedelta(minutes=1)).replace(microsecond=0)
        injected.append(
            Transaction(
                sender_id=sender.id,
                receiver_id=receiver.id,
                amount=round(max(10.0, amount), 2),
                timestamp=clamped_ts,
                status="completed",
            )
        )

    # -------------------------------------------------------------------------
    # Build 105 fraud instance specs (72 easy, 33 hard -> ~31% hard) spread across 60d
    # -------------------------------------------------------------------------
    specs: list[tuple[bool, str]] = []
    easy_topologies = ["hub_split", "chain", "circular", "hub_split"]
    hard_topologies = ["hard_cut_delay", "hard_slow_split", "hard_low_fan_chain"]
    for i in range(LARGE_EASY_INSTANCES):
        specs.append((False, easy_topologies[i % len(easy_topologies)]))
    for i in range(LARGE_HARD_INSTANCES):
        specs.append((True, hard_topologies[i % len(hard_topologies)]))
    rng.shuffle(specs)

    total_instances = len(specs)
    # Keep starts inside [T_start + 3h, T_end - 3h] and away from exact 12-day split boundaries
    # by a tiny buffer (90 min) so rings don't straddle split cutoffs awkwardly.
    usable_seconds = int((LARGE_HISTORY_DAYS * 86400) - 6 * 3600)
    slot_width = usable_seconds / total_instances

    for idx, (is_hard, topo) in enumerate(specs, start=1):
        ring_id = f"ring_{idx:03d}"
        offset_sec = int((idx - 1) * slot_width + rng.uniform(0.15, 0.85) * slot_width)
        ring_start = t_start + timedelta(hours=3, seconds=offset_sec)

        # Nudge away from exact 20-day split boundaries (20, 40) by 2.5 hours if close
        rel_hours = (ring_start - t_start).total_seconds() / 3600.0
        for boundary_day in (20, 40):
            boundary_hr = boundary_day * 24.0
            if abs(rel_hours - boundary_hr) < 2.5:
                ring_start = t_start + timedelta(hours=boundary_hr + (2.8 if rel_hours >= boundary_hr else -3.0))

        cohort_label = "hard_mule" if is_hard else "easy_mule"

        if not is_hard and topo == "hub_split":
            # Hub + 1..3 downstream sink mules
            n_sinks = rng.randint(1, 3)
            hub = take_mule_account()
            sinks = [take_mule_account() for _ in range(n_sinks)]
            ring_members = [hub, *sinks]
            for m in ring_members:
                ensure_created_before(m, ring_start, young_prob=0.22)
                m.is_mule = True
                m.ring_id = ring_id
                m.eval_cohort = cohort_label
                easy_mules.append(m.id)

            n_victims = rng.randint(5, 10)
            in_span_min = rng.uniform(4.0, 14.0)
            total_in = 0.0
            last_in_ts = ring_start
            for v_i in range(n_victims):
                victim = pick_counterparty(ring_start)
                amt = rng.uniform(900.0, 4500.0)
                total_in += amt
                ts_in = ring_start + timedelta(minutes=(v_i / max(1, n_victims)) * in_span_min)
                last_in_ts = ts_in
                add_tx(victim, hub, amt, ts_in)

            fwd_frac = rng.uniform(0.91, 0.98)
            hold_min = rng.uniform(1.0, 4.2)
            fwd_total = total_in * fwd_frac
            weights = [rng.uniform(0.5, 1.5) for _ in sinks]
            w_sum = sum(weights)
            for s_idx, sink in enumerate(sinks):
                share = fwd_total * (weights[s_idx] / w_sum)
                ts_hub_out = last_in_ts + timedelta(minutes=hold_min + s_idx * 0.4)
                add_tx(hub, sink, share, ts_hub_out)
                exit_acc = pick_counterparty(ts_hub_out)
                sink_hold = rng.uniform(1.0, 4.0)
                add_tx(sink, exit_acc, share * rng.uniform(0.91, 0.98), ts_hub_out + timedelta(minutes=sink_hold))

        elif not is_hard and topo == "chain":
            chain_len = rng.randint(2, 5)
            chain_mules = [take_mule_account() for _ in range(chain_len)]
            for m in chain_mules:
                ensure_created_before(m, ring_start, young_prob=0.25)
                m.is_mule = True
                m.ring_id = ring_id
                m.eval_cohort = cohort_label
                easy_mules.append(m.id)

            n_victims = rng.randint(4, 8)
            cur_ts = ring_start
            amt = 0.0
            for v_i in range(n_victims):
                victim = pick_counterparty(ring_start)
                v_amt = rng.uniform(1200.0, 5500.0)
                amt += v_amt
                cur_ts = ring_start + timedelta(minutes=v_i * rng.uniform(0.6, 1.5))
                add_tx(victim, chain_mules[0], v_amt, cur_ts)

            for hop in range(chain_len - 1):
                amt *= rng.uniform(0.91, 0.98)
                cur_ts += timedelta(minutes=rng.uniform(1.0, 4.0))
                add_tx(chain_mules[hop], chain_mules[hop + 1], amt, cur_ts)
            amt *= rng.uniform(0.91, 0.98)
            cur_ts += timedelta(minutes=rng.uniform(1.0, 4.0))
            exit_acc = pick_counterparty(cur_ts)
            add_tx(chain_mules[-1], exit_acc, amt, cur_ts)

        elif not is_hard and topo == "circular":
            loop_len = rng.randint(3, 4)
            loop_mules = [take_mule_account() for _ in range(loop_len)]
            for m in loop_mules:
                ensure_created_before(m, ring_start, young_prob=0.15)
                m.is_mule = True
                m.ring_id = ring_id
                m.eval_cohort = cohort_label
                easy_mules.append(m.id)

            # Seed capital from a victim so loop_mules[0] isn't the sole origin
            src = pick_counterparty(ring_start)
            amt = rng.uniform(8000.0, 26000.0)
            add_tx(src, loop_mules[0], amt, ring_start)
            cur_ts = ring_start
            for hop in range(loop_len):
                amt *= rng.uniform(0.92, 0.98)
                cur_ts += timedelta(minutes=rng.uniform(1.5, 6.0))
                add_tx(loop_mules[hop], loop_mules[(hop + 1) % loop_len], amt, cur_ts)

        elif topo == "hard_cut_delay":
            # 1-2 hard mules: keep larger cut (fwd 65-85%), hold 10-24 min, space inflows > 60m
            n_mules = rng.randint(1, 2)
            ring_mules = [take_mule_account() for _ in range(n_mules)]
            for m in ring_mules:
                ensure_created_before(m, ring_start, young_prob=0.05)
                m.is_mule = True
                m.ring_id = ring_id
                m.eval_cohort = cohort_label
                hard_mules.append(m.id)

            n_victims = rng.randint(3, 6)
            total_in = 0.0
            last_in = ring_start
            for v_i in range(n_victims):
                victim = pick_counterparty(ring_start)
                v_amt = rng.uniform(1200.0, 4200.0)
                total_in += v_amt
                # Spaced 18-30 min apart so fan-in 1h window stays < 5 distinct senders
                last_in = ring_start + timedelta(minutes=v_i * rng.uniform(18.0, 28.0))
                add_tx(victim, ring_mules[0], v_amt, last_in)

            fwd_frac = rng.uniform(0.65, 0.85)
            hold_min = rng.uniform(11.0, 24.0)
            cur_ts = last_in + timedelta(minutes=hold_min)
            amt = total_in * fwd_frac
            if n_mules == 2:
                add_tx(ring_mules[0], ring_mules[1], amt, cur_ts)
                cur_ts += timedelta(minutes=rng.uniform(11.0, 22.0))
                exit_acc = pick_counterparty(cur_ts)
                add_tx(ring_mules[1], exit_acc, amt * rng.uniform(0.70, 0.85), cur_ts)
            else:
                exit_acc = pick_counterparty(cur_ts)
                add_tx(ring_mules[0], exit_acc, amt, cur_ts)

        elif topo == "hard_slow_split":
            # Hub receives from 3-4 victims, waits 10-22 min, splits to 2-3 downstream accounts
            # (some sinks are mules, holding 12-25 min and forwarding 68-86%)
            n_sinks = rng.randint(1, 2)
            hub = take_mule_account()
            sinks = [take_mule_account() for _ in range(n_sinks)]
            for m in [hub, *sinks]:
                ensure_created_before(m, ring_start, young_prob=0.05)
                m.is_mule = True
                m.ring_id = ring_id
                m.eval_cohort = cohort_label
                hard_mules.append(m.id)

            n_victims = rng.randint(3, 4)
            total_in = 0.0
            last_in = ring_start
            for v_i in range(n_victims):
                victim = pick_counterparty(ring_start)
                v_amt = rng.uniform(1500.0, 5000.0)
                total_in += v_amt
                last_in = ring_start + timedelta(minutes=v_i * rng.uniform(6.0, 14.0))
                add_tx(victim, hub, v_amt, last_in)

            fwd_total = total_in * rng.uniform(0.70, 0.86)
            n_splits = rng.randint(2, 4)
            for sp_i in range(n_splits):
                target = sinks[sp_i % n_sinks] if sp_i < n_sinks else pick_counterparty(last_in)
                ts_out = last_in + timedelta(minutes=rng.uniform(11.0, 25.0) + sp_i * 4.0)
                share = fwd_total / n_splits
                add_tx(hub, target, share, ts_out)
                if target in sinks:
                    exit_acc = pick_counterparty(ts_out)
                    add_tx(
                        target,
                        exit_acc,
                        share * rng.uniform(0.72, 0.86),
                        ts_out + timedelta(minutes=rng.uniform(12.0, 24.0)),
                    )

        else:
            # hard_low_fan_chain: chain length 2-3, 3 victims, 70-88% forward, 10-22 min hold
            chain_len = rng.randint(2, 3)
            chain_mules = [take_mule_account() for _ in range(chain_len)]
            for m in chain_mules:
                ensure_created_before(m, ring_start, young_prob=0.05)
                m.is_mule = True
                m.ring_id = ring_id
                m.eval_cohort = cohort_label
                hard_mules.append(m.id)

            n_victims = rng.randint(3, 4)
            amt = 0.0
            cur_ts = ring_start
            for v_i in range(n_victims):
                victim = pick_counterparty(ring_start)
                v_amt = rng.uniform(1400.0, 4000.0)
                amt += v_amt
                cur_ts = ring_start + timedelta(minutes=v_i * rng.uniform(8.0, 15.0))
                add_tx(victim, chain_mules[0], v_amt, cur_ts)

            for hop in range(chain_len - 1):
                amt *= rng.uniform(0.70, 0.87)
                cur_ts += timedelta(minutes=rng.uniform(10.0, 22.0))
                add_tx(chain_mules[hop], chain_mules[hop + 1], amt, cur_ts)
            amt *= rng.uniform(0.70, 0.87)
            cur_ts += timedelta(minutes=rng.uniform(10.0, 22.0))
            exit_acc = pick_counterparty(cur_ts)
            add_tx(chain_mules[-1], exit_acc, amt, cur_ts)

    # -------------------------------------------------------------------------
    # Legitimate Look-Alikes (~5% of 3,000 = 150 accounts) spread evenly over 60d
    # -------------------------------------------------------------------------
    lookalike_specs: list[tuple[str, bool]] = (
        [("Busy Merchant", False)] * 45
        + [("Landlord", True)] * 30
        + [("Seasonal Pop-up", True)] * 25
        + [("Event Organizer", True)] * 25
        + [("Family Pool", False)] * 25
    )
    rng.shuffle(lookalike_specs)
    la_slot = usable_seconds / len(lookalike_specs)

    for idx, (la_kind, is_hard_la) in enumerate(lookalike_specs):
        offset_sec = int(idx * la_slot + rng.uniform(0.15, 0.85) * la_slot)
        la_start = t_start + timedelta(hours=3, seconds=offset_sec)
        rel_hours = (la_start - t_start).total_seconds() / 3600.0
        for boundary_day in (20, 40):
            boundary_hr = boundary_day * 24.0
            if abs(rel_hours - boundary_hr) < 2.5:
                la_start = t_start + timedelta(hours=boundary_hr + (2.8 if rel_hours >= boundary_hr else -3.0))

        is_merchant_role = la_kind in ("Busy Merchant", "Seasonal Pop-up")
        acc = take_merch() if is_merchant_role else take_ind()
        acc.eval_cohort = "lookalike"
        acc.name = f"{acc.name} ({la_kind})"

        if la_kind == "Seasonal Pop-up":
            ensure_created_before(acc, la_start, young_prob=0.65)
        elif la_kind == "Event Organizer":
            ensure_created_before(acc, la_start, young_prob=0.40)
        else:
            ensure_created_before(acc, la_start, young_prob=0.05)

        if is_hard_la:
            hard_legit_unusual.append(acc.id)
        else:
            easy_lookalikes.append(acc.id)

        if la_kind == "Busy Merchant":
            n_cust = rng.randint(6, 14)
            tot = 0.0
            for c_i in range(n_cust):
                cust = pick_counterparty(la_start)
                amt = rng.uniform(150.0, 1400.0)
                tot += amt
                add_tx(cust, acc, amt, la_start + timedelta(minutes=c_i * rng.uniform(3.0, 7.0)))
            supplier = pick_counterparty(la_start, prefer_merchant=True)
            add_tx(acc, supplier, tot * rng.uniform(0.45, 0.80), la_start + timedelta(hours=rng.uniform(4.0, 20.0)))

        elif la_kind == "Family Pool":
            n_rel = rng.randint(5, 9)
            tot = 0.0
            for r_i in range(n_rel):
                rel = pick_counterparty(la_start)
                amt = rng.uniform(800.0, 2800.0)
                tot += amt
                add_tx(rel, acc, amt, la_start + timedelta(minutes=r_i * rng.uniform(4.0, 10.0)))
            vendor = pick_counterparty(la_start, prefer_merchant=True)
            add_tx(acc, vendor, tot * rng.uniform(0.75, 0.96), la_start + timedelta(hours=rng.uniform(14.0, 48.0)))

        elif la_kind == "Landlord":
            n_ten = rng.randint(4, 8)
            tot = 0.0
            last_in = la_start
            for t_i in range(n_ten):
                tenant = pick_counterparty(la_start)
                amt = rng.uniform(4000.0, 12000.0)
                tot += amt
                last_in = la_start + timedelta(minutes=t_i * rng.uniform(1.0, 5.0))
                add_tx(tenant, acc, amt, last_in)
            bank = pick_counterparty(last_in, prefer_merchant=True)
            add_tx(acc, bank, tot * rng.uniform(0.82, 0.96), last_in + timedelta(minutes=rng.uniform(4.0, 25.0)))

        elif la_kind == "Seasonal Pop-up":
            n_cust = rng.randint(5, 11)
            tot = 0.0
            last_in = la_start
            for c_i in range(n_cust):
                cust = pick_counterparty(la_start)
                amt = rng.uniform(800.0, 4200.0)
                tot += amt
                last_in = la_start + timedelta(minutes=c_i * rng.uniform(1.0, 4.0))
                add_tx(cust, acc, amt, last_in)
            wholesale = pick_counterparty(last_in, prefer_merchant=True)
            add_tx(acc, wholesale, tot * rng.uniform(0.78, 0.94), last_in + timedelta(minutes=rng.uniform(5.0, 30.0)))

        else:  # Event Organizer
            n_friends = rng.randint(4, 9)
            tot = 0.0
            last_in = la_start
            for f_i in range(n_friends):
                friend = pick_counterparty(la_start)
                amt = rng.uniform(1500.0, 5500.0)
                tot += amt
                last_in = la_start + timedelta(minutes=f_i * rng.uniform(1.0, 5.0))
                add_tx(friend, acc, amt, last_in)
            booking = pick_counterparty(last_in, prefer_merchant=True)
            add_tx(acc, booking, tot * rng.uniform(0.80, 0.96), last_in + timedelta(minutes=rng.uniform(4.0, 28.0)))

    tracker = CaseTracker(
        easy_mules=easy_mules,
        hard_mules=hard_mules,
        easy_lookalikes=easy_lookalikes,
        hard_legit_unusual=hard_legit_unusual,
    )
    return injected, tracker


def _generate_large_normal_transactions(
    rng: random.Random,
    accounts: list[Account],
) -> list[Transaction]:
    """Generate ~60,000 background transactions with stationary per-account rates over 60 days."""
    from itertools import accumulate

    t_start = REFERENCE_END_TIME - timedelta(days=LARGE_HISTORY_DAYS)
    total_seconds = LARGE_HISTORY_DAYS * 86400

    # Weight each account by role AND active lifespan in [t_start, REFERENCE_END_TIME]
    # so accounts active across the whole 60 days maintain a stationary daily rate.
    sender_weights: list[float] = []
    receiver_weights: list[float] = []
    for a in accounts:
        active_start = max(t_start, a.created_at + timedelta(minutes=10))
        active_frac = max(0.02, (REFERENCE_END_TIME - active_start).total_seconds() / total_seconds)
        s_base = 4.0 if a.account_type == "individual" else 0.5
        r_base = 1.0 if a.account_type == "individual" else 2.5
        sender_weights.append(s_base * active_frac)
        receiver_weights.append(r_base * active_frac)

    sender_cum_weights = list(accumulate(sender_weights))
    receiver_cum_weights = list(accumulate(receiver_weights))

    txs: list[Transaction] = []
    for _ in range(LARGE_NORMAL_TRANSACTIONS_COUNT):
        sender = rng.choices(accounts, cum_weights=sender_cum_weights, k=1)[0]
        s_earliest = max(t_start, sender.created_at + timedelta(minutes=10))
        if s_earliest >= REFERENCE_END_TIME:
            s_earliest = REFERENCE_END_TIME - timedelta(hours=1)
        span_sec = max(60, int((REFERENCE_END_TIME - s_earliest).total_seconds()))
        ts = s_earliest + timedelta(seconds=rng.randint(0, span_sec))
        cutoff = ts - timedelta(minutes=10)

        receiver = rng.choices(accounts, cum_weights=receiver_cum_weights, k=1)[0]
        for _attempt in range(15):
            if receiver.id != sender.id and receiver.created_at <= cutoff:
                break
            receiver = rng.choices(accounts, cum_weights=receiver_cum_weights, k=1)[0]
        if receiver.id == sender.id or receiver.created_at > cutoff:
            receiver = next(a for a in accounts if a.id != sender.id and a.created_at <= cutoff)

        # Keep receiver rate stationary across the 60 days: if receiver came online late,
        # re-draw timestamp within both accounts' active overlap or keep stationary sampling.
        r_earliest = max(t_start, receiver.created_at + timedelta(minutes=10))
        if r_earliest > s_earliest:
            overlap_start = r_earliest
            if overlap_start < REFERENCE_END_TIME:
                span2 = max(60, int((REFERENCE_END_TIME - overlap_start).total_seconds()))
                ts = overlap_start + timedelta(seconds=rng.randint(0, span2))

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


def seed_database(
    db: Session | None = None,
    scale: str = "small",
    seed: int | None = None,
) -> CaseTracker:
    """Clear existing rows, seed synthetic accounts/transactions, and run detection."""
    init_db()
    own_session = db is None
    session = db if db is not None else SessionLocal()

    effective_seed = seed if seed is not None else (RANDOM_SEED if scale == "small" else 7)

    try:
        session.query(DetectionResult).delete()
        session.query(Transaction).delete()
        session.query(Account).delete()
        session.commit()

        rng = random.Random(effective_seed)

        if scale == "small":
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
        elif scale == "large":
            accounts = _create_large_accounts(rng)
            injected_txs, tracker = _inject_large_patterns(rng, accounts)
            normal_txs = _generate_large_normal_transactions(rng, accounts)
        else:
            raise ValueError(f"Unsupported scale '{scale}'. Expected 'small' or 'large'.")

        session.add_all(accounts)
        session.flush()
        session.add_all(normal_txs + injected_txs)
        session.commit()

        evaluated, flagged, ref_time = run_detection_for_accounts(session)
        _print_summary(session, tracker, evaluated, flagged, ref_time, scale=scale, seed=effective_seed)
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
    scale: str = "small",
    seed: int = RANDOM_SEED,
) -> None:
    """Print dataset and detection summary statistics."""
    total_accounts = session.query(Account).count()
    total_txs = session.query(Transaction).count()
    total_mules = session.query(Account).filter(Account.is_mule.is_(True)).count()

    results_by_id = {r.account_id: r for r in session.query(DetectionResult).all()}
    accounts_by_id = {a.id: a for a in session.query(Account).all()}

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

    print(f"=== MuleShield Synthetic Data Seed Summary (scale={scale}, seed={seed}) ===")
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


def main() -> None:
    """CLI entry point for seeding small (Level 1) or large (Level 2) datasets."""
    parser = argparse.ArgumentParser(description="Seed synthetic MuleShield dataset.")
    parser.add_argument(
        "--scale",
        choices=["small", "large"],
        default="small",
        help="Dataset size: 'small' (Level 1, 300 accounts) or 'large' (Level 2, 3,000 accounts).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (defaults to 42 for small, 7 for large).",
    )
    args = parser.parse_args()
    seed_database(scale=args.scale, seed=args.seed)


if __name__ == "__main__":
    main()
