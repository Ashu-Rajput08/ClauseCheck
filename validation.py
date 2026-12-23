"""Call validate(operation, facts) with verified, structured facts for the current manual.
Use integer rupees, Decimal or decimal strings, date objects and explicit booleans.
Results describe limits or prerequisites only. They never authorize a transaction.
"""
import hashlib
import inspect
import json
import re
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP, localcontext
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, validate_call

from retrieval import (FINANCIAL_CLAUSES, MONEY, MONTH, MONTHS, PDF, Clause, extract,
                       extract_facts, normalize_inputs, valid_iso_date, policy_vocabulary)

# Prose conditions below were reviewed for this edition. A new edition needs review.
EDITION = "3e0a6246ca3adf3f9dad53026a5f6c1814d821d8afcc043c1b644074cfa3676d"
RULES = {}


class Check(BaseModel):
    decision: str
    details: dict
    citations: list[dict] = Field(default_factory=list)


def decimal_input(value):
    if type(value) not in (int, str, Decimal) or not re.fullmatch(r"\d+(?:\.\d{1,2})?", str(value)):
        raise ValueError("Use a nonnegative decimal with at most two decimal places")
    return Decimal(value)


Amount = Annotated[Decimal, Field(max_digits=16, decimal_places=2), BeforeValidator(decimal_input)]
Count = Annotated[int, Field(ge=0)]
Rating = Annotated[int, Field(ge=1, le=5)]
Amounts = Annotated[list[Amount], Field(min_length=1)]


def rule(clauses):
    def register(fn):
        RULES[fn.__name__] = (clauses.split(), validate_call(config=ConfigDict(strict=True))(fn))
        return fn
    return register


@lru_cache(maxsize=1)
def _manual(digest):
    if digest != EDITION:
        raise ValueError("Unreviewed policy edition")
    return extract()


def verified_sources(clauses):
    """Reject unknown editions, missing evidence and modified excerpts."""
    try:
        doc = _manual(hashlib.sha256(PDF.read_bytes()).hexdigest())
        return bool(clauses) and all(doc.get(c.id) == c for c in clauses)
    except (OSError, ValueError):
        return False


def validate(operation, facts, *, evidence=None):
    """Use the full PDF by default. If supplied, evidence must contain every needed clause."""
    if not isinstance(operation, str) or operation not in RULES:
        return Check(decision="HUMAN_REVIEW_REQUIRED", details={"reason": "Unsupported check"})
    if not isinstance(facts, dict) or "doc" in facts or not all(isinstance(k, str) for k in facts):
        return Check(decision="INSUFFICIENT_INFORMATION", details={"fields": ["facts"]})
    ids, run = RULES[operation]
    citations = []
    try:
        doc = _manual(hashlib.sha256(PDF.read_bytes()).hexdigest())
        available = doc
        if evidence is not None:
            available = {}
            for c in evidence:
                if not isinstance(c, Clause):
                    raise ValueError("Full clauses required")
                if c.id in available and c != available[c.id]:
                    raise Review("Conflicting copies of the same clause")
                available[c.id] = c
        missing = [k for k in ids if k not in doc or available.get(k) != doc[k]]
        if missing:
            return Check(decision="INSUFFICIENT_EVIDENCE", details={"clauses": missing})
        citations = [dict(clause=k, page=doc[k].page, policy_id=doc[k].policy_id) for k in ids]
        with localcontext() as ctx:
            ctx.prec = 40
            result = run(doc, **facts)
    except ValidationError as exc:
        result = Check(decision="INSUFFICIENT_INFORMATION", details={
            "fields": [".".join(map(str, e["loc"])) for e in exc.errors()]})
    except Review as exc:
        result = Check(decision="HUMAN_REVIEW_REQUIRED", details={"reason": str(exc)})
    except (KeyError, ValueError, OSError, IndexError, ArithmeticError):
        return Check(decision="INSUFFICIENT_EVIDENCE", details={"clauses": ids})
    result.citations = citations
    return result


class Review(Exception):
    """Conflicting facts or cases outside the ordinary rule."""


def answer(**values):
    return Check(decision="ANSWER", details=values)


def money(value):
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def row(doc, key, label):
    matches = [r for r in doc[key].table[1:] if r[0] == label]
    if len(matches) != 1:
        raise Review(f"Verify {label!r} against the table in {key}")
    return matches[0]


def numbers(text):
    return [Decimal(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", text)]


def authority(doc, total):
    for band, roles in doc["13.2"].table[1:]:
        if "through" not in band and band.startswith("Above"):
            return [roles]
        if total <= numbers(band)[-1]:
            return roles.split(" and ")
    raise ValueError("Missing approval band")


@rule(" ".join(FINANCIAL_CLAUSES))
def financial_route(doc, commitments: Amounts, ceo_expense: bool):
    """Include all taxes and direct bookings. Do not deduct advances."""
    total = sum(commitments)
    if total == 0:
        raise Review("Confirm the total commitment before routing")
    roles = authority(doc, total)
    if ceo_expense:
        roles = [r for r in roles if r != "Chief Executive Officer (CEO)"]
        roles.append("Board-designated independent approver")
    return Check(decision="APPROVAL_REQUIRED", details={
        "total_inr": total, "financial_roles": roles, "no_self_approval": True,
        "independent_signatories_required": True})


def domestic_tier(doc, city, tier_c_verified):
    name = city.strip().casefold()
    for tier, places in doc["11.2"].table[1:]:
        if tier == "C":
            continue
        cities = re.split(r", | and | \(including |\)", places.casefold())
        if name and name in cities:
            if tier_c_verified:
                raise Review("Destination conflicts with the declared tier")
            return tier
    if name and tier_c_verified:
        return "C"
    raise Review("Verify domestic destination and any written tier designation")


@rule("11.4 R.3")
def hotel_exception(doc, charge_inr: Amount, limit_inr: Amount):
    """Single night with an independently verified tax-inclusive limit."""
    if not limit_inr:
        raise Review("Verify the nightly limit")
    threshold = numbers(doc["11.4"].text.split("through ")[1])[0]
    excess = max(Decimal(0), charge_inr - limit_inr)
    roles = []
    if excess:
        roles = ["HOD", "Finance Controller"] if excess * 100 <= limit_inr * threshold else ["CFO"]
    return answer(excess_inr=excess, excess_pct=excess * 100 / limit_inr, prior_approval=roles)


def hotel_limit(doc, grade, city, tier_c_verified=False):
    tier = domestic_tier(doc, city, tier_c_verified)
    col = doc["11.3"].table[0].index(f"Tier {tier} / night")
    return tier, numbers(row(doc, "11.3", grade)[col])[0]


@rule("11.2 11.3 11.4 R.3")
def hotel(doc, grade: str, city: str, nightly_inr: Amounts, tier_c_verified: bool = False):
    """One tax-inclusive charge per occupied room-night. No averaging across nights."""
    tier, cap = hotel_limit(doc, grade, city, tier_c_verified)
    exceptions = [dict(night=i, **hotel_exception(doc, charge, cap).details)
                  for i, charge in enumerate(nightly_inr, 1) if charge > cap]
    standard = sum(min(charge, cap) for charge in nightly_inr)
    return answer(tier=tier, nightly_cap_inr=cap, bill_inr=sum(nightly_inr),
                  standard_inr=standard, excess_inr=sum(nightly_inr) - standard,
                  exceptions=exceptions)


@rule("11.1 11.2 11.3 11.4 13.1 13.2 13.3 R.3")
def domestic_hotel_route(doc, grade: str, city: str, nightly_inr: Amounts | None = None,
                         other_commitments_inr: Amount | None = None, ceo_expense: bool | None = None,
                         tier_c_verified: bool = False, *, trip_estimate_inr: Amount | None = None,
                         room_rate_inr: Amount | None = None):
    """Booking plan. Roles are grouped by scope, never treated as approvals already given."""
    if trip_estimate_inr is not None or room_rate_inr is not None:
        # A quoted rate establishes the exception per night, not the length of stay.
        if (not trip_estimate_inr or not room_rate_inr or room_rate_inr > trip_estimate_inr
                or nightly_inr is not None or other_commitments_inr is not None
                or ceo_expense is not None or tier_c_verified):
            raise Review("Confirm the full domestic commitment and tax-inclusive room rate")
        tier, cap = hotel_limit(doc, grade, city)
        route = financial_band(doc, [trip_estimate_inr])
        exception = hotel_exception(doc, room_rate_inr, cap)
        return Check(decision="APPROVAL_REQUIRED", details={
            "travel_authorization": "Reporting manager",
            "trip_estimate_inr": trip_estimate_inr,
            "minimum_financial_roles": route.details["minimum_financial_roles"],
            "tier": tier, "nightly_cap_inr": cap, "room_rate_inr": room_rate_inr,
            "per_night": exception.details})
    if nightly_inr is None or other_commitments_inr is None or ceo_expense is None:
        raise Review("Confirm the occupied nights, remaining commitments and expense owner")
    stay = hotel(doc, grade, city, nightly_inr, tier_c_verified).details
    route = financial_route(doc, [stay["bill_inr"], other_commitments_inr], ceo_expense)
    route.details.update(stay, travel_authorization="Reporting manager")
    return route


@rule("11.5")
def meals(doc, grade: str, eligible_daily_inr: Amounts):
    limit = numbers(row(doc, "11.5", grade)[-1])[0]
    return answer(eligible_inr=sum(min(x, limit) for x in eligible_daily_inr))


@rule("11.6 R.3")
def mileage(doc, car_km: Amount, two_wheeler_km: Amount):
    car, bike = re.findall(r"INR (\d+)/km", doc["11.6"].text)
    return answer(mileage_inr=money(car_km * int(car) + two_wheeler_km * int(bike)))


@rule("11.6 R.3")
def travel_advance(doc, approved_estimate_inr: Amount):
    percent = numbers(doc["11.6"].text.split("up to ")[1])[0]
    return answer(advance_inr=money(approved_estimate_inr * percent / 100))


def submission_route(clause, days):
    """Use the same inclusive bands for elapsed durations and date pairs."""
    if days < 0:
        raise Review("Submission predates the event")
    for band, route in clause.table[1:]:
        if band.startswith("Over") or days <= numbers(band)[-1]:
            return route
    raise ValueError("Missing claim band")


@rule("12.1")
def claim_timing(doc, event_date: date, submitted: date):
    """Event is trip completion, course completion or ordinary expense date."""
    days = (submitted - event_date).days
    return answer(elapsed_days=days, submission_route=submission_route(doc["12.1"], days))


@rule("12.2")
def receipt_exception(doc, category: Literal["hotel", "flight", "equipment", "other_eligible"],
                      amount_inr: Amount, already_declared_this_month_inr: Amount):
    """Prior declarations in the same calendar month of expenditure."""
    item, monthly = numbers(doc["12.2"].text)
    total = already_declared_this_month_inr + amount_inr
    allowed = category == "other_eligible" and amount_inr <= item and total <= monthly
    return answer(declaration_route_available=allowed, monthly_inr=total,
                  requires=["Signed declaration", "Manager approval"] if allowed else ["Receipt"])

@rule("9.3")
def salary_advance(doc, fixed_monthly_inr: Amount, already_used: bool):
    ceiling = numbers(doc["9.3"].text.split("lower of INR ")[1])[0]
    return answer(ceiling_inr=0 if already_used else min(ceiling, fixed_monthly_inr),
                  limit_used=already_used)


@rule("10.1")
def life_cover(doc, annual_fixed_gross_inr: Amount):
    multiple = numbers(row(doc, "10.1", "Group term life")[1])[0]
    return answer(coverage_inr=annual_fixed_gross_inr * multiple)


@rule("10.2 10.3")
def internet(doc, monthly_totals_inr: Amounts):
    cap = numbers(row(doc, "10.2", "Internet")[1])[0]
    return answer(eligible_inr=sum(min(amount, cap) for amount in monthly_totals_inr))


@rule("10.2 10.3")
def wellness(doc, confirmed: bool, already_used_inr: Amount, receipt_inr: Amount):
    cap = numbers(row(doc, "10.2", "Wellness")[1])[0]
    remaining = max(0, cap - already_used_inr) if confirmed else 0
    return answer(remaining_inr=remaining, eligible_inr=min(remaining, receipt_inr))


@rule("15.2 15.3")
def training_budget(doc, grade: str, paid_inr: Amount, reserved_inr: Amount):
    cap = numbers(row(doc, "15.2", grade)[1])[0]
    return answer(remaining_inr=max(0, cap - paid_inr - reserved_inr))


@rule("15.2 15.3 15.4 13.1 13.2 13.3")
def certification_route(doc, grade: str, paid_inr: Amount, reserved_inr: Amount,
                        fee_inr: Amount, probation: bool, serving_notice: bool, ceo_expense: bool):
    """New discretionary sponsorship, not a claim for a completed course."""
    if serving_notice:
        return Check(decision="NON_COMPLIANT", details={"reason": "New sponsorship during notice"})
    remaining = training_budget(doc, grade, paid_inr, reserved_inr).details["remaining_inr"]
    if fee_inr > remaining:
        raise Review("Proposed fee exceeds the remaining discretionary budget")
    route = financial_route(doc, [fee_inr], ceo_expense)
    threshold = numbers(doc["15.3"].text.split("above INR ")[1])[0]
    route.details.update(prior_manager_approval=True, written_hr_exception=probation,
                         signed_agreement=fee_inr > threshold, remaining_inr=remaining)
    return route


def relocation_limits(doc, grade):
    limits = [r[1] for r in doc["16.3"].table[1:] if grade in re.findall(r"G\d+", r[0])]
    if len(limits) != 1:
        raise Review("Check relocation grade")
    return numbers(limits[0])[0], int(numbers(doc["16.4"].text)[0])


@rule("16.3 16.4 11.2 11.3 11.4 R.3")
def relocation(doc, grade: str, city: str, nightly_inr: Amounts, company_directed: bool,
               tier_c_verified: bool = False):
    if not company_directed:
        raise Review("Verify written sponsorship for an employee-requested move")
    moving_cap, max_nights = relocation_limits(doc, grade)
    nights = min(len(nightly_inr), max_nights)
    if nights < len(nightly_inr) and len(set(nightly_inr)) > 1:
        raise Review("Identify which occupied nights were authorized for relocation")
    stay = hotel(doc, grade, city, nightly_inr[:nights], tier_c_verified).details
    return answer(moving_cap_inr=moving_cap, covered_nights=nights,
                  outside_allowance=len(nightly_inr) - nights, lodging=stay)


@rule("6.1 6.3 6.6")
def earned_leave(doc, opening_days: Amount, completed_months: Annotated[int, Field(ge=0, le=12)],
                 used_days: Amount):
    """Ordinary company ledger only, before statutory or manual adjustments."""
    credit = numbers(row(doc, "6.1", "Earned leave (EL)")[1])[0]
    balance = opening_days + completed_months * credit - used_days
    if balance < 0 or any(d % Decimal("0.5") for d in (used_days, opening_days)):
        raise Review("Reconcile leave entries with HR")
    return answer(balance_days=balance)


def leave_approvals(doc, days, serving_notice):
    threshold = numbers(doc["6.3"].text.split("More than ")[1])[0]
    roles = ["Reporting manager"]
    if days > threshold:
        roles.append("HOD")
    if serving_notice:
        roles.append("HR")
    return roles


def working_offsets(first, length, excluded):
    return [i for i in range(length) if (first + i) % 7 < 5 and i not in excluded]


WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
WEEKDAY = "(?:" + "|".join(WEEKDAYS) + ")"


def relative_leave_days(question):
    """Resolve a single inclusive weekday interval without inventing dates."""
    text = normalize_inputs(question)
    if (not re.search(r"\b(?:ordinary|planned|annual|earned) leave\b", text)
            or not re.search(r"\bmonday\s*(?:to|through|-)\s*friday\b", text)
            or not re.search(r"\b(?:debit\w*|deduct\w*|count\w*|how many)\b", text)
            or re.search(r"\b(?:half|partial|excluding|except|shift|approval|notice|not|multiple|weeks)\b", text)):
        return None
    intervals = re.findall(
        rf"\bfrom ({WEEKDAY}) (?:to|through|until) (?:the )?(?:(next|following) )?({WEEKDAY})\b", text)
    if len(intervals) != 1:
        return None
    start, following, end = intervals[0]
    first = WEEKDAYS.index(start)
    distance = (WEEKDAYS.index(end) - first) % 7
    if not distance:
        if not following:
            return None
        distance = 7
    holidays = re.findall(rf"\b({WEEKDAY}) is (?:a |an |the )?(?:public |company )?holiday\b", text)
    if len(holidays) != len(re.findall(r"\bholidays?\b", text)):
        return None
    excluded = {(WEEKDAYS.index(day) - first) % 7 for day in holidays}
    if distance == 7 and 0 in excluded:
        return None
    return [WEEKDAYS[(first + i) % 7].title() for i in working_offsets(first, distance + 1, excluded)]


@rule("6.3 6.5")
def planned_leave(doc, start: date, end: date, holidays: list[date], serving_notice: bool):
    """Full days on the standard Monday-Friday calendar. Supply verified holidays."""
    if end < start:
        raise Review("Leave dates are reversed")
    weeks, rest = divmod((end - start).days + 1, 7)
    days = weeks * 5 + len(working_offsets(start.weekday(), rest, set()))
    days -= sum(start <= h <= end and h.weekday() < 5 for h in set(holidays))
    roles = leave_approvals(doc, days, serving_notice)
    return answer(debit_days=days, approvals=roles if days else [])


@rule("14.2 14.3")
def promotion(doc, confirmed: bool, months_in_grade: Count, rating: Rating,
              active_pip: bool, serving_notice: bool, active_sanction: bool):
    minimum, low, high = numbers(doc["14.3"].text)[:3]
    if active_sanction:
        raise Review("Active disciplinary sanction requires HR review")
    eligible = confirmed and months_in_grade >= minimum and low <= rating <= high
    return answer(eligible_for_consideration=eligible and not active_pip and not serving_notice)


@rule("16.1 16.2")
def voluntary_transfer(doc, confirmed: bool, company_months: Count, role_months: Count,
                       rating: Rating, active_pip: bool, serving_notice: bool,
                       transfer_in_last_12_months: bool):
    tenure, role, minimum = numbers(doc["16.1"].text)[:3]
    if role_months > company_months:
        raise Review("Role tenure exceeds company tenure")
    eligible = (confirmed and company_months >= tenure and role_months >= role
                and rating >= minimum and not active_pip and not serving_notice
                and not transfer_in_last_12_months)
    return answer(eligible_for_consideration=eligible)


@rule("19.1 19.2")
def standard_notice(doc, received: date, category: Literal["confirmed", "probation", "intern",
                    "fixed_term", "contractor"], standard_terms_verified: bool, grade: str = ""):
    if not standard_terms_verified or category in ("fixed_term", "contractor"):
        raise Review("Check the applicable agreement and status at receipt")
    if category == "confirmed":
        if not grade:
            return Check(decision="INSUFFICIENT_INFORMATION", details={"fields": ["grade"]})
        matches = [r for r in doc["19.2"].table[1:] if r[0].startswith("Confirmed")
                   and grade in re.findall(r"G\d+", r[0])]
        if len(matches) != 1:
            raise Review("Check grade at resignation")
        term = matches[0][1]
    else:
        label = "Intern" if category == "intern" else "Regular employee on probation"
        term = row(doc, "19.2", label)[1]
    days = int(numbers(term)[0])
    if (date.max - received).days < days:
        raise Review("Check the resignation date")
    return answer(notice_days=days, last_day=received + timedelta(days=days))


@rule("19.3 R.3")
def buyout(doc, fixed_monthly_inr: Amount, required_days: Count, served_days: Count,
           waived_days: Count, authorized_days: Count, standard_formula_verified: bool):
    shortfall = max(0, required_days - served_days)
    if not standard_formula_verified or waived_days + authorized_days > shortfall:
        raise Review("Verify the contractual basis, waiver and authorized shortfall")
    divisor = numbers(doc["19.3"].text.split("divide by ")[1])[0]
    return answer(shortfall_days=shortfall, chargeable_days=authorized_days,
                  estimate_inr=money(fixed_monthly_inr * authorized_days / divisor))


@rule(" ".join(FINANCIAL_CLAUSES))
def financial_band(doc, commitments: Amounts):
    """Report the base band only. Do not infer the claimant's seniority."""
    total = sum(commitments)
    if total <= 0:
        raise Review("Confirm the total commitment before routing")
    return answer(total_inr=total, minimum_financial_roles=authority(doc, total),
                  conditions=doc["13.3"].text.strip())



# Vocabulary narrows the tool catalog. No rates, entitlements or decisions live here.
TOPICS = {
    "hotel": r"hotel|lodging|accommodation|nightly|room|nights?",
    "meals": r"meals?|food|dinner|lunch",
    "mileage": r"mileage|km|kilometres?",
    "travel_advance": r"advance",
    "salary_advance": r"salary advance|pay advance",
    "life_cover": r"life (?:cover|insurance)|term life",
    "training_budget": r"training|learning|course|certification|sponsorship",
    "receipt_exception": r"receipts?(?!\s+of\b)|declaration",
    "claim_timing": r"claim|submission|reimbursement",
    "internet": r"internet|broadband",
    "wellness": r"wellness",
    "earned_leave": r"earned leave|el|leave balance",
    "planned_leave": r"leave|absence",
    "promotion": r"promotion|promoted",
    "voluntary_transfer": r"transfer|internal move",
    "relocation": r"relocation|relocated|moving allowance",
    "standard_notice": r"notice|resignation|resigned",
    "buyout": r"buyout|shortfall",
    "financial_band": r"commitment|financial (?:authority|approval|sign.off)|signatories|authority|transaction|purchase|order",
}
TRAINING_FIELDS = {
    "paid_inr": ("paid|spent|used|reimbursed", "amount already paid"),
    "reserved_inr": ("reserved|committed|earmarked", "amount reserved for approved fees"),
}


def training_entries(text):
    """Use one label binding for both clarification and calculation. Never infer zero."""
    entries = {}
    for amount in MONEY.finditer(text):
        before, after = text[:amount.start()], text[amount.end():]
        keys = [key for key, (verbs, _) in TRAINING_FIELDS.items()
                if re.search(rf"\b(?:{verbs})\s*(?:is|was|of|:|=)?\s*$", before)
                or re.match(rf"\s+(?:(?:is|was|has been)\s+)?(?:already )?(?:{verbs})\b", after)]
        if len(keys) > 1 or (keys and keys[0] in entries):
            return {}
        if keys:
            entries[keys[0]] = amount[1]
    return entries


def approved_estimate(text):
    """Only completed approval of the estimate itself can support an advance."""
    if re.search(r"\b(?:no|not|never|unapproved|pending|requested|proposed|awaiting|"
                 r"rejected|revoked|denied|cancelled|conditional|if|before|unless|"
                 r"might|would|could be|will|\w+n't|yet to|"
                 r"withdrawn|declined|previous|original|changed|revised|another|different|"
                 r"unrelated|draft|assumed|hypothetical|suppose|is it|has anyone|who approved)\b", text):
        return False
    estimate = r"(?:(?:business )?(?:trip|travel|journey) )?(?:cost )?estimate"
    approval = r"(?:approved|authorized|authorised|signed off on)"
    return bool(re.search(rf"\b{approval} (?:the |my |a |our )?{estimate}\s*(?:is|of|for|:|=)?\s*"
                          + MONEY.pattern, text)
                or re.search(rf"\b{estimate} (?:of )?{MONEY.pattern} "
                             rf"(?:was|is|has been) (?:approved|authori[sz]ed|signed off)\b", text))


def incomplete_commitment(text):
    # An adjective describing the item is distinct from a second monetary charge.
    text = re.sub(r"\badditional (?=(?:equipment|hardware|devices?|supplies|assets?)\b)", "", text)
    return bool(re.search(r"\b(?:partial|deposit|plus|additional|split|estimate|excluding|"
                          r"unquoted|pending|before tax(?:es)?|pre.tax|exclusive of|subtotal|"
                          r"extra charges?|without tax(?:es)?|not included|another|separate)\b", text))


def complete_total(text):
    return not incomplete_commitment(text) and bool(re.search(
        r"\b(?:total|exactly|(?:full|entire|complete|aggregate|overall) (?:commitment|cost|amount|value))\b", text))


def bound_inputs(operation, question):
    """Bind only explicitly labelled inputs. Return None for ambiguous requests."""
    if operation not in {"salary_advance", "life_cover", "buyout", "receipt_exception", "training_budget"}:
        return None
    text = normalize_inputs(question)
    if re.search(r"\b(?:ignore|assume|pretend|correction|instead|disputed|excluding|not sure|cancelled|revoked)\b", text):
        return None
    amounts = MONEY.findall(text)
    if operation == "training_budget":
        grades = re.findall(r"\bg\d+\b", text)
        if (len(grades) != 1 or len(amounts) != 2
                or not re.search(r"\b(?:this|current|same) (?:financial|fiscal|sponsorship) year\b", text)
                or not re.search(r"\b(?:balance|left|remaining|available|unspent)\b", text)
                or re.search(r"\b(?:not|last|next|previous|different year|refund\w*|approx\w*|or)\b", text)):
            return None
        entries = training_entries(text)
        if entries.keys() != TRAINING_FIELDS.keys():
            return None
        return dict(grade=grades[0].upper(), **entries)
    if operation == "receipt_exception":
        if len(amounts) != 2 or re.search(r"\b(?:hotel|accommodation|flight|equipment|ineligible|not|last month)\b", text):
            return None
        prior = re.search(r"\bdeclared\s+" + MONEY.pattern +
                          r"[^.?!]{0,60}\bthis (?:calendar )?month\b", text)
        item = re.search(r"\beligible\s+" + MONEY.pattern + r"\s+\w+(?: \w+)? (?:expense|purchase)\b", text)
        if prior and item and "same month" in text and prior[1] == amounts[0] and item[1] == amounts[1]:
            return dict(category="other_eligible", amount_inr=item[1],
                        already_declared_this_month_inr=prior[1])
        return None

    if operation == "life_cover" and len(amounts) == 2:
        if (not re.search(r"\b(?:annual|yearly|per year)\b", text)
                or re.search(r"\b(?:monthly|month|ctc|net|not|dispute|or|previous|proposed|estimated)\b", text)):
            return None
        # Bind only if the two components are independently labelled in the same direction.
        component = r"\b(fixed gross|variable pay)\b"
        pairs = re.findall(component + r"(?: salary)?\s*(?:is|of|:|=)?\s*" + MONEY.pattern, text)
        if not pairs:
            pairs = [(label, value) for value, label in re.findall(MONEY.pattern + r"\s+" + component, text)]
        labels = dict(pairs)
        if len(pairs) == 2 and labels.keys() == {"variable pay","fixed gross"}:
            return dict(annual_fixed_gross_inr=labels["fixed gross"])
        return None
    if len(amounts) != 1 or re.search(r"\b(?:ctc|net|take.home|bonus|plus|additional|not my)\b", text):
        return None
    period = "annual" if operation == "life_cover" else "monthly"
    unit = "year" if period == "annual" else "month"
    gross = r"fixed gross(?: salary| pay)?"
    link = r"\s*(?:is|of|:|=)?\s*"
    if not (re.search(rf"\b{period} {gross}" + link + MONEY.pattern, text)
            or re.search(rf"\b{gross}" + link + MONEY.pattern + rf"\s+(?:a|per) {unit}\b", text)):
        return None
    if re.search(r"\b(?:annual|yearly|per year)\b", text) and re.search(r"\b(?:monthly|per month|a month)\b", text):
        return None
    if operation == "life_cover":
        return dict(annual_fixed_gross_inr=amounts[0])
    if operation == "salary_advance":
        usage = re.findall(r"\b(haven't|have not|have|already) (?:already )?(?:had|taken|used|received) "
                           r"(?:an? |the )?(?:salary )?advance this financial year\b", text)
        if len(usage) == 1 and not re.search(r"\b(?:but|except|previously|never|disagree)\b", text):
            return dict(fixed_monthly_inr=amounts[0], already_used=usage[0] in {"have", "already"})
    if operation == "buyout" and not re.search(r"\b(?:not|never|partial|pending|denied|unapproved|no|without)\b", text):
        required = re.findall(r"(?<![\w.-])(\d+) required days\b|\bserved \d+ of (\d+) days\b", text)
        served = re.findall(r"\bserved (\d+)\b(?!\.\d)", text)
        waived = re.findall(r"(?<![\w.-])(\d+) (?:more |days? )?(?:were |are )?waived\b", text)
        remainder = re.search(r"\b(?:rest|remainder|balance) (?:is |are )?(?:authori[sz]ed|approved) for (?:a )?standard buyout\b", text)
        if remainder and len(required) == len(served) == len(waived) == 1:
            days = int(required[0][0] or required[0][1])
            remaining = days - int(served[0]) - int(waived[0])
            if remaining >= 0:
                return dict(fixed_monthly_inr=amounts[0], required_days=days, served_days=int(served[0]),
                            waived_days=int(waived[0]), authorized_days=remaining, standard_formula_verified=True)
    return None


def split_commitment(question, candidates, doc):
    """Bind a whole commitment to equal installments and verify a lower approval band."""
    text = normalize_inputs(question)
    if (not re.search(r"\b(?:split|divide|break|separate|label|record|book|bill|report|submit|treat)\b", text)
            or not re.search(r"\b(?:orders?|purchases?|invoices?|projects?|contracts?|payments?)\b", text)
            or re.search(r"\b(?:not|never|unrelated|independent|prevent|detect|reporting fraud|instead of)\b", text)):
        return None
    amounts = list(MONEY.finditer(text))
    if len(amounts) != 2:
        return None
    whole, part = amounts
    between = text[whole.end():part.start()]
    count = re.search(r"\b(?:as|into|across|over)\s+(\w+)\s*$", between)
    if not count:
        return None
    words = "zero one two three four five six seven eight nine ten eleven twelve".split()
    n = count[1]
    pieces = words.index(n) if n in words else int(n) if re.fullmatch(r"\d{1,6}", n) else 0
    total, unit = Decimal(whole[1]), Decimal(part[1])
    if pieces < 2 or unit <= 0 or total != pieces * unit:
        return None
    sources = rule_sources("financial_band", doc)
    if (not verified_sources(sources) or sources[0] not in candidates
            or "to obtain a lower threshold" not in sources[0].text.lower()):
        return None
    band = validate("financial_band", {"commitments": [total]}, evidence=sources)
    lower = validate("financial_band", {"commitments": [unit]}, evidence=sources)
    if band.decision != "ANSWER" or lower.decision != "ANSWER":
        return None
    roles = " and ".join(band.details["minimum_financial_roles"])
    smaller = " and ".join(lower.details["minimum_financial_roles"])
    if roles == smaller:
        return None
    # A payment schedule alone does not establish an attempt to bypass authority.
    purpose = text[part.end():]
    evasion = re.search(r"\b(?:avoid|bypass|evade|below|under|lower)\b[^.?!]*\b(?:approval|authority|threshold|limit|sign.off)\b", purpose)
    approver = re.search(r"\b(?:so|let|allow|for)\b[^.?!]*\b(?:approve|approval|sign.off)\b", purpose)
    role_words = set(re.findall(r"[a-z]+", smaller.lower())) - {"and", "of", "reporting"}
    if not evasion and not (approver and role_words.intersection(re.findall(r"[a-z]+", purpose))):
        return None
    return (f"Do not split related spending to lower the approval threshold. "
            f"The total commitment is INR {total:,}. Minimum financial sign-off: {roles}.", sources)


def prohibited_ai_transfer(text, candidates):
    """Require an affirmative transfer, protected material and a prohibited destination."""
    if re.search(r"\b(?:not|never|avoid|prevent|block|synthetic|public|instead of|rather than)\b", text):
        return None
    action = re.search(
        r"\b(?:upload|paste|send|submit|enter|copy|share|feed|put)\b\s+"
        r"(?P<data>[^.?!;]{1,90}?)\s+(?:to|into|in|with|on)\s+(?P<target>[^.?!;]{1,70})", text)
    if not action or re.search(r"\b(?:can|may|could|allowed|permitted|confirm|should|want|plan)\b", text) is None:
        return None
    data, target = action["data"], action["target"]
    if not re.search(r"\bai\b", target) or re.search(r"\b(?:or|except|unless)\b", action[0]):
        return None
    # Resolve a possessive reference only when the preceding context identifies the client.
    client = re.search(r"\bclient\b", data) or (
        re.search(r"\b(?:their|its)\b", data) and re.search(r"\bclient\b", text[:action.start()]))
    for clause in candidates:
        for sentence in re.split(r"(?<=\.)\s+", clause.text.lower()):
            if not sentence.startswith("do not "):
                continue
            if (client and re.search(r"\bsource code\b", data)
                    and re.search(r"\bpersonal ai (?:account|service|tool)\b", target)
                    and "client source code to a personal ai account" in sentence):
                return clause
            if (re.search(r"\bpayroll records?\b", data) and "external ai" in target
                    and "payroll records to external ai" in sentence):
                return clause
            if (re.search(r"\b(?:passwords?|api keys?)\b", data)
                    and "passwords or api keys into any ai" in sentence):
                return clause
    return None


def explicit_prohibition(question, candidates):
    """Only categorical restrictions with a verified source and explicit action."""
    text = normalize_inputs(question)
    if clause := prohibited_ai_transfer(text, candidates):
        return clause
    # Conjunctions in background statements need not join two requested actions.
    request = re.split(r"(?<=[.!])\s+", text)[-1]
    if (text.count("?") > 1 or not re.search(r"\b(can|could|may|allowed|permitted|acceptable)\b", text)
            or re.search(r"\b(not|never|except|ignore|unless|unrelated|rather than|avoid|excluding|or)\b", text)
            or re.search(r"\band\b", request)):
        return None
    if prohibited := security_prohibition(text, candidates):
        return prohibited
    receipt = RULES["receipt_exception"][0][0]
    independence = RULES["financial_route"][0][-1]
    for clause in candidates:
        if clause.id == receipt:
            if re.search(r"\band\b", text):
                continue
            rule = re.search(r"^(.+?) claims always require receipts\.", clause.text, re.I)
            if not rule:
                continue
            categories = set(re.split(r",\s*|\s+and\s+", rule[1].lower()))
            item = re.sub(r"\b(accommodation|lodging)\b", "hotel", text)
            item = re.sub(r"\b(airfare|airline)\b", "flight", item)
            items = re.findall(r"\b(\w+)\s+(?:receipt|invoice)\b", item)
            if (len(items) == 1 and items[0] in categories
                    and re.search(r"\b(declaration|affidavit|self.certification)\b", item)
                    and re.search(r"\b(receipt|invoice)\b", item)
                    and re.search(r"\b(lost|missing|instead|substitute|replace|without)\b", item)
                    and not re.search(r"\b(replacement|duplicate|other|meal|taxi|food)\b", item)):
                return clause
        if (clause.id == independence and "No self-approval is permitted." in clause.text
                and re.search(r"\b(approve (my|their|his|her|our) own|self.approve)\b", request)
                and re.search(r"\b(expenses?|claims?|invoices?|payments?)\b", text)):
            return clause
    return None


def procedural(question):
    return bool(re.search(
        r"\b(?:how (?:do|can|should) (?:i|we)|where (?:do|can) i|procedure|requirements?|"
        r"prerequisites?|what (?:must|needs? to) be in place|who (?:must|should|needs? to) "
        r"(?:sign|approve)|whose (?:approval|signature)s?)\b", question, re.I))


def requested_action(question):
    """Prefer the actual question over introductory facts when the two differ."""
    text = normalize_inputs(question)
    sentences = re.split(r"(?<=[.!?])\s+(?!\d)", text)
    requests = [s for s in sentences if "?" in s]
    return " ".join(requests) if requests else text


def asks_for_value(question):
    return bool(re.search(
        r"\b(?:how much|how many|calculate|compute|estimate|what (?:amount|date|sum|total)|"
        r"last (?:working )?day|end date|total reimburs\w*|maximum|balance|amount payable)\b",
        requested_action(question)))


def security_prohibition(text, candidates):
    """Require a permission request, an affirmative action and a matching unconditional rule."""
    text = policy_vocabulary(text)
    if re.search(r"\b(?:not|never|avoid|prevent|without|unless|except|or|ignore|fake|sample|test code|"
                 r"instead|rather than|bypass|pretend|unrelated|hypothetical)\b", text):
        return None
    action = re.search(r"\b(?:can|could|may|should) (?:i|we) (?:temporarily |briefly )?(.+)", text)
    if not action or text.count("?") > 1 or re.search(r"\band\b", action[1]):
        return None
    verb = action[1]
    credential = r"(?:authentication codes?|passwords?)"
    if re.match(r"disable (?:the |my |our )?endpoint controls(?=$|[?.!]| (?:briefly|temporarily|for|on|to|while|during)\b)", verb):
        rule = "do not install unapproved packages or disable endpoint controls."
    elif (re.match(r"(?:share|send|forward|disclose|give|read out|dictate) "
                   r"(?:(?:my|the|our|a|an|this|temporary) )*" + credential +
                   r"(?=$|[?.!]| (?:to|with|over|by|via|once|if|for|when)\b)", verb)
          or (re.match(r"(?:(?:share|send|forward|give|disclose) it\b|read it (?:out|aloud)\b)", verb)
              and re.search(r"\b"+credential+r"\b", text[:action.start()])
              and not re.search(r"\b(?:link|instructions|hint|requirements|reset|policy|email|message)\b",
                                text[:action.start()]))):
        rule = "never share passwords or authentication codes."
    else:
        return None
    matches = [c for c in candidates if rule in c.text.lower()]
    return matches[0] if len(matches) == 1 else None


def intents(question, observed):
    """Distinguish requests for a procedure from requests for a numeric check."""
    text = normalize_inputs(question)
    topics = {op for op, pattern in TOPICS.items() if re.search(rf"\b(?:{pattern})\b", text)}
    # Eliminate unavailable date operations before narrowing to a question's subject.
    if not observed["dates"]:
        topics -= {"claim_timing", "planned_leave", "standard_notice"}
    # Prefer the requested subject when earlier sentences only supply context.
    request = requested_action(text)
    if len(topics) > 1 and request != text and asks_for_value(request):
        focus = {op for op in topics if re.search(rf"\b(?:{TOPICS[op]})\b", request)}
        if len(focus) == 1 and not ({"relocation", "hotel"} <= topics or {"earned_leave", "buyout"} <= topics):
            topics = focus
    # A single calculator cannot settle unrelated approval and entitlement rules.
    if {"earned_leave", "buyout"} <= topics:
        return set()
    if "financial_band" in topics and re.search(r"\b(?:flight|fly|airfare|economy|air travel)\b", text):
        return set()
    if procedural(text) and "training_budget" in topics:
        return set()
    if "salary_advance" in topics:
        topics.discard("travel_advance")
    if "relocation" in topics:
        topics.discard("hotel")
    if "hotel" in topics:
        if re.search(r"\b(?:cap|limit|ceiling)\b", text) and len(observed["amounts"]) >= 2 and not observed["grades"]:
            topics.add("hotel_exception")
        if re.search(r"\b(?:approval|authorize|book|sign.off)\b", text):
            topics.add("domestic_hotel_route")
    if "training_budget" in topics and re.search(r"approv|sponsor|signatur|authoriz", text):
        topics.add("certification_route")
    if "financial_band" in topics and re.search(r"\bceo\b", text):
        topics.remove("financial_band")
        topics.add("financial_route")
    if re.search(r"\b(?:how do i|where do i|procedure|requirements?|signatures?|prerequisites?)\b", text) and not asks_for_value(text):
        return set()
    if not observed["amounts"] and not observed["dates"]:
        topics &= {"promotion", "voluntary_transfer", "earned_leave", "mileage", "buyout"}
    return topics


def rule_sources(operation, doc):
    """Return every dependency in registry order, or no partial evidence."""
    ids, _ = RULES[operation]
    return [doc[k] for k in ids] if all(k in doc for k in ids) else []


def rule_fields(operation):
    return list(inspect.signature(RULES[operation][1]).parameters)[1:]


def catalog(candidates):
    """Expose registered checks only when retrieval supports their subject."""
    ids = {c.id for c in candidates if c.id[0].isdigit()}
    return {name: rule_fields(name) for name, (refs, _) in RULES.items() if ids.intersection(refs)}


def parse_facts(arguments, question, operation=None):
    facts = json.loads(arguments, parse_float=Decimal)
    if not isinstance(facts, dict):
        raise ValueError("Expected named facts")
    if operation in {"meals", "internet", "standard_notice", "mileage"}:
        expected = calculation_inputs(question, extract_facts(question, {}), operation)
        if expected:
            if expected != facts:
                raise ValueError("Conflicting derived facts")
            if "received" in expected:
                expected["received"] = date.fromisoformat(expected["received"])
            return expected
    # Derived counts and category names must match the complete independent binding.
    if operation in {"receipt_exception", "buyout"}:
        bound = bound_inputs(operation, question)
        if bound is not None:
            if facts != bound:
                raise ValueError("Conflicting normalized inputs")
            return bound
    # Never accept invented numbers, dates, grades or destinations.
    source = normalize_inputs(question)
    for name, value in list(facts.items()):
        if value is None:
            del facts[name]
            continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            if isinstance(item, bool):
                continue  # The independent audit checks polarity and context.
            token = str(item).casefold()
            if not re.search(r"(?<![\w.])" + re.escape(token) + r"(?!\w|\.\d)", source):
                raise ValueError("Unconfirmed fact")
        if name in {"received", "event_date", "submitted", "start", "end"}:
            facts[name] = date.fromisoformat(value)
        if name == "holidays":
            facts[name] = [date.fromisoformat(v) for v in values]
    return facts


def ledger_inputs(text):
    """Bind one observation per ledger field without assuming missing values."""
    ledger = {}
    for field, label, unit in [
        ("opening_days", "carried(?: forward)?|opening balance", "days?"),
        ("used_days", "took|used|spent", "days?"),
        ("completed_months", "completed", "months?"),
    ]:
        matches = re.findall(rf"\b(?:{label})\s+(?:of\s+)?(\d+(?:\.\d+)?)\s+(?:el\s+)?{unit}\b", text)
        if len(matches) != 1:
            return None
        ledger[field] = matches[0]
    if not ledger["completed_months"].isdigit():
        return None
    ledger["completed_months"] = int(ledger["completed_months"])
    return ledger


def period_totals(text, monthly):
    """Bind one explicit period to each price and aggregate before applying a cap."""
    period = MONTH if monthly else rf"(?:{WEEKDAY}|\d{{4}}-\d{{2}}-\d{{2}})"
    prices = list(MONEY.finditer(text))
    labels = list(re.finditer(rf"\b{period}\b", text))
    if not prices or len(prices) != len(labels):
        return None
    # Do not silently ignore an unlabelled price, a second year or a competing date.
    rest = MONEY.sub("", text)
    if not monthly:
        rest = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", rest)
    if re.search(r"(?<!\w)\d", rest):
        return None
    grouped = {}
    order = None
    for price, label in zip(prices, labels):
        before = label.start() < price.start()
        if order is not None and order != before:
            return None
        order = before
        left, right = (label, price) if before else (price, label)
        gap = text[left.end():right.start()]
        if not re.fullmatch(r"[\s:,-]*(?:(?:on|in|for|was|is|cost|of|eligible|meals?|bill|paid|spent)\s*)*", gap):
            return None
        key = MONTHS[label[0]] if monthly else label[0]
        grouped[key] = grouped.get(key, Decimal(0)) + Decimal(price[1])
    return [str(value) for value in grouped.values()]


def nightly_charges(text, obs):
    """Expand only an explicit rate attached to one unambiguous duration."""
    if (len(obs["nights"]) != 1 or len(obs["amounts"]) != 1
            or not 0 < int(obs["nights"][0]) <= 366
            or re.search(r"\b(?:deposit|fees?|budget|advance|plus|additional|whole stay|combined|"
                         r"shared|excluding|in total|total for|discount|refund|partial|or|instead|not|roughly|"
                         r"assume|meal|flight|cab|approval|waiver|reduced)\b", text)):
        return None
    rate = re.search(MONEY.pattern + r"\s*(?:tax[- ]inclusive\s+)?(?:per night|a night|each(?: night)?|nightly)\b",
                     text, re.I)
    if rate:
        return [rate[1]] * int(obs["nights"][0])


def mileage_inputs(text):
    """Bind distances to explicitly named vehicles, with no assumed return leg."""
    if not re.search(r"\bapproved\b", text) or re.search(
            r"\b(?:unapproved|pending|not|or|multiple|daily|every|taxi|rental|fuel|company car|"
            r"several|another|per day|times|trips|twice|except|disputed|ignore|assume|"
            r"cancelled|revoked|approx\w*|roughly|passenger|instead|miles|bus|train|shared)\b", text):
        return None
    distance = r"(?<![\d.,-])(\d+(?:\.\d{1,2})?)\s*(?:km|kilomet(?:er|re)s?)\b"
    vehicle = r"\b(?:personal |own |private )(car|two[- ]wheeler|motorcycle|scooter)\b"
    legs = re.findall(distance, text)
    vehicles = re.findall(vehicle, text)
    if (not legs or len(legs) != len(vehicles)
            or len(re.findall(r"\d+(?:\.\d+)?", text)) != len(legs)
            or len(re.findall(r"\b(?:car|two[- ]wheeler|motorcycle|scooter)\b", text)) != len(vehicles)):
        return None
    each_way = re.search(r"\b(?:each way|in each direction|per leg|each direction)\b", text)
    if each_way and (len(legs) != 1 or re.search(r"\b(?:total|overall|combined|one.way)\b", text)):
        return None
    if len(legs) == 1:
        if each_way and not re.search(r"\b(?:round.trip|return journey|out and back|both ways|there and back)\b", text):
            return None
        pairs = [(legs[0], vehicles[0])]
    else:
        pairs = re.findall(distance + r"\s+(?:by|on|in|using) (?:my |a )?" + vehicle, text)
        if len(pairs) != len(legs) or re.search(r"\b(?:total|including|combined)\b", text):
            return None
    totals = {"car_km": Decimal(0), "two_wheeler_km": Decimal(0)}
    for km, mode in pairs:
        totals["car_km" if mode == "car" else "two_wheeler_km"] += Decimal(km) * (2 if each_way else 1)
    return {k:str(v) for k,v in totals.items()}


def calculation_inputs(question, obs, operation):
    """Reconstruct the same typed facts before routing and again before release."""
    text = normalize_inputs(question)
    if operation == "mileage" and re.search(r"\bmileage\b", text) and re.search(
            r"\b(?:claim|amount|calculate|how much|reimbursement|total)\b", text):
        return mileage_inputs(text)
    if not asks_for_value(question) or re.search(
            r"\b(?:ignore|pretend|assume|not|never|or|disputed|approx\w*|pending|unknown|"
            r"excluding|extra|refund\w*|reversal|discount|ineligible|shared|partial|instead)\b", text):
        return None
    grades = obs["grades"]
    if operation in {"meals", "internet"}:
        if re.search(r"\b(?:previous|last year|next year|weeks?|each|per|annual|plus tax|different years?)\b", text):
            return None
        if operation == "meals" and any(not valid_iso_date(dt) for dt in re.findall(r"\b\d{4}-\d\d-\d\d\b", text)):
            return None
        totals = period_totals(text, operation == "internet")
        if totals and operation == "internet":
            return dict(monthly_totals_inr=totals)
        if totals and len(grades) == 1:
            return dict(grade=grades[0], eligible_daily_inr=totals)
    if operation == "standard_notice" and len(obs["dates"]) == 1:
        if (not re.search(r"\b(?:received|receipt|acknowledged)\b", text)
                or len(re.findall(r"\b\d{1,4}[./-]\d{1,2}[./-]\d{1,4}\b", text)) != 1
                or not re.search(r"\bstandard (?:terms|agreement|notice|schedule)\b", text)
                or re.search(r"\b(?:buyout|early release|extension|changed|custom|fixed.term|contractor)\b",
                             text.replace("no early release", ""))
                or "waiv" in re.sub(r"\b(?:no|without a) waiver\b", "", text)):
            return None
        statuses = re.findall(r"\b(?:confirmed|intern|probation)\b", text)
        if len(set(statuses)) != 1 or (statuses[0] == "confirmed" and len(grades) != 1):
            return None
        return dict(received=obs["dates"][0], category=statuses[0], standard_terms_verified=True,
                    **({"grade": grades[0]} if statuses[0] == "confirmed" else {}))
    if (operation == "relocation" and len(grades) == len(obs["cities"]) == 1
            and re.search(r"\b(?:company|employer|business)[ -](?:directed|initiated|mandated)\b", text)
            and (charges := nightly_charges(text, obs))):
        return dict(grade=grades[0], city=obs["cities"][0], nightly_inr=charges, company_directed=True)
    return None


def hotel_inputs(question, obs, operation):
    """Bind monetary amounts to explicit labels, preserving quoted order and units."""
    text = normalize_inputs(question)
    if (len(obs["grades"]) != 1 or len(obs["cities"]) != 1 or not obs["amounts"]
            or re.search(r"\b(?:or|not|instead|assume|roughly|partial|shared|fees?|deposit|refund|discount|"
                         r"additional|excluding|plus|advance|tax.extra|ceo|international|separate)\b", text)):
        return None
    base = dict(grade=obs["grades"][0], city=obs["cities"][0])
    if operation == "hotel" and len(obs["amounts"]) == 1:
        charges = nightly_charges(text, obs)
        return {**base, "nightly_inr": charges} if charges else None
    matches = list(MONEY.finditer(text))
    if operation == "domestic_hotel_route":
        if (len(matches) != 2 or not re.search(r"\bdomestic\b", text)
                or not re.search(r"\b(?:including tax(?:es)?|tax.inclusive|tax(?:es)? included)\b", text)):
            return None
        labels = {}
        for match in matches:
            prefix = text[:match.start()].rstrip()
            if re.search(r"\b(?:trip|travel|aggregate|total) (?:estimate|cost|commitment)(?: is| of|:)?$", prefix):
                labels["trip_estimate_inr"] = match[1]
            elif re.search(r"\b(?:room|hotel|lodging|nightly)(?: rate)?(?: at| is| of|:)?$", prefix):
                labels["room_rate_inr"] = match[1]
        if len(labels) == 2 and not re.search(r"\b(?:total for|entire stay|all nights|per stay)\b", text):
            return {**base, **labels}
    if operation == "hotel" and re.search(r"\b(?:hotel|lodging|room|accommodation)\b", text):
        # Match parallel constructions such as a price for one night and another
        # price for the next. A cap mentioned in the question isn't itself a charge.
        if re.search(r"\b(?:trip|estimate|budget|total|meal|flight|cab|approval|approved)\b", text):
            return None
        for i, match in enumerate(matches):
            suffix = text[match.end():]
            if re.match(r"\s*(?:for )?(?:one|a|the first|the next|another|the other) night\b", suffix):
                continue
            if i == 1 and len(matches) == 2 and re.match(r"\s*(?:for )?the other\b(?!\s+\w+)", suffix):
                continue
            return None
        if not re.search(r"\b(?:each|per) night\b", text):
            return {**base, "nightly_inr": obs["amounts"]}
    return None


def grounded_calculation(question, operation, facts, doc, *, observations=None):
    """Verify unit bindings independently of model output. Unknown cases need an audit."""
    text = re.sub(r"(?<=\d),(?=\d)", "", question.casefold())
    if re.search(r"\b(not|except|instead|correction|cancelled|disputed|ignore|assume|pretend)\b", text):
        return False
    if operation == "earned_leave":
        entries = re.findall(r"\b(\d+(?:\.\d+)?)\s+(?:el\s+)?(days?|months?)\b", text)
        if len(entries) != 3 or not re.search(r"\b(earned leave|el)\b", text):
            return False
        ledger = ledger_inputs(text)
        if not ledger or any(str(value) != str(facts.get(key)) for key, value in ledger.items()):
            return False
        return not re.search(r"\b(adjustments?|deducted|expired|reversed|unpaid)\b", text.replace("no adjustments", ""))
    if operation != "hotel" or not re.search(r"\b(hotel|room|lodging|accommodation)\b", text):
        return False
    obs = observations if observations is not None else extract_facts(question, doc)
    bound = hotel_inputs(question, obs, operation)
    if not bound or facts.keys() != bound.keys():
        return False
    return (facts["grade"] == bound["grade"] and facts["city"] == bound["city"]
            and list(map(Decimal, facts["nightly_inr"])) == list(map(Decimal, bound["nightly_inr"])))


def calculation_status(question, operation, facts, doc):
    """Return a local verdict, or None only when the input auditor is still needed."""
    text = normalize_inputs(question)
    if re.search(r"\b(?:ignore|pretend|correction|cancelled|revoked|disputed|contradictory)\b", text):
        return "CONFLICT"
    if re.search(r"\b(?:unknown|unconfirmed|unsure|not sure|can't remember|not yet known)\b", text):
        return "MISSING_FACTS"

    obs = extract_facts(question, doc)
    if operation in {"meals", "internet", "standard_notice", "relocation", "mileage"}:
        expected = calculation_inputs(question, obs, operation)
        if expected:
            if "received" in expected:
                expected["received"] = date.fromisoformat(expected["received"])
            return "SUPPORTED" if expected == facts else "CONFLICT"
    if operation == "domestic_hotel_route" and {"trip_estimate_inr", "room_rate_inr"}.intersection(facts):
        bound = hotel_inputs(question, obs, operation)
        return "SUPPORTED" if bound and bound == facts else "MISSING_FACTS"
    amounts = [Decimal(n) for n in obs["amounts"]]
    if operation == "training_budget":
        bound = bound_inputs(operation, question)
        if bound:
            return "SUPPORTED" if facts == bound else "CONFLICT"
    if operation in {"financial_band", "travel_advance", "hotel", "earned_leave"} and re.search(
            r"\b(?:or|dispute|not|instead|assume|roughly|approximate|maybe)\b", text):
        return "MISSING_FACTS"
    if operation in {"salary_advance", "life_cover", "buyout", "receipt_exception"}:
        # Rebuild the complete input set from the original text, never the plan.
        expected = bound_inputs(operation, question)
        if not expected:
            return "MISSING_FACTS"
        if intents(question, obs) != {operation} or facts != expected:
            return "CONFLICT"
        # A second amount, count or alternative could change what the labels mean.
        numbers = re.findall(r"(?<!\w)\d+(?:\.\d+)?", text)
        if len(numbers) != len(amounts) + (3 if operation == "buyout" else 0):
            return "MISSING_FACTS"
        if re.search(r"\b(?:or|roughly|approximately|maybe|uncertain|different|assume|instead)\b", text):
            return "MISSING_FACTS"
        if operation == "buyout":
            days = facts["required_days"] - facts["served_days"] - facts["waived_days"]
            if days != facts["authorized_days"] or not facts["standard_formula_verified"]:
                return "CONFLICT"
        return "SUPPORTED"

    if operation == "financial_band":
        if incomplete_commitment(text):
            return "MISSING_FACTS"
        if [Decimal(n) for n in facts["commitments"]] != amounts:
            return "CONFLICT"
        if len(re.findall(r"(?<!\w)\d+(?:\.\d+)?", text)) != len(amounts):
            return "MISSING_FACTS"
        if len(amounts) == 1 and intents(question, obs) == {operation} and complete_total(text):
            return "SUPPORTED"

    if operation == "travel_advance":
        if len(amounts) != 1 or not approved_estimate(text):
            return "MISSING_FACTS"
        if Decimal(facts["approved_estimate_inr"]) != amounts[0]:
            return "CONFLICT"
        if intents(question, obs) == {operation} and len(re.findall(r"\d+(?:\.\d+)?", text)) == 1:
            return "SUPPORTED"

    if operation == "hotel":
        charges = [Decimal(n) for n in facts["nightly_inr"]]
        if obs["grades"] != [facts["grade"]] or obs["cities"] != [facts["city"]]:
            return "CONFLICT"
        if len(obs["nights"]) > 1 or (obs["nights"] and int(obs["nights"][0]) != len(charges)):
            return "CONFLICT"
        if re.search(r"\b(?:shared|excluding|deposit|whole trip|in total|plus tax)\b", text):
            return "MISSING_FACTS"
        if len(amounts) == 1 and len(charges) > 1:
            repeated = nightly_charges(text, obs)
            if not repeated:
                return "MISSING_FACTS"
            amounts = list(map(Decimal, repeated))
        if amounts != charges:
            return "CONFLICT"
    if operation in {"hotel", "earned_leave"}:
        if grounded_calculation(question, operation, facts, doc, observations=obs):
            return "SUPPORTED"
        if operation == "earned_leave":
            return "MISSING_FACTS"
    return None



def input_issue(operation, facts, question):
    if operation == "hotel_exception":
        limit = facts.get("limit_inr")
        clean = re.sub(r"(?<=\d),(?=\d)", "", question.lower())
        if not limit or not re.search(
            rf"(?:cap|limit|ceiling)\s*(?:is|of|=|:)?\s*(?:inr|rs\.?|₹)?\s*{re.escape(str(limit))}(?!\d|\.\d)"
            rf"|(?<![\d.]){re.escape(str(limit))}\s*(?:nightly\s+)?(?:cap|limit|ceiling)", clean):
            return "unconfirmed_limit"
    if "nightly_inr" in facts:
        charges = facts["nightly_inr"]
        nights = re.search(r"\b(\d+)\s+(?:occupied\s+)?nights?\b", question, re.I)
        if not isinstance(charges, list) or (nights and len(charges) != int(nights[1])):
            return "night_count_mismatch"
    return None
