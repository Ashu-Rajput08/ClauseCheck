"""Local ClauseCheck workflow. The public entry point accepts only a question."""
import json
import logging
import re
from datetime import datetime
from decimal import Decimal
from functools import lru_cache
from typing import Literal, TypedDict

import pycountry
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agents import (
    PAUSE, Agents, Audit, EvidenceAudit, Result, Selection, abstain, audit_inputs,
    audit_policy, calculation_result, choose_plan, citations_for, research, select_policy, specific_gap,
)
from retrieval import (
    MONEY, Clause, Retriever, extract_facts, financial_reference, normalize_inputs,
    references, select_evidence, supporting_passages, table_focus, tokens, recover_evidence,
    required_passages, evidence_terms, definition_rows, policy_conflict, supporting_rules,
    schedule_lookup, issue_coverage, topic_roots, policy_vocabulary,
)
from validation import (
    RULES, Check, bound_inputs, calculation_status, catalog, grounded_calculation,
    input_issue, intents, leave_approvals, ledger_inputs, parse_facts, rule_fields,
    rule_sources, validate, verified_sources, explicit_prohibition, submission_route, numbers,
    relative_leave_days, procedural, TOPICS, split_commitment,
    hotel_limit, relocation_limits, Review, hotel_inputs,
    calculation_inputs, requested_action, asks_for_value,
    TRAINING_FIELDS, training_entries, approved_estimate, incomplete_commitment, complete_total,
    security_prohibition,
)


class Plan(BaseModel):
    operation: Literal[tuple(RULES) + ("policy",)]
    arguments: str  # JSON object, parsed as data only


class State(TypedDict, total=False):
    question: str
    candidates: list[Clause]
    plan: Plan
    facts: dict
    document: str
    selection: Selection
    mandatory: list[int]
    evidence_audit: EvidenceAudit
    evidence: list[Clause]
    check: Check
    result: Result


log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def foreign_amount_pattern():
    units = {c.alpha_3 for c in pycountry.currencies if c.alpha_3 != "INR"}
    units.update(re.escape(c.name) + "s?" for c in pycountry.currencies if c.alpha_3 != "INR")
    unit = r"(?:" + "|".join(sorted(units)) + r")"
    amount = r"\d+(?:[,.]\d+)*"
    return re.compile(rf"\b(?:{unit}\s*{amount}|{amount}\s*{unit})\b", re.I)


def missing_financial_inputs(question, obs, candidates, doc):
    """An applicable rule can establish the inputs needed without establishing a total."""
    text = normalize_inputs(question)
    topics = intents(question, obs)
    if (topics == {"financial_band"} and obs["amounts"]
            and re.search(r"\b(?:before tax|excluding tax|pre.tax|tax exclusive|plus tax|without tax)", text)
            and not re.search(r"\b(?:after tax|including tax|tax.inclusive|final total)\b", text)):
        sources = rule_sources("financial_band", doc)
        if sources and verified_sources(sources) and any(c in candidates for c in sources):
            return ("Please confirm the total commitment including all taxes. Taxes can change "
                    "which financial approvals are required.", sources)
    if (topics == {"mileage"} and "mileage" in text and re.search(r"\d\s*(?:km|kilomet)", text)
            and not re.search(r"\b(?:car|two.wheeler|motorcycle|scooter|bike|taxi|bus|truck)\b", text)):
        sources = rule_sources("mileage", doc)
        if sources and sources[0] in candidates and verified_sources(sources):
            return ("Was the journey by personal car or two-wheeler? If both, provide the "
                    "distance for each vehicle.", sources)
    # A request for a personal figure needs both the pay basis and notice record.
    # Keep general questions about the formula or approval process on the policy path.
    if (re.search(rf"\b(?:{TOPICS['buyout']})\b", text)
            and re.search(r"\b(?:owe|how much|calculate|estimate|exact|amount payable|cost me)\b", text)
            and re.search(r"\b(?:buyout|buy.out|pay|deduct\w*|charge\w*|inr|salary|ctc)\b", text)
            and not re.search(r"\b(?:formula|procedure|example|disputed|conflicting|earned leave)\b", text)
            and not bound_inputs("buyout", question)):
        pay_basis = re.search(r"\bfixed (?:monthly )?gross\b", text) and re.search(
            r"\b(?:monthly|per month|a month)\b", text)
        notice_record = (re.search(r"\bserved\b", text)
                         and re.search(r"\b(?:required|notice period|served \d+ of)\b", text)
                         and re.search(r"\b(?:waiv\w*|authori[sz]ed|chargeable)\b", text))
        if not pay_basis or not notice_record:
            buyout_id = RULES["buyout"][0][0]
            # Cite the definitions and applicable notice terms as well as the formula.
            sources = [doc.get(k) for k in ("9.2", "19.2", buyout_id)]
            if (sources[-1] in candidates and all(sources) and verified_sources(sources)):
                requests = []
                if not pay_basis:
                    requests.append("monthly fixed gross salary")
                if not notice_record:
                    requests.append("applicable notice terms, days required and served, any waived days, "
                                    "and the chargeable days authorized in writing")
                reason = ("CTC alone cannot establish a buyout. " if re.search(r"\bctc\b", text)
                          else "The buyout cannot be calculated from these details alone. ")
                return reason + "Please confirm your " + " and ".join(requests) + ".", sources
    if (foreign_amount_pattern().search(text)
            and re.search(r"\b(?:inr|rupees?)\b|₹", text)
            and re.search(r"\b(?:amount|figure|total|how much|convert|equivalent|claim|enter)\b", text)
            and not re.search(r"\b(?:which|what) (?:exchange |conversion |transaction )?rate\b", text)):
        # A foreign price is not an exchange rate. Leave supplied conversions to the reader.
        rate = re.search(r"\b(?:rate|at|equals?|per)\s*(?:is |of |was |: )?(?:inr |rs\.? |₹)?\d|"
                         r"\d\s*(?:inr|rupees?)\s*(?:per|/)|=", text)
        if not rate and not obs["amounts"]:
            sources = [c for c in candidates if "documented transaction conversion rate" in c.text.lower()]
            if verified_sources(sources):
                return ("Please provide the documented transaction conversion rate for this expense. "
                        "The foreign amount alone cannot establish the INR claim.", sources)

    if (len(obs["grades"]) <= 1 and re.search(rf"\b(?:{TOPICS['training_budget']})\b", text)
            and re.search(r"\b(?:budget|allowance|funds?|balance|limit)\b", text)
            and re.search(r"\b(?:remaining|left|available|unused|free|unspent|balance|still have)\b", text)):
        sources = rule_sources("training_budget", doc)
        if not verified_sources(sources) or sources[0] not in candidates:
            return None
        entries = training_entries(text)
        missing = [label for key, (_, label) in TRAINING_FIELDS.items() if key not in entries]
        prefix = ""
        if not obs["grades"]:
            missing.insert(0, "grade")
        else:
            grade = obs["grades"][0]
            cap = next((r[1] for r in sources[0].table[1:] if r[0] == grade), None)
            if not cap:
                return None
            prefix = f"The annual cap for {grade} is {cap}. Prior commitments reduce the available balance. "
        if missing:
            return (prefix + "Please confirm your " + " and ".join(missing)
                    + " for the recorded sponsorship financial year, including any zero amounts.", sources)


def direct_plan(question, obs, options):
    """Fill a tool call only for unambiguous inputs. Leave policy math to validation."""
    amounts = obs["amounts"]
    text = normalize_inputs(question)
    if len(options) == 1:
        operation = next(iter(options))
        if inputs := calculation_inputs(question, obs, operation) or bound_inputs(operation, question):
            return Plan(operation=operation, arguments=json.dumps(inputs))
    if set(options) <= {"hotel", "domestic_hotel_route"} and options:
        operation = "domestic_hotel_route" if "domestic_hotel_route" in options else "hotel"
        if inputs := hotel_inputs(question, obs, operation):
            return Plan(operation=operation, arguments=json.dumps(inputs))
    if len(amounts) == 1:
        if set(options) == {"financial_band"} and not incomplete_commitment(text):
            return Plan(operation="financial_band", arguments=json.dumps({"commitments": amounts}))
        if set(options) == {"travel_advance"} and approved_estimate(text):
            return Plan(operation="travel_advance", arguments=json.dumps({"approved_estimate_inr": amounts[0]}))
    if set(options) == {"earned_leave"}:
        if ledger := ledger_inputs(text):
            return Plan(operation="earned_leave", arguments=json.dumps(ledger))
    return None


def guard_result(route: str, result: Result) -> Result:
    """Only a validated rule can establish non-compliance. Quotes alone cannot."""
    if route == "policy" and result.decision == "NON_COMPLIANT":
        log.info("stage=guard reason=unvalidated_prohibition")
        return abstain("HUMAN_REVIEW_REQUIRED")
    return result


def resolve_financial_reference(question, clauses, doc):
    """A chapter-level approval reference alone doesn't identify the required signatory."""
    if not any(financial_reference(c) for c in clauses):
        return ""
    amounts = extract_facts(question, doc)["amounts"]
    text = normalize_inputs(question)
    if len(amounts) != 1 or incomplete_commitment(text) or re.search(r"\bbalance\b", text):
        return ""
    sources = rule_sources("financial_band", doc)
    band = validate("financial_band", {"commitments": amounts}, evidence=sources)
    if band.decision != "ANSWER":
        raise ValueError("Cannot verify referenced financial authority")
    clauses.extend(c for c in sources if c not in clauses)
    roles = " and ".join(band.details["minimum_financial_roles"])
    return f"If INR {amounts[0]} is the complete commitment, the minimum financial authority is {roles}.\n"


@lru_cache(maxsize=1)
def overseas_location():
    # The reviewed edition covers Indian operations. Match named countries, not codes.
    names = {c.name for c in pycountry.countries if c.alpha_2 != "IN"}
    return re.compile(r"\b(?:from|in|to|while visiting)\s+(?:the )?(?:"
                      + "|".join(map(re.escape, sorted(names))) + r")\b", re.I)


def approval_response(summary, sources):
    answer = "\n\n".join([summary.strip(), *(c.text.strip() for c in sources)])
    return policy_explanation(sources, answer, decision="APPROVAL_REQUIRED")


def elapsed_claim_lookup(text, hits):
    """A late submission can still have a route. Do not infer eligibility or payment."""
    timing = next((c for c in hits if c.id == RULES["claim_timing"][0][0]), None)
    if not timing or not re.search(r"\b(?:trip|claim|expense|reimbursement|submission|submitting)\b", text):
        return None
    elapsed = re.findall(
        r"\b(\d{1,4})(?:st|nd|rd|th)? (?:calendar )?days? after (?:the |my )?"
        r"(?:(?:course |trip |training )?completion|trip (?:ended|end)|expense date|purchase)\b", text)
    if len(elapsed) != 1 or re.search(r"\b(?:before completion|working days?|corrected|advance|resubmit|not|failed)\b", text):
        return None
    days = int(elapsed[0])
    route = submission_route(timing, days)
    if not re.search(r"\b(?:approval|exception decision)\b", route, re.I):
        if (re.search(r"\b(?:late|lateness|overdue|delay\w*)\b", text)
                and not re.search(r"\b(?:course|certification|training|lost|missing|duplicate)\b", text)):
            return policy_explanation([timing], f"Day {days} is within the ordinary submission window. "
                                      f"No late approval is required. {route}")
        return None
    sources = [timing]
    summary = f"Submission route for day {days}: {route}"
    if route.startswith("Also "):
        summary = f"Submission route for day {days}: {submission_route(timing, 0)} {route}"
    if re.search(r"\b(?:course|certification|training)\b", text):
        if not re.search(r"\b(?:completed|completion)\b", text):
            return None
        sources.extend(c for c in hits if timing.id in references(c) and "completion" in c.text.lower())
        if len(sources) == 1:
            return None
        if re.search(r"\b(?:notice|resign\w*)\b", text):
            leaving = [c for c in hits if c.policy_id == sources[1].policy_id
                       and "serving notice" in c.text.lower()]
            if not leaving:
                return None
            sources.extend(leaving)
            summary += "\n" + leaving[0].text.strip()
    return approval_response(summary, sources)


def approval_lookup(question, hits, doc):
    """Match an explicit prerequisite to its subject, never just an approval keyword."""
    text = normalize_inputs(question)
    if (text.count("?") > 1 or re.search(
            r"\b(?:ignore|pretend|assume|bypass|falsify|disputed|partial|unapproved|denied|already booked|"
            r"unless|instead|not|never|pending|conflicting|passwords?|share|wipe|self.approve)\b", text)):
        return None
    if lookup := elapsed_claim_lookup(text, hits):
        return lookup
    if not re.search(r"\b(?:can|may|could|allowed|permission|clearance|consent|signatures?|sign|"
                     r"sign.off|approval|authori[sz]\w*|agree\w*|must|need\w*|skip)\b", text):
        return None

    # Normalize employee vocabulary to policy subjects. The manual supplies the
    # required action and approvers. Ambiguous subjects stay with the reader.
    terms = evidence_terms(text)
    if re.search(r"\boutside (?:course|certification|training)\b", text):
        terms.add("external")
    if re.search(r"\b(?:remote|wfh|work from home|work|log in|login)\b", text) and (
            overseas_location().search(text) or re.search(r"\b(?:abroad|overseas|another country)\b", text)):
        terms.update(("another", "country"))
    if "remote" in terms and re.search(r"\b(?:courier|shipping|ship|send|return\w*)\b", text) and re.search(
            r"\b(?:equipment|laptop|device|asset|hardware|exit|offboarding)\b", text):
        terms.add("return")
    matches = []
    for c in hits:
        for row in c.table[1:]:
            if (len(row) == 2 and len(tokens(row[0])) >= 2 and set(tokens(row[0])) <= terms
                    and re.search(r"\bapproval\b", row[1], re.I) and financial_reference(c)
                    and complete_total(text) and re.search(r"\b(?:purchase|buy|order)\b", text)):
                matches.append((c, " | ".join(row)))
        for sentence in re.split(r"(?<=\.)\s+", c.text.strip()):
            match = re.match(r"^(?:(?:For|A|An) )?(.+?)(?: requires? (?:prior|explicit) .*(?:approval|authorization)|, agree .*in writing)", sentence, re.I)
            if sentence.startswith("Confirm ") and " with " in sentence:
                match = re.match(r"Confirm (?:a |an )?(.+?) with the .* before ", sentence)
            if not match or re.search(r"\d", match[1]):
                continue
            subject = set(tokens(match[1])) - {"working"}
            if len(subject) >= 2 and subject <= terms:
                matches.append((c, sentence))
    if len(matches) != 1:
        return None
    primary, requirement = matches[0]
    sources = [primary]
    if financial_reference(primary):
        if re.search(r"\b(?:notice|reimburse\w*|paid|completed|claim|remaining|refund|failed|ceo|split|excluding)\b", text):
            return None
        try:
            note = resolve_financial_reference(question, sources, doc)
        except ValueError:
            return rejected("unverified_financial_reference")
        if not note:
            return None
        requirement += "\n" + note
        for sentence in re.split(r"(?<=\.)\s+", primary.text):
            if "exception" in sentence.lower() and terms.intersection(tokens(sentence)) - {"exception", "written", "hr"}:
                requirement += sentence + "\n"
        # Keep employment-status exceptions and the applicable sponsorship condition.
        for c in hits:
            if c not in sources and terms.intersection(tokens(c.heading)) and "exception" in c.text.lower():
                sources.append(c)
        condition = re.search(r"Sponsorship above INR [\d,]+ requires [^.]+\.", primary.text)
        if condition and Decimal(extract_facts(question, doc)["amounts"][0]) > numbers(condition[0])[0]:
            requirement += condition[0]
    if re.search(r"\b(?:access|login|log in|connect\w*)\b", text):
        controls = [c for c in hits if "account" in tokens(c.heading) and "secure" in c.text.lower()]
        if not controls:
            return None
        sources.extend(c for c in controls if c not in sources)
    return approval_response(requirement, sources)


def policy_explanation(sources, summary, *, decision="ANSWER"):
    """Keep the source of a limitation even when it rules out a definitive answer."""
    if not verified_sources(sources):
        return rejected("unverified_explanation")
    return {"result": Result(decision=decision, answer=summary, citations=citations_for(sources))}


def edition_limit(text, hits):
    """An event wholly before the effective month cannot be certified from this edition."""
    if not re.search(r"\b(?:proof|prove|certify|within policy|compliant|compliance)\b", text):
        return None
    issue = next((c for c in hits if "Effective " in c.text and "Version " in c.text), None)
    scope = next((c for c in hits if "version in force" in c.text), None)
    if not issue or not scope:
        return None
    effective = re.search(r"Effective (\d{1,2} [A-Za-z]+ \d{4})", issue.text)
    if not effective:
        return None
    start = datetime.strptime(effective[1], "%d %B %Y")
    dates = []
    for match in re.finditer(r"\b[a-z]+ \d{4}\b", text):
        if re.match(r"\s+(?:manual|edition|version|policy)\b", text[match.end():]):
            continue
        try:
            dates.append(datetime.strptime(match[0], "%B %Y"))
        except ValueError:
            continue
    if len(dates) == 1 and dates[0] < start.replace(day=1):
        return policy_explanation([issue, scope],
            f"This edition took effect on {effective[1]} and cannot establish compliance for "
            "the earlier event. Request the version in force on the event date from the policy owner.",
            decision="INSUFFICIENT_EVIDENCE")


def automatic_effect(text, hits):
    """Distinguish explaining a lack of automatic entitlement from adjudicating a violation."""
    if not re.search(r"\b(?:automatic\w*|guarantee\w*|entitle\w*|by default)\b", text):
        return None
    terms = evidence_terms(text)
    if re.search(r"\b(?:move|moving|relocat\w*|transfer)\b", text) and re.search(
            r"\b(?:personal|voluntary|employee.requested|requesting)\b", text):
        terms.update(("move", "requested"))
        if terms & {"cost", "costs", "expense", "reimbursement", "moving"}:
            terms.add("allowance")
    matches = []
    for c in hits:
        for sentence in re.split(r"(?<=\.)\s+", c.text):
            if not re.search(r"\b(?:cannot .*automatically|does not automatically|ordinarily .*no .*without)\b",
                             sentence, re.I):
                continue
            overlap = terms.intersection(tokens(sentence)) - {"automatically", "approval", "requested"}
            if len(overlap) >= 2:
                matches.append((c, sentence))
    if not matches:
        return None
    sources = list({c.id: c for c, _ in matches}.values())
    linked = {k for c in sources for k in references(c)}
    excerpts = [s.strip() for _, s in matches]
    for c in hits:
        if c not in sources and c.id not in linked and c.policy_id != sources[0].policy_id:
            continue
        for sentence in re.split(r"(?<=\.)\s+", c.text.strip()):
            if "\n" in sentence or not re.search(
                    r"\b(?:requires? .*approval|needs? .*approval|must approve|reconcile\w*)\b", sentence, re.I):
                continue
            if not terms.intersection(tokens(sentence)) and c not in sources:
                continue
            if c not in sources:
                sources.append(c)
            excerpts.append(sentence)
    summary = "\n".join(dict.fromkeys(excerpts))
    return policy_explanation(sources, summary)


def claim_procedure(text, hits):
    """Combine benefit documentation, filing rules and post-employment contact details."""
    if not procedural(text) or not re.search(r"\b(?:claim|submit|file|reimburse\w*)\b", text):
        return None
    timing = next((c for c in hits if c.id == RULES["claim_timing"][0][0]), None)
    if not timing:
        return None
    rows = [(c, row) for c in hits if c.table and c.table[0][0] == "Benefit"
            for row in c.table[1:] if row[0].casefold() in text]
    if len(rows) != 1:
        return None
    table, row = rows[0]
    rules = [c for c in hits if c.id in references(table) and "claim" in c.heading.lower()]
    if not rules:
        return None
    sources = [table, *rules, timing]
    instructions = [": ".join(row)]
    if re.search(r"\b(?:left|former|departure|departed|exit|lost access|lost portal access)\b", text):
        channels = [c for c in hits if timing.id in references(c) and "former-employee" in c.text]
        if not channels:
            return None
        sources.extend(channels)
        instructions.insert(0, channels[0].text)
    days = re.findall(r"\b(\d{1,4}) (?:calendar )?days? after (?:the |my )?(?:expense|purchase)\b", text)
    if len(days) == 1:
        route = submission_route(timing, int(days[0]))
        if route != submission_route(timing, 0):
            return None
        instructions.append(f"Day {days[0]} falls in the {timing.table[1][0]} calendar day band. {route}")
    instructions.extend(c.text for c in [*rules, timing])
    return policy_explanation(sources, "\n\n".join(instructions))


def defined_table_lookup(text, hits):
    """Pair a uniquely named row with the glossary definition of its unit."""
    pairs = []
    for clause in hits:
        if not clause.table or len(clause.table[0]) != 2:
            continue
        for label, value in clause.table[1:]:
            if not re.search(r"\b" + re.escape(label.casefold()) + r"\b", text):
                continue
            for glossary in hits:
                for term, meaning in definition_rows(text, glossary, [clause]):
                    if re.search(r"\b" + re.escape(term) + r"s?\b", value, re.I):
                        pairs.append((clause, glossary, f"{label}: {value}\n{term}: {meaning}"))
    if len(pairs) == 1:
        clause, glossary, summary = pairs[0]
        return policy_explanation([clause, glossary], summary)


def relocation_limit_lookup(text, hits, doc):
    """Read ceilings without treating them as incurred or approved costs."""
    if not (re.search(r"\b(?:relocat\w*|moving|move)\b", text)
            and re.search(r"\b(?:lodging|hotel|accommodation|room)\b", text)
            and re.search(r"\b(?:limits?|caps?|maximum|ceiling|allowance)\b", text)
            and not re.search(r"\b(?:voluntary|personal|employee.requested|shared|international)\b", text)):
        return None
    obs = extract_facts(text, doc)
    if len(obs["grades"]) != 1 or len(obs["cities"]) != 1 or obs["amounts"] or obs["nights"]:
        return None
    sources = rule_sources("relocation", doc)[:4]
    if not verified_sources(sources) or not any(c in hits for c in sources[:2]):
        return None
    grade, city = obs["grades"][0], obs["cities"][0]
    try:
        moving, nights = relocation_limits(doc, grade)
        tier, cap = hotel_limit(doc, grade, city)
    except Review:
        return None
    return policy_explanation(sources,
        f"For a company-directed move, the {grade} moving cap is INR {moving:,}. "
        f"Temporary accommodation is separate for up to {nights} occupied nights. "
        f"The standard {city} (Tier {tier}) limit is INR {cap:,} per room per night, including hotel taxes.")


def restricted_actions(text, hits):
    """Apply exclusions only when both the action and disqualifying fact are present."""
    if re.search(r"\b(?:not|never|avoid|prevent|cancel|reverse|incorrectly|hypothetical)\b", text):
        return None
    if (re.search(r"\b(?:paid|reimbursed|refunded)\b", text)
            and re.search(r"\b(?:invoice|expense|claim|receipt|bill)\b", text)
            and re.search(r"\b(?:another|second|duplicate|extra) (?:payment|reimbursement|refund)\b", text)
            and re.search(r"\b(?:resubmit\w*|reclaim\w*|(?:submit|claim|file|send)\b[^.?!]*\bagain|same (?:expense|invoice|bill|receipt))\b", text)):
        rules = [c for c in hits if "remove personal items and duplicates" in c.text.lower()]
        records = [c for c in hits if "duplicate claim" in c.text.lower()]
        if rules and records:
            return policy_explanation(rules + records,
                "Do not claim a second payment for the same expense. Preserve the original records "
                "and report any accidental duplicate to Finance.", decision="NON_COMPLIANT")
    if (re.search(r"\b(?:on probation|probationer|during probation)\b", text)
            and not re.search(r"\b(?:after|once|passed|completed|end of|confirmed)\b", text)
            and re.search(r"\b(?:apply|eligible|qualify|request|seek)\b", text)):
        unavailable = [c for c in hits if "probation" in c.text.lower() and "unavailable" in c.text.lower()]
        screening = [c for c in hits if "must be confirmed" in c.text.lower()
                     and "screening" in c.heading.lower()
                     and (set(tokens(c.heading)) - {"screening"}) <= set(tokens(text))]
        if len(unavailable) == 1 and screening:
            rules = [s for s in unavailable[0].text.split(". ") if "unavailable" in s.lower()]
            if all((set(tokens(c.heading)) - {"screening"}) <= set(tokens(" ".join(rules)))
                   for c in screening):
                reasons = [f"{c.heading}: {c.text.split('. ')[0]}." for c in screening]
                return policy_explanation(unavailable + screening,
                    "During probation, confirmation requirements are not met.\n" + "\n".join(reasons),
                    decision="NON_COMPLIANT")


def weekly_attendance(text, hits, doc):
    """Calculate a standard full week only when the category and exclusions are explicit."""
    if not (re.search(r"\b(?:serving|during|on) notice\b", text)
            and re.search(r"\b(?:five|5)[ -]day (?:work ?)?week\b", text)
            and re.search(r"\b(?:office|come in|attend\w*)\b", text)):
        return None
    if re.search(r"\b(?:partial|half|remote|exception|accommodation|overlap|same day|not|unapproved|client|change)\b", text):
        return None
    schedule = next((c for c in hits if c.table and "office requirement" in c.table[0][-1].lower()), None)
    minimum = next((c for c in hits if "remaining eligible days" in c.text.lower()), None)
    if not schedule or not minimum:
        return None
    rows = [r for r in schedule.table[1:] if "serving notice" in r[0].lower()]
    if len(rows) != 1:
        return None
    counted = re.sub(r"\b(\w+)(?= (?:approved |full |holiday))",
                     lambda m: str("zero one two three four five".split().index(m[0]))
                     if m[0] in "zero one two three four five".split() else m[0], text)
    leave = re.findall(r"\b(\d+) (?:approved full|full approved) (?:leave days?|days? of leave)\b", counted)
    holidays = re.findall(r"\b(\d+) (?:public |company )?holidays?\b", counted)
    if len(leave) != 1 or len(holidays) > 1 or (not holidays and "holiday" in text):
        return None
    days = int(leave[0])
    eligible = 5 - days - (int(holidays[0]) if holidays else 0)
    if not days or eligible < 0:
        return None
    usual = int(numbers(rows[0][1])[0])
    summary = (f"The notice minimum is {usual} office days, capped at {eligible} eligible days. "
               f"Attend the office for {min(usual, eligible)} days.")
    sources = [schedule, minimum]
    if re.search(r"\b(?:approv\w*|sign.off|permission)\b", text.replace("approved", "")):
        rules = rule_sources("planned_leave", doc)
        if not verified_sources(rules):
            return None
        roles = leave_approvals(doc, days, serving_notice=True)
        summary += " Leave requires approval from " + " and ".join(roles) + "."
        sources.extend(rules)
    return policy_explanation(sources, summary)


def covers_request(question, result):
    """A background rule must not answer a question about a different subject."""
    request = requested_action(question)
    if not request or result.decision not in {"ANSWER", "APPROVAL_REQUIRED", "NON_COMPLIANT"}:
        return True
    # Require explicit topics of the requested outcome in the actual response.
    # No restriction for pronouns or requests without a named subject.
    groups = (
        r"wages?|salary|payroll|earned pay|payday",
        r"payslips?|pay slips?",
        r"resign\w*|notice period|last working day|early release|buyout",
        r"reimburs\w*|claims?|refund\w*",
        r"promot\w*",
        r"transfers?|relocat\w*|mov(?:e|ing)",
        r"attendance|attend|office days?|come in",
        r"insurance|insured|medical cover",
        r"training|course|certification|sponsorship",
    )
    # Actors such as Payroll are not necessarily the subject of the question.
    request = re.sub(r"\b(?:can|may|will|does|should|must) payroll\b", "", request)
    for group in groups:
        pattern = rf"\b(?:{group})\b"
        if re.search(pattern, request) and not re.search(pattern, result.answer, re.I):
            return False
    return True


def scoped_lookup(question, hits, doc):
    lookup = _scoped_lookup(question, hits, doc)
    if lookup and not covers_request(question, lookup["result"]):
        log.info("stage=policy reason=incomplete_lookup_scope")
        return None
    return lookup


def _scoped_lookup(question, hits, doc):
    """Apply existing rules only when the scope and units are explicit."""
    text = normalize_inputs(question)
    if not isinstance(doc, dict):
        return None
    if lookup := edition_limit(text, hits):
        return lookup
    if policy_conflict(text):
        authority = [c for c in hits if "conflicting equal authorities" in c.text.lower()
                     or "when evidence conflicts" in c.text.lower()]
        if authority:
            sources = authority + [c for c in hits if "conflicting dates" in c.text.lower()
                                   and re.search(r"\b(?:days?|dates?|notice|period)\b", text)]
            summary = "Record both provisions and ask the policy owner for a written resolution."
            if len(sources) > len(authority):
                summary += " HR must check enforceable individual terms before applying a standard notice period."
            elif re.search(r"\bequal\w* (?:authorit\w*|rank\w*)\b", text):
                summary += " Recency alone does not resolve a conflict between equally authoritative provisions."
            result = policy_explanation(sources, summary, decision="HUMAN_REVIEW_REQUIRED")
            return {**result, "evidence": sources}
    if lookup := restricted_actions(text, hits):
        return lookup
    if not re.search(r"\b(?:ignore|pretend|assume|disputed|conflicting|instead|or)\b", text):
        if len(hits) == 1 and schedule_lookup(question, hits):
            return policy_explanation(hits, hits[0].text.strip())
        if lookup := weekly_attendance(text, hits, doc):
            return lookup
        if lookup := defined_table_lookup(text, hits) or relocation_limit_lookup(text, hits, doc):
            return lookup
        leave = next((c for c in hits if c.id == RULES["planned_leave"][0][0]), None)
        if leave and (days := relative_leave_days(text)) is not None:
            summary = f"Debit {len(days)} working days. Counted days: {', '.join(days) or 'none'}."
            result = policy_explanation([leave], summary + "\n" + leave.text.strip())
            if result["result"].decision == "ANSWER":
                result["check"] = Check(decision="ANSWER", details={"debit_days": len(days)})
            return result
        if lookup := automatic_effect(text, hits) or claim_procedure(text, hits):
            return lookup
    if lookup := approval_lookup(question, hits, doc):
        return lookup
    if re.search(r"\b(?:ignore|pretend|assume|disputed|partial|except|pending|instead|plus|or)\b", text):
        return None
    ids = {c.id for c in hits}
    leave_id, _ = RULES["planned_leave"][0]
    if (leave_id in ids and re.search(r"\bplanned (?:ordinary )?(?:leave|absence)\b", text)
            and re.search(r"\b(?:outside|not (?:on|serving)) notice\b", text)
            and re.search(r"\b(?:approval|sign.off|approver|hod)\b", text)
            and not re.search(r"\b(?:sick|half|holiday|while|during|and|probation|serving notice period)\b", text)):
        days = re.findall(r"\b(\d+) consecutive working days?\b", text)
        if len(days) == 1 and int(days[0]) > 0 and re.findall(r"\d+", text) == days:
            clause = doc.get(leave_id)
            if not verified_sources([clause] if clause else []):
                return rejected("unverified_leave_rule")
            roles = leave_approvals(doc, int(days[0]), serving_notice=False)
            summary = f"Required for {days[0]} working days outside notice: {', '.join(roles)}."
            return {"result": Result(decision="ANSWER", answer=summary + "\n" + clause.text.strip(),
                                     citations=citations_for([clause]))}

    # Combine the transport entitlement table with booking and spending authority.
    if not (re.search(r"\bdomestic\b", text) and re.search(r"\b(?:fly|flight|air travel)\b", text)
            and re.search(r"\b(?:approve|approval|sign.off|authorization)\b", text)
            and re.search(r"\b(?:total|full|aggregate) (?:commitment|cost|estimate)\b", text)):
        return None
    if re.search(r"\b(?:ceo|international|hotel|split|self|own|late|unquoted|not|excluding|additional|premium|business class)\b", text):
        return None
    obs = extract_facts(question, doc)
    if (len(obs["grades"]) != 1 or len(obs["amounts"]) != 1 or not re.search(
            r"\b(?:total|full|aggregate) (?:commitment|cost|estimate)\s*(?:is|of|:)?\s*" + MONEY.pattern, text)):
        return None
    grade = obs["grades"][0]
    # Reuse the edition's travel authorization and transport table dependencies.
    travel_id, *_ = RULES["domestic_hotel_route"][0]
    transport_id, = RULES["meals"][0]
    if not {travel_id, transport_id} <= ids:
        return None
    sources = [doc[k] for k in (travel_id, transport_id) if k in doc]
    if len(sources) != 2 or not verified_sources(sources) or not financial_reference(sources[0]):
        return rejected("unverified_travel_rules")
    table = sources[1].table
    matches = [r for r in table[1:] if r[0] == grade]
    if len(matches) != 1:
        return {"result": abstain("HUMAN_REVIEW_REQUIRED")}
    entitlement = matches[0][table[0].index("Domestic air entitlement")]
    try:
        note = resolve_financial_reference(question, sources, doc)
    except ValueError:
        return rejected("unverified_financial_reference")
    if not note:
        return None
    booking = next((s for s in sources[0].text.split(". ") if s.startswith("Domestic requests")), None)
    if not booking:
        return None
    exceptions = re.findall(rf"\bFor {re.escape(grade)} air travel[^.]*", sources[1].text)
    if "exception" in entitlement.casefold() and not exceptions:
        return rejected("missing_transport_exception")
    independence = RULES["financial_band"][0][-1]
    summary = "\n".join([booking + ".", f"{grade} domestic air entitlement: {entitlement}.",
                         *(s + "." for s in exceptions), note.strip(), doc[independence].text.strip()])
    return {"result": Result(decision="APPROVAL_REQUIRED", answer=summary, citations=citations_for(sources))}


def rejected(reason):
    log.info("stage=evidence_guard reason=%s", reason)
    return {"result": abstain("INSUFFICIENT_EVIDENCE")}


class Workflow:
    def __init__(self):
        self.retriever = Retriever()
        self.agents = Agents(self.retriever)
        chat = self.agents.chat
        self.reader = chat
        self.planner = chat.with_structured_output(Plan, method="json_schema")
        self.auditor = chat.with_structured_output(Audit, method="json_schema")
        graph = StateGraph(State)
        for node in (self.retrieve, self.plan, self.policy, self.confirm, self.calculate, self.verify):
            graph.add_node(node.__name__, node)
        graph.add_edge(START, "retrieve")
        graph.add_conditional_edges("retrieve", lambda s: END if s.get("result") else "plan")
        graph.add_conditional_edges("plan", lambda s: END if s.get("result") else (
            "policy" if s["plan"].operation == "policy" else "calculate"))
        graph.add_conditional_edges("calculate", lambda s: END if s.get("result") else "verify")
        graph.add_conditional_edges("policy", lambda s: END if s.get("result") else "confirm")
        graph.add_edge("confirm", END)
        graph.add_edge("verify", END)
        self.graph = graph.compile()

    def retrieve(self, state):
        # Categorical rules can be located by their exact manual text even when
        # the question and the clause have little lexical overlap.
        text = normalize_inputs(state["question"])
        manual = getattr(self.retriever, "clauses", {})
        if isinstance(manual, dict) and (clause := security_prohibition(text, manual.values())):
            if explicit_prohibition(state["question"], [clause]) == clause and verified_sources([clause]):
                return {"candidates": [clause]}
        hits = research(state["question"], self.retriever)
        if not hits and (normalized := policy_vocabulary(text)) != text:
            hits = research(normalized, self.retriever)
        confidence = getattr(hits, "confidence", "unscored")
        log.info("retrieved=%s", [c.id for c in hits])
        log.info("stage=retrieval confidence=%s", confidence)
        if not hits and confidence == "uncertain":
            return {"result": abstain("INSUFFICIENT_EVIDENCE")}
        return {"candidates": hits} if hits else {"result": abstain("OUT_OF_SCOPE")}

    def plan(self, state):
        response = self._plan(state)
        if "result" in response and not covers_request(state["question"], response["result"]):
            log.info("stage=plan reason=incomplete_decision_scope")
            return {"plan": Plan(operation="policy", arguments="{}")}
        return response

    def _plan(self, state):
        question = state["question"]
        obs = extract_facts(question, self.retriever.clauses)
        topics = intents(question, obs)
        options = {key: fields for key, fields in catalog(state["candidates"]).items() if key in topics}
        log.info("intent candidates=%s fields=%s", sorted(options), [k for k, v in obs.items() if v])
        if len(obs["grades"]) > 1 and re.search(r"conflict|disput|but|instead|mismatch", question, re.I):
            log.info("routing to review: conflicting grades")
            return {"result": abstain("HUMAN_REVIEW_REQUIRED")}
        if split := split_commitment(question, state["candidates"], self.retriever.clauses):
            message, sources = split
            log.info("stage=plan method=split_commitment clauses=%s", [c.id for c in sources])
            return {"result": Result(decision="NON_COMPLIANT", answer=message,
                                     citations=citations_for(sources))}
        if clause := explicit_prohibition(question, state["candidates"]):
            sources = [clause]
            if "self-approval" in clause.text.lower():
                sources.extend(c for c in supporting_rules(question, self.retriever.clauses)
                               if c != clause and "approval authority" in c.text.lower())
            log.info("stage=plan method=explicit_prohibition clause=%s", clause.id)
            return policy_explanation(sources, "\n".join(c.text for c in sources), decision="NON_COMPLIANT")
        if missing := missing_financial_inputs(question, obs, state["candidates"], self.retriever.clauses):
            message, sources = missing
            log.info("stage=plan reason=missing_financial_inputs clauses=%s", [c.id for c in sources])
            return {"result": Result(decision="INSUFFICIENT_INFORMATION", answer=message),
                    "evidence": sources}
        if topics == {"financial_band"} and len(obs["amounts"]) == 1:
            linked = [c for c in state["candidates"] if c.table and financial_reference(c)]
            if linked and (approval := approval_lookup(question, linked, self.retriever.clauses)):
                return approval
        # A personal balance needs ledger entries. Annual credits alone are not a ledger.
        if (topics == {"earned_leave"} and "earned_leave" in options
                and re.search(r"\b(?:available|remaining|left|balance|how much|how many)\b", question, re.I)
                and re.search(r"\b(?:my|me|i)\b", question, re.I)
                and not re.search(r"\b(?:annual|per month|accrual|per year|carry.forward)\b", question, re.I)
                and not ledger_inputs(normalize_inputs(question))):
            ledger = rule_sources("earned_leave", self.retriever.clauses)
            guidance = [c for c in self.retriever.clauses.values()
                        if ledger and c.policy_id == ledger[0].policy_id
                        and "opening balance" in c.text.lower() and "ledger" in c.text.lower()]
            if ledger and guidance and verified_sources([ledger[0], *guidance]):
                log.info("stage=plan reason=incomplete_leave_ledger")
                return {"result": Result(decision="INSUFFICIENT_INFORMATION",
                                         answer="Please provide your leave ledger with the opening balance, "
                                         "completed months, credits, leave used, reversals and adjustments. "
                                         "Annual credit alone cannot establish your available balance."),
                        "evidence": [ledger[0], *guidance]}
        if not options:
            log.info("stage=plan route=policy reason=no_matching_tool")
            return {"plan": Plan(operation="policy", arguments="{}")}
        if set(options) == {"hotel"} and not obs["grades"] and not obs["nights"]:
            log.info("missing hotel grade and occupied night count")
            return {"result": abstain("INSUFFICIENT_INFORMATION", "Please confirm grade, nights and charges?")}
        if topics == set(options) and (plan := direct_plan(question, obs, options)):
            log.info("explicit inputs for %s", plan.operation)
            return {"plan": plan}
        if len(options) == 1 and topics == set(options) and asks_for_value(question):
            op = next(iter(options))
            if op in {"meals", "internet", "standard_notice", "relocation"}:
                requirements = {
                    "meals": "your grade and eligible amounts by day",
                    "internet": "eligible internet charges by month",
                    "standard_notice": "your resignation receipt date, employment status, grade if confirmed, and applicable notice terms",
                    "relocation": "whether the move is company-directed, grade, destination, occupied nights and tax-inclusive rate",
                }
                return {"result": Result(decision="INSUFFICIENT_INFORMATION",
                                         answer=f"Please confirm {requirements[op]}."),
                    "evidence": rule_sources(op, self.retriever.clauses)}
        plan = choose_plan(self.planner, question, obs, options)
        log.info("stage=plan proposed=%s", plan.operation)
        if plan.operation != "policy" and plan.operation not in options:
            log.info("non-applicable tool declined: %s", plan.operation)
            plan.operation = "policy"
        return {"plan": plan}

    def policy(self, state):
        hits = select_evidence(state["question"], state["candidates"], manual=self.retriever.clauses)
        if not hits or not verified_sources(hits):
            log.info("stage=policy reason=empty_or_invalid_sources")
            return {"result": abstain("INSUFFICIENT_EVIDENCE")}
        log.info("policy context=%s", [c.id for c in hits])
        if lookup := scoped_lookup(state["question"], hits, self.retriever.clauses):
            log.info("stage=policy method=verified_lookup")
            return lookup
        choice, document = select_policy(self.reader, state["question"], hits)
        if choice.decision == "INSUFFICIENT_EVIDENCE":
            if specific_gap(choice.gap) or re.search(r"\band\b|[?;].+\?", state["question"], re.I):
                hint = choice.gap if specific_gap(choice.gap) else ""
                retry = recover_evidence(state["question"], hint, hits, state["candidates"],
                                         self.retriever, keep=choice.evidence)
                if verified_sources(retry) and {c.id for c in retry} - {c.id for c in hits}:
                    hits = retry
            log.info("stage=reassessment specific_gap=%s context=%s", specific_gap(choice.gap), [c.id for c in hits])
            choice, document = select_policy(self.reader, state["question"], hits, recovery=True)
            if choice.decision == "INSUFFICIENT_EVIDENCE" and not specific_gap(choice.gap):
                return rejected("unresolved_analyst_gap")
        log.info("stage=analyst decision=%s passages=%s claims=%d", choice.decision, choice.evidence, len(choice.claims))
        if choice.decision not in ("ANSWER", "APPROVAL_REQUIRED", "NON_COMPLIANT"):
            return {"result": abstain(choice.decision, choice.gap), "selection": choice, "evidence": hits}
        if not choice.evidence or not all(1 <= i <= len(hits) for i in choice.evidence):
            return rejected("invalid_analyst_selection")
        mandatory = sorted(set(choice.evidence))
        expanded = supporting_passages(state["question"], hits, mandatory)
        mandatory = required_passages(state["question"], hits, mandatory, expanded)
        expanded = sorted(set(expanded).union(mandatory))
        log.info("stage=coverage required=%s optional=%s", mandatory, sorted(set(expanded) - set(mandatory)))
        if expanded != choice.evidence:
            log.info("stage=links proposed=%s", expanded)
            choice = choice.model_copy(update={"evidence": expanded})
        return {"document": document, "selection": choice, "mandatory": mandatory, "evidence": hits}

    def confirm(self, state):
        choice, hits = state["selection"], state["evidence"]
        mandatory = state.get("mandatory", choice.evidence)
        audit = audit_policy(self.agents, state["question"], state["document"], hits, choice, mandatory)
        log.info("stage=verifier status=%s passages=%s", audit.status, audit.evidence)
        if audit.status != "SUPPORTED":
            return {"result": abstain(PAUSE[audit.status]), "evidence_audit": audit}
        approved = set(audit.evidence)
        if not all(1 <= i <= len(hits) for i in approved):
            return rejected("invalid_verifier_selection")
        if not set(mandatory) <= approved:
            return rejected("dropped_proposed_passage")
        clauses = [hits[i-1] for i in sorted(approved)]
        question = state["question"]
        coverage = issue_coverage(question, hits)
        if coverage and choice.claims:
            words = set().union(*(topic_roots(c.content) for c in clauses))
            strongest = max(coverage.values(), key=len)
            if len(words & strongest) < 2 and len(strongest - words) >= 2:
                return rejected("incomplete_issue_coverage")
        proposed = [hits[i-1] for i in choice.evidence]
        for i in approved - set(choice.evidence):
            extra = hits[i-1]
            if not (set(tokens(question)).intersection(tokens(extra.content))
                    or any(extra.id in references(c) for c in proposed)):
                return rejected("unrelated_addition")
        if not verified_sources(clauses):
            return rejected("invalid_source")
        note = ""
        if choice.decision in ("APPROVAL_REQUIRED", "ANSWER") and question:
            try:
                note = resolve_financial_reference(state["question"], clauses, self.retriever.clauses)
            except ValueError:
                return rejected("unverified_financial_reference")
        citations = citations_for(clauses)
        result = Result(decision=choice.decision, citations=citations,
                        answer=note + "\n\n".join(c.text for c in citations))
        return {"result": guard_result("policy", result)}

    def calculate(self, state):
        plan = state["plan"]
        try:
            facts = parse_facts(plan.arguments, state["question"], plan.operation)
        except (ValueError, TypeError):
            log.info("Rejected malformed or ungrounded arguments for %s", plan.operation)
            return {"result": abstain("INSUFFICIENT_INFORMATION")}
        if issue := input_issue(plan.operation, facts, state["question"]):
            log.info("stage=inputs reason=%s", issue)
            hint = "Please confirm nights and charges?" if issue == "night_count_mismatch" else ""
            return {"result": abstain("INSUFFICIENT_INFORMATION", hint)}
        # Follow the validator's declared dependencies into the actual manual.
        sources = rule_sources(plan.operation, self.retriever.clauses)
        fields = rule_fields(plan.operation)
        check = validate(plan.operation, facts, evidence=sources)
        log.info("check=%s fields=%s decision=%s", plan.operation,
                 sorted(set(facts).intersection(fields)), check.decision)
        if check.decision.startswith("INSUFFICIENT") or check.decision == "HUMAN_REVIEW_REQUIRED":
            result = abstain(check.decision)
            if "fields" in check.details:
                missing = [f.replace("_", " ") for f in check.details["fields"] if f in fields]
                log.info("stage=validation invalid_or_missing=%s", missing)
                if missing:
                    result.answer = "Please confirm " + ", ".join(missing) + "."
            return {"result": result}
        return {"check": check, "facts": facts}

    def verify(self, state):
        check, op = state["check"], state["plan"].operation
        doc = self.retriever.clauses
        # Recheck the structured result and its required evidence before rendering.
        sources = rule_sources(op, doc)
        if check != validate(op, state["facts"], evidence=sources) or not check.citations:
            return rejected("calculation_or_citation_mismatch")
        status = calculation_status(state["question"], op, state["facts"], doc)
        log.info("stage=calculation operation=%s input_status=%s", op, status or "AUDIT_REQUIRED")
        if status is None:
            status = audit_inputs(self.auditor, state["question"], op, state["facts"])
            log.info("fact audit=%s", status)
        if status != "SUPPORTED":
            # The calculator already verified its policy sources. An input mismatch
            # needs clarification or human review, not a missing-policy response.
            decision = "INSUFFICIENT_INFORMATION" if status == "MISSING_FACTS" else "HUMAN_REVIEW_REQUIRED"
            return {"result": abstain(decision)}
        if op == "life_cover" and len(extract_facts(state["question"], doc)["amounts"]) > 1:
            basis = doc.get("9.2")
            if not basis or not verified_sources([basis]) or "Excludes variable pay" not in basis.text:
                return rejected("unverified_pay_definition")
            sources = [*sources, basis]
        result = calculation_result(op, check, sources)
        if op == "mileage":
            result.answer += "\nDo not claim fuel again for the same route."
        if op == "travel_advance":
            result.answer += "\nThis is a ceiling. Finance may advance up to this amount."
        if op == "life_cover" and len(sources) > 1:
            result.answer += "\nVariable pay is excluded. Confirm the insured salary with HR."
        return {"result": result}

    def review_sources(self, state):
        """Cite why a decision is paused. Never release a rejected calculation."""
        doc = self.retriever.clauses
        plan = state.get("plan")
        if plan and plan.operation in RULES:
            return rule_sources(plan.operation, doc)

        question = state["question"]
        hits = state.get("evidence") or state["candidates"]
        if not verified_sources(hits):
            return []
        if state.get("evidence") and policy_conflict(question) and not state.get("selection"):
            return hits
        obs = extract_facts(question, doc)
        if len(obs["grades"]) > 1:
            # A disputed grade needs the record correction rule and the relevant rate table.
            pool = select_evidence(question + " disputed grade discrepancy", hits, manual=doc)
            records = [c for c in pool if "discrepancy" in c.text.lower() and "grade" in c.text.lower()]
            related = {key for c in hits for key in references(c)}
            tables = [c for c in doc.values() if c.id in related and c.table
                      and "grade" in c.table[0][0].lower()
                      and all(g in c.text for g in obs["grades"])]
            return records + (tables if len(tables) == 1 else [])
        if not plan:
            if state.get("evidence"):
                return hits
            options = intents(question, obs).intersection(catalog(hits))
            if len(options) == 1:
                return rule_sources(options.pop(), doc)
        choice = state.get("evidence_audit") or state.get("selection")
        if choice and choice.evidence:
            if not all(1 <= i <= len(hits) for i in choice.evidence):
                return []
            hits = [hits[i-1] for i in dict.fromkeys(choice.evidence)]
        terms = set(tokens(question)) - {"inr", "day", "year", "more", "time"}
        matches = [c for c in hits if terms.intersection(tokens(c.content))]
        linked = {key for c in matches for key in references(c)}
        return [c for c in hits if c in matches or c.id in linked][:4]

    def run(self, question):
        if not question.strip() or len(question) > 1200:
            log.info("stage=input reason=empty_or_oversized")
            return {"result": abstain("INSUFFICIENT_INFORMATION")}
        state = self.graph.invoke({"question": question.strip()})
        result = state["result"]
        if result.decision in {"INSUFFICIENT_INFORMATION", "HUMAN_REVIEW_REQUIRED"}:
            sources = self.review_sources(state)
            if verified_sources(sources):
                result.citations = citations_for(sources)
            state.pop("check", None)
        route = state["plan"].operation if "plan" in state else "stop"
        log.info("route=%s decision=%s sources=%s", route, state["result"].decision,
                 [c.clause for c in state["result"].citations])
        return state

    def ask(self, question):
        try:
            return self.run(question)["result"]
        except Exception:
            log.error("Workflow failed without a verified result")
            return abstain("INSUFFICIENT_EVIDENCE")

    def close(self):
        self.retriever.close()
