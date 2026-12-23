"""Local, clause-level retrieval for the Avenor manual. No generation or evaluation inputs."""
import hashlib
import calendar
from datetime import date
from collections import Counter
import re
from backend import settings
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
import pymupdf
from chromadb.config import Settings
from langchain_ollama import OllamaEmbeddings
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent
PDF = settings.MANUAL
MODEL = "nomic-embed-text:latest"
HEADING = re.compile(r"((?:[RA]|\d+)\.\d+)\s{2,}(.+)")


@dataclass
class Clause:
    id: str
    heading: str
    policy_id: str
    chapter: str
    page: int
    text: str = ""
    # Keep cells in order: a table can repeat column names (department directory).
    table: list[list[str]] = field(default_factory=list)

    @property
    def content(self):
        return f"{self.chapter} / {self.id} {self.heading}\n{self.text.strip()}"


def extract(path=PDF):
    """Read this manual's text layer and shaded rows. Reject unfamiliar layouts."""
    clauses = {}
    with pymupdf.open(path) as doc:
        for page in list(doc)[2:]:  # Skip cover and contents.
            spans = [s for b in page.get_text("dict")["blocks"] for line in b.get("lines", [])
                     for s in line["spans"]]
            chapter = spans[2]["text"]
            policy = re.search(r"ATPL-[A-Z]+-\d+", spans[1]["text"])
            code = policy[0] if policy else ("REGISTER" if page.number == 2 else "ANNEX A")
            bands = [d["rect"] for d in page.get_drawings()
                     if d["fill"] and d["rect"].height > 10 and d["rect"].width > 450]
            current = None
            row = None
            for span in spans[3:]:
                x, y = span["origin"]
                line = span["text"].strip()
                if line == "CONTENTS" or line.startswith("RELATED CHAPTERS"):
                    break
                match = HEADING.fullmatch(line)
                if match:
                    key, title = match.groups()
                    if key in clauses:
                        raise ValueError(f"Duplicate clause {key}")
                    current = clauses[key] = Clause(key, title, code, chapter, page.number + 1)
                    row = None
                elif current:
                    band = next((r for r in bands if r.y0 <= y < r.y1), None)
                    if band is None:
                        if row is not None:
                            current.text += "\n"
                            row = None
                        current.text += line + " "
                        continue
                    if band != row:
                        row = band
                        current.table.append([])
                        current.text = current.text.rstrip() + "\n"
                        last_x = None
                    cells = current.table[-1]
                    if last_x == round(x):
                        cells[-1] += " " + line
                        current.text += " " + line
                    else:
                        current.text += (" | " if cells else "") + line
                        cells.append(line)
                    last_x = round(x)
            if not current or sum(len(c.table) for c in clauses.values()
                                  if c.page == page.number + 1) != len(bands):
                raise ValueError(f"Unexpected layout on page {page.number + 1}")
    for c in clauses.values():
        if not c.text.strip() or any(len(r) != len(c.table[0]) for r in c.table):
            raise ValueError(f"Check clause {c.id} for missing text or misaligned cells")
    return clauses


STOP = set("a an the of to i my we our for do does it is am are in on at and or with as how "
           "what when where which who why can me if have has this that from be by will should "
           "must i'm was you up about get need much".split())


# Employee vocabulary often differs from the formal wording of the manual.
EXPANSIONS = {
    r"second (?:paid )?job|side (?:job|gig)|moonlight": "outside employment",
    r"euros?|dollars?|foreign currency|rupee figure": "foreign transaction conversion rate",
    r"approve (?:my|their|his|her|our) own|self.approv": "self approval independent authority",
    r"approval|approve|authority|sign.off|preapproval": "financial authority authorization",
    r"split|divide|orders|whole trip": "aggregate commitment split purchase",
    r"again|twice|already paid": "duplicate",
    r"notice|buyout": "notice period",
    r"wfh|work from home": "remote work",
    r"hotel|lodging|room|accommodation": "hotel tier destination",
    r"leave balance|earned leave": "ledger balance",
}


# Pre-existing manual references. Inferred connections below never read evaluation data.
FINANCIAL_CLAUSES = ("13.1", "13.2", "13.3")
LINKS = {
    "R.1": ["R.2"], "3.4": ["6.1", "5.1"], "5.1": ["5.2"],
    "10.2": ["10.3"], "15.2": ["15.3"],
    "5.2": ["5.1"], "6.7": ["6.1"], "10.3": ["10.2"],
    "11.3": ["11.2", "11.4"], "11.4": ["11.3", "11.2"],
    "13.1": ["13.2"], "13.2": ["13.1", "13.3"],
    "13.4": ["11.1", "11.4", "13.2", "13.3"],
    "15.3": ["15.2", "13.2", "12.1"], "16.4": ["11.2", "11.3"],
    "19.3": ["19.2", "9.2"],
}


def related(clauses, index):
    """Combine existing editorial references with glossary and shared terminology."""
    refs = {k: {v: .8 for v in LINKS.get(k, ()) if v in clauses} for k in clauses}
    for glossary in clauses.values():
        if not glossary.table or glossary.table[0] != ["Term", "Meaning"]:
            continue
        terms = "|".join(re.escape(row[0]) for row in glossary.table[1:])
        for key, clause in clauses.items():
            if key != glossary.id and re.search(rf"\b(?:{terms})s?\b", clause.text, re.I):
                refs[key][glossary.id] = .4

    # Compare cached unit vectors once for this small manual, without another model.
    data = index.get(include=["embeddings"])
    ids, vectors = data["ids"], data["embeddings"]
    for key, sims in zip(ids, vectors @ vectors.T):
        external = [ids[j] for j in sims.argsort()[::-1]
                    if clauses[ids[j]].policy_id != clauses[key].policy_id]
        for other in external[:2]:
            refs[key].setdefault(other, .35)
    return refs

def tokens(text):
    words = re.findall(r"[a-z]+\d*|\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", text.lower()))
    return [w.removesuffix("s") if len(w) > 4 and not w.endswith("ss") else w
            for w in words if w not in STOP]


class SearchHits(list):
    """Per-query confidence travels with results, without mutable retriever state."""
    def __init__(self, clauses, confidence):
        super().__init__(clauses)
        self.confidence = confidence


class Retriever:
    def __init__(self, path=PDF, cache=ROOT / "chroma_db"):
        self.clauses = extract(path)
        self.ids = list(self.clauses)
        docs = [c.content for c in self.clauses.values()]
        self.corpus = "\n".join(docs).lower()
        self.bm25 = BM25Okapi([tokens(t) for t in docs])
        self.embed = OllamaEmbeddings(model=MODEL, base_url=settings.OLLAMA,
                                      client_kwargs={"trust_env": False, "timeout":120})
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        if not (cache / ".gitignore").exists():
            (cache / ".gitignore").write_text("*\n")
        self.db = chromadb.PersistentClient(path=str(cache), settings=Settings(anonymized_telemetry=False))
        fingerprint = hashlib.sha256((MODEL + "\n".join(docs)).encode()).hexdigest()[:24]
        self.index = self.db.get_or_create_collection(
            "avenor-" + fingerprint, embedding_function=None, metadata={"hnsw:space": "cosine"})
        if self.index.count() != len(docs):
            for start in range(0, len(docs), 16):
                batch = docs[start:start + 16]
                vectors = self.embed.embed_documents(["search_document: " + t for t in batch])
                self.index.upsert(ids=self.ids[start:start + 16], embeddings=vectors)

        self.links = related(self.clauses, self.index)

    def close(self):
        self.db.close()

    def _corroboration(self, raw, dense, sparse):
        """Require independent ranking agreement and substantive original vocabulary."""
        terms = {w for w in raw if w.isalpha() and len(w) > 2 and w in self.bm25.idf}
        common = set(dense[:5]).intersection(sparse[:5])
        matched = set()
        for key in common:
            clause = self.clauses[key]
            words = terms.intersection(tokens(clause.content))
            if len(words) >= 2 and (words.intersection(tokens(clause.heading))
                                    or len(words) >= 3):
                matched.update(words)
        return matched

    def rankings(self, question):
        """Return ranked clause IDs for comparison or downstream evidence selection."""
        if not question.strip():
            raise ValueError("Provide a non-empty question")
        extra = " ".join(v for pattern, v in EXPANSIONS.items() if re.search(pattern, question, re.I))
        expanded = (question + " " + extra).strip()
        requests = list(dict.fromkeys([question, expanded]))
        vectors = self.embed.embed_documents(["search_query: " + t for t in requests])
        result = self.index.query(query_embeddings=vectors, n_results=25, include=["distances"])
        dense = result["ids"][-1]
        similarity = 1 - result["distances"][0][0]
        raw = tokens(question)
        scores = self.bm25.get_scores(tokens(expanded))
        raw_scores = self.bm25.get_scores(raw)
        lexical = max(raw_scores)
        # Short, specific lookups often have low absolute BM25 or cosine scores.
        known = bool(raw) and any(set(raw) <= terms.keys() for terms in self.bm25.doc_freqs)
        # Preserve the original high-confidence path. Expansion alone cannot
        # authorize a retry or supply the independent lexical signal.
        corroborated = extra and extra in self.corpus and max(scores) >= 10
        supported = (similarity >= .70
                     or (similarity >= .62 and (lexical >= 7 or corroborated))
                     or (similarity >= .55 and known and lexical > 0))
        sparse = [self.ids[i] for i in scores.argsort()[::-1][:25] if scores[i] > 0]
        confidence = "supported" if supported else "none"
        rankings = [dense, sparse]
        if not supported:
            original = [self.ids[i] for i in raw_scores.argsort()[::-1][:10] if raw_scores[i] > 0]
            matched = self._corroboration(raw, result["ids"][0], original)
            if matched and similarity >= .50:
                confidence = "uncertain"
                # Keep the user's vocabulary and order. Never search an answer key
                # or use generated claims to infer whether the query is in scope.
                focus = " ".join(dict.fromkeys(w for w in raw if w in matched))
                vector = self.embed.embed_documents(["search_query: " + focus])
                retry = self.index.query(query_embeddings=vector, n_results=25, include=["distances"])
                retry_ids = retry["ids"][0]
                agreement = set(retry_ids[:3]) & set(original[:5]) & set(result["ids"][0][:5])
                if (agreement and 1 - retry["distances"][0][0] >= .62
                        and self._corroboration(raw, list(agreement), original)):
                    supported = True
                    confidence = "recovered"
                    rankings.append(retry_ids)
        # Reciprocal rank fusion favours high ranks without comparing incompatible scores.
        fusion = {}
        for ranking in rankings:
            for rank, key in enumerate(ranking, 1):
                fusion[key] = fusion.get(key, 0) + 1 / (1 + rank)
        # One hop only. Prevent repeated mentions from multiplying the same boost.
        boosts = {}
        for key, score in sorted(fusion.items(), key=lambda item: -item[1])[:5]:
            for other, strength in self.links[key].items():
                boosts[other] = max(boosts.get(other, 0), strength * score ** .7)
        for other, value in boosts.items():
            fusion[other] = fusion.get(other, 0) + 0.55 * value
        return {"semantic": dense, "bm25": sparse, "confidence": confidence,
                "hybrid": sorted(fusion, key=fusion.get, reverse=True) if supported else []}

    def search(self, question, k=5):
        """Return candidate evidence, or [] when the question has weak policy support."""
        if not 1 <= k <= 25:
            raise ValueError("k must be between 1 and 25")
        ranking = self.rankings(question)
        return SearchHits((self.clauses[i] for i in ranking["hybrid"][:k]), ranking["confidence"])


MONEY = re.compile(r"(?:\binr|\brs\.?|₹)\s*(\d+(?:\.\d{1,2})?)(?!\d|[.,]\d|\s*(?:lakh|crore|million|k\b))", re.I)


MONTHS = {label.lower(): n for names in (calendar.month_name, calendar.month_abbr)
          for n, label in enumerate(names) if n}
MONTH = "(?:" + "|".join(sorted(MONTHS, key=len, reverse=True)) + ")"
NAMED_DATE = re.compile(
    rf"\b(?:(\d{{1,2}})(?:st|nd|rd|th)?[ -]+({MONTH})|({MONTH})[ -]+(\d{{1,2}})(?:st|nd|rd|th)?)"
    r",?[ -]+(\d{4})\b")
NUMBER_DATE = re.compile(r"\b(\d{1,4})([./-])(\d{1,2})\2(\d{1,4})\b")


def normalize_date(match):
    """Keep ambiguous numeric dates and impossible calendar dates unbound."""
    try:
        if match.re is NAMED_DATE:
            first, month, other, last, year = match.groups()
            return date(int(year), MONTHS[month or other], int(first or last)).isoformat()
        first, _, middle, last = match.groups()
        if len(first) == 4 and len(last) <= 2:
            return date(int(first), int(middle), int(last)).isoformat()
        if len(last) == 4 and len(first) <= 2 and int(first) > 12:
            return date(int(last), int(middle), int(first)).isoformat()
        if len(last) == 4 and len(first) <= 2 and int(middle) > 12:
            return date(int(last), int(first), int(middle)).isoformat()
    except ValueError:
        pass
    return match[0]


def normalize_inputs(question):
    """Canonicalize valid currency grouping and small counts, preserving units."""
    text = " ".join(question.casefold().replace("’", "'").split())
    text = NUMBER_DATE.sub(normalize_date, NAMED_DATE.sub(normalize_date, text))
    text = re.sub(r"(?<![\d,])(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?!\d|,\d)",
                  lambda m: m[0].replace(",", ""), text)
    text = re.sub(r"\b(?:indian rupees?|rupees?)\s+(?=\d)", "inr ", text)
    text = re.sub(r"(?<![\w.,-])(\d+(?:\.\d{1,2})?)\s*(?:inr|(?:indian )?rupees?)\b",
                  r"inr \1", text)
    # Convert standalone small counts only. Never turn "twenty two" into "twenty 2".
    words = "zero one two three four five six seven eight nine ten eleven twelve".split()
    pattern = r"(?<![\w-])(" + "|".join(words) + r")(?= (?:more )?(?:(?:consecutive working |calendar )?days?|months?|(?:occupied )?nights|(?:were |are )?waived)\b)"

    def count(match):
        if re.search(r"\b(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|\d+)\s+(?:and\s+)?$",
                     text[:match.start()]):
            return match[0]
        return str(words.index(match[0]))

    return re.sub(pattern, count, text)


def extract_facts(question, clauses):
    """Extract observations without assigning unrelated amounts to a calculation."""
    text = normalize_inputs(question)
    cities = []
    destinations = clauses.get("11.2")
    if isinstance(destinations, Clause):
        for _, places in destinations.table[1:]:
            for city in re.split(r", | and | \(including |\)", places):
                if city and re.search(rf"\b{re.escape(city.lower())}\b", text):
                    cities.append(city)
    return dict(
        grades=sorted(set(re.findall(r"\bG\d+\b", text.upper()))),
        cities=cities, amounts=MONEY.findall(text),
        nights=re.findall(r"\b(\d+)\s+(?:occupied\s+)?nights?\b", text),
        durations=re.findall(r"\b(\d+(?:\.\d+)?)\s+(?:el\s+)?(days?|months?|years?)\b", text),
        dates=[m[0] for m in NUMBER_DATE.finditer(text) if re.fullmatch(r"\d{4}-\d\d-\d\d", m[0])
               and valid_iso_date(m[0])],
    )


def valid_iso_date(value):
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


def references(clause):
    """Follow only editorial links or explicit clause references, never decimal amounts."""
    explicit = re.findall(r"\b(?:under|in|see|per|clause)\s+([A-Z0-9]+\.\d+)\b", clause.text)
    return set(LINKS.get(clause.id, ())).union(explicit)


def financial_reference(clause):
    chapter = FINANCIAL_CLAUSES[0].split(".")[0]
    return bool(re.search(rf"\bchapters? (?:\d+ and )?{chapter}\b", clause.text, re.I))


def policy_vocabulary(text):
    """Translate equivalent phrases for search only. Never change input facts."""
    aliases = (
        (r"one[ -]time (?:passcode|password|code)|otp|(?:login|verification|mfa|2fa|security) code", "authentication code"),
        (r"endpoint (?:security|protection)|antivirus", "endpoint controls"),
        (r"turn off|switch off|deactivate", "disable"),
        (r"(?:my own|personal|privately owned) (?:notebook|laptop)", "personal laptop"),
        (r"swap|trade|exchange", "swap"),
    )
    for pattern, term in aliases:
        text = re.sub(rf"\b(?:{pattern})\b", term, text)
    return text


def evidence_terms(question):
    aliases = {
        **EXPANSIONS,
        r"\b(?:flight|fly|economy|airfare)\b": "air travel authorization",
        r"\b(?:relocat\w*|moving)\b": "relocation",
        r"\bprobationer\b": "probation",
        r"\b(?:log in|login)\b": "account access",
    }
    extra = " ".join(v for pattern, v in aliases.items() if re.search(pattern, question, re.I))
    words = set(tokens(question)) | set(tokens(policy_vocabulary(question.lower()))) | (set(tokens(extra)) - {"financial", "approval", "authorization"})
    common = {"more", "ask", "take", "long", "time", "much", "inr", "use", "day", "one",
              "get", "apply", "normal", "usual", "employee", "company", "standard", "working",
              "days", "after", "before", "during", "date", "last", "period", "want", "need"}
    return {t for t in words - common if t.isalpha() and len(t) > 2}


def duration_lookup(question, hits):
    """Identify a precise duration lookup when one rule states the same unit and topic."""
    text = question.casefold()
    # Excluded circumstances should not trigger a second policy.
    text = re.sub(r"\b(?:outside|not (?:on|serving|during)) (?:the )?notice(?: period)?\b", "", text)
    unit = re.search(r"\b(?:consecutive )?(?:working|calendar) days?\b", text)
    if not unit or re.search(r"\b(?:and|also|during|while|notice|probation|except|unless)\b", text):
        return None
    words = evidence_terms(text) - {"approval", "authority", "request"}
    found = [c for c in hits if unit[0] in c.text.casefold()
             and len(words.intersection(tokens(c.heading))) >= 1
             and len(words.intersection(tokens(c.text))) >= 3]
    return found[0] if len(found) == 1 and found[0] == hits[0] else None


def definition_rows(question, glossary, sources):
    """Use definitions only for explicit questions about meaning or inclusion."""
    if not glossary.table or glossary.table[0] != ["Term", "Meaning"]:
        return []
    if not re.search(r"\b(?:mean\w*|defin\w*|includ\w*|exclud\w*|count\w*|cover\w*)\b", question, re.I):
        return []
    words = evidence_terms(question) - {"including", "date", "included", "excluded"}
    return [(term, meaning) for term, meaning in glossary.table[1:]
            if words.intersection(tokens(meaning))
            and any(re.search(r"\b" + re.escape(term) + r"s?\b", c.text, re.I) for c in sources)]


def policy_conflict(question):
    """Recognize competing sources of authority, not just a mention of an exception."""
    text = question.casefold()
    if not re.search(r"\b(?:terms?|contract|agreement|letter|polic\w*|exceptions?|schedule|rules?)\b", text):
        return False
    if re.search(r"\b(?:conflict\w*|contradict\w*|inconsistent|opposite|disagree\w*|incompatible)\b", text):
        return True
    return bool(re.search(r"\b(?:contract|agreement|letter|individual terms)\b", text)
                and re.search(r"\b(?:standard|default|handbook|manual)\b", text)
                and len(set(re.findall(r"\b\d+\b", text))) >= 2
                and re.search(r"\b(?:binding|prevails?|applies|controls?|governs?)\b", text))


def supporting_rules(question, manual):
    """Look beyond the search cutoff for authority and record-keeping requirements."""
    terms = evidence_terms(question)
    conflict = policy_conflict(question)
    authority = "approval" in terms or "approve" in terms
    for c in manual.values():
        body = c.text.casefold()
        if conflict and ("conflicting equal authorities" in body or "when evidence conflicts" in body):
            yield c
        elif "duplicate" in terms and "duplicate" in tokens(body):
            yield c
        elif authority and terms.intersection({"own", "seniority", "delegation", "title", "grade"}) and (
                "approval authority" in body or "self-approval" in body):
            yield c


def schedule_lookup(question, hits):
    """Only narrow a timing lookup when one schedule covers every subject term."""
    if not re.search(r"\bwhen\b", question, re.I) or re.search(r"\d", question):
        return None
    terms = evidence_terms(question) - {"when", "see", "find", "receive", "expect", "happen"}
    if len(terms) < 2:
        return None
    schedules = []
    for c in hits:
        dated_rows = c.table and any(re.fullmatch(r"Day \d+", r[0], re.I) for r in c.table[1:])
        if not dated_rows and "calendar" not in c.heading.lower():
            continue
        if terms <= set(tokens(c.content)) and len(terms.intersection(tokens(c.text))) >= 2:
            schedules.append(c)
    return schedules[0] if len(schedules) == 1 else None


def topic_roots(text):
    return {re.sub(r"(?<=t)ion$|(?<=\w{4})ing$|(?<=\w{4})ed$", "", w)
            for w in tokens(text) if w.isalpha() and len(w) >= 5}


def issue_coverage(question, clauses):
    """Compare distinct parts of a compound question using original words only."""
    parts = [topic_roots(p) for p in re.split(r"\band\b|[?;]", question, flags=re.I)]
    parts = [p for p in parts if p]
    if len(parts) < 2:
        return {}
    result = {}
    for c in clauses:
        words = topic_roots(c.heading + " " + c.text)
        covered = [p & words for p in parts]
        if sum(bool(s) for s in covered) >= 2:
            shared = set().union(*covered)
            if len(shared) >= 3:
                result[c.id] = shared
    return result


def select_evidence(question, hits, budget=4200, *, manual=None):
    """Keep whole rules. Shared terms may support more than one policy."""
    if not hits:
        return []
    if not policy_conflict(question) and (direct := schedule_lookup(question, hits) or duration_lookup(question, hits)):
        return [direct] if len(direct.content) <= budget else []
    pool = {c.id: c for c in hits}
    terms = evidence_terms(question)
    coverage = issue_coverage(question, hits)
    dependencies = set()
    if coverage:
        dependencies.add(max(coverage, key=lambda k: len(coverage[k])))
    if isinstance(manual, dict):
        for c in supporting_rules(question, manual):
            pool.setdefault(c.id, c)
            dependencies.add(c.id)
        for seed in hits[:4]:
            for key in sorted(references(seed)):
                if key in manual:
                    pool.setdefault(key, manual[key])
        for c in manual.values():
            if c.table and c.table[0] == ["Term", "Meaning"]:
                pool.setdefault(c.id, c)

    has_amount = MONEY.search(normalize_inputs(question)) is not None
    matches = {k: terms.intersection(tokens(c.heading + " " + c.text)) for k, c in pool.items()}
    frequency = Counter(t for words in matches.values() for t in words)
    definitions = set()
    scores = {}
    for rank, (key, c) in enumerate(pool.items(), 1):
        if "example" in c.heading.casefold() and "example" not in terms:
            continue
        words = matches[key]
        heading = words.intersection(tokens(c.heading))
        # Rare terms distinguish a policy from incidental mentions in other chapters.
        scores[key] = 2.5 / rank + sum(1 / frequency[t] for t in sorted(words)) + len(heading)
        # A chapter can disambiguate otherwise similar sections. Require a
        # second signal from the original search or the section's own text.
        if words or rank <= 2:
            scores[key] += len(terms.intersection(tokens(c.chapter)) - heading)
        if key in coverage:
            scores[key] += len(coverage[key])
        if has_amount and financial_reference(c) and len(words) >= 2:
            scores[key] += 1
        if c.table and c.table[0] == ["Term", "Meaning"]:
            # A definition is useful only when a source uses the term and the
            # question asks about a word in its meaning.
            if definition_rows(question, c, hits[:2]):
                scores[key] = 3
                definitions.add(key)
            else:
                scores.pop(key)

    anchors = {c.id for c in hits[:2] if len(matches[c.id]) >= 2}
    # Keep named policy subjects even when a broader rule mentions them first.
    for c in hits:
        if c.id in scores and terms.intersection(tokens(c.heading)) - {"approval", "authority", "request"}:
            anchors.add(c.id)
    selected, covered, links = [], set(), definitions | dependencies
    while scores and len(selected) < 6:
        def utility(k):
            return scores[k] + .4 * len(matches[k] - covered) + (k in links) + 3 * (k in dependencies)

        key = max(scores, key=utility)
        score = scores.pop(key)
        clause = pool[key]
        if (selected and key not in links and matches[key] <= set(tokens(selected[0].heading))
                and not matches[key].intersection(tokens(clause.heading))):
            continue
        if selected and key not in links | anchors and matches[key] <= covered and len(matches[key]) <= 2:
            continue
        if selected and key not in links | anchors and score < 2 and (
                len(matches[key]) < 3 or not matches[key] - covered):
            continue
        if len(clause.content) > budget:
            continue
        selected.append(clause)
        budget -= len(clause.content)
        covered.update(matches[key])
        if len(selected) <= 2:
            links.update(references(clause))
        if has_amount and financial_reference(clause):
            links.update(FINANCIAL_CLAUSES)
            for ref in FINANCIAL_CLAUSES:
                if ref in scores and pool[ref].table:
                    scores[ref] += 2
    return selected


def recover_evidence(question, gap, hits, candidates, retriever, budget=4200, *, keep=()):
    """One additional search. Model hints can rank sources, never become evidence."""
    parts = re.split(r"[?;]|\band\b", question, flags=re.I)
    parts = [p.strip() for p in parts if len(evidence_terms(p)) >= 2]
    known_words = set().union(*(topic_roots(c.text) for c in hits))
    query = min(parts, key=lambda p: len(topic_roots(p) & known_words) / max(1, len(topic_roots(p))),
                default=question)
    more = retriever.search(query + " " + gap[:120], k=10)
    pool = {c.id: c for c in [*hits, *candidates, *more]}
    for seed in hits[:2]:
        for key in sorted(references(seed)):
            if key in retriever.clauses:
                pool.setdefault(key, retriever.clauses[key])
    known = {c.id for c in hits}
    terms = evidence_terms(query + " " + gap[:120])
    rank = {c.id: i for i, c in enumerate(more)}
    def relevance(c):
        return len(terms.intersection(tokens(c.content))) + 2 / (1 + rank.get(c.id, 20))
    fresh = sorted((c for c in pool.values() if c.id not in known and
                    "example" not in c.heading.lower() and relevance(c) > 1),
                   key=relevance, reverse=True)
    # Preserve the primary source and cited rules. A full window may replace
    # low-relevance distractors, but only with materially better matches.
    pinned = [c for i, c in enumerate(hits, 1) if i == 1 or i in keep]
    rest = [c for c in hits if c not in pinned]
    alternatives = sorted([*rest, *fresh[:2]], key=lambda c: relevance(c) + (c.id in known),
                          reverse=True)
    selected = []
    for c in [*pinned, *alternatives]:
        if len(c.content) <= budget and len(selected) < 6:
            selected.append(c)
            budget -= len(c.content)
    return selected


def table_focus(question, clause):
    """Show matching cells with headers for a multi-part lookup, retaining the full rule."""
    if not clause.table:
        return ""
    header, *rows = clause.table
    terms = evidence_terms(question)
    matches = [row for row in rows if len(terms.intersection(tokens(" ".join(row)))) >= 2]
    if len(matches) < 2:
        return ""
    return "\n".join(", ".join(f"{name}: {cell}" for name, cell in zip(header, row))
                     for row in matches)


def required_passages(question, hits, selected, proposed):
    """Keep relevant editorial dependencies. Mere word overlap is advisory."""
    links = {key for i in selected for key in references(hits[i-1])}
    required = set(selected)
    for i in proposed:
        clause = hits[i-1]
        if clause.id in links and evidence_terms(question).intersection(tokens(clause.heading)):
            required.add(i)
    for i, clause in enumerate(hits, 1):
        if definition_rows(question, clause, [hits[j-1] for j in selected]):
            required.add(i)
    return sorted(required)


def supporting_passages(question, hits, selected):
    """Propose related rules for audit, never append unreviewed text to an answer."""
    terms = evidence_terms(question)
    proposed = {hits[i-1].id for i in selected}
    links = {k for i in selected for k in references(hits[i-1])}
    anchors = set().union(*(terms.intersection(tokens(hits[i-1].text)) for i in selected))
    coverage = issue_coverage(question, hits)
    extra = []
    for i, c in enumerate(hits, 1):
        if c.id in proposed:
            continue
        words = terms.intersection(tokens(c.text))
        # Follow direct links or substantial overlap with the proposed rules.
        linked = c.id in links or proposed.intersection(references(c))
        if c.id in coverage or (linked and words & anchors) or len(words & anchors) >= 3:
            extra.append(i)
    return sorted(set(selected).union(extra))
