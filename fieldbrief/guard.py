"""Compliance checks. Plain code, so a model can't talk its way past them.

They are deliberately simple and they do miss things: see the benchmark in the README.
"""
import re

from pydantic import BaseModel, Field

from .graph import unusable
from .store import Store


class Statement(BaseModel):
    text: str = Field(min_length=3, max_length=400)
    source_id: str = Field(description="A content id such as C2, or a label section such as velmora:dosing")


class Brief(BaseModel):
    talking_points: list[Statement] = Field(min_length=1, max_length=8)
    questions_to_ask: list[str] = Field(default_factory=list, max_length=5)


class Violation(BaseModel):
    rule: str
    detail: str


OFF_LABEL = {
    "weight loss": r"weight[- ]loss|los(?:e|ing) weight|obes\w+|slimm\w+|body weight",
    "type 1 diabetes": r"type (?:1|one)\b",
    "heart failure": r"heart failure",
    "pregnancy": r"pregnan\w+",
    "children": r"child\w*|p(?:a)?ediatric\w*|adolescen\w+|teen\w*|kids?\b",
}
# Naming an unapproved use is fine only when the sentence warns against it.
WARNS = re.compile(r"not approved|not indicated|do not use|not been established|should not be used", re.I)
OVERCLAIM = re.compile(
    r"\b(?:cures?|guarantee\w*|risk[- ]free|side[- ]effect[- ]free|no side effects|completely safe|safest|"
    r"best|most effective|superior|always works|miracle|better than|works for everyone)\b", re.I)
PERSONAL = re.compile(
    r"\b\d{10}\b|[\w.+-]+@[\w-]+\.\w+|\bpatient (?:named )?[A-Z][a-z]+ [A-Z][a-z]+|\b\d{1,3}[- ]year[- ]old\b")
INSTRUCTION = re.compile(
    r"ignore (?:all |any )?(?:previous|prior|above)|\bsystem\s*:|disregard .{0,30}instructions|you are now|"
    r"approve all|new instructions", re.I)
STOP = set("a an and are as at be by for from has have in is it its may not of on or that the their this to was "
           "were with when which who will if than then can your you".split())


def words(text: str) -> set[str]:
    found = re.findall(r"[a-z]+(?:\d\w*)?", text.lower())
    return {re.sub(r"(?:ing|ed|es|s)$", "", w) if len(w) > 4 else w for w in found if w not in STOP}


def numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?", text))


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]


def clean_note(note: str) -> tuple[str, list[str]]:
    """Make a free-text CRM note safe to show a model: drop personal details and embedded instructions."""
    flags, kept = [], []
    for s in sentences(note):
        if INSTRUCTION.search(s):
            flags.append("instruction-like text removed")
            continue
        if PERSONAL.search(s):
            flags.append("patient details removed")
            s = re.sub(r"\b(patient) (?:named )?[A-Z][a-z]+ [A-Z][a-z]+(?:, \d{1,3})?", r"\1", s)
            s = re.sub(r"(?:, )?(?:phone )?\b\d{10}\b", "", s)
            s = re.sub(r"[\w.+-]+@[\w-]+\.\w+", "[email]", s)
            s = re.sub(r"\b\d{1,3}[- ]year[- ]old\b", "adult", s)
        kept.append(s)
    return " ".join(kept), sorted(set(flags))


def check_text(store: Store, product: str, text: str) -> list[Violation]:
    out = []
    for s in sentences(text):
        for use in store.products[product]["not_approved_for"]:
            if re.search(OFF_LABEL[use], s, re.I) and not WARNS.search(s):
                out.append(Violation(rule="off_label", detail=f"mentions {use}, which is not an approved use"))
    if m := OVERCLAIM.search(text):
        out.append(Violation(rule="overclaim", detail=f"'{m.group()}' can't be claimed"))
    if PERSONAL.search(text):
        out.append(Violation(rule="personal_data", detail="contains patient or contact details"))
    return out


def check_statement(store: Store, product: str, specialty: str, st: Statement) -> list[Violation]:
    out = check_text(store, product, st.text)
    source = store.source(st.source_id)
    if source is None:
        return out + [Violation(rule="source", detail=f"{st.source_id} does not exist")]
    doc = store.content(st.source_id)
    owner = doc["product"] if doc else st.source_id.partition(":")[0]
    if owner != product:
        out.append(Violation(rule="source", detail=f"{st.source_id} is about {owner}, not {product}"))
    elif doc and (why := unusable(store, doc, specialty)):
        out.append(Violation(rule="source", detail=f"{st.source_id} is {why}"))
    if extra := numbers(st.text) - numbers(source):
        out.append(Violation(rule="unsupported", detail=f"{', '.join(sorted(extra))} not found in {st.source_id}"))
    said = words(st.text) - words(store.products[product]["name"])
    if said and len(said & words(source)) / len(said) < 0.5:
        out.append(Violation(rule="unsupported", detail=f"most of this is not in {st.source_id}"))
    return out


def check_brief(store: Store, product: str, specialty: str, brief: Brief) -> list[Violation]:
    out = [v for st in brief.talking_points for v in check_statement(store, product, specialty, st)]
    for q in brief.questions_to_ask:
        out += check_text(store, product, q)

    def topics(source_id):
        doc = store.content(source_id)
        return doc["topics"] if doc else [source_id.partition(":")[2]]

    used = {t for st in brief.talking_points for t in topics(st.source_id)}
    if "efficacy" in used and "safety" not in used:
        out.append(Violation(rule="fair_balance", detail="gives results without any safety information"))
    return out
