"""Text normalization and evidence matching for English and Bangla."""

import re
from unicodedata import normalize


WORD = re.compile(r"(?:\w|[\u0981-\u0983\u09bc-\u09cd\u09d7\u09e2\u09e3])+")


BENGALI = re.compile(r"[\u0980-\u09ff]")


BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


STOP = set("a an and are as at be been by can do does did for from had has have how i in into "
           "is it its me my of on or our should so than that the their then there these they "
           "this those to use used using was were what when where which who why will with would "
           "you your setting option কী কি কোন কীভাবে কোথায় কখন কেন হবে করে করা জন্য আমি আমার এর ও বা".split())


PROVISION = re.compile(r"\b(section|rule|ধারা|বিধি)\s+(\d+[a-zক-হ]?)", re.I)


PROVISION_TYPES = {"ধারা": "section", "বিধি": "rule"}


PROVISION_SUFFIXES = str.maketrans("কখগঘ", "abcd")


EVIDENCE_ALIASES = {
    "brochure": "prospectus", "brochures": "prospectus", "writing": "written",
    "cancels": "cancel", "cancellation": "cancel", "withdrawal": "cancel",
    "স্বত্ব": "মালিকানা", "স্বত্বের": "মালিকানা", "মালিকানার": "মালিকানা",
    "কাগজ": "নথি", "কাগজপত্র": "নথি", "নথির": "নথি",
}


RESEARCH_QUERY_FILLER = {"only", "supposed", "want", "read", "s", "দেখতে", "চাইলে", "ধারা", "বিধি"}


def words_of(text):
    text = normalize("NFC", text).casefold().translate(BN_DIGITS)
    return WORD.findall(text.replace("\u200c", "").replace("\u200d", ""))


def terms(text):
    return set(words_of(text)) - STOP


def provision_ids(text):
    return {(PROVISION_TYPES.get(kind, kind), number.translate(PROVISION_SUFFIXES))
            for kind, number in PROVISION.findall(normalize("NFC", text).casefold().translate(BN_DIGITS))}


def evidence_terms(text):
    return {EVIDENCE_ALIASES.get(term, term) for term in terms(text) - RESEARCH_QUERY_FILLER}


def evidence_score(query_terms, source_terms):
    matched = len(query_terms & source_terms)
    related = 0
    for word in query_terms - source_terms:
        if len(word) >= 4 and any(
            min(len(word), len(other)) >= 4 and abs(len(word) - len(other)) <= 3
            and (word.startswith(other) or other.startswith(word))
            for other in source_terms
        ):
            related += 1
    return (matched + 0.65 * related) / max(1, len(query_terms)), matched + related
