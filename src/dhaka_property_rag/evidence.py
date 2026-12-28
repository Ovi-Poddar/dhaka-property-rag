"""Scope checks, selection of retrieved evidence, and citation assembly."""

import re
from unicodedata import normalize

from .text import BENGALI, evidence_score, evidence_terms, provision_ids


RESEARCH_NO_EVIDENCE = "The indexed sources do not give enough evidence for this question."


RESEARCH_TOPICS = {
    "rent-advance": (r"rent|ভাড়া|ভাড়া", r"advance|up.front|অগ্রিম|অগ্রীম"),
    "rent-receipt": (r"rent|landlord|tenant|ভাড়া|ভাড়া", r"receipt|proof of (?:rent )?payment|রসিদ|রশিদ"),
    "lease-registration": (r"\blease\b|ইজারা|ভাড়ার চুক্তি|ভাড়ার চুক্তি",
                           r"regist|term|year.to.year|নিবন্ধন|মেয়াদ|মেয়াদ"),
    "developer-prospectus": (r"developer|ডেভেলপার", r"advertis|publici[sz]|বিজ্ঞাপন|প্রচার"),
    "mortgage-release": (r"mortgag|বন্ধক", r"release|redeem|clear|transfer|মুক্ত|অবমুক্ত|হস্তান্তর"),
    "handover-designs": (r"handover|possession|হস্তান্তর|দখল", r"drawings?|design|নকশা"),
    "sale-contract-interest": (r"contract (?:for|to) sale|sale agreement|agreement to buy|বায়নানামা|বায়নানামা",
                               r"\binterest\b|\bownership\b|\btitle\b|স্বত্ব|মালিকানা"),
    "sale-deed-map": (r"sale deed|instrument of sale|দলিল", r"\bmap\b|boundaries|নকশা|সীমানা"),
    "gazette-planning-validity": (r"planning approval|পরিকল্পনা অনুমোদন",
                                 r"validity|valid for|how long|expir|renew|মেয়াদ|মেয়াদ|নবায়ন"),
    "gazette-construction-validity": (r"construction (?:permit|approval)|নির্মাণ অনুমোদন",
                                     r"validity|valid for|how long|expir|মেয়াদ|মেয়াদ|প্লিন্থ"),
    "gazette-occupancy": (r"occupancy|use certificate|ব্যবহার সনদ|বসবাস সনদ",
                          r"utilit|connection|ইউটিলিটি|সংযোগ"),
}


SALE_CONTRACT_CLOCK = re.compile(
    r"register(?:ed)? (?:within|after)|date of execution|date of signing|when.*(?:register|present)|"
    r"নিবন্ধনের সময়|নিবন্ধনের সময়|নিবন্ধনের মেয়াদ|নিবন্ধনের মেয়াদ|সম্পাদনের দিন"
)


PROPERTY_CHECK = re.compile(
    r"\b(?:who owns|is (?:the title|this deed) (?:valid|genuine)|should i (?:buy|sign|pay))\b"
    r"|(?:আমার|নির্দিষ্ট|এই)\s+.*(?:মালিকানা|স্বত্ব|দলিল|অনুমতি).*যাচাই"
    r"|\b(?:verify|validate|confirm|authenticate)\b.*\b(?:my|this|specific)\b.*"
    r"\b(?:property|apartment|flat|plot|land|title|deed|permit)\b", re.I,
)


UNINDEXED_RESEARCH = re.compile(
    r"\b(?:exact|current|today'?s?|total|how much)\b.{0,64}\b(?:fees?|tax(?:es)?|dut(?:y|ies))\b"
    r"|\b(?:fees?|tax(?:es)?|dut(?:y|ies))\b.{0,45}\b(?:today|current|for my|for this)\b"
    r"|(?:আজ|সঠিক|মোট|কত টাকা).{0,55}(?:ফি|শুল্ক|কর\b)"
    r"|\b(?:deduct|subtract|offset|withhold)\b.{0,85}\b(?:repairs?|lift|maintenance)\b"
    r"|\b(?:repairs?|lift|maintenance)\b.{0,85}\b(?:deduct|subtract|offset|withhold)\b"
    r"|(?:মেরামত|রক্ষণাবেক্ষণ).{0,85}(?:কর্তন|কেটে|বাদ)", re.I,
)


def select_research_evidence(query, chunks):
    normalized = normalize("NFC", query).casefold()
    words = evidence_terms(query)
    requested = provision_ids(query)
    topics = {source for source, cues in RESEARCH_TOPICS.items()
              if all(re.search(cue, normalized) for cue in cues)}
    if (re.search(r"sale contract|contract for sale|বায়নানামা|বায়নানামা", normalized)
            and SALE_CONTRACT_CLOCK.search(normalized)
            and not re.search(r"amend|replac|সংশোধন|পরিবর্ত", normalized)):
        topics.add("sale-contract-deadline")
    candidates = [chunk for chunk in chunks if not requested or requested & provision_ids(chunk.locator)]
    selected = [chunk for chunk in candidates if chunk.file in topics]
    if selected and (not requested or requested <= set().union(*(provision_ids(chunk.locator) for chunk in selected))):
        return selected

    supported = []
    for chunk in candidates:
        if requested and not requested.issubset(provision_ids(chunk.locator)):
            continue
        heading_terms = evidence_terms(chunk.heading)
        evidence = heading_terms | evidence_terms(f"{chunk.locator} {chunk.text} {chunk.bangla} {chunk.passage}")
        overlap, matches = evidence_score(words, evidence)
        if matches >= 2 and overlap >= 0.42:
            heading_overlap, _ = evidence_score(words, heading_terms)
            supported.append((overlap + 0.5 * heading_overlap, chunk))
    if supported:
        _, chunk = max(supported, key=lambda entry: entry[0])
        return [chunk]
    return selected


def claim_response(claims):
    citations = {citation["file"]: citation for claim in claims for citation in claim["citations"]}
    return {"answer": "\n\n".join(claim["text"] for claim in claims),
            "citations": list(citations.values()), "claims": claims}


def research_abstention(query, requires_records=False):
    bangla = bool(BENGALI.search(query))
    if requires_records:
        if bangla:
            return {"answer": "নির্দিষ্ট সম্পত্তি যাচাই করতে তার নথি ও সংশ্লিষ্ট কর্তৃপক্ষের রেকর্ড দরকার। এই সহায়কে সেসব রেকর্ড নেই।", "citations": []}
        return {"answer": "Verifying a specific property requires its documents and official records. This assistant does not have those records.", "citations": []}
    if bangla:
        return {"answer": "নির্বাচিত উৎসে যথেষ্ট তথ্য পাওয়া যায়নি।", "citations": []}
    return {"answer": RESEARCH_NO_EVIDENCE, "citations": []}
