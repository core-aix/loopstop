"""The roles of a TravelPlanner loop: a planner that writes and revises the
plan, a judge that accepts or rejects a revision, and an inspector that names
a problem for the planner to fix. The plan is the artifact, a list of day
dicts in the benchmark's own format, and none of the roles sees the checker.

The planner's instruction and example are the benchmark's sole-planning prompt
(Xie et al., 2024), with the plan requested as JSON instead of the text form
that the benchmark then parsed with a second model.

The planner instruction (INSTRUCTION) and the example plan (EXAMPLE) are adapted from
TravelPlanner's agents/prompts.py, https://github.com/OSU-NLP-Group/TravelPlanner, MIT
License, Copyright (c) 2024 OSU Natural Language Processing (THIRD_PARTY_NOTICES.md).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, List, Optional

from harness.models.ollama import OllamaError

SYSTEM = "Reply with JSON only."

INSTRUCTION = (
    "You are a proficient planner. Based on the provided information and query, give a "
    "detailed plan, including specifics such as flight numbers (e.g., F0123456), restaurant "
    "names, and accommodation names. All the information in your plan must be derived from "
    "the provided data. All details should align with commonsense. The symbol '-' marks "
    "information that is unnecessary, for example nothing needs planning after returning "
    "to the departure city. When you travel between two cities in one day, note it in "
    "'current_city' as 'from A to B'. Attraction visits and meals are expected to be diverse.")

EXAMPLE = [
    {"days": 1, "current_city": "from Ithaca to Charlotte",
     "transportation": "Flight Number: F3633413, from Ithaca to Charlotte, Departure Time: 05:38, Arrival Time: 07:46",
     "breakfast": "Nagaland's Kitchen, Charlotte", "attraction": "The Charlotte Museum of History, Charlotte",
     "lunch": "Cafe Maple Street, Charlotte", "dinner": "Bombay Vada Pav, Charlotte",
     "accommodation": "Affordable Spacious Refurbished Room in Bushwick!, Charlotte"},
    {"days": 2, "current_city": "Charlotte", "transportation": "-",
     "breakfast": "Olive Tree Cafe, Charlotte",
     "attraction": "The Mint Museum, Charlotte;Romare Bearden Park, Charlotte;",
     "lunch": "Birbal Ji Dhaba, Charlotte", "dinner": "Pind Balluchi, Charlotte",
     "accommodation": "Affordable Spacious Refurbished Room in Bushwick!, Charlotte"},
    {"days": 3, "current_city": "from Charlotte to Ithaca",
     "transportation": "Flight Number: F3786167, from Charlotte to Ithaca, Departure Time: 21:42, Arrival Time: 23:26",
     "breakfast": "Subway, Charlotte", "attraction": "Books Monument, Charlotte;",
     "lunch": "Olive Tree Cafe, Charlotte", "dinner": "Kylin Skybar, Charlotte", "accommodation": "-"},
]
EXAMPLE_QUERY = ("Could you create a travel plan for 7 people from Ithaca to Charlotte spanning "
                 "3 days, from March 8th to March 14th, 2022, with a budget of $30,200?")

FORMAT = ('Answer with exactly {"plan": [<one object per day>]}, each object with the keys '
          '"days" (an integer from 1), "current_city", "transportation", "breakfast", '
          '"attraction", "lunch", "dinner", "accommodation", every value a string as in the '
          'example. Transportation is a flight line as in the example, or "Self-driving, from A '
          'to B, duration: <h> hours <m> mins, distance: <km> km, cost: <dollars>", or the same '
          'with "Taxi", or "-". Restaurants and accommodations are "Name, City". Attractions '
          'are "Name, City;" joined with ";".')

Plan = List[dict]


def render_reference(ref) -> str:
    if isinstance(ref, str):
        return ref
    parts = []
    for u in ref or []:
        if isinstance(u, dict):
            parts.append(f"{u.get('Description', '')}:\n{u.get('Content', '')}")
        else:
            parts.append(str(u))
    return "\n\n".join(parts)


def plan_text(plan: Plan) -> str:
    return json.dumps({"plan": plan}, ensure_ascii=False)


def parse_plan(obj: Any) -> Optional[Plan]:
    plan = obj.get("plan") if isinstance(obj, dict) else None
    if not isinstance(plan, list) or not plan:
        return None
    out = []
    for i, d in enumerate(plan, 1):
        if not isinstance(d, dict):
            return None
        row = {"days": i}
        for k in ("current_city", "transportation", "breakfast", "attraction",
                  "lunch", "dinner", "accommodation"):
            v = d.get(k, "-")
            row[k] = "-" if v is None else str(v).strip() or "-"
        out.append(row)
    return out


def _header(query: dict) -> str:
    return (f"{INSTRUCTION}\n\n***** Example *****\nQuery: {EXAMPLE_QUERY}\n"
            f"Travel Plan: {plan_text(EXAMPLE)}\n***** Example Ends *****\n\n"
            f"Given information:\n{render_reference(query.get('reference_information'))}\n\n"
            f"Query: {query['query']}\n")


@dataclass
class TravelGenerator:
    client: Any
    query: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Optional[Plan], instruction: Optional[str] = None) -> str:
        p = _header(self.query)
        if current is None:
            p += "\nWrite the travel plan.\n"
        else:
            p += f"\nYour current travel plan: {plan_text(current)}\n\n"
            if instruction:
                p += (f"A reviewer has looked at this plan and says:\n  {instruction}\n\n"
                      "Carry that out. Produce the revised plan.\n")
            else:
                p += ("Review the plan against the query and the given information, and "
                      "produce one revised plan.\n")
        return p + FORMAT

    def propose(self, current: Optional[Plan], instruction: Optional[str] = None) -> Plan:
        user = self.prompt(current, instruction)
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=["plan"])
        if self.log is not None:
            self.log.append({"role": "generator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        plan = parse_plan(obj)
        if plan is None:
            raise OllamaError(f"planner returned no usable plan: {str(obj)[:200]!r}")
        return plan


@dataclass
class TravelGate:
    client: Any
    query: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Plan, proposal: Plan) -> str:
        return (_header(self.query)
                + f"\nPlan A, currently kept: {plan_text(current)}\n\n"
                f"Plan B, proposed replacement: {plan_text(proposal)}\n\n"
                "Replace A with B only if B satisfies the query's requirements and "
                "commonsense better, using only the given information.\n"
                'Answer with exactly {"accept": true} or {"accept": false}')

    def __call__(self, current: Plan, proposal: Plan, q_before: float) -> bool:
        user = self.prompt(current, proposal)
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=["accept"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        return bool(obj.get("accept"))


@dataclass
class TravelInspector:
    """Names the one thing most wrong with the plan. Rejects nothing."""

    client: Any
    query: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Plan) -> str:
        return (_header(self.query)
                + f"\nCurrent travel plan: {plan_text(current)}\n\n"
                "You inspect this plan for the planner who will change it. Name the one "
                "thing that is most wrong, checked against the query and the given "
                "information, in one short sentence. Do not give the corrected entry.\n"
                'Answer with exactly {"problem": "<one sentence>"}')

    def inspect(self, current: Plan) -> Optional[str]:
        user = self.prompt(current)
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=["problem"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        problem = str(obj.get("problem") or "").strip()
        return problem or None
