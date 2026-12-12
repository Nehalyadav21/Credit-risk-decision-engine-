"""Plain-English scenario assistant.

With a GEMINI_API_KEY the question goes to Gemini, which can only answer by calling
the CreditEngine tools below; its answer is then checked so that every number in it
appears in a tool result. Without a key, a small rule-based router calls the same
tools and fills a template, so the app still works offline.
"""
import os
import re
from dataclasses import dataclass, field

from engine.config import GEMINI_MODEL, SCENARIOS
from engine.service import CreditEngine

from .grounding import ungrounded_numbers

SYSTEM_PROMPT = f"""You are the analyst assistant for a credit-risk decision engine built on Lending Club loans.

Rules:
- Answer ONLY from the results of the tools you call in this conversation. Never use outside knowledge,
  never estimate, never do your own arithmetic on top of tool results beyond restating them.
- If the tools cannot answer the question, say so plainly and suggest what the engine can do.
- Always call a tool before stating any number.
- Scenario names: {", ".join(SCENARIOS)}. Cutoffs are probabilities of default (approve when PD < cutoff).
- Report rates as percentages with one decimal and money in $ with K/M suffixes.
- Expected loss reduction is measured against approving every applicant in the same scenario.
- Be brief: 2-5 sentences or a short list. Mention the scenario and cutoff you used.
"""

TOOL_SCHEMAS = [
    {"name": "list_scenarios", "description": "List the available stress scenarios and the current cutoff.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "model_summary", "description": "Model performance (AUC, Gini, KS), data size, cutoff, LGD and top risk drivers.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "run_scenario",
     "description": "Approval rate, expected loss, expected-loss reduction and profit for one scenario at a cutoff.",
     "parameters": {"type": "object", "properties": {
         "scenario": {"type": "string", "enum": list(SCENARIOS)},
         "cutoff": {"type": "number", "description": "PD cutoff between 0 and 1; omit for the current cutoff"}},
         "required": ["scenario"]}},
    {"name": "compare_scenarios", "description": "Side-by-side results for every scenario at one cutoff.",
     "parameters": {"type": "object", "properties": {"cutoff": {"type": "number"}}}},
    {"name": "evaluate_cutoff", "description": "Portfolio results if the PD cutoff were changed.",
     "parameters": {"type": "object", "properties": {
         "cutoff": {"type": "number"}, "scenario": {"type": "string", "enum": list(SCENARIOS)}},
         "required": ["cutoff"]}},
    {"name": "cutoff_for_approval_rate", "description": "Find the cutoff that approves a target share of applicants, with its results.",
     "parameters": {"type": "object", "properties": {
         "approval_rate": {"type": "number", "description": "Target approval share, 0-1"},
         "scenario": {"type": "string", "enum": list(SCENARIOS)}},
         "required": ["approval_rate"]}},
    {"name": "explain_loan", "description": "Decision, PD and SHAP reasons for one holdout loan.",
     "parameters": {"type": "object", "properties": {
         "loan_id": {"type": "integer"}, "scenario": {"type": "string", "enum": list(SCENARIOS)}},
         "required": ["loan_id"]}},
    {"name": "drift_summary", "description": "PSI drift results vs. the training sample, optionally for one batch.",
     "parameters": {"type": "object", "properties": {"batch": {"type": "string"}}}},
]


@dataclass
class Answer:
    text: str
    tool_calls: list = field(default_factory=list)   # [(name, args, result)]
    grounded: bool = True
    mode: str = "offline"
    flagged: list = field(default_factory=list)


def _call(engine: CreditEngine, name: str, args: dict):
    if name not in {t["name"] for t in TOOL_SCHEMAS}:
        return {"error": f"unknown tool {name}"}
    try:
        return getattr(engine, name)(**(args or {}))
    except (TypeError, ValueError) as e:
        return {"error": str(e)}


# ---------------------------------------------------------------- Gemini mode
class GeminiAssistant:
    def __init__(self, engine: CreditEngine, api_key: str | None = None, model: str = GEMINI_MODEL, client=None):
        from google import genai
        from google.genai import types
        self.types = types
        self.engine = engine
        self.model = model
        self.client = client or genai.Client(api_key=api_key or os.environ["GEMINI_API_KEY"])
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["parameters"]) for t in TOOL_SCHEMAS])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def ask(self, question: str, max_steps: int = 6) -> Answer:
        t = self.types
        contents = [t.Content(role="user", parts=[t.Part(text=question)])]
        calls = []
        resp = self.client.models.generate_content(model=self.model, contents=contents, config=self.config)
        for _ in range(max_steps):
            fcs = resp.function_calls or []
            if not fcs:
                break
            contents.append(resp.candidates[0].content)
            parts = []
            for fc in fcs:
                args = dict(fc.args or {})
                result = _call(self.engine, fc.name, args)
                calls.append((fc.name, args, result))
                parts.append(t.Part.from_function_response(name=fc.name, response={"result": result}))
            contents.append(t.Content(role="user", parts=parts))
            resp = self.client.models.generate_content(model=self.model, contents=contents, config=self.config)

        text = (resp.text or "").strip()
        bad = ungrounded_numbers(text, [c[2] for c in calls], question)
        if not calls and re.search(r"\d", text):
            bad = bad or ["(numbers given without calling a tool)"]
        if bad:
            fallback = OfflineAssistant(self.engine).ask(question)
            note = ("The AI answer contained figures not found in the model outputs "
                    f"({', '.join(bad[:4])}), so it was withheld. Grounded result:\n\n")
            return Answer(note + fallback.text, calls + fallback.tool_calls, grounded=False,
                          mode="gemini (fallback)", flagged=bad)
        return Answer(text, calls, grounded=True, mode="gemini")


# ---------------------------------------------------------------- offline mode
def _pct(v):
    return f"{v * 100:.1f}%"


def _money(v):
    a = abs(v)
    s = "-" if v < 0 else ""
    return f"{s}${a / 1e6:.1f}M" if a >= 1e6 else f"{s}${a / 1e3:.0f}K" if a >= 1e3 else f"{s}${a:,.0f}"


class OfflineAssistant:
    """Keyword router over the same tools. Deterministic, always grounded."""

    def __init__(self, engine: CreditEngine):
        self.engine = engine

    @staticmethod
    def _scenario(q: str) -> str:
        if re.search(r"recession|downturn|stress|crisis", q):
            return "recession"
        if re.search(r"interest rate|rates? (hike|rise|increase|shock|go up|goes up)|higher rates|"
                     r"\+ ?2|two percent|2 ?% (rate|hike|increase)|rate hike", q):
            return "rate_plus_2"
        return "base"

    def ask(self, question: str) -> Answer:
        q = question.lower()
        calls = []

        def call(name, **args):
            r = _call(self.engine, name, args)
            calls.append((name, args, r))
            return r

        m_loan = re.search(r"loan\s*(?:id\s*)?#?\s*(\d{2,})", q)
        m_cut = re.search(r"cut ?off (?:of |at |to )?(0?\.\d+|\d{1,2}(?:\.\d+)? ?%)", q)
        m_appr = re.search(r"approv\w* (?:rate )?(?:of |at |to )?(\d{1,3}(?:\.\d+)?) ?%", q)
        scen = self._scenario(q)

        if m_loan:
            r = call("explain_loan", loan_id=int(m_loan.group(1)), scenario=scen)
            if "error" in r:
                return Answer(r["error"], calls)
            why = "; ".join(f"{x['label']} ({x['value']}) {x['direction']}" for x in r["reasons"])
            text = (f"Loan {r['loan_id']} is a **{r['decision']}** under the {SCENARIOS[scen]['label'].lower()} "
                    f"scenario: PD {_pct(r['pd'])} vs. cutoff {_pct(r['cutoff'])}. Main reasons: {why}. "
                    f"(Actual outcome in the data: {r['actual_outcome']}.)")
        elif "drift" in q or "psi" in q:
            r = call("drift_summary")
            lines = []
            for b in r["batches"]:
                flags = ", ".join(f"{f['variable']} {f['psi']:.3f} ({f['status']})" for f in b["flagged"]) or "nothing flagged"
                lines.append(f"- {b['batch']}: score PSI {b['score_psi']:.3f}; {flags}")
            text = (f"PSI vs. the training sample (monitor > {r['thresholds']['monitor']}, "
                    f"alert > {r['thresholds']['alert']}):\n" + "\n".join(lines))
        elif m_appr:
            target = float(m_appr.group(1)) / 100
            r = call("cutoff_for_approval_rate", approval_rate=target, scenario=scen)
            text = (f"To approve {_pct(r['approval_rate'])} of applicants ({SCENARIOS[scen]['label'].lower()}), "
                    f"set the cutoff at PD {r['cutoff']:.3f}. Expected loss falls {_pct(r['expected_loss_reduction'])} "
                    f"vs. approving everyone, to {_money(r['expected_loss_approved'])}; expected profit "
                    f"{_money(r['expected_profit_approved'])}.")
        elif re.search(r"compare|all scenarios|each scenario|side by side", q):
            r = call("compare_scenarios")
            lines = [f"- {s['label']}: approve {_pct(s['approval_rate'])}, expected loss cut "
                     f"{_pct(s['expected_loss_reduction'])}, expected profit {_money(s['expected_profit_approved'])}"
                     for s in r["scenarios"]]
            text = f"At cutoff PD {r['cutoff']:.3f}:\n" + "\n".join(lines)
        elif re.search(r"auc|gini|accura|model perform|how good|driver", q):
            r = call("model_summary")
            text = (f"The {r['model'].replace('_', ' ')} model scores a holdout AUC of {r['holdout_auc']:.3f} "
                    f"(Gini {r['holdout_gini']:.3f}, KS {r['holdout_ks']:.3f}) on {r['holdout_loans']:,} unseen loans. "
                    f"Top risk drivers: {', '.join(r['top_risk_drivers'])}.")
        else:
            cutoff = None
            if m_cut:
                tok = m_cut.group(1).replace(" ", "")
                cutoff = float(tok[:-1]) / 100 if tok.endswith("%") else float(tok)
            r = call("run_scenario", scenario=scen, cutoff=cutoff)
            if "error" in r:
                return Answer(r["error"], calls)
            text = (f"{r['label']} at cutoff PD {r['cutoff']:.3f}: approve {_pct(r['approval_rate'])} of "
                    f"{r['applicants']:,} applicants. Expected loss on approved loans is "
                    f"{_money(r['expected_loss_approved'])}, {_pct(r['expected_loss_reduction'])} lower than "
                    f"approving everyone; expected profit {_money(r['expected_profit_approved'])}. "
                    f"Mean PD of approved loans: {_pct(r['mean_pd_approved'])}.")
        return Answer(text, calls, grounded=True, mode="offline")


def make_assistant(engine: CreditEngine, api_key: str | None = None):
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if key:
        try:
            return GeminiAssistant(engine, api_key=key)
        except Exception:  # SDK missing or bad key: degrade gracefully
            pass
    return OfflineAssistant(engine)
