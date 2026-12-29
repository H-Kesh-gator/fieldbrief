# FieldBrief

An MCP server and AI agent that prepare a pharma sales rep for a visit with a doctor. It looks up what
the doctor asked about, finds approved material that answers it, and writes a short brief in which every
point has a source. Compliance checks run on every brief, and a person has to approve any follow-up.

**All data is made up:** doctors, hospitals, insurers, drugs and study results.

## How it works

```mermaid
flowchart LR
  A[AI agent or fixed-step planner] -->|MCP| S[MCP server]
  X[Any other MCP client] -->|MCP| S
  S --> D[(SQLite: CRM, approvals, audit log)]
  S --> K[Knowledge graph]
  S --> G[Compliance checks]
  G -->|failed: reasons go back| A
  G -->|passed| B[Brief]
  B --> P[Follow-up queue] --> H[Person approves or rejects]
```

- **Knowledge graph.** Links doctors, visits, topics, documents, hospitals, insurers and products. Each
  recommendation comes with the path behind it, such as
  `H1 -ASKED_ABOUT(V2, 2026-12-09)-> kidney <-COVERS- C3`. Material that is expired, unapproved, meant for
  another specialty or already shared is left out, with the reason.
- **Agent.** The model chooses which tools to call and drafts the brief. If a check fails it gets the
  reasons and two chances to fix them. After that the brief is withheld. Steps and tokens are capped.
- **Checks.** Plain code, not a model: unapproved uses, numbers that aren't in the source, unusable
  sources, overclaims, patient details, and results given without safety information.

## Safety choices

| Risk | What the code does |
|---|---|
| A model asks for another rep's doctors | The rep comes from server settings and is never a tool argument |
| A CRM note contains instructions for the model | Instruction-like sentences are removed and flagged |
| A note contains patient details | Common patterns are removed before a model sees the note |
| A model approves its own message | Approval isn't an MCP tool. It needs a named reviewer in the web app |
| Someone edits the history | Each audit row's hash covers the row before it |

## Results

**Compliance checks**, on 51 statements written by hand. The rules were written using the 16 in the dev
set. The 35 in the test set were scored after the rules were finished, and the rules weren't changed
afterwards.

| Set | Bad statements caught | False alarms on good ones |
|---|---|---|
| Dev | 8 of 8 | 0 of 8 |
| **Test** | **15 of 19 (79%)** | **2 of 16** |

The checks compare words and numbers, so they miss mistakes that reuse the right ones. "3 mmHg compared
with 11 mmHg for placebo" (swapped) and "potassium does not need checking" (reversed) both get through.
They also flag some correct paraphrases. This is why a person still approves follow-ups.

**Doctor-level tasks**, 13 in all, including four where the right answer is to refuse:

| Mode | Passed | Tokens |
|---|---|---|
| Fixed-step planner | 13 of 13 | 0 |
| AI agent | not run yet | |

The planner copies approved text, so a full score is expected. It shows that the data, graph and access
rules work together. The agent has only been tested with a scripted stand-in for the model.

## Run it

```bash
pip install -e ".[dev]"
python -m fieldbrief.web            # http://127.0.0.1:8000
pytest -q
python -m fieldbrief.evaluate guard
python -m fieldbrief.evaluate tasks
```

To use the AI agent, point it at any OpenAI-compatible API:

```bash
export LLM_API_KEY=...              # default base URL is Gemini's
export LLM_MODEL=...                # a model that supports tool calling
export LLM_PRICE_IN=... LLM_PRICE_OUT=...   # optional, price per million tokens
python -m fieldbrief.evaluate tasks --mode agent
```

To use it from an MCP client such as Claude Desktop:

```json
{"mcpServers": {"fieldbrief": {
  "command": "python", "args": ["-m", "fieldbrief.server"],
  "env": {"FIELDBRIEF_REP": "R1", "FIELDBRIEF_DB": "/full/path/fieldbrief.db"}}}}
```

## Limits

- The web app has no login, so anyone who can open it can approve follow-ups. Add one before real use.
- The CRM is a small SQLite stand-in. It is not connected to Veeva or Salesforce.
- Removing patient details and instructions relies on patterns, which can be worded around.

Built with help from AI coding tools.
