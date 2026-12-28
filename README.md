# Epistemic Consensus & Argumentation Runtime

Epistemic Consensus & Argumentation Runtime (ECAR) is a deterministic engine for settling disagreement across a multi-agent swarm. Agents submit claims, categorical votes, probabilistic forecasts, resolved outcomes, cited evidence, and pro/con arguments with attacks. The runtime returns consensus labels, pooled probabilities, agent skill scores, warnings about correlated or duplicated voters, citation-cycle checks, Dung argumentation extensions, and per-claim arbitration verdicts with reasons.

It is not a language model. It does not decide whether a claim is true. It applies fixed rules to the votes, forecasts, evidence, and arguments that your agents submit.

Two ways to run it:

1. **Free local/edge stdio MCP server.** Run `python3 ecar_mcp_stdio.py` on your own machine. No account is needed.
2. **Hosted pay-per-call endpoint.** Call `consensus` mode of the Apify Actor [Spreadsheet & PDF QA Verifier](https://apify.com/balmy_carving/spreadsheet-pdf-qa-verifier) through the Apify MCP server or the Apify REST API. Each successful call is priced at $0.10 (`consensus-arbitration`) plus the Actor start event. Invalid input is not charged the `consensus-arbitration` event.

The local files are written for Python 3.12 and use only the Python standard library. They have no runtime dependencies.

## What it does

- **Dawid-Skene consensus.** `estimate_consensus` estimates each agent's reliability and each claim's label by expectation-maximization, and reports the iteration count and whether it converged. `options.method` can be `auto`, `dawid_skene`, or `majority`.
- **Skill-weighted opinion pools.** `score_agent_skill` computes each agent's Brier score and log score from resolved outcomes. A lower Brier score gives a strictly higher skill weight (`1 / (brier + 0.05)`, normalized). `pool_forecasts` combines probabilistic forecasts with a skill-weighted logarithmic opinion pool, which is the normalized weighted geometric mean of the forecasts, with probabilities clipped by `options.prob_clip_eps`.
- **Correlated voters and Sybil blocs.** `detect_correlated_agents` clusters agents whose votes agree closely, reports the effective number of independent voters (`n_eff`) against the headcount, and warns about lockstep blocs.
- **Citation provenance.** `audit_evidence_provenance` builds the graph of evidence `cites` links, finds citation cycles (strongly connected components), counts independent origins, and discounts claims whose evidence traces back to fewer origins.
- **Dung argumentation.** `solve_argumentation` computes the grounded, preferred, and stable extensions of the argument attack graph. When there are more arguments than `options.preferred_cap_args`, only the grounded extension is returned and `preferred_skipped` and `stable_skipped` are true. Self-attacking arguments are excluded from every extension and reported in a warning.
- **Arbitration.** `arbitrate_claim_graph` combines the consensus posterior, pooled probability, independence discount, and argumentation status into one verdict per claim, with a `reasons` list.

### Preferred-extension acceptance

When several preferred extensions disagree, `options.preferred_acceptance` decides how an argument is accepted:

- `skeptical` (default): an argument is accepted only if it is in **every** preferred extension.
- `credulous`: an argument is accepted if it is in **at least one** preferred extension.

An argument that is in no preferred extension is `rejected` when every preferred extension attacks it, and `undecided` otherwise. A claim is `accepted` when a pro argument is accepted and no con argument is, `rejected` in the opposite case, and `undecided` otherwise.

## Local stdio MCP server

```bash
python3 ecar_mcp_stdio.py
```

The server speaks MCP over standard input and output. It accepts one JSON-RPC message per line, and also accepts `Content-Length` framed messages. MCP client configuration:

```json
{
  "mcpServers": {
    "epistemic-consensus-runtime": {
      "command": "python3",
      "args": ["/absolute/path/to/ecar_mcp_stdio.py"]
    }
  }
}
```

Tools:

| Tool | Role | Purpose |
| --- | --- | --- |
| `submit_claims_and_votes` | Proposer / Critic | Validate and normalize claims and categorical votes. |
| `estimate_consensus` | Synthesizer | Dawid-Skene or majority consensus over votes. |
| `pool_forecasts` | Synthesizer | Skill-weighted logarithmic opinion pool over probabilistic forecasts. |
| `score_agent_skill` | Verifier | Brier score, log score, and skill weights from resolved outcomes. |
| `detect_correlated_agents` | Critic | Correlated-agent clusters, Sybil blocs, and `n_eff`. |
| `audit_evidence_provenance` | Scout / Verifier | Citation cycles, independent origins, independence discount. |
| `solve_argumentation` | Critic / Verifier | Dung grounded, preferred, and stable extensions and claim acceptance. |
| `arbitrate_claim_graph` | Synthesizer | Combine the modules into per-claim verdicts with reasons. |
| `consensus_step` | Batch caller | Run the requested operations (or every applicable operation) end to end. |

Each tool takes the same input object described below, either directly as `arguments` or nested under `arguments.input`. The eight role tools force their own operation, so an `operations` list in their arguments is replaced. `consensus_step` runs the `operations` you pass, or every operation applicable to the supplied data when `operations` is omitted.

### Statelessness

Every tool call is independent. The server keeps no claims, votes, or results between calls or across restarts, and each call must include all the data it needs. The same input always produces the same canonical output and `result_sha256`, including when the order of votes or other input arrays is shuffled.

## Local batch CLI

```bash
python3 ecar_cli.py --input quick-consensus-arbitration-demo-input.json
python3 ecar_cli.py < quick-consensus-arbitration-demo-input.json
```

The CLI reads one JSON payload from a file (`--input` or `-i`), or from standard input when no file is given. It prints canonical JSON (sorted keys, compact separators) followed by a newline. On success it exits 0 with `status: "ok"`. Invalid input exits 2 and prints `status: "invalid_input"` with a sorted `errors` list on standard output. The demo input runs all eight operations, and its result_sha256 is `3426bca77e9d8803ade7f55a418993cc2cbe4d6feab23648be66a06b0c444b98`.

You can also import the engine: `from ecar_cli import run_consensus_step`.

## Hosted pay-per-call endpoint

MCP (Streamable HTTP):

```text
https://mcp.apify.com?tools=balmy_carving/spreadsheet-pdf-qa-verifier
```

- MCP tool name: `balmy_carving--spreadsheet-pdf-qa-verifier`
- MCP auth: Apify OAuth, or the header `Authorization: Bearer <your Apify API token>`. Runs are billed to your Apify account. Do not commit a real token.

REST, returning the dataset items:

```bash
curl -X POST \
  "https://api.apify.com/v2/actors/balmy_carving~spreadsheet-pdf-qa-verifier/run-sync-get-dataset-items" \
  -H "Authorization: Bearer <APIFY_TOKEN>" \
  -H "Content-Type: application/json" \
  -d @quick-consensus-arbitration-demo-input.json
```

The same Actor checks spreadsheets and PDFs in its default mode. Send `"mode": "consensus"` to use ECAR. If `mode` is omitted, an input that contains `claims` and none of `fileUrl`, `fileBase64`, or `fileName` is also routed to ECAR.

### Input

| Field | Type | Description |
| --- | --- | --- |
| `mode` | string | `"consensus"`. Defaults to `"consensus"` when omitted. |
| `claims` | array | `{ "id", "text", "labels" }`. Each claim declares at least 2 distinct labels. |
| `votes` | array | `{ "agent", "claim", "label", "confidence" }`. One vote per agent per claim; `label` must be declared for the claim; `confidence` is in [0, 1] and defaults to 1. |
| `forecasts` | array | `{ "agent", "claim", "p" }`, with `p` in [0, 1]. |
| `outcomes` | array | Resolved outcomes for skill scoring: `{ "claim", "label", "value" }`, `value` 0 or 1. |
| `evidence` | array | `{ "id", "claim", "source", "cites", "agent" }`. `cites` lists other evidence ids. |
| `arguments` | array | `{ "id", "claim", "stance" }`, `stance` is `pro` or `con`. |
| `attacks` | array | `{ "from", "to" }`, argument ids. |
| `operations` | array | Optional subset of the eight operations. Omit to run every applicable operation. |
| `options` | object | Optional: `method`, `max_em_iters`, `tol`, `preferred_cap_args`, `preferred_acceptance`, `prob_clip_eps`, `correlation_threshold`, `min_shared_claims`. Unknown option keys are rejected. |

### Output

`status: "ok"`, `engine_version`, `mode`, `operations_run`, per-operation results in `modules`, `verdicts` (claim, label, posterior, pooled_p, argumentation_status, independence_discount, reasons), `agents` (reliability, Brier score, log score, skill weight, cluster), `warnings`, and `result_sha256`, the SHA-256 of the canonical result without the hash field. Consensus fields (`consensus_method`, `em_iterations`, `converged`), correlation fields (`n_eff`, `headcount`), and argumentation fields (`grounded`, `preferred`, `stable`, `preferred_skipped`, `stable_skipped`) appear at the top level when the corresponding operation ran.

Invalid input, such as an unknown claim id, a probability outside [0, 1], or an unknown operation, returns `status: "invalid_input"` with `errors` from the local CLI and MCP tools. In hosted mode it fails the run with an `invalid_input` message, writes no dataset item, and is not charged the `consensus-arbitration` event.

## Price

| Event | Price | When it is charged |
| --- | --- | --- |
| `consensus-arbitration` | $0.10 | Once per successful consensus call, after the result is saved. |
| `apify-actor-start` | $0.00005 | When the Actor starts. |

The local stdio server and CLI are free to run on your own machine. See the Actor's Pricing tab for current prices.

## Discovery files

- `server.json`: Official MCP Registry metadata for the hosted endpoint.
- `.well-known/agent.json` and `.well-known/agent-card.json`: discovery cards. They are discovery documents, not a native A2A protocol endpoint.
- `llms.txt`: short summary for language models.

## License

MIT. See `LICENSE`.


## Glama

[![jmeitz-claw/epistemic-consensus-runtime-mcp MCP server](https://glama.ai/mcp/servers/jmeitz-claw/epistemic-consensus-runtime-mcp/badges/score.svg)](https://glama.ai/mcp/servers/jmeitz-claw/epistemic-consensus-runtime-mcp)

On [Glama](https://glama.ai/mcp/servers/jmeitz-claw/epistemic-consensus-runtime-mcp), you can browse this server's tools and check its quality score, or test an MCP server online with the [Glama MCP Inspector](https://glama.ai/mcp/inspector).



