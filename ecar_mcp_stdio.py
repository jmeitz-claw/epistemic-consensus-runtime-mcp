#!/usr/bin/env python3
"""ECAR MCP stdio server with bundled deterministic consensus engine.

Standalone single-file Python 3.12 stdlib JSON-RPC 2.0 server.
Usage: python3 ecar_mcp_stdio.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from typing import Any

ENGINE_VERSION = "0.1.0"

ALL_OPERATIONS = (
    "submit_claims_and_votes",
    "estimate_consensus",
    "pool_forecasts",
    "score_agent_skill",
    "detect_correlated_agents",
    "audit_evidence_provenance",
    "solve_argumentation",
    "arbitrate_claim_graph",
)

DEFAULT_OPTIONS = {
    "method": "auto",
    "max_em_iters": 200,
    "tol": 1e-9,
    "preferred_cap_args": 40,
    "preferred_acceptance": "skeptical",
    "prob_clip_eps": 1e-6,
    "correlation_threshold": 0.90,
    "min_shared_claims": 2,
}

ALLOWED_OPTION_KEYS = frozenset(DEFAULT_OPTIONS)
ALLOWED_METHODS = frozenset({"auto", "dawid_skene", "majority"})
ALLOWED_ACCEPTANCE = frozenset({"skeptical", "credulous"})
ALLOWED_STANCES = frozenset({"pro", "con"})
INPUT_ARRAY_KEYS = (
    "claims",
    "votes",
    "forecasts",
    "outcomes",
    "evidence",
    "arguments",
    "attacks",
)

# Skill weight: lower Brier => strictly higher raw weight.
# raw_w = 1.0 / (brier + 0.05); skill_weight = raw_w / sum(raw_w).
SKILL_BRIER_OFFSET = 0.05

# Laplace / Dirichlet additive smoothing for Dawid-Skene counts.
DS_SMOOTHING = 1.0


class InvalidInput(Exception):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def canonical_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def attach_hash(result: dict[str, Any]) -> dict[str, Any]:
    payload = {k: v for k, v in result.items() if k != "result_sha256"}
    result["result_sha256"] = sha256_hex(canonical_dumps(payload))
    return result


def clip_prob(p: float, eps: float) -> float:
    if p < eps:
        return eps
    if p > 1.0 - eps:
        return 1.0 - eps
    return p


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _as_float(value: Any) -> float:
    return float(value)


def _require_dict(value: Any, path: str, errors: list[str]) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        errors.append(f"{path} must be an object")
        return None
    return value


def _require_list(value: Any, path: str, errors: list[str]) -> list[Any] | None:
    if not isinstance(value, list):
        errors.append(f"{path} must be an array")
        return None
    return value


def _require_str(value: Any, path: str, errors: list[str]) -> str | None:
    if not isinstance(value, str) or value == "":
        errors.append(f"{path} must be a non-empty string")
        return None
    return value


def invalid_result(errors: list[str]) -> dict[str, Any]:
    result = {
        "status": "invalid_input",
        "engine_version": ENGINE_VERSION,
        "errors": sorted(errors),
        "warnings": [],
    }
    return attach_hash(result)


def parse_options(raw: Any, errors: list[str]) -> dict[str, Any]:
    options = dict(DEFAULT_OPTIONS)
    if raw is None:
        return options
    obj = _require_dict(raw, "options", errors)
    if obj is None:
        return options
    for key in obj:
        if key not in ALLOWED_OPTION_KEYS:
            errors.append(f"unknown option: {key}")
    if "method" in obj:
        method = obj["method"]
        if method not in ALLOWED_METHODS:
            errors.append("options.method must be auto, dawid_skene, or majority")
        else:
            options["method"] = method
    if "max_em_iters" in obj:
        value = obj["max_em_iters"]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            errors.append("options.max_em_iters must be an integer >= 1")
        else:
            options["max_em_iters"] = value
    if "tol" in obj:
        value = obj["tol"]
        if not _is_number(value) or _as_float(value) <= 0.0:
            errors.append("options.tol must be a positive number")
        else:
            options["tol"] = _as_float(value)
    if "preferred_cap_args" in obj:
        value = obj["preferred_cap_args"]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            errors.append("options.preferred_cap_args must be an integer >= 0")
        else:
            options["preferred_cap_args"] = value
    if "preferred_acceptance" in obj:
        value = obj["preferred_acceptance"]
        if value not in ALLOWED_ACCEPTANCE:
            errors.append("options.preferred_acceptance must be skeptical or credulous")
        else:
            options["preferred_acceptance"] = value
    if "prob_clip_eps" in obj:
        value = obj["prob_clip_eps"]
        if not _is_number(value) or not (0.0 < _as_float(value) < 0.5):
            errors.append("options.prob_clip_eps must be in (0, 0.5)")
        else:
            options["prob_clip_eps"] = _as_float(value)
    if "correlation_threshold" in obj:
        value = obj["correlation_threshold"]
        if not _is_number(value) or not (0.0 <= _as_float(value) <= 1.0):
            errors.append("options.correlation_threshold must be in [0, 1]")
        else:
            options["correlation_threshold"] = _as_float(value)
    if "min_shared_claims" in obj:
        value = obj["min_shared_claims"]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            errors.append("options.min_shared_claims must be an integer >= 1")
        else:
            options["min_shared_claims"] = value
    return options


def parse_operations(raw: Any, errors: list[str]) -> list[str] | None:
    if raw is None:
        return None
    items = _require_list(raw, "operations", errors)
    if items is None:
        return None
    seen: set[str] = set()
    parsed: list[str] = []
    for i, item in enumerate(items):
        if not isinstance(item, str):
            errors.append(f"operations[{i}] must be a string")
            continue
        if item not in ALL_OPERATIONS:
            errors.append(f"unknown operation: {item}")
            continue
        if item in seen:
            errors.append(f"duplicate operation: {item}")
            continue
        seen.add(item)
        parsed.append(item)
    return parsed


def validate_and_normalize(payload: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(payload, dict):
        raise InvalidInput(["input must be a JSON object"])

    mode = payload.get("mode", "consensus")
    if mode != "consensus":
        errors.append('mode must be "consensus"')

    options = parse_options(payload.get("options"), errors)
    operations = parse_operations(payload.get("operations"), errors)

    claims_raw = payload.get("claims", [])
    votes_raw = payload.get("votes", [])
    forecasts_raw = payload.get("forecasts", [])
    outcomes_raw = payload.get("outcomes", [])
    evidence_raw = payload.get("evidence", [])
    arguments_raw = payload.get("arguments", [])
    attacks_raw = payload.get("attacks", [])

    claims_list = _require_list(claims_raw, "claims", errors) or []
    votes_list = _require_list(votes_raw, "votes", errors) or []
    forecasts_list = _require_list(forecasts_raw, "forecasts", errors) or []
    outcomes_list = _require_list(outcomes_raw, "outcomes", errors) or []
    evidence_list = _require_list(evidence_raw, "evidence", errors) or []
    arguments_list = _require_list(arguments_raw, "arguments", errors) or []
    attacks_list = _require_list(attacks_raw, "attacks", errors) or []

    claims: list[dict[str, Any]] = []
    claim_ids: set[str] = set()
    labels_by_claim: dict[str, list[str]] = {}
    for i, item in enumerate(claims_list):
        obj = _require_dict(item, f"claims[{i}]", errors)
        if obj is None:
            continue
        cid = _require_str(obj.get("id"), f"claims[{i}].id", errors)
        text = obj.get("text", "")
        if text is None:
            text = ""
        if not isinstance(text, str):
            errors.append(f"claims[{i}].text must be a string")
            text = ""
        labels_raw = obj.get("labels")
        labels_list = _require_list(labels_raw, f"claims[{i}].labels", errors)
        labels: list[str] = []
        if labels_list is not None:
            if len(labels_list) < 2:
                errors.append(f"claims[{i}].labels must contain at least 2 labels")
            seen_labels: set[str] = set()
            for j, lab in enumerate(labels_list):
                if not isinstance(lab, str) or lab == "":
                    errors.append(f"claims[{i}].labels[{j}] must be a non-empty string")
                    continue
                if lab in seen_labels:
                    errors.append(f"claims[{i}].labels contains duplicate {lab}")
                    continue
                seen_labels.add(lab)
                labels.append(lab)
        if cid is not None:
            if cid in claim_ids:
                errors.append(f"duplicate claim id: {cid}")
            else:
                claim_ids.add(cid)
                labels_by_claim[cid] = labels
                claims.append({"id": cid, "text": text, "labels": labels})

    votes: list[dict[str, Any]] = []
    vote_keys: set[tuple[str, str]] = set()
    for i, item in enumerate(votes_list):
        obj = _require_dict(item, f"votes[{i}]", errors)
        if obj is None:
            continue
        agent = _require_str(obj.get("agent"), f"votes[{i}].agent", errors)
        claim = _require_str(obj.get("claim"), f"votes[{i}].claim", errors)
        label = _require_str(obj.get("label"), f"votes[{i}].label", errors)
        confidence = obj.get("confidence", 1.0)
        if not _is_number(confidence) or not (0.0 <= _as_float(confidence) <= 1.0):
            errors.append(f"votes[{i}].confidence must be in [0, 1]")
            confidence = 1.0
        if claim is not None and claim not in claim_ids:
            errors.append(f"unknown claim id: {claim}")
        if claim is not None and label is not None and claim in labels_by_claim:
            if label not in labels_by_claim[claim]:
                errors.append(f"votes[{i}].label {label} is not declared for claim {claim}")
        if agent is not None and claim is not None:
            key = (agent, claim)
            if key in vote_keys:
                errors.append(f"duplicate vote for agent {agent} on claim {claim}")
            else:
                vote_keys.add(key)
        if agent is not None and claim is not None and label is not None:
            votes.append(
                {
                    "agent": agent,
                    "claim": claim,
                    "label": label,
                    "confidence": _as_float(confidence),
                }
            )

    outcomes: list[dict[str, Any]] = []
    outcome_ids: set[str] = set()
    outcome_by_claim: dict[str, dict[str, Any]] = {}
    for i, item in enumerate(outcomes_list):
        obj = _require_dict(item, f"outcomes[{i}]", errors)
        if obj is None:
            continue
        claim = _require_str(obj.get("claim"), f"outcomes[{i}].claim", errors)
        label = obj.get("label")
        if label is not None and (not isinstance(label, str) or label == ""):
            errors.append(f"outcomes[{i}].label must be a non-empty string")
            label = None
        value = obj.get("value")
        y: float | None = None
        if value is not None:
            if not _is_number(value) or _as_float(value) not in (0.0, 1.0):
                errors.append(f"outcomes[{i}].value must be 0 or 1")
            else:
                y = _as_float(value)
        elif isinstance(label, str):
            if label in ("supported", "true", "yes", "1"):
                y = 1.0
            elif label in ("refuted", "false", "no", "0"):
                y = 0.0
            else:
                errors.append(f"outcomes[{i}] needs value 0/1 or a binary label")
        else:
            errors.append(f"outcomes[{i}] requires label or value")
        if claim is not None:
            if claim in outcome_ids:
                errors.append(f"duplicate outcome claim: {claim}")
            else:
                outcome_ids.add(claim)
                rec = {"claim": claim, "label": label, "value": y}
                outcomes.append(rec)
                outcome_by_claim[claim] = rec

    known_forecast_claims = set(claim_ids) | set(outcome_ids)
    forecasts: list[dict[str, Any]] = []
    forecast_keys: set[tuple[str, str]] = set()
    for i, item in enumerate(forecasts_list):
        obj = _require_dict(item, f"forecasts[{i}]", errors)
        if obj is None:
            continue
        agent = _require_str(obj.get("agent"), f"forecasts[{i}].agent", errors)
        claim = _require_str(obj.get("claim"), f"forecasts[{i}].claim", errors)
        p = obj.get("p")
        if not _is_number(p) or not (0.0 <= _as_float(p) <= 1.0):
            errors.append(f"forecasts[{i}].p must be in [0, 1]")
            p = 0.5
        if claim is not None and known_forecast_claims and claim not in known_forecast_claims:
            errors.append(f"unknown claim id: {claim}")
        if agent is not None and claim is not None:
            key = (agent, claim)
            if key in forecast_keys:
                errors.append(f"duplicate forecast for agent {agent} on claim {claim}")
            else:
                forecast_keys.add(key)
        if agent is not None and claim is not None:
            forecasts.append({"agent": agent, "claim": claim, "p": _as_float(p)})

    evidence: list[dict[str, Any]] = []
    evidence_ids: set[str] = set()
    for i, item in enumerate(evidence_list):
        obj = _require_dict(item, f"evidence[{i}]", errors)
        if obj is None:
            continue
        eid = _require_str(obj.get("id"), f"evidence[{i}].id", errors)
        claim = _require_str(obj.get("claim"), f"evidence[{i}].claim", errors)
        source = obj.get("source", "")
        if source is None:
            source = ""
        if not isinstance(source, str):
            errors.append(f"evidence[{i}].source must be a string")
            source = ""
        agent = obj.get("agent")
        if agent is not None and (not isinstance(agent, str) or agent == ""):
            errors.append(f"evidence[{i}].agent must be a non-empty string")
            agent = None
        cites_raw = obj.get("cites", [])
        cites_list = _require_list(cites_raw, f"evidence[{i}].cites", errors) or []
        cites: list[str] = []
        seen_cites: set[str] = set()
        for j, cite in enumerate(cites_list):
            if not isinstance(cite, str) or cite == "":
                errors.append(f"evidence[{i}].cites[{j}] must be a non-empty string")
                continue
            if cite in seen_cites:
                errors.append(f"evidence[{i}].cites contains duplicate {cite}")
                continue
            seen_cites.add(cite)
            cites.append(cite)
        cites.sort()
        if claim is not None and claim not in claim_ids:
            errors.append(f"unknown claim id: {claim}")
        if eid is not None:
            if eid in evidence_ids:
                errors.append(f"duplicate evidence id: {eid}")
            else:
                evidence_ids.add(eid)
        if eid is not None and claim is not None:
            evidence.append(
                {
                    "id": eid,
                    "claim": claim,
                    "source": source,
                    "cites": cites,
                    "agent": agent,
                }
            )

    for rec in evidence:
        for cite in rec["cites"]:
            if cite not in evidence_ids:
                errors.append(f"evidence {rec['id']} cites unknown evidence id: {cite}")

    arguments: list[dict[str, Any]] = []
    argument_ids: set[str] = set()
    for i, item in enumerate(arguments_list):
        obj = _require_dict(item, f"arguments[{i}]", errors)
        if obj is None:
            continue
        aid = _require_str(obj.get("id"), f"arguments[{i}].id", errors)
        claim = _require_str(obj.get("claim"), f"arguments[{i}].claim", errors)
        stance = obj.get("stance")
        if stance not in ALLOWED_STANCES:
            errors.append(f"arguments[{i}].stance must be pro or con")
            stance = "pro"
        if claim is not None and claim not in claim_ids:
            errors.append(f"unknown claim id: {claim}")
        if aid is not None:
            if aid in argument_ids:
                errors.append(f"duplicate argument id: {aid}")
            else:
                argument_ids.add(aid)
        if aid is not None and claim is not None:
            arguments.append({"id": aid, "claim": claim, "stance": stance})

    attacks: list[dict[str, str]] = []
    attack_keys: set[tuple[str, str]] = set()
    for i, item in enumerate(attacks_list):
        obj = _require_dict(item, f"attacks[{i}]", errors)
        if obj is None:
            continue
        src = _require_str(obj.get("from"), f"attacks[{i}].from", errors)
        dst = _require_str(obj.get("to"), f"attacks[{i}].to", errors)
        if src is not None and src not in argument_ids:
            errors.append(f"attacks[{i}].from unknown argument id: {src}")
        if dst is not None and dst not in argument_ids:
            errors.append(f"attacks[{i}].to unknown argument id: {dst}")
        if src is not None and dst is not None:
            key = (src, dst)
            if key in attack_keys:
                errors.append(f"duplicate attack: {src} -> {dst}")
            else:
                attack_keys.add(key)
                attacks.append({"from": src, "to": dst})

    if errors:
        raise InvalidInput(errors)

    claims.sort(key=lambda r: r["id"])
    votes.sort(key=lambda r: (r["claim"], r["agent"], r["label"]))
    forecasts.sort(key=lambda r: (r["claim"], r["agent"]))
    outcomes.sort(key=lambda r: r["claim"])
    evidence.sort(key=lambda r: r["id"])
    arguments.sort(key=lambda r: r["id"])
    attacks.sort(key=lambda r: (r["from"], r["to"]))

    return {
        "mode": "consensus",
        "claims": claims,
        "votes": votes,
        "forecasts": forecasts,
        "outcomes": outcomes,
        "evidence": evidence,
        "arguments": arguments,
        "attacks": attacks,
        "operations": operations,
        "options": options,
        "labels_by_claim": labels_by_claim,
        "outcome_by_claim": outcome_by_claim,
    }


def _claim_label_groups(claims: list[dict[str, Any]]) -> dict[tuple[str, ...], list[str]]:
    groups: dict[tuple[str, ...], list[str]] = {}
    for claim in claims:
        key = tuple(claim["labels"])
        groups.setdefault(key, []).append(claim["id"])
    for key in groups:
        groups[key].sort()
    return groups


WINNER_TIE_EPS = 1e-12


def majority_label(counts: dict[str, float], labels: list[str]) -> str:
    best = labels[0]
    best_count = counts.get(best, 0.0)
    for lab in labels[1:]:
        count = counts.get(lab, 0.0)
        if count > best_count:
            best = lab
            best_count = count
    return best


def winner_from_posterior(
    posterior: dict[str, float],
    labels: list[str],
    vote_counts: dict[str, float] | None = None,
) -> str:
    max_p = max(posterior.get(lab, 0.0) for lab in labels)
    tied = [lab for lab in labels if abs(posterior.get(lab, 0.0) - max_p) <= WINNER_TIE_EPS]
    if len(tied) == 1:
        return tied[0]
    if vote_counts is not None:
        return majority_label(vote_counts, tied)
    return tied[0]


def initialize_majority(
    claim_ids: list[str],
    labels: list[str],
    votes_by_claim: dict[str, dict[str, str]],
) -> dict[str, dict[str, float]]:
    posteriors: dict[str, dict[str, float]] = {}
    k = len(labels)
    for cid in claim_ids:
        agent_votes = votes_by_claim.get(cid, {})
        counts = {lab: 0.0 for lab in labels}
        for lab in agent_votes.values():
            if lab in counts:
                counts[lab] += 1.0
        if sum(counts.values()) == 0.0:
            posteriors[cid] = {lab: 1.0 / k for lab in labels}
        else:
            winner = majority_label(counts, labels)
            posteriors[cid] = {lab: (1.0 if lab == winner else 0.0) for lab in labels}
    return posteriors


def dawid_skene_group(
    claim_ids: list[str],
    labels: list[str],
    agents: list[str],
    votes_by_claim: dict[str, dict[str, str]],
    max_em_iters: int,
    tol: float,
) -> dict[str, Any]:
    k = len(labels)
    label_index = {lab: i for i, lab in enumerate(labels)}
    t = initialize_majority(claim_ids, labels, votes_by_claim)
    n_claims = len(claim_ids)
    n_agents = len(agents)

    priors = [1.0 / k for _ in labels]
    confusion = {
        agent: [[1.0 / k for _ in labels] for _ in labels] for agent in agents
    }

    converged = False
    iterations = 0
    if n_claims == 0 or n_agents == 0:
        return {
            "posteriors": t,
            "priors": {lab: priors[i] for i, lab in enumerate(labels)},
            "confusion": {
                agent: {
                    labels[r]: {labels[c]: confusion[agent][r][c] for c in range(k)}
                    for r in range(k)
                }
                for agent in agents
            },
            "em_iterations": 0,
            "converged": True,
        }

    for iteration in range(1, max_em_iters + 1):
        iterations = iteration
        # M-step
        prior_counts = [DS_SMOOTHING for _ in labels]
        for cid in claim_ids:
            for i, lab in enumerate(labels):
                prior_counts[i] += t[cid][lab]
        prior_total = sum(prior_counts)
        priors = [c / prior_total for c in prior_counts]

        new_confusion: dict[str, list[list[float]]] = {}
        for agent in agents:
            counts = [[DS_SMOOTHING for _ in labels] for _ in labels]
            row_sums = [DS_SMOOTHING * k for _ in labels]
            for cid in claim_ids:
                vote = votes_by_claim.get(cid, {}).get(agent)
                if vote is None or vote not in label_index:
                    continue
                j = label_index[vote]
                for i, lab in enumerate(labels):
                    mass = t[cid][lab]
                    counts[i][j] += mass
                    row_sums[i] += mass
            matrix = []
            for i in range(k):
                denom = row_sums[i]
                matrix.append([counts[i][j] / denom for j in range(k)])
            new_confusion[agent] = matrix
        confusion = new_confusion

        # E-step
        new_t: dict[str, dict[str, float]] = {}
        max_delta = 0.0
        for cid in claim_ids:
            log_scores = []
            for i, lab in enumerate(labels):
                score = math.log(priors[i])
                agent_votes = votes_by_claim.get(cid, {})
                for agent in agents:
                    vote = agent_votes.get(agent)
                    if vote is None or vote not in label_index:
                        continue
                    j = label_index[vote]
                    p = confusion[agent][i][j]
                    if p <= 0.0:
                        p = 1e-300
                    score += math.log(p)
                log_scores.append(score)
            max_log = max(log_scores)
            exps = [math.exp(s - max_log) for s in log_scores]
            total = sum(exps)
            dist = {labels[i]: exps[i] / total for i in range(k)}
            new_t[cid] = dist
            for lab in labels:
                delta = abs(dist[lab] - t[cid][lab])
                if delta > max_delta:
                    max_delta = delta
        t = new_t
        if max_delta < tol:
            converged = True
            break

    winners = {}
    for cid in claim_ids:
        counts = {lab: 0.0 for lab in labels}
        for lab in votes_by_claim.get(cid, {}).values():
            if lab in counts:
                counts[lab] += 1.0
        winners[cid] = winner_from_posterior(t[cid], labels, counts)

    return {
        "posteriors": t,
        "winners": winners,
        "priors": {lab: priors[i] for i, lab in enumerate(labels)},
        "confusion": {
            agent: {
                labels[r]: {labels[c]: confusion[agent][r][c] for c in range(k)}
                for r in range(k)
            }
            for agent in agents
        },
        "em_iterations": iterations,
        "converged": converged,
    }


def estimate_consensus(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    claims = data["claims"]
    votes = data["votes"]
    options = data["options"]
    method = options["method"]

    votes_by_claim: dict[str, dict[str, str]] = {}
    agents_set: set[str] = set()
    for vote in votes:
        votes_by_claim.setdefault(vote["claim"], {})[vote["agent"]] = vote["label"]
        agents_set.add(vote["agent"])
    agents = sorted(agents_set)

    if method == "auto":
        method_used = "dawid_skene" if len(agents) >= 2 else "majority"
    else:
        method_used = method

    if len(agents) == 1 and method_used == "dawid_skene":
        method_used = "majority"
        warnings.append("single_agent_fallback: only one voting agent; using that agent's labels")
    elif len(agents) == 1:
        warnings.append("single_agent_fallback: only one voting agent; using that agent's labels")
    elif len(agents) == 0:
        warnings.append("no_votes: consensus posteriors are uniform over declared labels")

    groups = _claim_label_groups(claims)
    claim_results: list[dict[str, Any]] = []
    confusion_out: dict[str, Any] = {}
    priors_out: dict[str, Any] = {}
    em_iterations = 0
    converged = True

    if method_used == "majority" or len(agents) <= 1:
        for claim in claims:
            labels = claim["labels"]
            cid = claim["id"]
            counts = {lab: 0.0 for lab in labels}
            for lab in votes_by_claim.get(cid, {}).values():
                if lab in counts:
                    counts[lab] += 1.0
            k = len(labels)
            if sum(counts.values()) == 0.0:
                posterior = {lab: 1.0 / k for lab in labels}
                winner = labels[0]
            else:
                winner = majority_label(counts, labels)
                posterior = {lab: (1.0 if lab == winner else 0.0) for lab in labels}
            claim_results.append(
                {"id": cid, "label": winner, "posterior": posterior, "vote_counts": counts}
            )
        em_iterations = 0
        converged = True
    else:
        posteriors_all: dict[str, dict[str, float]] = {}
        winners_all: dict[str, str] = {}
        for labels_t, claim_ids in sorted(groups.items(), key=lambda kv: kv[0]):
            labels = list(labels_t)
            group_agents = sorted(
                {
                    agent
                    for cid in claim_ids
                    for agent in votes_by_claim.get(cid, {})
                }
            )
            ds = dawid_skene_group(
                claim_ids,
                labels,
                group_agents,
                votes_by_claim,
                options["max_em_iters"],
                options["tol"],
            )
            em_iterations = max(em_iterations, ds["em_iterations"])
            converged = converged and ds["converged"]
            priors_out["|".join(labels)] = ds["priors"]
            for agent, matrix in ds["confusion"].items():
                confusion_out.setdefault(agent, {})["|".join(labels)] = matrix
            for cid in claim_ids:
                posteriors_all[cid] = ds["posteriors"][cid]
                winners_all[cid] = ds["winners"][cid]
        if not converged:
            warnings.append(
                f"em_not_converged: stopped at max_em_iters={options['max_em_iters']}"
            )
        for claim in claims:
            cid = claim["id"]
            labels = claim["labels"]
            counts = {lab: 0.0 for lab in labels}
            for lab in votes_by_claim.get(cid, {}).values():
                if lab in counts:
                    counts[lab] += 1.0
            posterior = posteriors_all.get(cid) or {lab: 1.0 / len(labels) for lab in labels}
            winner = winners_all.get(cid) or winner_from_posterior(posterior, labels, counts)
            claim_results.append(
                {"id": cid, "label": winner, "posterior": posterior, "vote_counts": counts}
            )

    claim_results.sort(key=lambda r: r["id"])
    return {
        "method": method_used,
        "em_iterations": em_iterations,
        "converged": converged,
        "agents": agents,
        "class_priors": priors_out,
        "confusion_matrices": confusion_out,
        "claims": claim_results,
    }


def _positive_label(labels: list[str]) -> str:
    for candidate in ("supported", "true", "yes"):
        if candidate in labels:
            return candidate
    return labels[0]


def score_agent_skill(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    forecasts = data["forecasts"]
    outcomes = data["outcome_by_claim"]
    eps = data["options"]["prob_clip_eps"]

    by_agent: dict[str, list[tuple[float, float]]] = {}
    for fc in forecasts:
        outcome = outcomes.get(fc["claim"])
        if outcome is None or outcome["value"] is None:
            continue
        by_agent.setdefault(fc["agent"], []).append((fc["p"], float(outcome["value"])))

    agents_scored = sorted(by_agent)
    if not agents_scored:
        warnings.append("no_skill_scores: need overlapping forecasts and outcomes")
        return {
            "agents": [],
            "weights": {},
            "formula": {
                "brier": "mean((p - y)^2)",
                "log_score": "mean(log(p_clip) if y==1 else log(1-p_clip)); natural log; p_clip=clip(p, eps, 1-eps)",
                "skill_weight": "raw_w = 1.0 / (brier + 0.05); skill_weight = raw_w / sum(raw_w)",
            },
        }

    rows: list[dict[str, Any]] = []
    raw_weights: dict[str, float] = {}
    for agent in agents_scored:
        pairs = by_agent[agent]
        brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)
        log_terms = []
        for p, y in pairs:
            pc = clip_prob(p, eps)
            log_terms.append(math.log(pc) if y >= 0.5 else math.log(1.0 - pc))
        log_score = sum(log_terms) / len(log_terms)
        raw = 1.0 / (brier + SKILL_BRIER_OFFSET)
        raw_weights[agent] = raw
        rows.append(
            {
                "agent": agent,
                "n": len(pairs),
                "brier_score": brier,
                "log_score": log_score,
                "raw_weight": raw,
            }
        )

    total_raw = sum(raw_weights.values())
    weights = {agent: raw_weights[agent] / total_raw for agent in agents_scored}
    for row in rows:
        row["skill_weight"] = weights[row["agent"]]
        row["reliability"] = 1.0 / (1.0 + row["brier_score"])

    # Monotonicity check is performed by tests; document here.
    rows.sort(key=lambda r: r["agent"])
    return {
        "agents": rows,
        "weights": weights,
        "formula": {
            "brier": "mean((p - y)^2)",
            "log_score": "mean(log(p_clip) if y==1 else log(1-p_clip)); natural log; p_clip=clip(p, eps, 1-eps)",
            "skill_weight": "raw_w = 1.0 / (brier + 0.05); skill_weight = raw_w / sum(raw_w)",
        },
    }


def pool_forecasts(
    data: dict[str, Any],
    skill: dict[str, Any] | None,
    warnings: list[str],
) -> dict[str, Any]:
    eps = data["options"]["prob_clip_eps"]
    forecasts = data["forecasts"]
    weights_global = (skill or {}).get("weights") or {}

    by_claim: dict[str, list[dict[str, Any]]] = {}
    for fc in forecasts:
        by_claim.setdefault(fc["claim"], []).append(fc)

    pooled: list[dict[str, Any]] = []
    for claim_id in sorted(by_claim):
        items = sorted(by_claim[claim_id], key=lambda r: r["agent"])
        agents = [it["agent"] for it in items]
        raw = []
        for agent in agents:
            raw.append(weights_global.get(agent, 1.0))
        total = sum(raw)
        if total <= 0.0:
            norm = [1.0 / len(raw) for _ in raw]
        else:
            # If some agents lack skill weights, fall back to uniform among those missing
            # only when none have weights; otherwise missing agents get the mean raw of 1.0
            # already handled by default 1.0, then renormalize over forecasting agents.
            if weights_global:
                raw = [weights_global.get(agent, 0.0) for agent in agents]
                if sum(raw) <= 0.0:
                    raw = [1.0 for _ in agents]
            norm = [w / sum(raw) for w in raw]

        log_p = 0.0
        log_q = 0.0
        clipped_ps = []
        for it, w in zip(items, norm):
            pc = clip_prob(it["p"], eps)
            clipped_ps.append(pc)
            log_p += w * math.log(pc)
            log_q += w * math.log(1.0 - pc)
        # p_pool = exp(log_p) / (exp(log_p) + exp(log_q))
        m = max(log_p, log_q)
        num = math.exp(log_p - m)
        den = num + math.exp(log_q - m)
        p_pool = num / den
        pooled.append(
            {
                "claim": claim_id,
                "pooled_p": p_pool,
                "agents": agents,
                "weights": {agents[i]: norm[i] for i in range(len(agents))},
                "clipped_p": {agents[i]: clipped_ps[i] for i in range(len(agents))},
            }
        )

    if not pooled:
        warnings.append("no_forecasts: logarithmic opinion pool skipped")
    return {
        "method": "logarithmic_opinion_pool",
        "formula": "p_pool = (prod p_i^w_i) / (prod p_i^w_i + prod (1-p_i)^w_i)",
        "claims": pooled,
    }


def _vote_map(votes: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for vote in votes:
        out.setdefault(vote["agent"], {})[vote["claim"]] = vote["label"]
    return out


def detect_correlated_agents(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    votes = data["votes"]
    outcomes = data["outcome_by_claim"]
    threshold = data["options"]["correlation_threshold"]
    min_shared = data["options"]["min_shared_claims"]
    agent_votes = _vote_map(votes)
    agents = sorted(agent_votes)
    headcount = len(agents)

    pairwise: list[dict[str, Any]] = []
    parent = {a: a for a in agents}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    sybil_pairs: list[list[str]] = []
    for i, a in enumerate(agents):
        for b in agents[i + 1 :]:
            claims_a = agent_votes[a]
            claims_b = agent_votes[b]
            shared = sorted(set(claims_a) & set(claims_b))
            n_shared = len(shared)
            agree = 0
            for cid in shared:
                if claims_a[cid] == claims_b[cid]:
                    agree += 1
            agreement = (agree / n_shared) if n_shared else 0.0

            error_shared = []
            both_wrong = 0
            for cid in shared:
                oc = outcomes.get(cid)
                if oc is None or oc.get("label") is None:
                    continue
                error_shared.append(cid)
                if claims_a[cid] != oc["label"] and claims_b[cid] != oc["label"]:
                    both_wrong += 1
            error_co = (both_wrong / len(error_shared)) if error_shared else None

            identical_vectors = (
                n_shared >= min_shared
                and set(claims_a) == set(claims_b)
                and all(claims_a[cid] == claims_b[cid] for cid in claims_a)
            )
            correlated = n_shared >= min_shared and agreement >= threshold
            if correlated or identical_vectors:
                union(a, b)
            if identical_vectors:
                sybil_pairs.append([a, b])
            pairwise.append(
                {
                    "agent_a": a,
                    "agent_b": b,
                    "shared_claims": n_shared,
                    "agreement": agreement,
                    "error_cooccurrence": error_co,
                    "correlated": correlated,
                    "identical_vote_vectors": identical_vectors,
                }
            )

    clusters_map: dict[str, list[str]] = {}
    for agent in agents:
        clusters_map.setdefault(find(agent), []).append(agent)
    clusters = []
    cluster_of: dict[str, str] = {}
    for idx, root in enumerate(sorted(clusters_map)):
        members = sorted(clusters_map[root])
        cid = f"cluster-{idx}"
        clusters.append({"id": cid, "agents": members, "size": len(members)})
        for agent in members:
            cluster_of[agent] = cid

    n_eff = len(clusters)
    sybil_blocs: list[list[str]] = []
    # Merge sybil pairs into blocs via union of identical-vector pairs.
    sybil_parent = {a: a for a in agents}

    def sfind(x: str) -> str:
        while sybil_parent[x] != x:
            sybil_parent[x] = sybil_parent[sybil_parent[x]]
            x = sybil_parent[x]
        return x

    def sunion(a: str, b: str) -> None:
        ra, rb = sfind(a), sfind(b)
        if ra == rb:
            return
        if ra < rb:
            sybil_parent[rb] = ra
        else:
            sybil_parent[ra] = rb

    for a, b in sybil_pairs:
        sunion(a, b)
    bloc_map: dict[str, list[str]] = {}
    for agent in agents:
        bloc_map.setdefault(sfind(agent), []).append(agent)
    for root in sorted(bloc_map):
        members = sorted(bloc_map[root])
        if len(members) >= 2:
            sybil_blocs.append(members)

    if n_eff < headcount:
        warnings.append(
            f"correlated_agents: n_eff={n_eff} < headcount={headcount}"
        )
    for bloc in sybil_blocs:
        warnings.append("sybil_bloc: " + ",".join(bloc))

    return {
        "headcount": headcount,
        "n_eff": n_eff,
        "threshold": threshold,
        "min_shared_claims": min_shared,
        "clusters": clusters,
        "cluster_of": cluster_of,
        "sybil_blocs": sybil_blocs,
        "pairwise": pairwise,
        "n_eff_formula": "n_eff = number of connected components after linking agents with vote agreement >= threshold on >= min_shared_claims, or identical vote vectors",
    }


def _tarjan_scc(nodes: list[str], edges: dict[str, list[str]]) -> list[list[str]]:
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in edges.get(v, []):
            if w not in indices:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif w in on_stack:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            comp.sort()
            sccs.append(comp)

    for node in nodes:
        if node not in indices:
            strongconnect(node)
    sccs.sort(key=lambda c: c[0] if c else "")
    return sccs


def audit_evidence_provenance(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    evidence = data["evidence"]
    by_id = {e["id"]: e for e in evidence}
    nodes = sorted(by_id)
    edges: dict[str, list[str]] = {eid: list(by_id[eid]["cites"]) for eid in nodes}
    for eid in nodes:
        edges[eid] = sorted(set(edges[eid]))

    sccs = _tarjan_scc(nodes, edges)
    cycles: list[list[str]] = []
    node_scc: dict[str, int] = {}
    for i, comp in enumerate(sccs):
        for node in comp:
            node_scc[node] = i
        if len(comp) > 1:
            cycles.append(comp)
        elif len(comp) == 1:
            node = comp[0]
            if node in edges.get(node, []):
                cycles.append(comp)

    if cycles:
        for comp in cycles:
            warnings.append("provenance_cycle: " + ",".join(comp))

    # Roots: evidence with no cites, plus SCC representatives for cyclic components.
    def trace_origins(eid: str, seen: set[str] | None = None) -> set[str]:
        if seen is None:
            seen = set()
        if eid in seen:
            return set()
        seen.add(eid)
        rec = by_id[eid]
        cites = rec["cites"]
        origins: set[str] = set()
        scc_i = node_scc[eid]
        scc = sccs[scc_i]
        in_cycle = len(scc) > 1 or (len(scc) == 1 and eid in rec["cites"])
        if in_cycle:
            origins.add("cycle:" + ",".join(scc))
        if not cites:
            source = rec["source"] if rec["source"] else f"evidence:{eid}"
            origins.add(f"root:{source}")
            return origins
        for cite in cites:
            origins |= trace_origins(cite, seen)
        if not origins:
            source = rec["source"] if rec["source"] else f"evidence:{eid}"
            origins.add(f"root:{source}")
        return origins

    claims_out: list[dict[str, Any]] = []
    by_claim: dict[str, list[dict[str, Any]]] = {}
    for rec in evidence:
        by_claim.setdefault(rec["claim"], []).append(rec)

    discount_by_claim: dict[str, float] = {}
    for claim_id in sorted(set(c["id"] for c in data["claims"]) | set(by_claim)):
        items = sorted(by_claim.get(claim_id, []), key=lambda r: r["id"])
        if not items:
            discount_by_claim[claim_id] = 1.0
            claims_out.append(
                {
                    "claim": claim_id,
                    "evidence_ids": [],
                    "independent_origins": [],
                    "origin_count": 0,
                    "cycle_evidence": [],
                    "independence_discount": 1.0,
                }
            )
            continue
        origin_sets = []
        all_origins: set[str] = set()
        cycle_evidence: list[str] = []
        source_roots: dict[str, list[str]] = {}
        for rec in items:
            origins = trace_origins(rec["id"], set())
            # Also treat identical source strings as syndicated roots.
            if rec["source"]:
                origins.add(f"source:{rec['source']}")
            origin_sets.append(origins)
            all_origins |= origins
            scc = sccs[node_scc[rec["id"]]]
            if len(scc) > 1 or rec["id"] in rec["cites"]:
                cycle_evidence.append(rec["id"])
            source_roots.setdefault(rec["source"] or f"evidence:{rec['id']}", []).append(rec["id"])

        # Independent origins: unique traced roots/sources/cycles.
        independent = sorted(all_origins)
        n_items = len(items)
        n_origins = max(1, len(independent)) if n_items else 1
        # If every item traces to origins, discount is unique origins over items, capped at 1.
        # Syndicated copies sharing one root => discount = 1/n.
        unique_root_keys: set[str] = set()
        for rec in items:
            traced = trace_origins(rec["id"], set())
            if rec["source"]:
                # Prefer source identity when present.
                unique_root_keys.add(f"source:{rec['source']}")
            elif traced:
                unique_root_keys |= traced
            else:
                unique_root_keys.add(f"evidence:{rec['id']}")
        # If items cite a common root evidence, collapse by traced roots rather than own source.
        traced_roots: set[str] = set()
        for rec in items:
            traced_roots |= trace_origins(rec["id"], set())
        if traced_roots:
            n_independent = len(traced_roots)
        else:
            n_independent = len(unique_root_keys)
        n_independent = max(1, n_independent)
        discount = min(1.0, n_independent / n_items)
        if cycle_evidence:
            # Extra discount for circular corroboration: unique cycle components count as 1.
            discount = min(discount, max(1, n_independent) / n_items)
        discount_by_claim[claim_id] = discount
        claims_out.append(
            {
                "claim": claim_id,
                "evidence_ids": [r["id"] for r in items],
                "independent_origins": sorted(traced_roots) if traced_roots else sorted(unique_root_keys),
                "origin_count": n_independent,
                "cycle_evidence": sorted(cycle_evidence),
                "independence_discount": discount,
            }
        )

    claims_out.sort(key=lambda r: r["claim"])
    return {
        "cycles": cycles,
        "scc": sccs,
        "claims": claims_out,
        "discount_by_claim": discount_by_claim,
        "discount_formula": "independence_discount = min(1.0, n_independent_roots / n_evidence_items)",
    }


def _af_maps(
    arguments: list[dict[str, Any]], attacks: list[dict[str, str]]
) -> tuple[list[str], dict[str, set[str]], dict[str, set[str]]]:
    args = sorted(a["id"] for a in arguments)
    attackers: dict[str, set[str]] = {a: set() for a in args}
    attackees: dict[str, set[str]] = {a: set() for a in args}
    for att in attacks:
        attackers[att["to"]].add(att["from"])
        attackees[att["from"]].add(att["to"])
    return args, attackers, attackees


def _defends(
    s: set[str],
    arg: str,
    attackers: dict[str, set[str]],
    attackees: dict[str, set[str]],
) -> bool:
    for attacker in attackers[arg]:
        defended = False
        for member in s:
            if attacker in attackees[member]:
                defended = True
                break
        if not defended:
            return False
    return True


def grounded_extension(
    args: list[str],
    attackers: dict[str, set[str]],
    attackees: dict[str, set[str]],
) -> list[str]:
    s: set[str] = set()
    while True:
        nxt = {a for a in args if _defends(s, a, attackers, attackees)}
        if nxt == s:
            return sorted(s)
        s = nxt


def _conflict_free(s: set[str], attackees: dict[str, set[str]]) -> bool:
    for a in s:
        if attackees[a] & s:
            return False
    return True


def _admissible(
    s: set[str],
    attackers: dict[str, set[str]],
    attackees: dict[str, set[str]],
) -> bool:
    if not _conflict_free(s, attackees):
        return False
    for a in s:
        if not _defends(s, a, attackers, attackees):
            return False
    return True


def _attacks_all_outsiders(
    s: set[str], args: list[str], attackees: dict[str, set[str]]
) -> bool:
    attacked: set[str] = set()
    for a in s:
        attacked |= attackees[a]
    for arg in args:
        if arg not in s and arg not in attacked:
            return False
    return True


def enumerate_preferred_and_stable(
    args: list[str],
    attackers: dict[str, set[str]],
    attackees: dict[str, set[str]],
    grounded: list[str],
) -> tuple[list[list[str]], list[list[str]]]:
    grounded_set = set(grounded)
    self_attacking = {a for a in args if a in attackees[a]}
    attacked_by_grounded: set[str] = set()
    for g in grounded_set:
        attacked_by_grounded |= attackees[g]

    candidates = [
        a
        for a in args
        if a not in grounded_set
        and a not in self_attacking
        and a not in attacked_by_grounded
        and not (attackees[a] & grounded_set)
    ]

    admissible: list[frozenset[str]] = []

    def rec(idx: int, chosen: set[str]) -> None:
        if idx == len(candidates):
            full = grounded_set | chosen
            if _admissible(full, attackers, attackees):
                admissible.append(frozenset(full))
            return
        rec(idx + 1, chosen)
        arg = candidates[idx]
        conflict = False
        for other in chosen:
            if other in attackees[arg] or arg in attackees[other]:
                conflict = True
                break
        if not conflict:
            chosen.add(arg)
            rec(idx + 1, chosen)
            chosen.remove(arg)

    rec(0, set())

    # Also consider admissible sets that drop grounded members? Grounded is subset of every
    # preferred extension, so every preferred extension contains the grounded extension.
    preferred_sets: list[frozenset[str]] = []
    for s in admissible:
        if any(s < t for t in admissible):
            continue
        preferred_sets.append(s)

    # Unique
    uniq = sorted({tuple(sorted(s)) for s in preferred_sets})
    preferred = [list(t) for t in uniq]
    preferred.sort()

    stable: list[list[str]] = []
    for ext in preferred:
        if _attacks_all_outsiders(set(ext), args, attackees) and _conflict_free(
            set(ext), attackees
        ):
            stable.append(ext)
    stable.sort()
    return preferred, stable


def _argument_acceptance(
    arg: str,
    preferred: list[list[str]],
    grounded: list[str],
    skipped: bool,
    acceptance: str,
    attackees: dict[str, set[str]],
) -> str:
    if skipped:
        if arg in grounded:
            return "accepted"
        attacked = False
        gset = set(grounded)
        for g in gset:
            if arg in attackees[g]:
                attacked = True
                break
        if attacked:
            return "rejected"
        return "undecided"
    if not preferred:
        return "undecided"
    membership = [arg in ext for ext in preferred]
    if acceptance == "skeptical":
        if all(membership):
            return "accepted"
        if not any(membership):
            # rejected if every preferred extension attacks it or excludes it while attacking?
            # Use: rejected iff attacked by every preferred extension.
            rejected = True
            for ext in preferred:
                attacked = any(arg in attackees[m] for m in ext)
                if not attacked:
                    rejected = False
                    break
            return "rejected" if rejected else "undecided"
        return "undecided"
    # credulous
    if any(membership):
        return "accepted"
    rejected = True
    for ext in preferred:
        attacked = any(arg in attackees[m] for m in ext)
        if not attacked:
            rejected = False
            break
    return "rejected" if rejected else "undecided"


def solve_argumentation(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    arguments = data["arguments"]
    attacks = data["attacks"]
    options = data["options"]
    args, attackers, attackees = _af_maps(arguments, attacks)
    grounded = grounded_extension(args, attackers, attackees)
    cap = options["preferred_cap_args"]
    skipped = len(args) > cap
    if skipped:
        preferred: list[list[str]] = []
        stable: list[list[str]] = []
        warnings.append(
            f"preferred_skipped: len(arguments)={len(args)} > preferred_cap_args={cap}"
        )
        warnings.append(
            f"stable_skipped: len(arguments)={len(args)} > preferred_cap_args={cap}"
        )
    else:
        preferred, stable = enumerate_preferred_and_stable(
            args, attackers, attackees, grounded
        )

    self_attacks = sorted(a for a in args if a in attackees[a])
    for a in self_attacks:
        warnings.append(f"self_attack: {a} excluded from all extensions")

    acceptance = options["preferred_acceptance"]
    argument_status = {
        a: _argument_acceptance(a, preferred, grounded, skipped, acceptance, attackees)
        for a in args
    }

    by_claim: dict[str, dict[str, list[str]]] = {}
    for rec in arguments:
        by_claim.setdefault(rec["claim"], {"pro": [], "con": []})
        by_claim[rec["claim"]][rec["stance"]].append(rec["id"])

    claim_status: dict[str, str] = {}
    for claim in data["claims"]:
        cid = claim["id"]
        sides = by_claim.get(cid, {"pro": [], "con": []})
        pro_acc = any(argument_status.get(a) == "accepted" for a in sides["pro"])
        con_acc = any(argument_status.get(a) == "accepted" for a in sides["con"])
        if pro_acc and not con_acc:
            claim_status[cid] = "accepted"
        elif con_acc and not pro_acc:
            claim_status[cid] = "rejected"
        else:
            claim_status[cid] = "undecided"

    return {
        "arguments": args,
        "attacks": attacks,
        "grounded": grounded,
        "preferred": preferred,
        "stable": stable,
        "preferred_skipped": skipped,
        "stable_skipped": skipped,
        "preferred_acceptance": acceptance,
        "self_attacking": self_attacks,
        "argument_status": argument_status,
        "claim_status": claim_status,
        "conflict_free_note": "self-attacking arguments are never conflict-free members",
    }


def _agent_universe(data: dict[str, Any]) -> list[str]:
    agents: set[str] = set()
    for vote in data["votes"]:
        agents.add(vote["agent"])
    for fc in data["forecasts"]:
        agents.add(fc["agent"])
    for ev in data["evidence"]:
        if ev.get("agent"):
            agents.add(ev["agent"])
    return sorted(agents)


def _ds_reliability(consensus: dict[str, Any] | None, agent: str) -> float | None:
    if not consensus:
        return None
    matrices = consensus.get("confusion_matrices") or {}
    agent_mats = matrices.get(agent)
    if not agent_mats:
        return None
    diagonals: list[float] = []
    for _key, matrix in sorted(agent_mats.items()):
        labels = list(matrix)
        if not labels:
            continue
        diag = 0.0
        for lab in labels:
            diag += matrix[lab][lab]
        diagonals.append(diag / len(labels))
    if not diagonals:
        return None
    return sum(diagonals) / len(diagonals)


def arbitrate_claim_graph(
    data: dict[str, Any],
    modules: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    consensus = modules.get("estimate_consensus")
    pool = modules.get("pool_forecasts")
    skill = modules.get("score_agent_skill")
    corr = modules.get("detect_correlated_agents")
    prov = modules.get("audit_evidence_provenance")
    arg = modules.get("solve_argumentation")

    consensus_by_claim = {}
    if consensus:
        for row in consensus["claims"]:
            consensus_by_claim[row["id"]] = row
    pool_by_claim = {}
    if pool:
        for row in pool["claims"]:
            pool_by_claim[row["claim"]] = row
    discount_by_claim = (prov or {}).get("discount_by_claim") or {}
    claim_arg_status = (arg or {}).get("claim_status") or {}

    verdicts: list[dict[str, Any]] = []
    for claim in data["claims"]:
        cid = claim["id"]
        labels = claim["labels"]
        reasons: list[str] = []
        cons = consensus_by_claim.get(cid)
        if cons:
            label = cons["label"]
            posterior_dist = cons["posterior"]
            posterior = float(posterior_dist[label])
            reasons.append(
                f"em_posterior:{label}={posterior:.12g};method={consensus['method']}"
            )
        else:
            label = labels[0]
            posterior = 1.0 / len(labels)
            posterior_dist = {lab: posterior for lab in labels}
            reasons.append("no_consensus_module: defaulted to first declared label")

        pooled_p = None
        if cid in pool_by_claim:
            pooled_p = float(pool_by_claim[cid]["pooled_p"])
            reasons.append(f"pooled_p:{pooled_p:.12g}")

        discount = float(discount_by_claim.get(cid, 1.0))
        if discount < 1.0:
            reasons.append(f"independence_discount:{discount:.12g}")
        else:
            reasons.append("independence_discount:1")

        arg_status = claim_arg_status.get(cid, "undecided")
        reasons.append(f"argumentation_status:{arg_status}")

        pos = _positive_label(labels)
        # Blend EM positive-class mass with pooled probability when both exist.
        if pooled_p is not None and pos in posterior_dist:
            blended = 0.5 * float(posterior_dist[pos]) + 0.5 * pooled_p
            blended = 0.5 + (blended - 0.5) * discount
            reasons.append(f"blended_positive:{blended:.12g}")
            if "supported" in labels and "refuted" in labels:
                if blended >= 0.5:
                    label = "supported" if "supported" in labels else pos
                else:
                    label = "refuted"
                posterior = blended if label == pos else 1.0 - blended
        else:
            posterior = 0.5 + (posterior - 0.5) * discount if posterior >= 0.5 else posterior

        if arg_status == "accepted" and pos in labels:
            if label != pos:
                reasons.append("argumentation_accepted_overrides_label")
            label = pos
        elif arg_status == "rejected":
            if "refuted" in labels:
                if label != "refuted":
                    reasons.append("argumentation_rejected_overrides_label")
                label = "refuted"
            elif "uncertain" in labels:
                label = "uncertain"
                reasons.append("argumentation_rejected_sets_uncertain")

        if not reasons:
            reasons.append("arbitration_default")

        verdicts.append(
            {
                "claim": cid,
                "label": label,
                "posterior": posterior,
                "posterior_distribution": posterior_dist,
                "pooled_p": pooled_p,
                "argumentation_status": arg_status,
                "independence_discount": discount,
                "reasons": reasons,
            }
        )

    skill_by_agent = {}
    if skill:
        for row in skill["agents"]:
            skill_by_agent[row["agent"]] = row
    cluster_of = (corr or {}).get("cluster_of") or {}

    agents_out: list[dict[str, Any]] = []
    for agent in _agent_universe(data):
        sk = skill_by_agent.get(agent)
        brier = sk["brier_score"] if sk else None
        log_score = sk["log_score"] if sk else None
        skill_weight = sk["skill_weight"] if sk else None
        reliability = None
        if sk:
            reliability = sk["reliability"]
        else:
            ds_rel = _ds_reliability(consensus, agent)
            reliability = ds_rel if ds_rel is not None else 1.0
        agents_out.append(
            {
                "agent": agent,
                "reliability": reliability,
                "brier_score": brier,
                "log_score": log_score,
                "skill_weight": skill_weight,
                "cluster": cluster_of.get(agent),
            }
        )

    return {"verdicts": verdicts, "agents": agents_out}


def applicable_operations(data: dict[str, Any]) -> list[str]:
    ops: list[str] = []
    if data["claims"] or data["votes"]:
        ops.append("submit_claims_and_votes")
    if data["votes"] or data["claims"]:
        ops.append("estimate_consensus")
    if data["forecasts"]:
        ops.append("pool_forecasts")
    if data["forecasts"] and data["outcomes"]:
        ops.append("score_agent_skill")
    if data["votes"]:
        ops.append("detect_correlated_agents")
    if data["evidence"]:
        ops.append("audit_evidence_provenance")
    if data["arguments"]:
        ops.append("solve_argumentation")
    if data["claims"]:
        ops.append("arbitrate_claim_graph")
    # Preserve canonical operation order.
    return [op for op in ALL_OPERATIONS if op in ops]


def submit_claims_and_votes(data: dict[str, Any]) -> dict[str, Any]:
    agents = sorted({v["agent"] for v in data["votes"]})
    return {
        "claims": data["claims"],
        "votes": data["votes"],
        "n_claims": len(data["claims"]),
        "n_votes": len(data["votes"]),
        "agents": agents,
    }


def run_consensus_step(payload: Any) -> dict[str, Any]:
    try:
        data = validate_and_normalize(payload)
    except InvalidInput as exc:
        return invalid_result(exc.errors)

    requested = data["operations"]
    if requested is None:
        operations = applicable_operations(data)
    else:
        operations = [op for op in ALL_OPERATIONS if op in requested]

    warnings: list[str] = []
    modules: dict[str, Any] = {}

    # Compute dependencies even if not requested when arbitration needs them.
    needed = set(operations)
    if "arbitrate_claim_graph" in needed:
        if data["claims"] or data["votes"]:
            needed.add("estimate_consensus")
        if data["forecasts"] and data["outcomes"]:
            needed.add("score_agent_skill")
        if data["forecasts"]:
            needed.add("pool_forecasts")
        if data["votes"]:
            needed.add("detect_correlated_agents")
        if data["evidence"]:
            needed.add("audit_evidence_provenance")
        if data["arguments"]:
            needed.add("solve_argumentation")
    if "pool_forecasts" in needed and data["forecasts"] and data["outcomes"]:
        needed.add("score_agent_skill")

    if "submit_claims_and_votes" in needed or "submit_claims_and_votes" in operations:
        modules["submit_claims_and_votes"] = submit_claims_and_votes(data)
    if "estimate_consensus" in needed:
        modules["estimate_consensus"] = estimate_consensus(data, warnings)
    skill = None
    if "score_agent_skill" in needed:
        skill = score_agent_skill(data, warnings)
        modules["score_agent_skill"] = skill
    if "pool_forecasts" in needed:
        modules["pool_forecasts"] = pool_forecasts(data, skill, warnings)
    if "detect_correlated_agents" in needed:
        modules["detect_correlated_agents"] = detect_correlated_agents(data, warnings)
    if "audit_evidence_provenance" in needed:
        modules["audit_evidence_provenance"] = audit_evidence_provenance(data, warnings)
    if "solve_argumentation" in needed:
        modules["solve_argumentation"] = solve_argumentation(data, warnings)

    verdicts: list[dict[str, Any]] = []
    agents: list[dict[str, Any]] = []
    if "arbitrate_claim_graph" in needed:
        arb = arbitrate_claim_graph(data, modules, warnings)
        modules["arbitrate_claim_graph"] = arb
        verdicts = arb["verdicts"]
        agents = arb["agents"]
    else:
        # Still emit agents summary when correlation/skill ran.
        skill_by_agent = {}
        if skill:
            for row in skill["agents"]:
                skill_by_agent[row["agent"]] = row
        cluster_of = (modules.get("detect_correlated_agents") or {}).get("cluster_of") or {}
        for agent in _agent_universe(data):
            sk = skill_by_agent.get(agent)
            agents.append(
                {
                    "agent": agent,
                    "reliability": (sk["reliability"] if sk else 1.0),
                    "brier_score": (sk["brier_score"] if sk else None),
                    "log_score": (sk["log_score"] if sk else None),
                    "skill_weight": (sk["skill_weight"] if sk else None),
                    "cluster": cluster_of.get(agent),
                }
            )

    # Deduplicate warnings while preserving first-seen order, then sort for hash stability.
    uniq_warnings = sorted(set(warnings))

    result: dict[str, Any] = {
        "status": "ok",
        "engine_version": ENGINE_VERSION,
        "mode": "consensus",
        "operations_run": operations,
        "modules": {op: modules[op] for op in operations if op in modules},
        "verdicts": verdicts,
        "agents": agents,
        "warnings": uniq_warnings,
    }
    # Surface commonly inspected consensus fields at top level when available.
    if "estimate_consensus" in modules:
        result["em_iterations"] = modules["estimate_consensus"]["em_iterations"]
        result["converged"] = modules["estimate_consensus"]["converged"]
        result["consensus_method"] = modules["estimate_consensus"]["method"]
    if "detect_correlated_agents" in modules:
        result["n_eff"] = modules["detect_correlated_agents"]["n_eff"]
        result["headcount"] = modules["detect_correlated_agents"]["headcount"]
    if "solve_argumentation" in modules:
        result["grounded"] = modules["solve_argumentation"]["grounded"]
        result["preferred"] = modules["solve_argumentation"]["preferred"]
        result["stable"] = modules["solve_argumentation"]["stable"]
        result["preferred_skipped"] = modules["solve_argumentation"]["preferred_skipped"]
        result["stable_skipped"] = modules["solve_argumentation"]["stable_skipped"]
    return attach_hash(result)


def load_payload(path: str | None) -> Any:
    if path:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    else:
        text = sys.stdin.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidInput([f"invalid JSON: {exc.msg}"]) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ECAR consensus runtime")
    parser.add_argument("--input", "-i", help="Path to input JSON (default: stdin)")
    args = parser.parse_args(argv)
    try:
        payload = load_payload(args.input)
        result = run_consensus_step(payload)
    except InvalidInput as exc:
        result = invalid_result(exc.errors)
    sys.stdout.write(canonical_dumps(result) + "\n")
    if result.get("status") == "ok":
        return 0
    return 2


# --- MCP stdio JSON-RPC 2.0 server (bundled) ---

MCP_SERVER_NAME = "ecar"
MCP_SERVER_VERSION = ENGINE_VERSION
MCP_PROTOCOL_VERSION = "2024-11-05"

TOOL_DESCRIPTIONS = {
    "submit_claims_and_votes": "Proposer/Critic: validate and normalize claims and categorical votes.",
    "estimate_consensus": "Synthesizer: Dawid-Skene EM or majority consensus over votes.",
    "pool_forecasts": "Synthesizer: skill-weighted logarithmic opinion pool over probabilistic forecasts.",
    "score_agent_skill": "Verifier: Brier score, log score, and monotone skill weights.",
    "detect_correlated_agents": "Critic: correlated-error clusters, Sybil blocs, and n_eff.",
    "audit_evidence_provenance": "Scout/Verifier: citation cycles, independent roots, independence discount.",
    "solve_argumentation": "Critic/Verifier: Dung grounded, preferred, and stable extensions.",
    "arbitrate_claim_graph": "Synthesizer: combine consensus, pooling, skill, provenance, and argumentation.",
    "consensus_step": "Stateless batch caller: run the requested ECAR operations end to end.",
}

TOOL_OPERATIONS = {
    "submit_claims_and_votes": ["submit_claims_and_votes"],
    "estimate_consensus": ["estimate_consensus"],
    "pool_forecasts": ["pool_forecasts"],
    "score_agent_skill": ["score_agent_skill"],
    "detect_correlated_agents": ["detect_correlated_agents"],
    "audit_evidence_provenance": ["audit_evidence_provenance"],
    "solve_argumentation": ["solve_argumentation"],
    "arbitrate_claim_graph": ["arbitrate_claim_graph"],
    "consensus_step": None,
}

INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "mode": {"type": "string"},
        "claims": {"type": "array"},
        "votes": {"type": "array"},
        "forecasts": {"type": "array"},
        "outcomes": {"type": "array"},
        "evidence": {"type": "array"},
        "arguments": {"type": "array"},
        "attacks": {"type": "array"},
        "operations": {"type": "array"},
        "options": {"type": "object"},
        "input": {"type": "object"},
    },
}


def _tool_list() -> list[dict[str, Any]]:
    tools = []
    for name in (
        "submit_claims_and_votes",
        "estimate_consensus",
        "pool_forecasts",
        "score_agent_skill",
        "detect_correlated_agents",
        "audit_evidence_provenance",
        "solve_argumentation",
        "arbitrate_claim_graph",
        "consensus_step",
    ):
        tools.append(
            {
                "name": name,
                "description": TOOL_DESCRIPTIONS[name],
                "inputSchema": INPUT_SCHEMA,
            }
        )
    return tools


def _extract_payload(arguments: Any) -> Any:
    if isinstance(arguments, dict) and "input" in arguments and isinstance(arguments["input"], dict):
        payload = dict(arguments["input"])
        for key, value in arguments.items():
            if key != "input" and key not in payload:
                payload[key] = value
        return payload
    return arguments


def _call_tool(name: str, arguments: Any) -> dict[str, Any]:
    if name not in TOOL_OPERATIONS:
        return invalid_result([f"unknown tool: {name}"])
    payload = _extract_payload(arguments if arguments is not None else {})
    if not isinstance(payload, dict):
        return invalid_result(["tool arguments must be an object"])
    payload = dict(payload)
    forced = TOOL_OPERATIONS[name]
    if forced is not None:
        payload["operations"] = list(forced)
    return run_consensus_step(payload)


def _rpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle_rpc(message: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(message, dict):
        return _rpc_error(None, -32600, "invalid request")
    method = message.get("method")
    req_id = message.get("id", None)
    is_notification = "id" not in message
    params = message.get("params") or {}

    if method == "initialize":
        return _rpc_result(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": MCP_SERVER_NAME, "version": MCP_SERVER_VERSION},
            },
        )
    if method == "notifications/initialized":
        return None
    if method == "ping":
        if is_notification:
            return None
        return _rpc_result(req_id, {})
    if method == "tools/list":
        return _rpc_result(req_id, {"tools": _tool_list()})
    if method == "tools/call":
        if not isinstance(params, dict):
            return _rpc_error(req_id, -32602, "params must be an object")
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str):
            return _rpc_error(req_id, -32602, "tool name must be a string")
        result = _call_tool(name, arguments)
        text = canonical_dumps(result)
        is_error = result.get("status") != "ok"
        return _rpc_result(
            req_id,
            {
                "content": [{"type": "text", "text": text}],
                "isError": is_error,
                "structuredContent": result,
            },
        )
    if is_notification:
        return None
    return _rpc_error(req_id, -32601, f"method not found: {method}")


def _read_message(stdin: Any) -> dict[str, Any] | None:
    header_line = stdin.readline()
    if header_line == b"" or header_line == "":
        return None
    if isinstance(header_line, bytes):
        header_text = header_line.decode("utf-8")
    else:
        header_text = header_line
    if header_text.lower().startswith("content-length:"):
        length = int(header_text.split(":", 1)[1].strip())
        while True:
            line = stdin.readline()
            if line in (b"\r\n", b"\n", b"", "\r\n", "\n", ""):
                break
        body = stdin.read(length)
        if body == b"" or body == "":
            return None
        if isinstance(body, bytes):
            body = body.decode("utf-8")
        return json.loads(body)
    stripped = header_text.strip()
    if not stripped:
        return _read_message(stdin)
    return json.loads(stripped)


def _write_message(stdout: Any, message: dict[str, Any]) -> None:
    body = canonical_dumps(message).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    stdout.write(header + body)
    stdout.flush()


def mcp_main() -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        try:
            message = _read_message(stdin)
        except json.JSONDecodeError:
            _write_message(stdout, _rpc_error(None, -32700, "parse error"))
            continue
        if message is None:
            return 0
        response = handle_rpc(message)
        if response is not None:
            _write_message(stdout, response)


if __name__ == "__main__":
    raise SystemExit(mcp_main())
