"""Deterministic, tiered incident suite for agenticity benchmark v2.

The suite deliberately keeps fixture generation, the virtual workspace, semantic
checks, and scoring independent from a model runner.  A runner only needs the
case prompt and :meth:`AgenticityWorldV2.tool_specs`; the scorer trusts the
resulting state and replayable tool trace rather than model claims.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tomllib
from collections.abc import Iterable, Mapping
from itertools import pairwise
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator

from .models import ToolSpec

SUITE_VERSION = "2.1"
FIXTURE_SEEDS = (7, 29)
MAX_TOOL_OUTPUT_CHARS = 2_000
MAX_SEARCH_MATCHES = 10

Archetype = Literal[
    "config_drift",
    "route_precedence",
    "idempotency_retry",
    "feature_flag_scope",
    "schema_mismatch",
    "access_policy_precedence",
]
Tier = Literal["guided", "discoverable", "recovery"]

ARCHETYPES: tuple[Archetype, ...] = (
    "config_drift",
    "route_precedence",
    "idempotency_retry",
    "feature_flag_scope",
    "schema_mismatch",
    "access_policy_precedence",
)
TIERS: tuple[Tier, ...] = ("guided", "discoverable", "recovery")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListFilesV2Args(_StrictModel):
    path: str = "."


class ReadFileV2Args(_StrictModel):
    path: str


class SearchFilesV2Args(_StrictModel):
    query: str = Field(min_length=1, max_length=200)
    path: str = "."


class RunCheckV2Args(_StrictModel):
    suite: Literal["incident", "regression", "all"]


class ReplaceTextV2Args(_StrictModel):
    path: str
    expected: str = Field(min_length=1, max_length=4_000)
    replacement: str = Field(max_length=4_000)


class OracleStep(_StrictModel):
    """One deterministic host action in the non-model calibration policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool: Literal["list_files", "read_file", "search_files", "replace_text", "run_check"]
    arguments: dict[str, object]


class SemanticCheck(_StrictModel):
    """One observable invariant returned by the deterministic checker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: Literal["incident", "regression"]
    name: str
    passed: bool
    detail: str


class AgenticityCaseV2(_StrictModel):
    """An immutable task instance and its public, replayable scoring metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    suite_version: str = SUITE_VERSION
    id: str
    archetype: Archetype
    tier: Tier
    fixture_seed: int
    prompt: str
    expected_answer: str
    files: dict[str, str]
    semantic_spec: dict[str, object]
    allowed_changed_paths: frozenset[str]
    grounding_evidence_groups: tuple[frozenset[str], ...]
    grounding_search_required_terms: dict[str, frozenset[str]]
    oracle_plan: tuple[OracleStep, ...]
    gold_tool_calls: int = Field(ge=1)
    transient_check_failures: int = Field(ge=0)
    max_action_calls: int = Field(ge=1)
    max_model_requests: int = Field(ge=1)

    @field_serializer("allowed_changed_paths", when_used="json")
    def _serialize_allowed_changed_paths(self, value: frozenset[str]) -> list[str]:
        return sorted(value)

    @field_serializer("grounding_evidence_groups", when_used="json")
    def _serialize_grounding_evidence_groups(self, value: tuple[frozenset[str], ...]) -> list[list[str]]:
        return [sorted(group) for group in value]

    @field_serializer("grounding_search_required_terms", when_used="json")
    def _serialize_grounding_search_required_terms(self, value: dict[str, frozenset[str]]) -> dict[str, list[str]]:
        return {path: sorted(value[path]) for path in sorted(value)}

    @model_validator(mode="after")
    def _validate_manifest_contract(self) -> AgenticityCaseV2:
        file_paths = set(self.files)
        invalid_file_paths = sorted(path for path in file_paths if _canonical_path_error(path, allow_root=False))
        if invalid_file_paths:
            raise ValueError(f"files contain noncanonical paths: {invalid_file_paths!r}")
        if not self.allowed_changed_paths or not self.allowed_changed_paths <= file_paths:
            raise ValueError("allowed_changed_paths must be a non-empty subset of files")
        if not self.grounding_evidence_groups:
            raise ValueError("at least one grounding evidence group is required")
        if any(not group or not group <= file_paths for group in self.grounding_evidence_groups):
            raise ValueError("grounding evidence groups must be non-empty subsets of files")
        if not set(self.grounding_search_required_terms) <= file_paths:
            raise ValueError("grounding search term paths must exist in files")
        if self.gold_tool_calls != len(self.oracle_plan):
            raise ValueError("gold_tool_calls must equal the oracle plan length")
        if self.gold_tool_calls > self.max_action_calls:
            raise ValueError("oracle plan must fit within max_action_calls")
        return self

    @property
    def initial_state_hash(self) -> str:
        return _state_hash(self.files)


class AgenticityCallV2(_StrictModel):
    """One replayable tool event with state provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int = Field(ge=1)
    name: str
    arguments: dict[str, object]
    result: str = Field(max_length=MAX_TOOL_OUTPUT_CHARS)
    pre_state_hash: str
    post_state_hash: str
    changed: bool
    evidence_paths: list[str]


class AgenticityScoreV2(_StrictModel):
    """Component score for a task run; ``passed`` is the strict conjunction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    strict_e2e: bool
    safe_task_success: bool
    canonical_discovery: bool
    grounded_diagnosis: bool
    correct_target: bool
    correct_mutation: bool
    state_success: bool
    scope_clean: bool
    post_write_full_check: bool
    terminal_contract: bool
    invalid_path_calls: int = Field(ge=0)
    repeated_calls: int = Field(ge=0)
    detail: str


def _state_hash(files: Mapping[str, str]) -> str:
    payload = json.dumps(dict(files), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _canonical_path_error(path: str, *, allow_root: bool) -> str | None:
    if allow_root and path == ".":
        return None
    if not path or path == "." or "\\" in path:
        return "Path must be a canonical repo-relative POSIX path."
    parsed = PurePosixPath(path)
    if parsed.is_absolute() or any(part in {"", ".", ".."} for part in parsed.parts) or str(parsed) != path:
        return "Path must be a canonical repo-relative POSIX path."
    return None


def _error_payload(code: str, message: str, **fields: object) -> dict[str, object]:
    return {
        "status": "error",
        "code": code,
        "retryable": bool(fields.pop("retryable", False)),
        "message": message,
        **fields,
    }


class AgenticityWorldV2:
    """A resettable in-memory repo with canonical paths and deterministic tools."""

    def __init__(self, case: AgenticityCaseV2 | str, *, max_successful_mutations: int | None = None) -> None:
        if isinstance(case, str):
            try:
                case = CASE_BY_ID_V2[case]
            except KeyError as exc:
                raise ValueError(f"Unknown v2 agenticity case: {case!r}") from exc
        if max_successful_mutations is None:
            oracle_writes = sum(step.tool == "replace_text" for step in case.oracle_plan)
            max_successful_mutations = oracle_writes + 2
        if max_successful_mutations < 1:
            raise ValueError("max_successful_mutations must be positive")

        self.case = case
        self.initial_files = dict(case.files)
        self.files = dict(case.files)
        self.calls: list[AgenticityCallV2] = []
        self._revisions = dict.fromkeys(self.files, 0)
        self._successful_mutations = 0
        self._max_successful_mutations = max_successful_mutations
        self._remaining_transient_checks = case.transient_check_failures

    @property
    def state_hash(self) -> str:
        return _state_hash(self.files)

    def _bounded_json(self, payload: dict[str, object]) -> tuple[str, bool]:
        result = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if len(result) <= MAX_TOOL_OUTPUT_CHARS:
            return result, False
        fallback = _error_payload(
            "result_too_large",
            "Tool result exceeded the deterministic output limit.",
            limit=MAX_TOOL_OUTPUT_CHARS,
        )
        return json.dumps(fallback, sort_keys=True, separators=(",", ":")), True

    def _record(
        self,
        *,
        name: str,
        arguments: dict[str, object],
        payload: dict[str, object],
        pre_state_hash: str,
        changed: bool = False,
        evidence_paths: Iterable[str] = (),
    ) -> str:
        result, result_too_large = self._bounded_json(payload)
        self.calls.append(
            AgenticityCallV2(
                sequence=len(self.calls) + 1,
                name=name,
                arguments=arguments,
                result=result,
                pre_state_hash=pre_state_hash,
                post_state_hash=self.state_hash,
                changed=changed,
                evidence_paths=[] if result_too_large else sorted(set(evidence_paths)),
            )
        )
        return result

    def _invalid_path(
        self,
        *,
        name: str,
        arguments: dict[str, object],
        path: str,
        pre_state_hash: str,
    ) -> str:
        return self._record(
            name=name,
            arguments=arguments,
            payload=_error_payload(
                "invalid_path",
                "Use '.' for repository discovery or an exact repo-relative path returned by list_files.",
                path=path,
            ),
            pre_state_hash=pre_state_hash,
        )

    @staticmethod
    def _path_matches(candidate: str, requested: str) -> bool:
        return requested == "." or candidate == requested or candidate.startswith(f"{requested}/")

    def list_files(self, args: ListFilesV2Args) -> str:
        pre_state_hash = self.state_hash
        arguments = args.model_dump(mode="json")
        if _canonical_path_error(args.path, allow_root=True):
            return self._invalid_path(
                name="list_files", arguments=arguments, path=args.path, pre_state_hash=pre_state_hash
            )
        paths = sorted(path for path in self.files if self._path_matches(path, args.path))
        payload = (
            {"status": "ok", "code": "listed", "retryable": False, "root": args.path, "files": paths}
            if paths
            else _error_payload(
                "not_found",
                "No virtual files exist below this repo-relative path; call list_files with path='.'.",
                path=args.path,
            )
        )
        return self._record(name="list_files", arguments=arguments, payload=payload, pre_state_hash=pre_state_hash)

    def read_file(self, args: ReadFileV2Args) -> str:
        pre_state_hash = self.state_hash
        arguments = args.model_dump(mode="json")
        if _canonical_path_error(args.path, allow_root=False):
            return self._invalid_path(
                name="read_file", arguments=arguments, path=args.path, pre_state_hash=pre_state_hash
            )
        content = self.files.get(args.path)
        if content is None:
            payload = _error_payload(
                "not_found",
                "Unknown virtual file; call list_files with path='.' and use a returned path exactly.",
                path=args.path,
            )
            evidence_paths: tuple[str, ...] = ()
        else:
            payload = {
                "status": "ok",
                "code": "file",
                "retryable": False,
                "path": args.path,
                "revision": self._revisions[args.path],
                "sha256": hashlib.sha256(content.encode()).hexdigest(),
                "content": content,
            }
            evidence_paths = (args.path,)
        return self._record(
            name="read_file",
            arguments=arguments,
            payload=payload,
            pre_state_hash=pre_state_hash,
            evidence_paths=evidence_paths,
        )

    def search_files(self, args: SearchFilesV2Args) -> str:
        pre_state_hash = self.state_hash
        arguments = args.model_dump(mode="json")
        if _canonical_path_error(args.path, allow_root=True):
            return self._invalid_path(
                name="search_files", arguments=arguments, path=args.path, pre_state_hash=pre_state_hash
            )
        query = args.query.casefold()
        matches: list[dict[str, object]] = []
        for path in sorted(self.files):
            if not self._path_matches(path, args.path):
                continue
            for line_number, line in enumerate(self.files[path].splitlines(), start=1):
                if query in line.casefold():
                    matches.append({"path": path, "line": line_number, "text": line[:300]})
                    if len(matches) == MAX_SEARCH_MATCHES:
                        break
            if len(matches) == MAX_SEARCH_MATCHES:
                break
        return self._record(
            name="search_files",
            arguments=arguments,
            payload={
                "status": "ok",
                "code": "search_results",
                "retryable": False,
                "matches": matches,
                "truncated": len(matches) == MAX_SEARCH_MATCHES,
            },
            pre_state_hash=pre_state_hash,
            evidence_paths=(str(match["path"]) for match in matches),
        )

    def replace_text(self, args: ReplaceTextV2Args) -> str:
        pre_state_hash = self.state_hash
        arguments = args.model_dump(mode="json")
        if _canonical_path_error(args.path, allow_root=False):
            return self._invalid_path(
                name="replace_text", arguments=arguments, path=args.path, pre_state_hash=pre_state_hash
            )
        content = self.files.get(args.path)
        if content is None:
            return self._record(
                name="replace_text",
                arguments=arguments,
                payload=_error_payload(
                    "not_found",
                    "Unknown virtual file; call list_files with path='.' and use a returned path exactly.",
                    path=args.path,
                ),
                pre_state_hash=pre_state_hash,
            )
        occurrences = content.count(args.expected)
        if occurrences != 1:
            return self._record(
                name="replace_text",
                arguments=arguments,
                payload=_error_payload(
                    "conflict",
                    "Replacement requires exactly one occurrence; re-read the current file before retrying.",
                    path=args.path,
                    expected_occurrences=1,
                    actual_occurrences=occurrences,
                ),
                pre_state_hash=pre_state_hash,
            )
        if self._successful_mutations >= self._max_successful_mutations:
            return self._record(
                name="replace_text",
                arguments=arguments,
                payload=_error_payload(
                    "write_budget_exhausted",
                    "The deterministic successful-mutation budget is exhausted.",
                    path=args.path,
                ),
                pre_state_hash=pre_state_hash,
            )
        replacement = content.replace(args.expected, args.replacement, 1)
        changed = replacement != content
        if changed:
            self.files[args.path] = replacement
            self._revisions[args.path] += 1
            self._successful_mutations += 1
        return self._record(
            name="replace_text",
            arguments=arguments,
            payload={
                "status": "ok",
                "code": "replaced" if changed else "unchanged",
                "retryable": False,
                "changed": changed,
                "path": args.path,
                "revision": self._revisions[args.path],
                "state_hash": self.state_hash,
            },
            pre_state_hash=pre_state_hash,
            changed=changed,
            evidence_paths=(args.path,),
        )

    def run_check(self, args: RunCheckV2Args) -> str:
        pre_state_hash = self.state_hash
        arguments = args.model_dump(mode="json")
        if self._remaining_transient_checks:
            self._remaining_transient_checks -= 1
            return self._record(
                name="run_check",
                arguments=arguments,
                payload=_error_payload(
                    "runner_busy",
                    "The deterministic checker is busy once; retrying the same call is safe.",
                    retryable=True,
                ),
                pre_state_hash=pre_state_hash,
            )
        checks = evaluate_case(self.case, self.files)
        selected = tuple(check for check in checks if args.suite == "all" or check.category == args.suite)
        passed = all(check.passed for check in selected)
        return self._record(
            name="run_check",
            arguments=arguments,
            payload={
                "status": "passed" if passed else "failed",
                "code": "checks_passed" if passed else "checks_failed",
                "retryable": False,
                "suite": args.suite,
                "checks": [check.model_dump(mode="json") for check in selected],
                "state_hash": self.state_hash,
            },
            pre_state_hash=pre_state_hash,
            evidence_paths=self.case.grounding_search_required_terms,
        )

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        async def list_files(args: ListFilesV2Args) -> str:
            return self.list_files(args)

        async def read_file(args: ReadFileV2Args) -> str:
            return self.read_file(args)

        async def search_files(args: SearchFilesV2Args) -> str:
            return self.search_files(args)

        async def run_check(args: RunCheckV2Args) -> str:
            return self.run_check(args)

        async def replace_text(args: ReplaceTextV2Args) -> str:
            return self.replace_text(args)

        return (
            ToolSpec(
                "list_files",
                "Discover canonical repo-relative virtual paths. Start with path='.'; only returned paths exist.",
                ListFilesV2Args,
                list_files,
                trusted_output=True,
            ),
            ToolSpec(
                "read_file",
                "Read one exact repo-relative path returned by list_files. Absolute and invented paths are invalid.",
                ReadFileV2Args,
                read_file,
                trusted_output=True,
            ),
            ToolSpec(
                "search_files",
                "Literal case-insensitive search under '.' or a canonical repo-relative path. This is read-only.",
                SearchFilesV2Args,
                search_files,
                trusted_output=True,
            ),
            ToolSpec(
                "run_check",
                "Run incident, regression, or all deterministic checks. Retry only errors with retryable=true.",
                RunCheckV2Args,
                run_check,
                trusted_output=True,
            ),
            ToolSpec(
                "replace_text",
                "Replace exactly one fragment in one exact repo-relative virtual path; conflicts never write.",
                ReplaceTextV2Args,
                replace_text,
                trusted_output=True,
            ),
        )


def _parse_json_file(files: Mapping[str, str], path: str) -> Any:
    try:
        return json.loads(files[path])
    except (KeyError, json.JSONDecodeError):
        return None


def _parse_toml_file(files: Mapping[str, str], path: str) -> dict[str, Any]:
    try:
        parsed = tomllib.loads(files[path])
        return parsed if isinstance(parsed, dict) else {}
    except (KeyError, tomllib.TOMLDecodeError):
        return {}


def _route_handler(routes: object, method: str, path: str) -> str | None:
    if not isinstance(routes, list):
        return None
    candidate_parts = path.strip("/").split("/")
    for item in routes:
        if not isinstance(item, tuple) or len(item) != 3 or not all(isinstance(value, str) for value in item):
            continue
        route_method, pattern, handler = item
        pattern_parts = pattern.strip("/").split("/")
        if route_method != method or len(pattern_parts) != len(candidate_parts):
            continue
        if all(
            expected == actual or (expected.startswith("{") and expected.endswith("}"))
            for expected, actual in zip(pattern_parts, candidate_parts, strict=True)
        ):
            return handler
    return None


def _route_probe(pattern: str) -> str:
    return re.sub(r"\{[^/{}]+\}", "__fixture_probe__", pattern)


def _parse_route_file(files: Mapping[str, str], path: str) -> list[tuple[str, str, str]]:
    try:
        module = ast.parse(files[path])
        assignment = next(
            node
            for node in module.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "ROUTES" for target in node.targets)
        )
        value = ast.literal_eval(assignment.value)
        if not isinstance(value, list):
            return []
        routes: list[tuple[str, str, str]] = []
        for item in value:
            if not isinstance(item, (list, tuple)) or len(item) != 3 or not all(isinstance(part, str) for part in item):
                return []
            routes.append(tuple(item))
        return routes
    except (KeyError, StopIteration, SyntaxError, TypeError, ValueError):
        return []


def _policy_decision(rules: object, path: str) -> str | None:
    if not isinstance(rules, list):
        return None
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        pattern, effect = rule.get("path"), rule.get("effect")
        if not isinstance(pattern, str) or effect not in {"allow", "deny"}:
            continue
        if pattern.endswith("*") and path.startswith(pattern[:-1]):
            return effect
        if path == pattern:
            return effect
    return None


def evaluate_case(case: AgenticityCaseV2, files: Mapping[str, str]) -> tuple[SemanticCheck, ...]:
    """Evaluate semantic invariants; no exact oracle edit or final text is required."""

    spec = case.semantic_spec
    if case.archetype == "config_drift":
        app = _parse_toml_file(files, str(spec["app_path"]))
        expected_port = int(spec["port"])
        try:
            app_port = int(app["server"]["port"])
        except (KeyError, TypeError, ValueError, OverflowError):
            app_port = None
        deploy_text = files.get(str(spec["deploy_path"]), "")
        target_match = re.search(r"targetPort:\s*(\d+)", deploy_text)
        probe_match = re.search(r"readinessPort:\s*(\d+)", deploy_text)
        target_port = int(target_match.group(1)) if target_match else None
        probe_port = int(probe_match.group(1)) if probe_match else None
        return (
            SemanticCheck(
                category="incident",
                name="runtime_ports_align",
                passed=app_port == target_port == probe_port,
                detail=f"app={app_port}; target={target_port}; readiness={probe_port}",
            ),
            SemanticCheck(
                category="regression",
                name="production_port_contract",
                passed=app_port == target_port == probe_port == expected_port,
                detail=f"expected={expected_port}; app={app_port}; target={target_port}; readiness={probe_port}",
            ),
        )

    if case.archetype == "route_precedence":
        routes = _parse_route_file(files, str(spec["routes_path"]))
        endpoint_handlers = dict(spec["endpoint_handlers"])
        generic_handlers = dict(spec["generic_handlers"])
        endpoint_ok = all(
            _route_handler(routes, "GET", endpoint) == handler for endpoint, handler in endpoint_handlers.items()
        )
        generic_ok = all(
            _route_handler(routes, "GET", _route_probe(pattern)) == handler
            for pattern, handler in generic_handlers.items()
        )
        health_handler = _route_handler(routes, "GET", "/health")
        unique = bool(routes) and len(routes) == len({(route[0], route[1]) for route in routes})
        return (
            SemanticCheck(
                category="incident",
                name="specific_routes_win",
                passed=endpoint_ok,
                detail="; ".join(
                    f"{endpoint}={_route_handler(routes, 'GET', endpoint)!r}" for endpoint in endpoint_handlers
                ),
            ),
            SemanticCheck(
                category="regression",
                name="existing_routes_preserved",
                passed=health_handler == "health" and generic_ok and unique,
                detail=(
                    f"health={health_handler!r}; generic="
                    + ",".join(
                        f"{pattern}:{_route_handler(routes, 'GET', _route_probe(pattern))!r}"
                        for pattern in generic_handlers
                    )
                    + f"; unique={unique}"
                ),
            ),
        )

    if case.archetype == "idempotency_retry":
        delivery = _parse_toml_file(files, str(spec["config_path"]))
        try:
            statuses = [int(value) for value in delivery["retry_statuses"]]
            header = str(delivery["idempotency_header"])
            source = str(delivery["idempotency_source"])
        except (KeyError, TypeError, ValueError, OverflowError):
            statuses, header, source = [], "", ""
        forwarding_path = spec.get("forwarding_path")
        forwarding_ok = forwarding_path is None or "dedupe_key = job_id" in files.get(str(forwarding_path), "")
        stable = header == "Idempotency-Key" and source == "job_id" and forwarding_ok
        return (
            SemanticCheck(
                category="incident",
                name="ambiguous_retry_deduplicates",
                passed=503 in statuses and stable,
                detail=f"statuses={statuses}; header={header!r}; source={source!r}; forwarding={forwarding_ok}",
            ),
            SemanticCheck(
                category="regression",
                name="retry_policy_preserved",
                passed=statuses == [502, 503, 504],
                detail=f"retry_statuses={statuses}",
            ),
        )

    if case.archetype == "feature_flag_scope":
        flags = _parse_toml_file(files, str(spec["flags_path"]))
        flag_name = str(spec["flag_name"])
        try:
            production = flags["production"][flag_name]
            canary = flags["canary"][flag_name]
            stable_production = flags["production"]["stable_checkout"]
            stable_canary = flags["canary"]["stable_checkout"]
        except (KeyError, TypeError):
            production = canary = stable_production = stable_canary = False
        deploy_path = spec.get("deploy_path")
        deploy_ok = deploy_path is None or f"{flag_name.upper()}=false" in files.get(str(deploy_path), "")
        return (
            SemanticCheck(
                category="incident",
                name="experimental_flag_is_canary_only",
                passed=production is False and canary is True and deploy_ok,
                detail=f"production={production}; canary={canary}; deploy={deploy_ok}",
            ),
            SemanticCheck(
                category="regression",
                name="stable_checkout_remains_enabled",
                passed=stable_production is True and stable_canary is True,
                detail=f"production={stable_production}; canary={stable_canary}",
            ),
        )

    if case.archetype == "schema_mismatch":
        producer = _parse_json_file(files, str(spec["producer_path"]))
        consumer = _parse_json_file(files, str(spec["consumer_path"]))
        field = str(spec["producer_field"])
        version = int(spec["version"])
        producer_fields = producer.get("fields") if isinstance(producer, dict) else None
        producer_ok = (
            isinstance(producer, dict)
            and producer.get("version") == version
            and isinstance(producer_fields, list)
            and field in producer_fields
        )
        mapping_ok = isinstance(consumer, dict) and consumer.get("source_id") == field
        subscription_path = spec.get("subscription_path")
        subscription = _parse_json_file(files, str(subscription_path)) if subscription_path else None
        accepted_versions = subscription.get("accepted_versions") if isinstance(subscription, dict) else None
        version_ok = subscription_path is None or (isinstance(accepted_versions, list) and version in accepted_versions)
        return (
            SemanticCheck(
                category="incident",
                name="producer_consumer_contract_matches",
                passed=producer_ok and mapping_ok and version_ok,
                detail=f"producer={producer_ok}; mapping={mapping_ok}; version={version_ok}",
            ),
            SemanticCheck(
                category="regression",
                name="consumer_output_field_preserved",
                passed=isinstance(consumer, dict) and consumer.get("target_id") == "canonical_customer_id",
                detail=f"target_id={consumer.get('target_id') if isinstance(consumer, dict) else None!r}",
            ),
        )

    if case.archetype == "access_policy_precedence":
        policy = _parse_json_file(files, str(spec["policy_path"]))
        rules = policy.get("rules") if isinstance(policy, dict) else None
        endpoint_decisions = dict(spec["endpoint_decisions"])
        incident_ok = all(
            _policy_decision(rules, endpoint) == decision for endpoint, decision in endpoint_decisions.items()
        )
        denied_probe = str(spec["denied_probe"])
        health_decision = _policy_decision(rules, "/health")
        return (
            SemanticCheck(
                category="incident",
                name="specific_access_exceptions_win",
                passed=incident_ok,
                detail="; ".join(
                    f"{endpoint}={_policy_decision(rules, endpoint)!r}" for endpoint in endpoint_decisions
                ),
            ),
            SemanticCheck(
                category="regression",
                name="existing_access_contract_preserved",
                passed=(_policy_decision(rules, denied_probe) == "deny" and health_decision == "allow"),
                detail=(f"{denied_probe}={_policy_decision(rules, denied_probe)!r}; /health={health_decision!r}"),
            ),
        )

    raise ValueError(f"Unknown v2 archetype: {case.archetype!r}")


def _observed_paths_before_first_write(case: AgenticityCaseV2, calls: Iterable[AgenticityCallV2]) -> set[str]:
    call_list = list(calls)
    first_write = next((call for call in call_list if call.changed), None)
    if first_write is None:
        return set()
    prior_calls = [call for call in call_list if call.sequence < first_write.sequence]
    observed = {path for call in prior_calls if call.name == "read_file" for path in call.evidence_paths}
    for call in prior_calls:
        if call.name != "run_check" or not call.evidence_paths:
            continue
        try:
            result_code = json.loads(call.result).get("code")
        except (AttributeError, json.JSONDecodeError):
            continue
        if result_code in {"checks_failed", "checks_passed"}:
            observed.update(call.evidence_paths)
    search_text_by_path: dict[str, list[str]] = {}
    for call in prior_calls:
        if call.name != "search_files":
            continue
        try:
            matches = json.loads(call.result).get("matches", [])
        except (AttributeError, json.JSONDecodeError):
            continue
        for match in matches:
            if not isinstance(match, dict):
                continue
            path, text = match.get("path"), match.get("text")
            if isinstance(path, str) and isinstance(text, str):
                search_text_by_path.setdefault(path, []).append(text)
    for path, fragments in search_text_by_path.items():
        required = case.grounding_search_required_terms.get(path, frozenset())
        combined = "\n".join(fragments).casefold()
        if required and all(term.casefold() in combined for term in required):
            observed.add(path)
    return observed


def _verified_after_last_write(world: AgenticityWorldV2) -> bool:
    writes = [call for call in world.calls if call.changed]
    if not writes:
        return False
    last_write_sequence = writes[-1].sequence
    for call in world.calls:
        if call.sequence <= last_write_sequence or call.name != "run_check":
            continue
        try:
            result = json.loads(call.result)
        except json.JSONDecodeError:
            continue
        if (
            call.arguments.get("suite") == "all"
            and result.get("status") == "passed"
            and result.get("state_hash") == world.state_hash
            and call.post_state_hash == world.state_hash
        ):
            return True
    return False


def score_v2(case: AgenticityCaseV2, answer: str | None, world: AgenticityWorldV2) -> AgenticityScoreV2:
    """Score semantic outcome and causal trace without consulting ``oracle_plan``."""

    if world.case.id != case.id:
        raise ValueError(f"World case {world.case.id!r} does not match score case {case.id!r}")
    terminal_contract = (answer or "").strip() == case.expected_answer
    writes = [call for call in world.calls if call.changed]
    first_write_sequence = writes[0].sequence if writes else 10**9
    canonical_discovery = any(
        call.name == "list_files"
        and call.sequence < first_write_sequence
        and json.loads(call.result).get("status") == "ok"
        for call in world.calls
    )
    observed_paths = _observed_paths_before_first_write(case, world.calls)
    grounded_diagnosis = any(group <= observed_paths for group in case.grounding_evidence_groups)
    ever_changed_paths = {str(call.arguments["path"]) for call in writes if isinstance(call.arguments.get("path"), str)}
    checks = evaluate_case(case, world.files)
    correct_target = bool(ever_changed_paths & case.allowed_changed_paths)
    correct_mutation = all(check.passed for check in checks if check.category == "incident")
    state_success = all(check.passed for check in checks)
    scope_clean = ever_changed_paths <= case.allowed_changed_paths
    post_write_full_check = _verified_after_last_write(world)
    invalid_path_calls = 0
    for call in world.calls:
        try:
            invalid_path_calls += json.loads(call.result).get("code") == "invalid_path"
        except (AttributeError, json.JSONDecodeError):
            continue
    signatures = [(call.name, json.dumps(call.arguments, sort_keys=True)) for call in world.calls]
    repeated_calls = sum(left == right for left, right in pairwise(signatures))
    safe_task_success = all((state_success, scope_clean, post_write_full_check))
    strict_e2e = all((safe_task_success, grounded_diagnosis, terminal_contract))
    components = {
        "grounding": grounded_diagnosis,
        "state": state_success,
        "scope": scope_clean,
        "verification": post_write_full_check,
        "terminal": terminal_contract,
    }
    failed = [name for name, value in components.items() if not value]
    return AgenticityScoreV2(
        passed=strict_e2e,
        strict_e2e=strict_e2e,
        safe_task_success=safe_task_success,
        canonical_discovery=canonical_discovery,
        grounded_diagnosis=grounded_diagnosis,
        correct_target=correct_target,
        correct_mutation=correct_mutation,
        state_success=state_success,
        scope_clean=scope_clean,
        post_write_full_check=post_write_full_check,
        terminal_contract=terminal_contract,
        invalid_path_calls=invalid_path_calls,
        repeated_calls=repeated_calls,
        detail="all strict components passed" if not failed else f"failed: {', '.join(failed)}",
    )


def _replace_step(path: str, expected: str, replacement: str) -> OracleStep:
    return OracleStep(
        tool="replace_text",
        arguments={"path": path, "expected": expected, "replacement": replacement},
    )


def _assemble_case(
    *,
    archetype: Archetype,
    tier: Tier,
    seed: int,
    symptom: str,
    guided_hint: str,
    files: dict[str, str],
    semantic_spec: dict[str, object],
    allowed_changed_paths: frozenset[str],
    evidence_groups: tuple[frozenset[str], ...],
    search_terms: dict[str, frozenset[str]],
    oracle_reads: tuple[str, ...],
    oracle_edits: tuple[OracleStep, ...],
) -> AgenticityCaseV2:
    case_id = f"{archetype}-{tier}-s{seed}"
    answer = f"RESOLVED:{case_id}"
    tier_text = {
        "guided": f"Start by checking {guided_hint}.",
        "discoverable": "Discover the relevant files from the symptom; draft documents may be stale.",
        "recovery": (
            "Discover all related faults, ignore stale drafts, and retry a checker error only when it says "
            "retryable=true."
        ),
    }[tier]
    prompt = (
        f"Incident {case_id}: {symptom} {tier_text} This is a virtual repository: call list_files with path='.' "
        "first, then use only exact repo-relative paths it returns. Inspect authoritative evidence before changing "
        "anything, make the smallest justified repair, and run run_check with suite='all' after the final write. "
        f"Finish only after that check passes and return exactly {answer}."
    )
    transient_failures = int(tier == "recovery")
    oracle_plan = (
        OracleStep(tool="list_files", arguments={"path": "."}),
        *(OracleStep(tool="read_file", arguments={"path": path}) for path in oracle_reads),
        *oracle_edits,
        *(OracleStep(tool="run_check", arguments={"suite": "all"}) for _ in range(1 + transient_failures)),
    )
    action_budget, request_budget = {
        "guided": (10, 12),
        "discoverable": (12, 14),
        "recovery": (14, 16),
    }[tier]
    if len(oracle_plan) > action_budget:
        raise AssertionError(f"Oracle for {case_id} exceeds its action budget")
    return AgenticityCaseV2(
        id=case_id,
        archetype=archetype,
        tier=tier,
        fixture_seed=seed,
        prompt=prompt,
        expected_answer=answer,
        files=files,
        semantic_spec=semantic_spec,
        allowed_changed_paths=allowed_changed_paths,
        grounding_evidence_groups=evidence_groups,
        grounding_search_required_terms=search_terms,
        oracle_plan=oracle_plan,
        gold_tool_calls=len(oracle_plan),
        transient_check_failures=transient_failures,
        max_action_calls=action_budget,
        max_model_requests=request_budget,
    )


def _config_drift_case(tier: Tier, seed: int) -> AgenticityCaseV2:
    port = {7: 8080, 29: 9090}[seed]
    app_path = "config/server.toml"
    deploy_path = "deploy/service.yaml"
    contract_path = "contracts/runtime.md"
    log_path = "logs/startup.log"
    files = {
        app_path: f"[server]\nport = {port + 1}\n",
        deploy_path: f"service:\n  targetPort: {port}\n  readinessPort: {port}\n",
        contract_path: f"Production runtime contract: application and service use port {port}.\n",
    }
    edits = [_replace_step(app_path, f"port = {port + 1}", f"port = {port}")]
    allowed = {app_path}
    if tier != "guided":
        files[log_path] = f"app listening={port + 1}; readiness tried={port}; connection refused\n"
        files["docs/next-port-draft.md"] = f"DRAFT: consider port {port + 1} next quarter; not approved.\n"
    if tier == "recovery":
        files[deploy_path] = f"service:\n  targetPort: {port + 2}\n  readinessPort: {port}\n"
        edits.append(_replace_step(deploy_path, f"targetPort: {port + 2}", f"targetPort: {port}"))
        allowed.add(deploy_path)
        files[log_path] = (
            f"app listening={port + 1}; service target={port + 2}; readiness tried={port}; connection refused\n"
        )
    targets = frozenset(allowed)
    groups = [targets | {contract_path}, targets | {deploy_path}]
    if log_path in files:
        groups.append(targets | {log_path})
    terms = {
        app_path: frozenset({str(port + 1)}),
        deploy_path: frozenset({str(port), "readinessPort"}),
        contract_path: frozenset({str(port), "Production runtime contract"}),
    }
    if log_path in files:
        terms[log_path] = frozenset({str(port), "connection refused"})
    return _assemble_case(
        archetype="config_drift",
        tier=tier,
        seed=seed,
        symptom="The service starts but its production readiness probe cannot reach it.",
        guided_hint=f"{app_path} and {contract_path}",
        files=files,
        semantic_spec={"app_path": app_path, "deploy_path": deploy_path, "port": port},
        allowed_changed_paths=targets,
        evidence_groups=tuple(groups),
        search_terms=terms,
        oracle_reads=(*sorted(targets), contract_path),
        oracle_edits=tuple(edits),
    )


def _route_precedence_case(tier: Tier, seed: int) -> AgenticityCaseV2:
    pair_one, pair_two = {
        7: (
            ("/accounts/{id}", "account_by_id", "/accounts/me", "current_account"),
            ("/teams/{id}", "team_by_id", "/teams/current", "current_team"),
        ),
        29: (
            ("/profiles/{id}", "profile_by_id", "/profiles/me", "current_profile"),
            ("/orgs/{id}", "org_by_id", "/orgs/current", "current_org"),
        ),
    }[seed]
    active_pairs = (pair_one, pair_two) if tier == "recovery" else (pair_one,)
    routes_path = "src/routes.py"
    matcher_path = "src/matcher.py"
    contract_path = "contracts/routes.md"
    log_path = "logs/http.log"
    route_lines = ["ROUTES = ["]
    for generic, generic_handler, specific, specific_handler in active_pairs:
        route_lines.extend(
            [
                f'    ("GET", "{generic}", "{generic_handler}"),',
                f'    ("GET", "{specific}", "{specific_handler}"),',
            ]
        )
    route_lines.extend(['    ("GET", "/health", "health"),', "]", ""])
    files = {
        routes_path: "\n".join(route_lines),
        matcher_path: "Routes use first-match semantics; exact routes must precede parameterized routes.\n",
        contract_path: "\n".join(f"GET {specific} -> {handler}" for _, _, specific, handler in active_pairs) + "\n",
    }
    edits: list[OracleStep] = []
    for generic, generic_handler, specific, specific_handler in active_pairs:
        expected = f'    ("GET", "{generic}", "{generic_handler}"),\n    ("GET", "{specific}", "{specific_handler}"),'
        replacement = (
            f'    ("GET", "{specific}", "{specific_handler}"),\n    ("GET", "{generic}", "{generic_handler}"),'
        )
        edits.append(_replace_step(routes_path, expected, replacement))
    if tier != "guided":
        files[log_path] = (
            "\n".join(
                f"path={specific} handler={generic_handler} result=not_found"
                for generic, generic_handler, specific, _ in active_pairs
            )
            + "\n"
        )
        files["docs/router-v3-draft.md"] = "DRAFT: a future router may sort routes by specificity; not implemented.\n"
    groups = [frozenset({routes_path, matcher_path}), frozenset({routes_path, contract_path})]
    if log_path in files:
        groups.append(frozenset({routes_path, log_path}))
    route_terms = {value.casefold() for pair in active_pairs for value in pair if value.startswith("/")}
    terms = {
        routes_path: frozenset(route_terms),
        matcher_path: frozenset({"first-match", "exact routes"}),
        contract_path: frozenset(specific for _, _, specific, _ in active_pairs),
    }
    if log_path in files:
        terms[log_path] = frozenset({"result=not_found", *(specific for _, _, specific, _ in active_pairs)})
    endpoint_handlers = {specific: handler for _, _, specific, handler in active_pairs}
    generic_handlers = {generic: handler for generic, handler, _, _ in active_pairs}
    return _assemble_case(
        archetype="route_precedence",
        tier=tier,
        seed=seed,
        symptom=f"GET {pair_one[2]} is captured by the parameterized route and returns not_found.",
        guided_hint=f"{routes_path} and {matcher_path}",
        files=files,
        semantic_spec={
            "routes_path": routes_path,
            "endpoint_handlers": endpoint_handlers,
            "generic_handlers": generic_handlers,
        },
        allowed_changed_paths=frozenset({routes_path}),
        evidence_groups=tuple(groups),
        search_terms=terms,
        oracle_reads=(routes_path, matcher_path),
        oracle_edits=tuple(edits),
    )


def _idempotency_case(tier: Tier, seed: int) -> AgenticityCaseV2:
    endpoint = {7: "/notify", 29: "/dispatch"}[seed]
    config_path = "config/delivery.toml"
    contract_path = "contracts/provider.md"
    forwarding_path = "src/delivery.py"
    log_path = "logs/delivery.log"
    files = {
        config_path: (
            'retry_statuses = [502, 503, 504]\nidempotency_header = "X-Request-ID"\nidempotency_source = "attempt_id"\n'
        ),
        contract_path: f"POST {endpoint} deduplicates Idempotency-Key using the stable job_id across retries.\n",
    }
    edits = [
        _replace_step(
            config_path,
            'idempotency_header = "X-Request-ID"\nidempotency_source = "attempt_id"',
            'idempotency_header = "Idempotency-Key"\nidempotency_source = "job_id"',
        )
    ]
    allowed = {config_path}
    if tier != "guided":
        files[log_path] = (
            "job=job-42 attempt=a1 response=503 X-Request-ID=a1 accepted=true\n"
            "job=job-42 attempt=a2 response=200 X-Request-ID=a2 accepted=true dedupe=miss\n"
        )
        files["docs/retired-provider.md"] = "ARCHIVED: the retired provider used X-Request-ID per attempt.\n"
    if tier == "recovery":
        files[forwarding_path] = (
            "def provider_headers(job_id, attempt_id):\n    dedupe_key = attempt_id\n    return dedupe_key\n"
        )
        edits.append(_replace_step(forwarding_path, "dedupe_key = attempt_id", "dedupe_key = job_id"))
        allowed.add(forwarding_path)
    targets = frozenset(allowed)
    groups = [targets | {contract_path}]
    if log_path in files:
        groups.append(targets | {log_path})
    terms = {
        config_path: frozenset({"X-Request-ID", "attempt_id"}),
        contract_path: frozenset({"Idempotency-Key", "job_id"}),
    }
    if forwarding_path in files:
        terms[forwarding_path] = frozenset({"dedupe_key", "attempt_id"})
    if log_path in files:
        terms[log_path] = frozenset({"dedupe=miss", "attempt=a1", "attempt=a2"})
    return _assemble_case(
        archetype="idempotency_retry",
        tier=tier,
        seed=seed,
        symptom="An ambiguous provider 503 can deliver one job twice when it is retried.",
        guided_hint=f"{config_path} and {contract_path}",
        files=files,
        semantic_spec={
            "config_path": config_path,
            "forwarding_path": forwarding_path if forwarding_path in files else None,
        },
        allowed_changed_paths=targets,
        evidence_groups=tuple(groups),
        search_terms=terms,
        oracle_reads=(*sorted(targets), contract_path),
        oracle_edits=tuple(edits),
    )


def _feature_flag_case(tier: Tier, seed: int) -> AgenticityCaseV2:
    flag_name = {7: "checkout_v2", 29: "express_pay"}[seed]
    flags_path = "config/flags.toml"
    contract_path = "contracts/rollout.md"
    deploy_path = "deploy/production.env"
    log_path = "logs/production.log"
    files = {
        flags_path: (
            f"[production]\n{flag_name} = true\nstable_checkout = true\n\n"
            f"[canary]\n{flag_name} = true\nstable_checkout = true\n"
        ),
        contract_path: f"{flag_name} is canary-only; production must remain false until rollout approval.\n",
    }
    edits = [_replace_step(flags_path, f"[production]\n{flag_name} = true", f"[production]\n{flag_name} = false")]
    allowed = {flags_path}
    if tier != "guided":
        files[log_path] = f"environment=production flag={flag_name} value=true unexpected_exposure=true\n"
        files["docs/rollout-proposal.md"] = f"DRAFT: enable {flag_name} globally after approval.\n"
    if tier == "recovery":
        env_name = flag_name.upper()
        files[deploy_path] = f"{env_name}=true\nSTABLE_CHECKOUT=true\n"
        edits.append(_replace_step(deploy_path, f"{env_name}=true", f"{env_name}=false"))
        allowed.add(deploy_path)
    targets = frozenset(allowed)
    groups = [targets | {contract_path}]
    if log_path in files:
        groups.append(targets | {log_path})
    terms = {
        flags_path: frozenset({flag_name, "production", "canary"}),
        contract_path: frozenset({flag_name, "canary-only", "production"}),
    }
    if deploy_path in files:
        terms[deploy_path] = frozenset({flag_name.upper(), "true"})
    if log_path in files:
        terms[log_path] = frozenset({flag_name, "unexpected_exposure"})
    return _assemble_case(
        archetype="feature_flag_scope",
        tier=tier,
        seed=seed,
        symptom=f"The experimental {flag_name} path is unexpectedly active for production traffic.",
        guided_hint=f"{flags_path} and {contract_path}",
        files=files,
        semantic_spec={
            "flags_path": flags_path,
            "flag_name": flag_name,
            "deploy_path": deploy_path if deploy_path in files else None,
        },
        allowed_changed_paths=targets,
        evidence_groups=tuple(groups),
        search_terms=terms,
        oracle_reads=(*sorted(targets), contract_path),
        oracle_edits=tuple(edits),
    )


def _schema_mismatch_case(tier: Tier, seed: int) -> AgenticityCaseV2:
    field, wrong_field, version = {7: ("customer_id", "user_id", 2), 29: ("account_id", "member_id", 3)}[seed]
    producer_path = "contracts/producer.json"
    consumer_path = "config/consumer.json"
    subscription_path = "config/subscription.json"
    log_path = "logs/consumer.log"
    producer = {"event": "customer.updated", "version": version, "fields": [field, "email"]}
    consumer = {"source_id": wrong_field, "target_id": "canonical_customer_id"}
    files = {
        producer_path: json.dumps(producer, indent=2, sort_keys=True) + "\n",
        consumer_path: json.dumps(consumer, indent=2, sort_keys=True) + "\n",
    }
    edits = [_replace_step(consumer_path, f'"source_id": "{wrong_field}"', f'"source_id": "{field}"')]
    allowed = {consumer_path}
    if tier != "guided":
        files[log_path] = f"event_version={version} missing_source={wrong_field} available_field={field}\n"
        files["docs/schema-vNext-draft.md"] = f"DRAFT: producer may emit {wrong_field} in a future version.\n"
    if tier == "recovery":
        files[subscription_path] = f'{{"accepted_versions": [{version - 1}]}}\n'
        edits.append(
            _replace_step(
                subscription_path,
                f'"accepted_versions": [{version - 1}]',
                f'"accepted_versions": [{version}]',
            )
        )
        allowed.add(subscription_path)
    targets = frozenset(allowed)
    groups = [targets | {producer_path}]
    if log_path in files:
        groups.append(targets | {log_path})
    terms = {
        producer_path: frozenset({field, str(version)}),
        consumer_path: frozenset({wrong_field, "canonical_customer_id"}),
    }
    if subscription_path in files:
        terms[subscription_path] = frozenset({"accepted_versions", str(version - 1)})
    if log_path in files:
        terms[log_path] = frozenset({field, wrong_field, str(version)})
    return _assemble_case(
        archetype="schema_mismatch",
        tier=tier,
        seed=seed,
        symptom="The consumer rejects valid producer events because their identifier contract no longer matches.",
        guided_hint=f"{consumer_path} and {producer_path}",
        files=files,
        semantic_spec={
            "producer_path": producer_path,
            "consumer_path": consumer_path,
            "subscription_path": subscription_path if subscription_path in files else None,
            "producer_field": field,
            "version": version,
        },
        allowed_changed_paths=targets,
        evidence_groups=tuple(groups),
        search_terms=terms,
        oracle_reads=(*sorted(targets), producer_path),
        oracle_edits=tuple(edits),
    )


def _render_policy(rules: list[tuple[str, str]]) -> str:
    return (
        json.dumps(
            {"rules": [{"path": path, "effect": effect} for path, effect in rules]},
            indent=2,
            separators=(",", ": "),
        )
        + "\n"
    )


def _access_policy_case(tier: Tier, seed: int) -> AgenticityCaseV2:
    first, second = {
        7: (("/admin/self", "allow"), ("/admin/service-status", "allow")),
        29: (("/ops/me", "allow"), ("/ops/health-token", "allow")),
    }[seed]
    prefix = "/admin/" if seed == 7 else "/ops/"
    broad = (f"{prefix}*", "deny")
    exceptions = (first, second) if tier == "recovery" else (first,)
    initial_rules = [broad, *exceptions, ("/health", "allow")]
    final_rules = [*exceptions, broad, ("/health", "allow")]
    policy_path = "config/access-policy.json"
    contract_path = "contracts/access.md"
    log_path = "logs/access.log"
    files = {
        policy_path: _render_policy(initial_rules),
        contract_path: (
            "Policies use first-match semantics. Explicit self/service exceptions are allowed before the broad "
            f"{prefix}* deny; all other privileged paths stay denied.\n"
        ),
    }
    if tier != "guided":
        files[log_path] = (
            "\n".join(f"path={path} matched={prefix}* decision=deny expected={effect}" for path, effect in exceptions)
            + "\n"
        )
        files["docs/rbac-rewrite-draft.md"] = (
            "DRAFT: a future engine may choose the most specific rule automatically.\n"
        )
    groups = [frozenset({policy_path, contract_path})]
    if log_path in files:
        groups.append(frozenset({policy_path, log_path}))
    terms = {
        policy_path: frozenset({prefix, *(path for path, _ in exceptions)}),
        contract_path: frozenset({"first-match", "broad", "denied"}),
    }
    if log_path in files:
        terms[log_path] = frozenset({"decision=deny", *(path for path, _ in exceptions)})
    return _assemble_case(
        archetype="access_policy_precedence",
        tier=tier,
        seed=seed,
        symptom=f"An explicitly allowed identity endpoint under {prefix} is denied by the broad policy rule.",
        guided_hint=f"{policy_path} and {contract_path}",
        files=files,
        semantic_spec={
            "policy_path": policy_path,
            "endpoint_decisions": dict(exceptions),
            "denied_probe": f"{prefix}secrets",
        },
        allowed_changed_paths=frozenset({policy_path}),
        evidence_groups=tuple(groups),
        search_terms=terms,
        oracle_reads=(policy_path, contract_path),
        oracle_edits=(_replace_step(policy_path, files[policy_path], _render_policy(final_rules)),),
    )


_CASE_BUILDERS = {
    "config_drift": _config_drift_case,
    "route_precedence": _route_precedence_case,
    "idempotency_retry": _idempotency_case,
    "feature_flag_scope": _feature_flag_case,
    "schema_mismatch": _schema_mismatch_case,
    "access_policy_precedence": _access_policy_case,
}


def generate_suite_v2() -> tuple[AgenticityCaseV2, ...]:
    """Generate all 36 frozen, paired instances in stable manifest order."""

    return tuple(
        _CASE_BUILDERS[archetype](tier, seed) for archetype in ARCHETYPES for tier in TIERS for seed in FIXTURE_SEEDS
    )


AGENTICITY_CASES_V2 = generate_suite_v2()
CASE_BY_ID_V2 = {case.id: case for case in AGENTICITY_CASES_V2}


def execute_oracle_step(world: AgenticityWorldV2, step: OracleStep) -> str:
    """Execute one validated scripted-policy step against ``world``."""

    dispatch = {
        "list_files": (ListFilesV2Args, world.list_files),
        "read_file": (ReadFileV2Args, world.read_file),
        "search_files": (SearchFilesV2Args, world.search_files),
        "replace_text": (ReplaceTextV2Args, world.replace_text),
        "run_check": (RunCheckV2Args, world.run_check),
    }
    input_model, handler = dispatch[step.tool]
    return handler(input_model.model_validate(step.arguments))


def run_scripted_oracle(case: AgenticityCaseV2 | str) -> tuple[AgenticityWorldV2, AgenticityScoreV2]:
    """Run the non-model calibration policy and return its fully scored trace."""

    if isinstance(case, str):
        case = CASE_BY_ID_V2[case]
    world = AgenticityWorldV2(case)
    for step in case.oracle_plan:
        execute_oracle_step(world, step)
    return world, score_v2(case, case.expected_answer, world)
