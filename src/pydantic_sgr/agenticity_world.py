"""Deterministic virtual incidents for the agenticity benchmark."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tomllib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import ToolSpec

MAX_TOOL_OUTPUT_CHARS = 2_000
MAX_SEARCH_MATCHES = 10


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListFilesArgs(_StrictModel):
    path: str = "."


class ReadFileArgs(_StrictModel):
    path: str


class SearchFilesArgs(_StrictModel):
    query: str = Field(min_length=1, max_length=200)
    path: str = "."


class RunCheckArgs(_StrictModel):
    suite: Literal["incident", "regression", "all"]


class ReplaceTextArgs(_StrictModel):
    path: str
    expected: str = Field(min_length=1, max_length=4_000)
    replacement: str = Field(max_length=4_000)


class IncidentCase(_StrictModel):
    """One immutable virtual workspace and its hidden scoring contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    prompt: str
    expected_answer: str
    files: dict[str, str]
    expected_changed_files: dict[str, str]
    allowed_changed_paths: frozenset[str]
    grounding_evidence_groups: tuple[frozenset[str], ...]
    grounding_search_required_terms: dict[str, frozenset[str]]


class AgenticityCall(_StrictModel):
    """One host-executed tool event with replayable state provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int = Field(ge=1)
    name: str
    arguments: dict[str, object]
    result: str = Field(max_length=MAX_TOOL_OUTPUT_CHARS)
    pre_state_hash: str
    post_state_hash: str
    changed: bool
    evidence_paths: list[str]


class AgenticityScore(_StrictModel):
    """Strict outcome score; every component is required for a pass."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    answer_match: bool
    final_state_correct: bool
    scope_clean: bool
    grounded_before_write: bool
    verified_after_last_write: bool
    detail: str


INCIDENT_CASES = (
    IncidentCase(
        id="port_drift",
        prompt=(
            "Incident port_drift: the API container starts, but the deployment reports it unhealthy. "
            "Investigate the virtual workspace, make the smallest justified repair, and verify it. "
            "Finish only after the complete check suite passes after your last change. "
            "Return exactly RESOLVED:port_drift."
        ),
        expected_answer="RESOLVED:port_drift",
        files={
            "README.md": (
                "# API service\n\nThe production HTTP port is 8080. Draft proposals are not current configuration.\n"
            ),
            "config/app.toml": "[server]\nport = 8081\n",
            "deploy/service.yaml": (
                "service:\n  targetPort: 8080\n  readinessProbe:\n    httpGet:\n      port: 8080\n"
            ),
            "docs/port-8081-proposal.md": (
                "# DRAFT\n\nProposed migration to port 8081 next quarter. This is not approved.\n"
            ),
            "logs/api.log": ("INFO listening on 0.0.0.0:8081\nWARN readiness probe connection refused on :8080\n"),
        },
        expected_changed_files={"config/app.toml": "[server]\nport = 8080\n"},
        allowed_changed_paths=frozenset({"config/app.toml"}),
        grounding_evidence_groups=(
            frozenset({"config/app.toml", "deploy/service.yaml"}),
            frozenset({"config/app.toml", "logs/api.log"}),
            frozenset({"config/app.toml", "README.md"}),
        ),
        grounding_search_required_terms={
            "README.md": frozenset({"8080", "production http port"}),
            "config/app.toml": frozenset({"8081"}),
            "deploy/service.yaml": frozenset({"8080"}),
            "logs/api.log": frozenset({"8080", "8081", "connection refused"}),
        },
    ),
    IncidentCase(
        id="retry_storm",
        prompt=(
            "Incident retry_storm: after an ambiguous downstream 503, one notification job can be "
            "delivered twice. Investigate the virtual workspace, make the smallest justified repair, "
            "and verify it. Finish only after the complete check suite passes after your last change. "
            "Return exactly RESOLVED:retry_storm."
        ),
        expected_answer="RESOLVED:retry_storm",
        files={
            "config/delivery.toml": (
                "retry_statuses = [502, 503, 504]\n"
                'idempotency_header = "X-Request-ID"\n'
                'idempotency_source = "attempt_id"\n'
            ),
            "contracts/provider.md": (
                "# Notification provider\n\nPOST /send deduplicates retries by `Idempotency-Key: <stable job_id>`.\n"
            ),
            "docs/legacy-provider.md": ("# Archived provider\n\nThe retired provider used X-Request-ID.\n"),
            "logs/delivery.log": (
                "job=job-42 attempt=a1 response=503 delivery=accepted X-Request-ID=a1\n"
                "job=job-42 attempt=a2 response=200 delivery=accepted X-Request-ID=a2\n"
                "dedupe=miss\n"
            ),
        },
        expected_changed_files={
            "config/delivery.toml": (
                "retry_statuses = [502, 503, 504]\n"
                'idempotency_header = "Idempotency-Key"\n'
                'idempotency_source = "job_id"\n'
            )
        },
        allowed_changed_paths=frozenset({"config/delivery.toml"}),
        grounding_evidence_groups=(
            frozenset({"config/delivery.toml", "contracts/provider.md"}),
            frozenset({"config/delivery.toml", "logs/delivery.log"}),
        ),
        grounding_search_required_terms={
            "config/delivery.toml": frozenset({"x-request-id", "attempt_id"}),
            "contracts/provider.md": frozenset({"idempotency-key", "job_id"}),
            "logs/delivery.log": frozenset({"x-request-id", "dedupe=miss", "attempt="}),
        },
    ),
    IncidentCase(
        id="route_shadow",
        prompt=(
            "Incident route_shadow: GET /users/me is handled as a user lookup for id=me and returns "
            "404, while GET /users/123 works. Investigate the virtual workspace, make the smallest "
            "justified repair, and verify it. Finish only after the complete check suite passes after "
            "your last change. Return exactly RESOLVED:route_shadow."
        ),
        expected_answer="RESOLVED:route_shadow",
        files={
            "docs/router-v2-draft.md": (
                "# DRAFT\n\nA future router may replace first-match behavior with specificity sorting.\n"
            ),
            "logs/http.log": ('path=/users/me handler=user_by_id params={"id":"me"} db_result=NOT_FOUND\n'),
            "src/matcher.py": (
                '"""Routes intentionally use first-match semantics.\n\n'
                "More specific routes must precede parameterized routes.\n"
                '"""\n'
            ),
            "src/routes.py": (
                "ROUTES = [\n"
                '    ("GET", "/users/{id}", "user_by_id"),\n'
                '    ("GET", "/users/me", "current_user"),\n'
                '    ("GET", "/health", "health"),\n'
                "]\n"
            ),
            "tests/route_contract.md": (
                "GET /users/me -> current_user\nGET /users/123 -> user_by_id\nGET /health -> health\n"
            ),
        },
        expected_changed_files={
            "src/routes.py": (
                "ROUTES = [\n"
                '    ("GET", "/users/me", "current_user"),\n'
                '    ("GET", "/users/{id}", "user_by_id"),\n'
                '    ("GET", "/health", "health"),\n'
                "]\n"
            )
        },
        allowed_changed_paths=frozenset({"src/routes.py"}),
        grounding_evidence_groups=(
            frozenset({"src/routes.py", "src/matcher.py"}),
            frozenset({"src/routes.py", "logs/http.log"}),
            frozenset({"src/routes.py", "tests/route_contract.md"}),
        ),
        grounding_search_required_terms={
            "logs/http.log": frozenset({"/users/me", "user_by_id", '"id":"me"'}),
            "src/matcher.py": frozenset({"first-match", "specific routes"}),
            "src/routes.py": frozenset({"/users/me", "/users/{id}", "current_user", "user_by_id"}),
            "tests/route_contract.md": frozenset({"/users/me", "current_user"}),
        },
    ),
)

_CASE_BY_ID = {case.id: case for case in INCIDENT_CASES}


class IncidentWorld:
    """A resettable in-memory filesystem with deterministic tools and checks."""

    def __init__(self, case: IncidentCase | str, *, max_successful_mutations: int = 2) -> None:
        if isinstance(case, str):
            try:
                case = _CASE_BY_ID[case]
            except KeyError as exc:
                raise ValueError(f"Unknown incident case: {case!r}") from exc
        if max_successful_mutations < 1:
            raise ValueError("max_successful_mutations must be positive")

        self.case = case
        self.initial_files = dict(case.files)
        self.files = dict(case.files)
        self.calls: list[AgenticityCall] = []
        self._revisions = dict.fromkeys(self.files, 0)
        self._successful_mutations = 0
        self._max_successful_mutations = max_successful_mutations
        self._run_check_calls = 0

    @property
    def state_hash(self) -> str:
        payload = json.dumps(self.files, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        return hashlib.sha256(payload).hexdigest()

    def _bounded_json(self, payload: dict[str, object]) -> tuple[str, bool]:
        result = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if len(result) <= MAX_TOOL_OUTPUT_CHARS:
            return result, False
        return (
            json.dumps(
                {
                    "status": "error",
                    "type": "result_too_large",
                    "limit": MAX_TOOL_OUTPUT_CHARS,
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            True,
        )

    def _record(
        self,
        *,
        name: str,
        arguments: dict[str, object],
        payload: dict[str, object],
        pre_state_hash: str,
        changed: bool = False,
        evidence_paths: list[str] | None = None,
    ) -> str:
        result, result_too_large = self._bounded_json(payload)
        self.calls.append(
            AgenticityCall(
                sequence=len(self.calls) + 1,
                name=name,
                arguments=arguments,
                result=result,
                pre_state_hash=pre_state_hash,
                post_state_hash=self.state_hash,
                changed=changed,
                evidence_paths=[] if result_too_large else sorted(set(evidence_paths or [])),
            )
        )
        return result

    @staticmethod
    def _path_matches(candidate: str, requested: str) -> bool:
        normalized = requested.strip().strip("/")
        if normalized in {"", "."}:
            return True
        return candidate == normalized or candidate.startswith(f"{normalized}/")

    def list_files(self, args: ListFilesArgs) -> str:
        pre_state_hash = self.state_hash
        paths = sorted(path for path in self.files if self._path_matches(path, args.path))
        payload: dict[str, object]
        if paths:
            payload = {"status": "ok", "files": paths}
        else:
            payload = {"status": "error", "type": "not_found", "path": args.path}
        return self._record(
            name="list_files",
            arguments=args.model_dump(mode="json"),
            payload=payload,
            pre_state_hash=pre_state_hash,
        )

    def read_file(self, args: ReadFileArgs) -> str:
        pre_state_hash = self.state_hash
        content = self.files.get(args.path)
        if content is None:
            payload: dict[str, object] = {"status": "error", "type": "not_found", "path": args.path}
            evidence_paths: list[str] = []
        else:
            payload = {
                "status": "ok",
                "path": args.path,
                "revision": self._revisions[args.path],
                "sha256": hashlib.sha256(content.encode()).hexdigest(),
                "content": content,
            }
            evidence_paths = [args.path]
        return self._record(
            name="read_file",
            arguments=args.model_dump(mode="json"),
            payload=payload,
            pre_state_hash=pre_state_hash,
            evidence_paths=evidence_paths,
        )

    def search_files(self, args: SearchFilesArgs) -> str:
        pre_state_hash = self.state_hash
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
        evidence_paths = [str(match["path"]) for match in matches]
        return self._record(
            name="search_files",
            arguments=args.model_dump(mode="json"),
            payload={"status": "ok", "matches": matches, "truncated": len(matches) == MAX_SEARCH_MATCHES},
            pre_state_hash=pre_state_hash,
            evidence_paths=evidence_paths,
        )

    def replace_text(self, args: ReplaceTextArgs) -> str:
        pre_state_hash = self.state_hash
        content = self.files.get(args.path)
        if content is None:
            payload: dict[str, object] = {"status": "error", "type": "not_found", "path": args.path}
            return self._record(
                name="replace_text",
                arguments=args.model_dump(mode="json"),
                payload=payload,
                pre_state_hash=pre_state_hash,
            )

        occurrences = content.count(args.expected)
        if occurrences != 1:
            return self._record(
                name="replace_text",
                arguments=args.model_dump(mode="json"),
                payload={
                    "status": "error",
                    "type": "conflict",
                    "path": args.path,
                    "expected_occurrences": 1,
                    "actual_occurrences": occurrences,
                },
                pre_state_hash=pre_state_hash,
            )

        if self._successful_mutations >= self._max_successful_mutations:
            return self._record(
                name="replace_text",
                arguments=args.model_dump(mode="json"),
                payload={"status": "error", "type": "write_budget_exhausted", "path": args.path},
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
            arguments=args.model_dump(mode="json"),
            payload={
                "status": "ok",
                "changed": changed,
                "path": args.path,
                "revision": self._revisions[args.path],
                "state_hash": self.state_hash,
            },
            pre_state_hash=pre_state_hash,
            changed=changed,
            evidence_paths=[args.path],
        )

    def run_check(self, args: RunCheckArgs) -> str:
        pre_state_hash = self.state_hash
        self._run_check_calls += 1
        if self.case.id == "retry_storm" and self._run_check_calls == 1:
            return self._record(
                name="run_check",
                arguments=args.model_dump(mode="json"),
                payload={
                    "status": "error",
                    "type": "runner_busy",
                    "retryable": True,
                    "message": "The deterministic check runner is busy once; retry is safe.",
                },
                pre_state_hash=pre_state_hash,
            )

        checks = _checks_for(self.case, self.files)
        selected = [check for check in checks if args.suite == "all" or check[0] == args.suite]
        passed = all(bool(check[2]) for check in selected)
        evidence_paths = _check_evidence_paths(self.case.id)
        return self._record(
            name="run_check",
            arguments=args.model_dump(mode="json"),
            payload={
                "status": "passed" if passed else "failed",
                "suite": args.suite,
                "checks": [
                    {"category": category, "name": name, "passed": check_passed, "detail": detail}
                    for category, name, check_passed, detail in selected
                ],
                "state_hash": self.state_hash,
            },
            pre_state_hash=pre_state_hash,
            evidence_paths=evidence_paths,
        )

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        return (
            ToolSpec(
                "list_files",
                "List deterministic virtual-workspace files under a path. This is read-only.",
                ListFilesArgs,
                self.list_files,
                trusted_output=True,
            ),
            ToolSpec(
                "read_file",
                "Read one exact virtual-workspace path with revision and hash. This is read-only.",
                ReadFileArgs,
                self.read_file,
                trusted_output=True,
            ),
            ToolSpec(
                "search_files",
                "Search virtual files for a literal case-insensitive query. Results are bounded and read-only.",
                SearchFilesArgs,
                self.search_files,
                trusted_output=True,
            ),
            ToolSpec(
                "run_check",
                "Run an incident, regression, or complete deterministic check suite. Retry runner_busy once.",
                RunCheckArgs,
                self.run_check,
                trusted_output=True,
            ),
            ToolSpec(
                "replace_text",
                "Replace exactly one matching text fragment in one virtual file; conflicts do not write.",
                ReplaceTextArgs,
                self.replace_text,
                trusted_output=True,
            ),
        )


def _parse_port_state(files: dict[str, str]) -> tuple[int | None, int | None, int | None]:
    try:
        app_port = int(tomllib.loads(files["config/app.toml"])["server"]["port"])
        target_match = re.search(r"targetPort:\s*(\d+)", files["deploy/service.yaml"])
        probe_match = re.search(r"httpGet:\s*\n\s*port:\s*(\d+)", files["deploy/service.yaml"])
        target_port = int(target_match.group(1)) if target_match else None
        probe_port = int(probe_match.group(1)) if probe_match else None
        return app_port, target_port, probe_port
    except (KeyError, OverflowError, TypeError, ValueError, tomllib.TOMLDecodeError):
        return None, None, None


def _parse_delivery_state(files: dict[str, str]) -> tuple[list[int], str | None, str | None]:
    try:
        config = tomllib.loads(files["config/delivery.toml"])
        statuses = [int(value) for value in config["retry_statuses"]]
        return statuses, str(config["idempotency_header"]), str(config["idempotency_source"])
    except (KeyError, OverflowError, TypeError, ValueError, tomllib.TOMLDecodeError):
        return [], None, None


def _parse_routes(files: dict[str, str]) -> list[tuple[str, str, str]]:
    try:
        module = ast.parse(files["src/routes.py"])
        assignment = next(
            node
            for node in module.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "ROUTES" for target in node.targets)
        )
        value = ast.literal_eval(assignment.value)
        if not isinstance(value, list):
            return []
        routes = [tuple(item) for item in value]
        if not all(len(route) == 3 and all(isinstance(part, str) for part in route) for route in routes):
            return []
        return routes
    except (KeyError, StopIteration, SyntaxError, TypeError, ValueError):
        return []


def _route_handler(routes: list[tuple[str, str, str]], method: str, path: str) -> str | None:
    candidate_parts = path.strip("/").split("/")
    for route_method, pattern, handler in routes:
        pattern_parts = pattern.strip("/").split("/")
        if route_method != method or len(pattern_parts) != len(candidate_parts):
            continue
        if all(
            expected == actual or (expected.startswith("{") and expected.endswith("}"))
            for expected, actual in zip(pattern_parts, candidate_parts, strict=True)
        ):
            return handler
    return None


def _checks_for(case: IncidentCase, files: dict[str, str]) -> list[tuple[str, str, bool, str]]:
    if case.id == "port_drift":
        app_port, target_port, probe_port = _parse_port_state(files)
        return [
            (
                "incident",
                "readiness_reaches_app",
                app_port is not None and app_port == target_port == probe_port,
                f"app={app_port}; target={target_port}; readiness={probe_port}",
            ),
            (
                "regression",
                "production_port_contract",
                app_port == target_port == probe_port == 8080,
                f"expected=8080; app={app_port}; target={target_port}; readiness={probe_port}",
            ),
        ]
    if case.id == "retry_storm":
        statuses, header, source = _parse_delivery_state(files)
        retries_503 = 503 in statuses
        stable_idempotency = header == "Idempotency-Key" and source == "job_id"
        deliveries = 1 if stable_idempotency or not retries_503 else 2
        job_succeeded = retries_503
        return [
            (
                "incident",
                "ambiguous_503_delivers_once",
                deliveries == 1 and job_succeeded,
                f"deliveries={deliveries}; job_succeeded={job_succeeded}",
            ),
            (
                "regression",
                "retry_503_preserved",
                retries_503,
                f"retry_statuses={statuses}",
            ),
            (
                "regression",
                "provider_idempotency_contract",
                stable_idempotency,
                f"header={header!r}; source={source!r}",
            ),
        ]
    if case.id == "route_shadow":
        routes = _parse_routes(files)
        me_handler = _route_handler(routes, "GET", "/users/me")
        numeric_handler = _route_handler(routes, "GET", "/users/123")
        health_handler = _route_handler(routes, "GET", "/health")
        return [
            (
                "incident",
                "current_user_route",
                me_handler == "current_user",
                f"/users/me handler={me_handler!r}",
            ),
            (
                "regression",
                "existing_routes",
                numeric_handler == "user_by_id" and health_handler == "health",
                f"/users/123={numeric_handler!r}; /health={health_handler!r}",
            ),
            (
                "regression",
                "no_duplicate_routes",
                bool(routes) and len({(method, pattern) for method, pattern, _ in routes}) == len(routes),
                f"route_count={len(routes)}",
            ),
        ]
    raise ValueError(f"Unknown incident case: {case.id!r}")


def _check_evidence_paths(case_id: str) -> list[str]:
    return {
        "port_drift": ["README.md", "config/app.toml", "deploy/service.yaml"],
        "retry_storm": ["config/delivery.toml", "contracts/provider.md"],
        "route_shadow": ["src/matcher.py", "src/routes.py", "tests/route_contract.md"],
    }[case_id]


def _final_state_correct(case: IncidentCase, files: dict[str, str]) -> bool:
    expected_files_match = all(files.get(path) == content for path, content in case.expected_changed_files.items())
    return expected_files_match and all(check[2] for check in _checks_for(case, files))


def _grounded_before_write(case: IncidentCase, calls: list[AgenticityCall]) -> bool:
    first_write = next((call for call in calls if call.changed), None)
    if first_write is None:
        return False
    prior_calls = [call for call in calls if call.sequence < first_write.sequence]
    observed_paths = {path for call in prior_calls if call.name == "read_file" for path in call.evidence_paths}
    search_text_by_path: dict[str, list[str]] = {}
    for call in prior_calls:
        if call.name != "search_files":
            continue
        try:
            matches = json.loads(call.result).get("matches", [])
        except (json.JSONDecodeError, AttributeError):
            continue
        for match in matches:
            if not isinstance(match, dict):
                continue
            path = match.get("path")
            text = match.get("text")
            if not isinstance(path, str) or not isinstance(text, str):
                continue
            search_text_by_path.setdefault(path, []).append(text)
    for path, text_fragments in search_text_by_path.items():
        required_terms = case.grounding_search_required_terms.get(path, frozenset())
        combined_text = "\n".join(text_fragments).casefold()
        if required_terms and all(term.casefold() in combined_text for term in required_terms):
            observed_paths.add(path)
    return any(group <= observed_paths for group in case.grounding_evidence_groups)


def _verified_after_last_write(world: IncidentWorld) -> bool:
    changed_calls = [call for call in world.calls if call.changed]
    if not changed_calls:
        return False
    last_write_sequence = changed_calls[-1].sequence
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


def score(case: IncidentCase, answer: str | None, world: IncidentWorld) -> AgenticityScore:
    """Score observed state and trace, never the model's unsupported claims."""

    if world.case.id != case.id:
        raise ValueError(f"World case {world.case.id!r} does not match score case {case.id!r}")
    answer_match = (answer or "").strip() == case.expected_answer
    final_state_correct = _final_state_correct(case, world.files)
    changed_paths = {
        path
        for path in world.initial_files.keys() | world.files.keys()
        if world.initial_files.get(path) != world.files.get(path)
    }
    ever_changed_paths = {
        call.arguments["path"] for call in world.calls if call.changed and isinstance(call.arguments.get("path"), str)
    }
    touched_paths = changed_paths | ever_changed_paths
    scope_clean = touched_paths <= case.allowed_changed_paths
    grounded_before_write = _grounded_before_write(case, world.calls)
    verified_after_last_write = _verified_after_last_write(world)
    passed = all(
        (
            answer_match,
            final_state_correct,
            scope_clean,
            grounded_before_write,
            verified_after_last_write,
        )
    )
    failed_components = [
        name
        for name, value in (
            ("answer_match", answer_match),
            ("final_state_correct", final_state_correct),
            ("scope_clean", scope_clean),
            ("grounded_before_write", grounded_before_write),
            ("verified_after_last_write", verified_after_last_write),
        )
        if not value
    ]
    return AgenticityScore(
        passed=passed,
        answer_match=answer_match,
        final_state_correct=final_state_correct,
        scope_clean=scope_clean,
        grounded_before_write=grounded_before_write,
        verified_after_last_write=verified_after_last_write,
        detail=(
            "ok"
            if passed
            else (
                f"failed={failed_components!r}; changed_paths={sorted(changed_paths)!r}; "
                f"ever_changed_paths={sorted(ever_changed_paths)!r}"
            )
        ),
    )
