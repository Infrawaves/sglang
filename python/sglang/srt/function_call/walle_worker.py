"""Walle canonicalization worker, run as a standalone script by kimi_k3_tool_schema.py.

Writes ``{"ready": true}`` once walle is loaded, then answers each stdin line
(a walle validateLevel prefixed with ``response:`` for answer schemas, a
space, then one schema JSON) with one stdout line
``{"canonical": str | null, "warning": str | null, "error": str | null}``,
``canonical`` with the properties back in declaration order. Exits at stdin EOF.

libwalle embeds a Go runtime that breaks after fork and must be called from the
main thread, so it only ever runs here, in a fresh interpreter that imports
nothing from sglang. Top-level imports stay stdlib-only so callers/tests can
import ``restore_property_order`` without loading libwalle.
"""

import json
import re
import sys
import traceback
from collections import deque
from functools import partial
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Optional,
    Tuple,
)

# The subschema keywords walle keeps below a schema's root. A schema with none
# of them declares nothing a canonical object could take its order from.
_STRUCTURE_KEYWORDS = frozenset(
    {"properties", "items", "additionalProperties", "anyOf"}
)
_DEFS_REF_PREFIX = "#/$defs/"
_NO_TYPES = object()
_NULLABLE_KEYWORDS = {
    "object": frozenset(
        {
            "properties",
            "required",
            "additionalProperties",
            "minProperties",
            "maxProperties",
        }
    ),
    "array": frozenset({"items", "minItems", "maxItems", "uniqueItems"}),
    "string": frozenset({"minLength", "maxLength", "pattern"}),
    "integer": frozenset({"minimum", "maximum"}),
    "number": frozenset({"minimum", "maximum"}),
    "boolean": frozenset(),
}
_ANNOTATIONS = frozenset(
    {
        "title",
        "description",
        "default",
        "examples",
        "example",
        "readOnly",
        "writeOnly",
        "deprecated",
        "$comment",
    }
)

_Sources = List[dict]


def restore_property_order(*, canonical: Any, original: Any) -> Any:
    """Reorder, in place, each canonical object's properties as the original
    declares them, and return ``canonical``.

    A canonical object is matched to the original object(s) it came from by
    path, through walle's $ref inlining, anyOf distribution and dropped anyOf
    branches; a property no match declares falls back to where the original
    first declares that name."""
    if isinstance(canonical, dict) and isinstance(original, dict):
        _PropertyOrderRestorer(original).restore(canonical)
    return canonical


class _PropertyOrderRestorer:
    def __init__(self, original: Dict[str, Any]):
        self.root = original
        self.first_declared = _first_declarations(original)
        # Canonical $defs name -> the original schemas a use site matched it to.
        self.def_sources: Dict[str, _Sources] = {}
        self.reached_defs: Deque[str] = deque()
        # id(original schema) -> the structural schemas it and its $ref chain
        # declare with, targets first; shared between the chain's members.
        self._expansions: Dict[int, _Sources] = {}
        self._types: Dict[int, Any] = {}

    def restore(self, canonical: Dict[str, Any]) -> None:
        self._restore_tree(
            node=canonical, sources_fn=partial(self._expand, nodes=[self.root])
        )
        defs = canonical.get("$defs")
        if not isinstance(defs, dict):
            return
        done = set()
        by_name = iter(defs)
        while len(done) < len(defs):
            # Defs a $ref has reached are matched there; the rest by name.
            name = None
            while self.reached_defs and name is None:
                candidate = self.reached_defs.popleft()
                if candidate in defs and candidate not in done:
                    name = candidate
            if name is None:
                name = next(candidate for candidate in by_name if candidate not in done)
            done.add(name)
            if not isinstance(defs[name], dict):
                continue
            # A def keeping its original $defs name copies that schema. Walle
            # renames the defs it hoists from other pointers (definitions/...);
            # those take the sources of the use site that reached them.
            target = self._def_target(name)
            if target is not None:
                sources_fn = partial(self._expand, nodes=[target])
            else:
                sources_fn = partial(_constant, value=self.def_sources.get(name, []))
            self._restore_tree(node=defs[name], sources_fn=sources_fn)

    def _restore_tree(
        self, *, node: Dict[str, Any], sources_fn: Callable[[], _Sources]
    ) -> None:
        stack = [(node, sources_fn, None, None)]
        while stack:
            node, sources_fn, producer, own = stack.pop()
            children = self._restore_node(
                node=node, sources_fn=sources_fn, producer=producer, own=own
            )
            stack.extend(reversed(children))

    def _restore_node(
        self,
        *,
        node: Dict[str, Any],
        sources_fn: Callable[[], _Sources],
        producer: Optional[int],
        own: Any,
    ) -> List[Tuple[dict, Callable[[], _Sources], Optional[int], Any]]:
        ref = node.get("$ref")
        reaches_def = False
        if isinstance(ref, str) and ref.startswith(_DEFS_REF_PREFIX):
            name = ref[len(_DEFS_REF_PREFIX) :]
            reaches_def = (
                name not in self.def_sources and self._def_target(name) is None
            )
        structural = not _STRUCTURE_KEYWORDS.isdisjoint(node)
        if not (reaches_def or structural):
            return []
        sources = sources_fn()
        if reaches_def:
            self.def_sources[name] = sources
            self.reached_defs.append(name)
        if not structural:
            return []
        children: List[Tuple[dict, Callable[[], _Sources], Optional[int], Any]] = []
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                node[key] = self._ordered_properties(properties=value, sources=sources)
                for name, child in node[key].items():
                    if isinstance(child, dict):
                        children.append(
                            (
                                child,
                                partial(
                                    self._property_sources, sources=sources, name=name
                                ),
                                None,
                                None,
                            )
                        )
            elif key in ("items", "additionalProperties") and isinstance(value, dict):
                children.append(
                    (
                        value,
                        partial(self._keyword_sources, sources=sources, key=key),
                        None,
                        None,
                    )
                )
            elif key == "anyOf" and isinstance(value, list):
                aligned, branch_producer = self._aligned_branches(
                    branches=value, sources=sources, producer=producer, own=own
                )
                for branch, original in zip(value, aligned):
                    if isinstance(branch, dict):
                        children.append(
                            (
                                branch,
                                partial(
                                    self._branch_sources,
                                    sources=sources,
                                    original=original,
                                ),
                                branch_producer,
                                original,
                            )
                        )
        return children

    def _property_sources(self, *, sources: _Sources, name: str) -> _Sources:
        return self._expand(
            nodes=[
                source["properties"].get(name)
                for source in sources
                if isinstance(source.get("properties"), dict)
            ]
        )

    def _keyword_sources(self, *, sources: _Sources, key: str) -> _Sources:
        return self._expand(nodes=[source.get(key) for source in sources])

    def _branch_sources(self, *, sources: _Sources, original: Any) -> _Sources:
        # Walle distributes the parent's keywords into every branch, so the
        # parent's declarations come first, then the branch's own.
        if original is None:
            return sources
        return _merged(first=sources, second=self._expand(nodes=[original]))

    def _aligned_branches(
        self, *, branches: list, sources: _Sources, producer: Optional[int], own: Any
    ) -> Tuple[List[Any], Optional[int]]:
        # The most specific source first: a branch's own original, then the
        # parent's sources whose anyOf did not already produce this branch.
        candidates = self._expand(nodes=[own]) if own is not None else []
        taken = {id(source) for source in candidates}
        if producer is not None:
            taken.add(producer)
        candidates = candidates + [s for s in sources if id(s) not in taken]
        for source in candidates:
            original = _anyof(source)
            if len(original) == len(branches):
                return list(original), id(source)
        for source in candidates:
            original = _anyof(source)
            if len(original) > len(branches):
                aligned = self._subsequence(
                    branches=branches, original=original, source=source, sources=sources
                )
                return aligned, id(source)
        return [None] * len(branches), None

    def _subsequence(
        self, *, branches: list, original: list, source: dict, sources: _Sources
    ) -> List[Any]:
        # Walle only drops branches and keeps the rest in order, so each
        # canonical branch is the next compatible original one.
        parent_names = set()
        for parent in sources:
            declared = parent.get("properties")
            if isinstance(declared, dict):
                parent_names.update(declared)
        parent_types = self._declared_types(source)
        aligned: List[Any] = []
        position = 0
        for branch in branches:
            match = None
            while position < len(original):
                candidate = original[position]
                position += 1
                if self._compatible(
                    branch=branch,
                    candidate=candidate,
                    parent_names=parent_names,
                    parent_types=parent_types,
                ):
                    match = candidate
                    break
            aligned.append(match)
        return aligned

    def _compatible(
        self,
        *,
        branch: Any,
        candidate: Any,
        parent_names: set,
        parent_types: Optional[FrozenSet[str]],
    ) -> bool:
        if not isinstance(branch, dict) or not isinstance(candidate, dict):
            return False
        ref = branch.get("$ref")
        if isinstance(ref, str):
            # Walle keeps a $ref only where the original had one.
            return self._reaches(candidate=candidate, canonical_ref=ref)
        declared_types = self._declared_types(candidate)
        if (
            parent_types is not None
            and declared_types is not None
            and not parent_types & declared_types
        ):
            # Walle drops a branch whose type the parent's type excludes.
            return False
        canonical_types = _type_set(branch.get("type"))
        candidate_types = declared_types or parent_types
        if canonical_types is not None and candidate_types is not None:
            if not canonical_types <= candidate_types:
                return False
        names = branch.get("properties")
        if not isinstance(names, dict) or not names:
            return True
        declared = set(parent_names)
        for schema in self._expand(nodes=[candidate]):
            if isinstance(schema.get("properties"), dict):
                declared.update(schema["properties"])
        return all(name in declared for name in names)

    def _ordered_properties(
        self, *, properties: Dict[str, Any], sources: _Sources
    ) -> Dict[str, Any]:
        local_order: Dict[str, int] = {}
        for source in sources:
            declared = source.get("properties")
            if isinstance(declared, dict):
                for name in declared:
                    local_order.setdefault(name, len(local_order))

        def order(name: str) -> Tuple[int, int]:
            if name in local_order:
                return 0, local_order[name]
            return 1, self.first_declared.get(name, len(self.first_declared))

        return {name: properties[name] for name in sorted(properties, key=order)}

    def _expand(self, *, nodes: List[Any]) -> _Sources:
        if len(nodes) == 1:
            return self._expansion(nodes[0])
        expanded: _Sources = []
        seen = set()
        for node in nodes:
            for schema in self._expansion(node):
                if id(schema) not in seen:
                    seen.add(id(schema))
                    expanded.append(schema)
        return expanded

    def _expansion(self, node: Any) -> _Sources:
        if not isinstance(node, dict):
            return []
        known = self._expansions.get(id(node))
        if known is not None:
            return known
        chain = []
        on_chain = set()
        current: Any = node
        base: _Sources = []
        while isinstance(current, dict):
            known = self._expansions.get(id(current))
            if known is not None:
                base = known
                break
            if id(current) in on_chain:
                break  # a $ref cycle
            on_chain.add(id(current))
            chain.append(current)
            current = self._ref_target(current)
        for member in reversed(chain):
            # A pure alias (or an annotation-only schema) shares its target's list.
            if not _STRUCTURE_KEYWORDS.isdisjoint(member):
                base = base + [member]
            self._expansions[id(member)] = base
        return self._expansions[id(node)]

    def _declared_types(self, node: Any) -> Optional[FrozenSet[str]]:
        chain = []
        on_chain = set()
        current: Any = node
        found: Any = None
        while isinstance(current, dict):
            known = self._types.get(id(current), _NO_TYPES)
            if known is not _NO_TYPES:
                found = known
                break
            if id(current) in on_chain:
                break
            on_chain.add(id(current))
            chain.append(current)
            if "type" in current:
                found = _type_set(current["type"])
                break
            current = self._ref_target(current)
        for member in chain:
            self._types[id(member)] = found
        return found

    def _reaches(self, *, candidate: dict, canonical_ref: str) -> bool:
        target: Any = None
        if canonical_ref.startswith(_DEFS_REF_PREFIX):
            target = self._def_target(canonical_ref[len(_DEFS_REF_PREFIX) :])
        has_ref = False
        on_chain = set()
        current: Any = candidate
        while isinstance(current, dict) and id(current) not in on_chain:
            if target is not None and current is target:
                return True
            on_chain.add(id(current))
            ref = current.get("$ref")
            if not isinstance(ref, str):
                break
            if ref == canonical_ref:
                return True
            has_ref = True
            current = self._ref_target(current)
        # A canonical name traced to no original: any $ref branch may be it.
        return has_ref and target is None

    def _def_target(self, name: str) -> Any:
        pool = self.root.get("$defs")
        target = pool.get(name) if isinstance(pool, dict) else None
        return target if isinstance(target, dict) else None

    def _ref_target(self, node: dict) -> Any:
        ref = node.get("$ref")
        return (
            _resolve_pointer(ref=ref, root=self.root) if isinstance(ref, str) else None
        )


def _schema_nodes(root: Dict[str, Any]) -> Iterator[Tuple[dict, str]]:
    """Yield nodes and original JSON pointers before a caller moves children."""
    stack: List[Tuple[Any, str]] = [(root, "#")]
    while stack:
        node, path = stack.pop()
        if not isinstance(node, dict):
            continue
        children: List[Any] = []
        for key, value in node.items():
            if key in ("properties", "$defs", "definitions") and isinstance(
                value, dict
            ):
                for name, child in value.items():
                    escaped = name.replace("~", "~0").replace("/", "~1")
                    children.append((child, f"{path}/{key}/{escaped}"))
            elif key in ("items", "additionalProperties"):
                children.append((value, f"{path}/{key}"))
            elif key == "anyOf" and isinstance(value, list):
                children.extend(
                    (child, f"{path}/{key}/{i}") for i, child in enumerate(value)
                )
        stack.extend(reversed(children))
        yield node, path


def _first_declarations(root: Dict[str, Any]) -> Dict[str, int]:
    order: Dict[str, int] = {}
    for node, _ in _schema_nodes(root):
        properties = node.get("properties")
        if isinstance(properties, dict):
            for name in properties:
                order.setdefault(name, len(order))
    return order


def _bounded_string_pattern(
    pattern: str, minimum: int, maximum: Optional[int]
) -> Optional[str]:
    """Intersect one repeated ASCII class and fixed literals with length bounds.

    XGrammar cannot enforce both keywords. For other regexes, keep the
    pattern in the grammar and both constraints in the original prompt.
    """
    # Loose Walle validation may pass non-numeric bounds to this worker.
    if not isinstance(pattern, str):
        raise ValueError("pattern must be a string")
    bounds = (minimum,) if maximum is None else (minimum, maximum)
    for bound in bounds:
        integer = type(bound) is int or (
            isinstance(bound, float) and bound.is_integer()
        )
        if not integer or bound < 0:
            raise ValueError("minLength and maxLength must be non-negative integers")
    if maximum is not None and maximum < minimum:
        return None  # No string can satisfy these bounds, even for a complex pattern.
    if max(bounds) > 2**31 - 1:
        return pattern  # Do not emit an out-of-range repeat count.
    match = re.fullmatch(
        r"\^([A-Za-z0-9_-]*)(\[[A-Za-z0-9_-]+\])([+*])([A-Za-z0-9_-]*)\$", pattern
    )
    if not match:
        return pattern
    prefix, atom, quantifier, suffix = match.groups()
    fixed = len(prefix) + len(suffix)
    lower = max(1 if quantifier == "+" else 0, int(minimum) - fixed)
    upper = int(maximum) - fixed if maximum is not None else None
    if upper is not None and upper < lower:
        return None  # Only the null branch can satisfy the schema.
    if upper == 0:
        return f"^{prefix}{suffix}$"
    return f"^{prefix}{atom}{{{lower},{upper if upper is not None else ''}}}{suffix}$"


def _response_grammar_schema(schema: str) -> str:
    """Preserve simple nullable pairs when Walle canonicalizes an accepted answer.

    Only type-specific assertions belong on the non-null branch. An enum,
    reference or combinator can also constrain null and must stay intact.
    """
    if '"null"' not in schema:
        return schema
    root = json.loads(schema)
    moved: Dict[int, int] = {}
    changed = False
    refs = []
    for node, path in _schema_nodes(root):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            refs.append(node)
        types = node.get("type")
        if not isinstance(types, list) or len(types) != 2 or "null" not in types:
            continue
        kind = types[1] if types[0] == "null" else types[0]
        if not isinstance(kind, str) or kind not in _NULLABLE_KEYWORDS:
            continue

        # Walle 0.1.19 errors on a null enum member before trying the
        # second type if the first one is numeric. Keep the enum intact.
        enum = node.get("enum")
        if (
            kind in ("integer", "number")
            and types[0] == kind
            and isinstance(enum, list)
            and None in enum
        ):
            node["type"] = ["null", kind]
            changed = True

        keywords = _NULLABLE_KEYWORDS[kind]
        # Leave identifiers and declarations at their original scope.
        extra = (
            node.keys()
            - keywords
            - _ANNOTATIONS
            - {"type", "$defs", "definitions", "$id", "$schema"}
        )
        # The type already permits null. OpenAPI metadata adds no constraint.
        if any(
            not key.startswith("x-") and not (key == "nullable" and node[key] is True)
            for key in extra
        ):
            continue
        # Even a default of null can cause Walle to erase a scalar's type.
        for key in _ANNOTATIONS.intersection(node) | extra:
            del node[key]
            changed = True
        if keywords.isdisjoint(node):
            continue

        branch = {"type": kind}
        for key in list(node):
            if key in keywords:
                branch[key] = node.pop(key)
        if (
            kind == "string"
            and "pattern" in branch
            and ("minLength" in branch or "maxLength" in branch)
        ):
            pattern = _bounded_string_pattern(
                branch["pattern"],
                branch.pop("minLength", 0),
                branch.pop("maxLength", None),
            )
            if pattern is None:
                node["type"] = "null"
                changed = True
                continue
            branch["pattern"] = pattern
        if "minItems" in branch or "maxItems" in branch:
            # XGrammar's strict mode closes arrays without an items schema.
            # A length bound alone still permits elements of any type.
            branch.setdefault("items", {})
        # Match Walle's handling of ordinary containers. These assertions
        # stay in the prompt, but Walle drops them from the grammar. Remove
        # them together so they cannot exhaust its repair attempts.
        branch.pop("uniqueItems", None)
        if kind == "object":
            branch.pop("minProperties", None)
            max_properties = branch.pop("maxProperties", None)
            # Walle removes required names not listed in properties. Give
            # them the policy that already applies to undeclared keys.
            properties = branch.get("properties", {})
            required = branch.get("required", [])
            missing = []
            if isinstance(required, list) and isinstance(properties, dict):
                missing = [
                    name
                    for name in required
                    if isinstance(name, str) and name not in properties
                ]
            if missing:
                policy = branch.setdefault("additionalProperties", True)
                if policy is False or max_properties == 0:
                    node["type"] = "null"
                    changed = True
                    continue
                field = {}
                if isinstance(policy, dict):
                    # Share a large or nested policy via the same local
                    # pointer rewrite as references from the client.
                    field["$ref"] = f"{path}/additionalProperties"
                    refs.append(field)
                properties.update(dict.fromkeys(missing, field))
                branch["properties"] = properties
            elif branch.get("properties") == {} and max_properties != 0:
                # XGrammar closes an empty properties map by default.
                branch.setdefault("additionalProperties", True)
        del node["type"]
        node["anyOf"] = [branch if t == kind else {"type": "null"} for t in types]
        moved[id(node)] = types.index(kind)
    if not moved and not changed:
        return schema

    # References to a container still name the union. A pointer through
    # properties or items must now descend through its non-null branch.
    for node in refs:
        target = root
        path = []
        for part in node["$ref"][2:].split("/"):
            index = moved.get(id(target))
            if index is not None and part in (
                "properties",
                "items",
                "additionalProperties",
            ):
                target = target["anyOf"][index]
                path.extend(("anyOf", str(index)))
            path.append(part)
            target = _pointer_child(target, part)
        node["$ref"] = "#/" + "/".join(path)
    return json.dumps(root, ensure_ascii=False)


def _type_set(value: Any) -> Optional[FrozenSet[str]]:
    if isinstance(value, str):
        types = {value}
    elif isinstance(value, list):
        types = {item for item in value if isinstance(item, str)}
    else:
        return None
    if "number" in types:
        types.add("integer")
    return frozenset(types)


def _constant(*, value: _Sources) -> _Sources:
    return value


def _merged(*, first: _Sources, second: _Sources) -> _Sources:
    seen = {id(source) for source in first}
    return first + [source for source in second if id(source) not in seen]


def _anyof(schema: dict) -> list:
    branches = schema.get("anyOf")
    return branches if isinstance(branches, list) else []


def _pointer_child(node: Any, part: str) -> Any:
    if isinstance(node, dict):
        return node.get(part.replace("~1", "/").replace("~0", "~"))
    if isinstance(node, list) and part.isdigit() and int(part) < len(node):
        return node[int(part)]
    return None


def _resolve_pointer(*, ref: str, root: Dict[str, Any]) -> Any:
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        return None
    node: Any = root
    for part in ref[2:].split("/"):
        node = _pointer_child(node, part)
        if node is None:
            return None
    return node


def _declared_order(*, canonical: str, original: str) -> str:
    if canonical == "{}":
        return canonical
    try:
        restored = restore_property_order(
            canonical=json.loads(canonical), original=json.loads(original)
        )
    except Exception:
        # The prompt keeps the original schema. This text sets the grammar's property order.
        traceback.print_exc()
        return canonical
    return json.dumps(restored, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    from walle import WalleValidator

    validator = WalleValidator()
    # Loads libwalle before the first schema, so its start-up is not billed to it.
    validator.validate_schema("{}", {"validateLevel": "lite"})
    validator.canonical_schema("{}")
    out = sys.stdout.buffer
    out.write(b'{"ready": true}\n')
    out.flush()
    for line in sys.stdin.buffer:
        header, _, schema = line.rstrip(b"\n").decode("utf-8").partition(" ")
        level = header.removeprefix("response:")
        try:
            validator.validate_schema(schema, {"validateLevel": level})
            grammar = (
                _response_grammar_schema(schema)
                if header.startswith("response:")
                else schema
            )
            canonical, warning = validator.canonical_schema(grammar)
            if canonical == "{}" and grammar != schema:
                # Expansion can push a valid input over Walle's size limit.
                # Retry without annotations, never with an unconstrained root.
                root = json.loads(grammar)
                for node, _ in _schema_nodes(root):
                    for key in _ANNOTATIONS.intersection(node):
                        del node[key]
                stripped = json.dumps(root, ensure_ascii=False)
                if stripped != grammar:
                    canonical, warning = validator.canonical_schema(stripped)
                if (
                    canonical == "{}"
                    and warning
                    and "exceeds maximum allowed size" in warning
                ):
                    # Canonicalization has a fixed size budget. Only use the
                    # expanded grammar verbatim if it passes Walle's strictest
                    # checks. Loose validation skips the original size check.
                    if level == "loose":
                        validator.validate_schema(schema, {"validateLevel": "lite"})
                    # Go re-encodes numbers and may emit a six-byte escape
                    # per character (e.g. &). Use that upper bound only for
                    # the expansion of the size-checked original.
                    validator.validate_schema(
                        stripped,
                        {
                            "validateLevel": "ultra",
                            "maxSchemaSize": 6 * len(stripped),
                        },
                    )
                    canonical, warning = stripped, None
                if canonical == "{}":
                    raise ValueError(warning or "empty grammar after schema expansion")
            canonical = _declared_order(canonical=canonical, original=grammar)
            reply = {"canonical": canonical, "warning": warning, "error": None}
        except ValueError as exc:
            reply = {"canonical": None, "warning": None, "error": str(exc)}
        out.write(json.dumps(reply).encode("ascii") + b"\n")
        out.flush()


if __name__ == "__main__":
    main()
