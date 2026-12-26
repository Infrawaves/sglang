import logging
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

from xgrammar import StructuralTag
from xgrammar.structural_tag import (
    AnyTextFormat,
    AnyTokensFormat,
    ConstStringFormat,
    ExcludeTokenFormat,
    Format,
    GrammarFormat,
    JSONSchemaFormat,
    OptionalFormat,
    OrFormat,
    RegexFormat,
    SequenceFormat,
    StarFormat,
    TagFormat,
    TagsWithSeparatorFormat,
    TokenFormat,
    TriggeredTagsFormat,
)

from sglang.srt.entrypoints.openai.protocol import AllowedToolChoice, Tool, ToolChoice
from sglang.srt.function_call.kimik3_format import (
    ARGUMENT_CLOSE,
    CALL_CLOSE,
    CALL_OPEN,
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    THINK_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)
from sglang.srt.runtime_context import get_serving

logger = logging.getLogger(__name__)

_JSON_TYPES = (
    "string",
    "number",
    "integer",
    "boolean",
    "array",
    "object",
    "null",
)
_CLOSE_TOKEN = "<|close|>"
_ARGUMENT_CLOSE_SUFFIX = ARGUMENT_CLOSE.removeprefix(_CLOSE_TOKEN)
_JSON_TO_XTML_TYPE = {
    "string": "string",
    "number": "number",
    "integer": "number",
    "boolean": "boolean",
    "array": "array",
    "object": "object",
    "null": "null",
}
_STRING_KEYWORDS = {"format", "maxLength", "minLength", "pattern"}
_LENGTH_ONLY_STRING_KEYS = frozenset(
    {
        "type",
        "minLength",
        "maxLength",
        "description",
        "title",
        "default",
        "examples",
        "$comment",
        "deprecated",
        "readOnly",
        "writeOnly",
        "$defs",
        "definitions",
    }
)
# Caps the 2-state `<|` DFA so uncached compile stays under ~200 ms.
_MAX_CLOSE_FREE_DFA_MIN_LENGTH = 32
# Longer than ~99.9% of vocab tokens (the rest are runs of spaces or separators),
# avoiding slow mask fills across the minLength boundary in the `[^<]` fallback.
_MIN_LENGTH_SPELLED_OUT_CHARS = 32
_NUMBER_KEYWORDS = {
    "exclusiveMaximum",
    "exclusiveMinimum",
    "maximum",
    "minimum",
    "multipleOf",
}
_ARRAY_KEYWORDS = {
    "contains",
    "items",
    "maxContains",
    "maxItems",
    "minContains",
    "minItems",
    "prefixItems",
    "uniqueItems",
}
_OBJECT_KEYWORDS = {
    "additionalProperties",
    "dependentRequired",
    "dependentSchemas",
    "maxProperties",
    "minProperties",
    "patternProperties",
    "properties",
    "propertyNames",
    "required",
}


def _escape_attr(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;")


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _matches_json_type(value: Any, json_type: str) -> bool:
    value_type = _json_type(value)
    return value_type == json_type or (
        json_type == "number" and value_type == "integer"
    )


def _resolve_local_ref(
    ref: str, root_schema: Dict[str, Any]
) -> Optional[Union[bool, Dict[str, Any]]]:
    if not ref.startswith("#/"):
        return None
    value: Any = root_schema
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    if isinstance(value, (bool, dict)):
        return value
    return None


def _schema_types(
    schema: Union[bool, Dict[str, Any]],
    root_schema: Dict[str, Any],
    seen_refs: Optional[Set[str]] = None,
) -> List[str]:
    if schema is False:
        return []
    if schema is True:
        return list(_JSON_TYPES)

    ref = schema.get("$ref")
    if isinstance(ref, str):
        seen_refs = set() if seen_refs is None else set(seen_refs)
        if ref not in seen_refs:
            target = _resolve_local_ref(ref, root_schema)
            if target is not None:
                seen_refs.add(ref)
                return _schema_types(target, root_schema, seen_refs)

    schema_type = schema.get("type")
    if isinstance(schema_type, str):
        return [schema_type] if schema_type in _JSON_TYPES else list(_JSON_TYPES)
    if isinstance(schema_type, list):
        return [item for item in _JSON_TYPES if item in schema_type]

    for keyword in ("anyOf", "oneOf"):
        options = schema.get(keyword)
        if isinstance(options, list):
            option_types = {
                item
                for option in options
                if isinstance(option, (bool, dict))
                for item in _schema_types(option, root_schema, seen_refs)
            }
            return [item for item in _JSON_TYPES if item in option_types]

    options = schema.get("allOf")
    if isinstance(options, list):
        type_sets = [
            set(_schema_types(option, root_schema, seen_refs))
            for option in options
            if isinstance(option, (bool, dict))
        ]
        constrained = [types for types in type_sets if types != set(_JSON_TYPES)]
        if constrained:
            result = constrained[0] | (
                {"integer"} if "number" in constrained[0] else set()
            )
            for types in constrained[1:]:
                result &= types | ({"integer"} if "number" in types else set())
            # number survives the intersection only if every branch allows it,
            # making the widened integer redundant rather than the other way.
            if "number" in result and "integer" in result:
                result.remove("integer")
            return [item for item in _JSON_TYPES if item in result]

    if "const" in schema:
        return [_json_type(schema["const"])]
    enum = schema.get("enum")
    if isinstance(enum, list):
        enum_types = {_json_type(value) for value in enum}
        return [item for item in _JSON_TYPES if item in enum_types]
    if _OBJECT_KEYWORDS.intersection(schema):
        return ["object"]
    if _ARRAY_KEYWORDS.intersection(schema):
        return ["array"]
    if _STRING_KEYWORDS.intersection(schema):
        return ["string"]
    if _NUMBER_KEYWORDS.intersection(schema):
        return ["number"]
    return list(_JSON_TYPES)


def _with_root_definitions(
    schema: Union[bool, Dict[str, Any]], root_schema: Dict[str, Any]
) -> Union[bool, Dict[str, Any]]:
    if not isinstance(schema, dict):
        return schema
    result = dict(schema)
    for key in ("$defs", "definitions"):
        if key in root_schema and key not in result:
            result[key] = root_schema[key]
    return result


def _is_root_structure_ref(ref: Any) -> bool:
    # Every argument schema carries the root's definition pools; other local
    # refs point into the root's own structure, which an argument schema lacks.
    return (
        isinstance(ref, str)
        and (ref == "#" or ref.startswith("#/"))
        and not ref.startswith(("#/$defs/", "#/definitions/"))
    )


def _localize_root_refs(
    schema: Union[bool, Dict[str, Any]], root_schema: Dict[str, Any]
) -> Union[bool, Dict[str, Any]]:
    # Each argument value compiles as its own schema, so every root-structure ref
    # target is copied under its $defs and the ref rewritten to point there.
    if not isinstance(schema, dict):
        return schema
    pools = [schema.get(key) for key in ("$defs", "definitions")]
    taken = {name for pool in pools if isinstance(pool, dict) for name in pool}
    names: Dict[str, str] = {}
    pending: List[str] = []

    def rewrite(node: Any) -> Any:
        if isinstance(node, list):
            return [rewrite(item) for item in node]
        if not isinstance(node, dict):
            return node
        result = {key: rewrite(value) for key, value in node.items()}
        ref = node.get("$ref")
        if _is_root_structure_ref(ref) and (
            ref == "#" or _resolve_local_ref(ref, root_schema) is not None
        ):
            if ref not in names:
                index = len(names)
                while f"root_ref_{index}" in taken:
                    index += 1
                names[ref] = f"root_ref_{index}"
                taken.add(names[ref])
                pending.append(ref)
            result["$ref"] = f"#/$defs/{names[ref]}"
        return result

    result = rewrite(schema)
    if not pending:
        return schema
    hoisted: Dict[str, Any] = {}
    while pending:
        ref = pending.pop()
        target = root_schema if ref == "#" else _resolve_local_ref(ref, root_schema)
        hoisted[names[ref]] = rewrite(target)
    defs = result.get("$defs")
    result["$defs"] = {**(defs if isinstance(defs, dict) else {}), **hoisted}
    return result


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# min > max makes walle degrade the enclosing schema to {}
# (SimplifyDegradeEnclosingSchema); XGrammar would refuse to compile it.
_BOUND_PAIRS = (
    ("minLength", "maxLength"),
    ("minimum", "maximum"),
    ("minItems", "maxItems"),
)


_BOUND_KEYS = frozenset(key for pair in _BOUND_PAIRS for key in pair)


def _has_contradicting_bounds(schema: Dict[str, Any]) -> bool:
    for low_key, high_key in _BOUND_PAIRS:
        low, high = schema.get(low_key), schema.get(high_key)
        if _is_number(low) and _is_number(high) and low > high:
            return True
    return False


def _merge_anyof_branch(
    parent: Dict[str, Any], branch: Dict[str, Any]
) -> Dict[str, Any]:
    merged = {**parent, **branch}
    for low_key, high_key in _BOUND_PAIRS:
        for key, stricter in ((low_key, max), (high_key, min)):
            values = (parent.get(key), branch.get(key))
            if all(_is_number(value) for value in values):
                merged[key] = stricter(*values)
    if _has_contradicting_bounds(merged):
        # walle moved the parent's bounds into the branch it degraded.
        return {key: value for key, value in parent.items() if key not in _BOUND_KEYS}
    return merged


def _restrict_schema_type(
    schema: Union[bool, Dict[str, Any]],
    json_type: str,
    root_schema: Dict[str, Any],
) -> Union[bool, Dict[str, Any]]:
    if not isinstance(schema, dict):
        return {"type": json_type} if schema else False

    ref = schema.get("$ref")
    if isinstance(ref, str):
        target = _resolve_local_ref(ref, root_schema)
        if target is not None:
            return _with_root_definitions(
                _restrict_schema_type(target, json_type, root_schema), root_schema
            )

    result = dict(schema)
    schema_type = result.get("type")
    if isinstance(schema_type, list):
        if json_type not in schema_type:
            return False
        result["type"] = json_type
    elif isinstance(schema_type, str):
        if schema_type != json_type:
            return False
    else:
        result["type"] = json_type

    for keyword in ("anyOf", "oneOf"):
        options = result.get(keyword)
        if not isinstance(options, list):
            continue
        restricted = [
            _restrict_schema_type(option, json_type, root_schema)
            for option in options
            if isinstance(option, (bool, dict))
            and json_type in _schema_types(option, root_schema)
        ]
        if not restricted:
            return False
        if len(restricted) == 1 and isinstance(restricted[0], dict):
            result.pop(keyword)
            result = _merge_anyof_branch(parent=result, branch=restricted[0])
        else:
            result[keyword] = restricted

    enum = result.get("enum")
    if isinstance(enum, list):
        result["enum"] = [
            value for value in enum if _matches_json_type(value, json_type)
        ]
        if not result["enum"]:
            return False
    if "const" in result and not _matches_json_type(result["const"], json_type):
        return False
    return _with_root_definitions(result, root_schema)


def _length_bounded_close_free_string(
    min_length: int,
    max_length: Optional[int],
) -> GrammarFormat:
    # 2-state DFA over the first min_length codepoints: s{k} is normal,
    # and t{k} follows "<" to forbid "|"; t0 carries that guard across the seam.
    lines = [f"root ::= s{min_length}"]
    for k in range(min_length, 0, -1):
        lines.append(f's{k} ::= [^<] s{k - 1} | "<" t{k - 1}')
        if k < min_length:
            lines.append(f't{k} ::= [^<|] s{k - 1} | "<" t{k - 1}')
    if max_length == min_length:
        lines.append('s0 ::= ""')
        lines.append('t0 ::= ""')
    else:
        tail_dispatch = (
            f'TagDispatch(loop_after_dispatch=false, excludes=("{_CLOSE_TOKEN}"))'
        )
        if max_length is None:
            lines.append(f"s0 ::= {tail_dispatch}")
            lines.append('t0 ::= "" | [^<|] s0 | "<" t0')
        else:
            rem = max_length - min_length
            lines.append(f"s0[max_chars={rem}] ::= {tail_dispatch}")
            lines.append(f"tail0_raw ::= {tail_dispatch}")
            lines.append(
                f't0[max_chars={rem}] ::= "" | [^<|] tail0_raw | "<" tail1_inner'
            )
            lines.append('tail1_inner ::= "" | [^<|] tail0_raw | "<" tail1_inner')
    return GrammarFormat(grammar="\n".join(lines))


def _value_format(
    schema: Union[bool, Dict[str, Any]],
    json_type: str,
    loose_string: bool = False,
) -> Format:
    if loose_string and json_type == "string":
        return AnyTextFormat()
    if (
        json_type == "string"
        and isinstance(schema, dict)
        and _LENGTH_ONLY_STRING_KEYS.issuperset(schema)
    ):
        min_length = schema.get("minLength", 0)
        max_length = schema.get("maxLength")
        if (
            isinstance(min_length, int)
            and not isinstance(min_length, bool)
            and min_length >= 0
            and (
                "maxLength" not in schema
                or (
                    isinstance(max_length, int)
                    and not isinstance(max_length, bool)
                    and max_length >= min_length
                )
            )
        ):
            # XGrammar 0.2.7 qwen_xml strings admit <|close|>, allowing early stop;
            # remove once length bounds work with excludes (mlc-ai/xgrammar#989).
            if max_length is not None and (min_length == 0 or max_length > min_length):
                logger.warning(
                    "Kimi-K3 strict string uses XGrammar max_chars budget "
                    "(min_length=%d, max_length=%d), which may increase "
                    "fill_next_token_bitmask latency near the length boundary.",
                    min_length,
                    max_length,
                )
            if min_length == 0:
                return AnyTextFormat(excludes=[_CLOSE_TOKEN], max_chars=max_length)
            if min_length <= _MAX_CLOSE_FREE_DFA_MIN_LENGTH:
                return _length_bounded_close_free_string(
                    min_length=min_length, max_length=max_length
                )
            logger.warning(
                "Kimi-K3 strict string min_length=%d exceeds close-free DFA "
                "threshold (%d); falling back to [^<] prefix (higher uncached "
                "compile latency and '<' disallowed in prefix).",
                min_length,
                _MAX_CLOSE_FREE_DFA_MIN_LENGTH,
            )
            # Spell out trailing chars so XGrammar precomputes masks across minLength.
            spelled_out = min(min_length, _MIN_LENGTH_SPELLED_OUT_CHARS)
            remainder = min_length - spelled_out
            prefix_terms = [f"[^<]{{{remainder}}}"] if remainder else []
            prefix_terms.extend(["[^<]"] * spelled_out)
            prefix_format = GrammarFormat(grammar="root ::= " + " ".join(prefix_terms))
            if max_length == min_length:
                return prefix_format
            return SequenceFormat(
                elements=[
                    prefix_format,
                    AnyTextFormat(
                        excludes=[_CLOSE_TOKEN],
                        max_chars=(
                            None if max_length is None else max_length - min_length
                        ),
                    ),
                ]
            )
    # XGrammar 0.2.1 miscompiles a one-sided negative integer lower bound:
    # {"type": "integer", "minimum": -N} accepts the incomplete value "-"
    # and rejects every valid negative integer. Splitting the range at zero
    # avoids that converter bug without weakening the schema.
    if (
        json_type == "integer"
        and isinstance(schema, dict)
        and "maximum" not in schema
        and "exclusiveMaximum" not in schema
        and "multipleOf" not in schema
    ):
        lower_bounds = []
        minimum = schema.get("minimum")
        if isinstance(minimum, int) and not isinstance(minimum, bool):
            lower_bounds.append(minimum)
        exclusive_minimum = schema.get("exclusiveMinimum")
        if isinstance(exclusive_minimum, int) and not isinstance(
            exclusive_minimum, bool
        ):
            lower_bounds.append(exclusive_minimum + 1)
        if lower_bounds and max(lower_bounds) < 0:
            negative = dict(schema)
            negative["maximum"] = -1
            nonnegative = dict(schema)
            nonnegative.pop("exclusiveMinimum", None)
            nonnegative["minimum"] = 0
            schema = {"anyOf": [negative, nonnegative]}
    return JSONSchemaFormat(
        json_schema=schema,
        style="qwen_xml" if json_type == "string" else "json",
    )


def _argument_value_variants(
    schema: Union[bool, Dict[str, Any]],
    root_schema: Dict[str, Any],
    loose_strings: bool = False,
) -> List[Tuple[str, Format]]:
    return [
        (
            json_type,
            _value_format(
                _localize_root_refs(restricted, root_schema),
                json_type,
                loose_string=loose_strings,
            ),
        )
        for json_type in _schema_types(schema, root_schema)
        if (restricted := _restrict_schema_type(schema, json_type, root_schema))
        is not False
    ]


def _known_argument_format(
    key: str,
    schema: Union[bool, Dict[str, Any]],
    root_schema: Dict[str, Any],
) -> Optional[Format]:
    escaped_key = _escape_attr(key)
    variants = [
        TagFormat(
            begin=(
                f'<|open|>argument key="{escaped_key}" '
                f'type="{_JSON_TO_XTML_TYPE[json_type]}"<|sep|>'
            ),
            content=value_format,
            end=ARGUMENT_CLOSE,
        )
        for json_type, value_format in _argument_value_variants(schema, root_schema)
    ]
    if not variants:
        return None
    if len(variants) == 1:
        return variants[0]
    return OrFormat(elements=variants)


# Characters an argument key attribute can hold unescaped; `&` and `"` only
# appear escaped, so a raw key is drawn from the rest.
_KEY_CLASS_EXCLUDES = r'"& \t\r\n\f\v=<>'
_KEY_FORBIDDEN_CHARS = frozenset(_KEY_CLASS_EXCLUDES.encode().decode("unicode_escape"))
_ANY_KEY_CHAR = f"[^{_KEY_CLASS_EXCLUDES}]"
_REGEX_META = frozenset("\\.^$|?*+()[]{}/")
_CLASS_META = frozenset("\\]^-[")


def _attribute_key_regex(excluded_keys) -> str:
    # A declared key spelled through the additionalProperties path would escape
    # its typed tag. Only ASCII names are excluded: XGrammar's negated character
    # classes do not exclude a multi-byte character.
    names = {
        key
        for key in excluded_keys
        if isinstance(key, str)
        and key
        and key.isascii()
        and not (_KEY_FORBIDDEN_CHARS & set(key))
    }
    if not names:
        return _ANY_KEY_CHAR + "+"

    trie: Dict[Optional[str], Any] = {}
    for name in names:
        node = trie
        for char in name:
            node = node.setdefault(char, {})
        node[None] = True

    def build(node: Dict[Optional[str], Any], is_root: bool) -> str:
        children = sorted(char for char in node if char is not None)
        diverge = "".join("\\" + c if c in _CLASS_META else c for c in children)
        alternatives = [f"[^{_KEY_CLASS_EXCLUDES}{diverge}]{_ANY_KEY_CHAR}*"]
        for char in children:
            literal = "\\" + char if char in _REGEX_META else char
            alternatives.append(literal + build(node[char], False))
        group = "(" + "|".join(alternatives) + ")"
        # The empty key is not a key; a declared name may not stop here.
        return group if is_root or None in node else group + "?"

    return build(trie, True)


def _dynamic_argument_format(
    schema: Union[bool, Dict[str, Any]],
    root_schema: Dict[str, Any],
    loose_strings: bool = False,
    excluded_keys=(),
) -> Format:
    key_pattern = _attribute_key_regex(excluded_keys)
    variants = [
        SequenceFormat(
            elements=[
                RegexFormat(pattern=key_pattern),
                ConstStringFormat(
                    value=(f'" type="{_JSON_TO_XTML_TYPE[json_type]}"<|sep|>')
                ),
                value_format,
            ]
        )
        for json_type, value_format in _argument_value_variants(
            schema, root_schema, loose_strings=loose_strings
        )
    ]
    if not variants:
        raise ValueError("Kimi K3 additional parameter schema accepts no values")
    content = variants[0] if len(variants) == 1 else OrFormat(elements=variants)
    return TagFormat(
        begin='<|open|>argument key="',
        content=content,
        end=ARGUMENT_CLOSE,
    )


def _strict_arguments_format(parameters: Dict[str, Any]) -> Format:
    properties = parameters.get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError("Kimi K3 tool parameters 'properties' must be an object")
    required = parameters.get("required", [])
    if not isinstance(required, list) or not all(
        isinstance(item, str) for item in required
    ):
        raise ValueError("Kimi K3 tool parameters 'required' must be a string list")

    required_set = set(required)
    missing = required_set.difference(properties)
    if missing:
        raise ValueError(
            f"Kimi K3 required parameters are missing schemas: {sorted(missing)!r}"
        )

    elements: List[Format] = []
    for key, schema in properties.items():
        if not isinstance(key, str) or not isinstance(schema, (bool, dict)):
            raise ValueError("Kimi K3 tool property schemas must be JSON schemas")
        argument = _known_argument_format(key, schema, parameters)
        if argument is None:
            if key in required_set:
                raise ValueError(
                    f"Kimi K3 required parameter {key!r} accepts no values"
                )
            continue
        elements.append(
            argument if key in required_set else OptionalFormat(content=argument)
        )

    # Omitted, it closes a root that declares keys, as XGrammar closes nested
    # objects; an open root's key regex is slow to compile.
    additional = parameters.get("additionalProperties", not properties)
    if additional is True or isinstance(additional, dict):
        # additionalProperties governs only undeclared keys.
        elements.append(
            StarFormat(
                content=_dynamic_argument_format(
                    schema=additional,
                    root_schema=parameters,
                    excluded_keys=properties.keys(),
                )
            )
        )
    elif additional is not False:
        raise ValueError(
            "Kimi K3 tool parameters 'additionalProperties' must be a schema"
        )
    if not elements:
        return ConstStringFormat(value="")
    return SequenceFormat(elements=elements)


def _tool_arguments_format(tool: Tool) -> Format:
    parameters = tool.function.parameters
    if not tool.function.strict:
        root_schema = parameters if isinstance(parameters, dict) else {}
        return StarFormat(
            content=_dynamic_argument_format(True, root_schema, loose_strings=True)
        )
    if parameters is None:
        # Server-side strict levels mark tools without parameters strict too;
        # they take no arguments rather than failing the whole constraint.
        return ConstStringFormat(value="")
    if not isinstance(parameters, dict):
        raise ValueError(
            f"Kimi K3 strict tool {tool.function.name!r} must define parameters"
        )
    # The caller passes the canonical form from kimi_k3_tool_schema.py: what it
    # repairs would otherwise raise here or fail to compile in XGrammar.
    schema_types = _schema_types(parameters, parameters)
    if "object" not in schema_types:
        raise ValueError(
            f"Kimi K3 tool {tool.function.name!r} parameters must be an object schema"
        )
    return _strict_arguments_format(parameters)


def _tool_call_tag(tool: Tool, arguments_format: Optional[Format] = None) -> TagFormat:
    name = _escape_attr(tool.function.name)
    if arguments_format is None:
        arguments_format = _tool_arguments_format(tool)
    return TagFormat(
        begin=f'{CALL_OPEN} tool="{name}" index="',
        content=SequenceFormat(
            elements=[
                RegexFormat(pattern=r"[1-9][0-9]*"),
                ConstStringFormat(value='"<|sep|>'),
                arguments_format,
            ]
        ),
        end=CALL_CLOSE,
    )


def _tool_calls_tag(call_tags: List[TagFormat], parallel_tool_calls: bool) -> TagFormat:
    if parallel_tool_calls:
        content: Format = TagsWithSeparatorFormat(
            tags=call_tags, separator="", at_least_one=True
        )
    elif len(call_tags) == 1:
        content = call_tags[0]
    else:
        content = OrFormat(elements=call_tags)
    return TagFormat(begin=TOOLS_OPEN, content=content, end=TOOLS_CLOSE)


# Channel text admits no control token: an exclude list of known markers would
# miss the near-misses the model emits (<|close|>Message, a stray TOOLS_CLOSE).
_CHANNEL_TEXT = AnyTextFormat(excludes=["<|open|>", _CLOSE_TOKEN])


def _response(content: Format) -> OrFormat:
    # Without thinking the prompt already opens the response channel, so the
    # output starts inside it; after reasoning the model opens it itself.
    return OrFormat(
        elements=[
            TagFormat(begin=RESPONSE_OPEN, content=content, end=RESPONSE_CLOSE),
            TagFormat(begin="", content=content, end=RESPONSE_CLOSE),
        ]
    )


_RESPONSE = _response(_CHANNEL_TEXT)
# A model that wanted a tool otherwise closes an empty response block when no
# tool may be called, and the client gets no content.
_NONEMPTY_RESPONSE = _response(
    SequenceFormat(elements=[RegexFormat(pattern=r"[^ \t\r\n<]|<[^|<]"), _CHANNEL_TEXT])
)

# K3 emits MESSAGE_CLOSE before EOS, and EOS is masked until the grammar
# completes, so a grammar ending at the tools close must still admit it.
_OPTIONAL_MESSAGE_CLOSE = OptionalFormat(content=ConstStringFormat(value=MESSAGE_CLOSE))


def _auto_suffix(tools_tag: TagFormat, parallel_tool_calls: bool) -> Format:
    # A retriggered second tools section would evade the single-call limit.
    triggered = TriggeredTagsFormat(
        triggers=[TOOLS_OPEN],
        tags=[tools_tag],
        excludes=[THINK_OPEN, THINK_CLOSE, CALL_OPEN],
        stop_after_first=not parallel_tool_calls,
    )
    if parallel_tool_calls:
        return triggered
    return SequenceFormat(elements=[triggered, _OPTIONAL_MESSAGE_CLOSE])


def _with_reasoning(suffix: Format, thinking_mode: bool) -> Format:
    if not thinking_mode:
        return suffix
    return SequenceFormat(
        elements=[
            TagFormat(begin="", content=AnyTextFormat(), end=THINK_CLOSE),
            suffix,
        ]
    )


def _single_xtml_type(
    schema: Union[bool, Dict[str, Any]], root_schema: Dict[str, Any]
) -> Optional[str]:
    schema_types = _schema_types(schema, root_schema)
    if len(schema_types) != 1:
        return None
    return _JSON_TO_XTML_TYPE[schema_types[0]]


def _nonempty_argument_format(key: str, xtml_type: str) -> Format:
    # A token-based end keeps the first close token out of both content formats.
    argument = TagFormat(
        begin=(f'<|open|>argument key="{_escape_attr(key)}" type="{xtml_type}"<|sep|>'),
        content=SequenceFormat(elements=[ExcludeTokenFormat(), AnyTokensFormat()]),
        end=TokenFormat(token=_CLOSE_TOKEN),
    )
    return SequenceFormat(
        elements=[
            argument,
            ConstStringFormat(value=_ARGUMENT_CLOSE_SUFFIX),
        ]
    )


_AUTO_KEY_PATTERN = rf"(?:{_ANY_KEY_CHAR}|&amp;|&quot;)+"
_AUTO_SCALAR_TYPE_PATTERN = r"string|number|boolean|null"
# Measured on Kimi's 164k vocab to bound compiled grammar size when
# --constrained-json-max-whitespace-cnt is unset.
_DEFAULT_AUTO_JSON_MAX_WHITESPACE_CNT = 16


def _resolve_auto_json_max_whitespace_cnt(
    max_whitespace_cnt: Optional[int] = None,
) -> int:
    if max_whitespace_cnt is not None:
        return max(0, max_whitespace_cnt)
    try:
        configured = get_serving().constrained_json_max_whitespace_cnt
    except ValueError:
        configured = None
    if configured is not None:
        return max(0, configured)
    return _DEFAULT_AUTO_JSON_MAX_WHITESPACE_CNT


def _auto_json_container_format(
    *, xtml_type: Literal["object", "array"], max_whitespace_cnt: int
) -> JSONSchemaFormat:
    return JSONSchemaFormat(
        json_schema={"type": xtml_type},
        style="json",
        max_whitespace_cnt=max_whitespace_cnt,
    )


def _auto_argument_format(
    *, key: str, xtml_type: str, max_whitespace_cnt: int
) -> Format:
    if xtml_type in ("object", "array"):
        return TagFormat(
            begin=(
                f'<|open|>argument key="{_escape_attr(key)}" type="{xtml_type}"<|sep|>'
            ),
            content=_auto_json_container_format(
                xtml_type=xtml_type, max_whitespace_cnt=max_whitespace_cnt
            ),
            end=ARGUMENT_CLOSE,
        )
    return _nonempty_argument_format(key=key, xtml_type=xtml_type)


def _auto_extra_arguments_format(*, max_whitespace_cnt: int) -> Format:
    variants: List[Format] = [
        SequenceFormat(
            elements=[
                RegexFormat(pattern=_AUTO_KEY_PATTERN),
                ConstStringFormat(value='" type="'),
                RegexFormat(pattern=_AUTO_SCALAR_TYPE_PATTERN),
                ConstStringFormat(value='"<|sep|>'),
                AnyTextFormat(),
            ]
        ),
        *(
            SequenceFormat(
                elements=[
                    RegexFormat(pattern=_AUTO_KEY_PATTERN),
                    ConstStringFormat(value=f'" type="{xtml_type}"<|sep|>'),
                    _auto_json_container_format(
                        xtml_type=xtml_type, max_whitespace_cnt=max_whitespace_cnt
                    ),
                ]
            )
            for xtml_type in ("object", "array")
        ),
    ]
    return StarFormat(
        content=TagFormat(
            begin='<|open|>argument key="',
            content=OrFormat(elements=variants),
            end=ARGUMENT_CLOSE,
        )
    )


def _auto_tool_arguments_format(tool: Tool, *, max_whitespace_cnt: int) -> Format:
    fallback = _auto_extra_arguments_format(max_whitespace_cnt=max_whitespace_cnt)
    parameters = tool.function.parameters
    if not isinstance(parameters, dict):
        return fallback
    properties = parameters.get("properties", {})
    required = parameters.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        return fallback

    required_tags: List[Format] = []
    for key in required:
        schema = properties.get(key)
        if not isinstance(key, str) or not isinstance(schema, (bool, dict)):
            return fallback
        xtml_type = _single_xtml_type(schema, parameters)
        if xtml_type is None:
            return fallback
        required_tags.append(
            _auto_argument_format(
                key=key,
                xtml_type=xtml_type,
                max_whitespace_cnt=max_whitespace_cnt,
            )
        )

    if required_tags:
        elements = required_tags
    else:
        alternatives = [
            _auto_argument_format(
                key=key,
                xtml_type=xtml_type,
                max_whitespace_cnt=max_whitespace_cnt,
            )
            for key, schema in properties.items()
            if isinstance(key, str)
            and isinstance(schema, (bool, dict))
            and (xtml_type := _single_xtml_type(schema, parameters)) is not None
        ]
        if not alternatives:
            return fallback
        elements = [
            (
                alternatives[0]
                if len(alternatives) == 1
                else OrFormat(elements=alternatives)
            )
        ]

    return SequenceFormat(
        elements=[
            *elements,
            _auto_extra_arguments_format(max_whitespace_cnt=max_whitespace_cnt),
        ]
    )


def get_kimik3_auto_tool_call_structural_tag(
    tools: List[Tool],
    thinking_mode: bool = False,
    parallel_tool_calls: bool = True,
    max_whitespace_cnt: Optional[int] = None,
) -> Optional[StructuralTag]:
    if not tools:
        return None
    resolved_max_ws = _resolve_auto_json_max_whitespace_cnt(max_whitespace_cnt)

    call_tags = [
        _tool_call_tag(
            tool,
            _auto_tool_arguments_format(tool, max_whitespace_cnt=resolved_max_ws),
        )
        for tool in tools
    ]
    suffix = _auto_suffix(
        _tool_calls_tag(call_tags, parallel_tool_calls), parallel_tool_calls
    )
    return StructuralTag(format=_with_reasoning(suffix, thinking_mode))


def get_kimik3_json_response_structural_tag(
    json_schema: Union[bool, Dict[str, Any]],
    thinking_mode: bool = False,
    max_whitespace_cnt: Optional[int] = None,
) -> StructuralTag:
    """JSON output written as the K3 response block.

    A bare JSON grammar rejects the markers that open and close the block, so a
    model about to open it is pushed onto whitespace or into a string it cannot
    leave, and generates until max_tokens."""
    answer = _response(
        JSONSchemaFormat(json_schema=json_schema, max_whitespace_cnt=max_whitespace_cnt)
    )
    elements: List[Format] = []
    if thinking_mode:
        # The prompt already opened think. A response close inside free
        # reasoning would make the parser return that text as the answer.
        elements.append(TagFormat(begin="", content=_CHANNEL_TEXT, end=THINK_CLOSE))
    elements.extend([answer, _OPTIONAL_MESSAGE_CLOSE])
    return StructuralTag(format=SequenceFormat(elements=elements))


def _select_tools(
    tools: List[Tool],
    tool_choice: Union[ToolChoice, AllowedToolChoice, Literal["auto", "required"]],
) -> Tuple[List[Tool], bool]:
    if isinstance(tool_choice, AllowedToolChoice):
        names = {tool.function.name for tool in tool_choice.allowed_tools.tools}
        return (
            [tool for tool in tools if tool.function.name in names],
            tool_choice.allowed_tools.mode == "required",
        )
    if not isinstance(tool_choice, ToolChoice):
        return tools, tool_choice == "required"
    name = tool_choice.function.name
    selected = [tool for tool in tools if tool.function.name == name]
    if not selected:
        raise ValueError(f"Kimi K3 tool choice {name!r} is not in the tools list")
    return selected, True


def get_kimik3_structural_tag(
    tools: List[Tool],
    tool_choice: Union[
        ToolChoice, AllowedToolChoice, Literal["auto", "required", "none"]
    ] = "auto",
    thinking_mode: bool = False,
    parallel_tool_calls: bool = True,
    response_channel_open: bool = False,
    answer_prefilled: bool = False,
) -> StructuralTag:
    """Build the K3 tool-call constraint.

    ``response_channel_open`` says the generation prompt already opened the
    response channel, which is what the encoder emits when thinking is off. It
    decides how a forced call reaches the tools section: from inside an open
    response channel the model must close it first, otherwise the tools section
    comes immediately.

    ``answer_prefilled`` says that open channel already holds answer text the
    request asked to continue, so the answer is not empty however it goes on.
    """
    if tool_choice == "none":
        # The K3 prompt still lists the tools, so forbid the tools section
        # instead of letting raw call markup reach the content. A continued
        # answer may resume with whitespace or end at once.
        response = _RESPONSE if answer_prefilled else _NONEMPTY_RESPONSE
        suffix = SequenceFormat(elements=[response, _OPTIONAL_MESSAGE_CLOSE])
        return StructuralTag(format=_with_reasoning(suffix, thinking_mode))

    selected_tools, at_least_one = _select_tools(tools, tool_choice)
    if not selected_tools:
        if isinstance(tool_choice, AllowedToolChoice):
            # Empty allowlists disable calls, including in required mode.
            return StructuralTag(
                format=_with_reasoning(
                    AnyTextFormat(
                        excludes=[TOOLS_OPEN, THINK_OPEN, THINK_CLOSE, CALL_OPEN]
                    ),
                    thinking_mode,
                )
            )
        raise ValueError("Kimi K3 structural tags require at least one tool")

    call_tags = [_tool_call_tag(tool) for tool in selected_tools]
    tools_tag = _tool_calls_tag(call_tags, parallel_tool_calls)
    if at_least_one:
        # Inside an already-open response channel the model must close it before
        # the tools section, and the close comes first: left free, the model
        # answers in that channel and never reaches the tools section, and since
        # the grammar still requires one it cannot stop either -- generation runs
        # to max_tokens with no tool call at all. With the channel not yet open
        # (reasoning on, so the model closes think first) a complete response
        # block before the call is legitimate and stays allowed.
        suffix: Format = SequenceFormat(
            elements=[
                (
                    ConstStringFormat(value=RESPONSE_CLOSE)
                    if response_channel_open
                    # Only a response may precede the tools section, so a model
                    # that decides no tool is needed cannot close the message or
                    # end the turn without making the call.
                    else OptionalFormat(content=_RESPONSE)
                ),
                tools_tag,
                _OPTIONAL_MESSAGE_CLOSE,
            ]
        )
    else:
        suffix = _auto_suffix(tools_tag, parallel_tool_calls)
    return StructuralTag(format=_with_reasoning(suffix, thinking_mode))
