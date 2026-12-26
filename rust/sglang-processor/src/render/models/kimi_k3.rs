//! Kimi K3 prompts as SGLang's `serving_chat.py` builds them, on Dynamo's K3 formatter.

use std::collections::HashMap;

use dynamo_renderer::kimi_k3::KimiK3Formatter;
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter, RenderedPrompt, RenderedSegment};
use serde_json::{Map, Value, json};

use super::pydantic_dump::{
    continues_final_message, engine_message, pydantic_bool, tool_arguments,
};
use super::schema_types::normalize_json_schema_types;
use crate::render::reasoning::{requested_effort, requested_thinking};
use crate::render::{ChatFormatter, RenderError};

const IMAGE_PLACEHOLDER: &str = "<|kimi_image_placeholder|>";
const THINKING_EFFORTS: [&str; 3] = ["low", "high", "max"];
const TOKENIZER_ARGS: [&str; 8] = [
    "conversation",
    "messages",
    "tools",
    "add_generation_prompt",
    "padding",
    "truncation",
    "max_length",
    "return_tensors",
];

/// Whether a K3 chat request asks to continue the last assistant message.
pub(crate) fn kimi_k3_continues_final_message(request: &Value) -> Result<bool, String> {
    let continuing = continues_final_message(request)?;
    let Some(last) = request["messages"]
        .as_array()
        .and_then(|messages| messages.last())
    else {
        return Ok(false);
    };
    if !last["role"]
        .as_str()
        .is_some_and(|role| role.eq_ignore_ascii_case("assistant"))
    {
        return Ok(false);
    }
    let partial = last
        .get("partial")
        .filter(|value| !value.is_null())
        .map(pydantic_bool)
        .transpose()?;
    Ok(continuing || partial == Some(true))
}

impl ChatFormatter {
    /// A typed template fallback cannot reproduce a raw K3 continuation.
    pub fn continues_kimi_k3_message(&self, request: &Value) -> Result<bool, String> {
        Ok(matches!(self, Self::KimiK3) && kimi_k3_continues_final_message(request)?)
    }

    /// The channel a K3 continuation left open. Fresh turns carry a pending
    /// generation stub. Literal prefix text cannot introduce channel markers.
    pub fn kimi_k3_continuation_reasoning(&self, prompt: &RenderedPrompt) -> Option<bool> {
        if !matches!(self, Self::KimiK3) || prompt.pending_segments() != 0 {
            return None;
        }
        match prompt.segments()?.windows(3).rev().find_map(channel_opener) {
            Some("think") => Some(true),
            Some("response") => Some(false),
            _ => None,
        }
    }
}

fn channel_opener(tag: &[RenderedSegment]) -> Option<&str> {
    (tag[0].allow_special
        && tag[0].text == "<|open|>"
        && !tag[1].allow_special
        && tag[2].allow_special
        && tag[2].text == "<|sep|>")
        .then_some(tag[1].text.as_str())
}

/// Render the whole prompt as XTML segments, including any assistant continuation.
pub(crate) fn render(
    mut request: Value,
    defaults: &HashMap<String, Value>,
) -> Result<(RenderedPrompt, String), RenderError> {
    let continuing = kimi_k3_continues_final_message(&request)?;
    let Some(Value::Array(mut messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    let partial = if continuing {
        messages.pop().map(prepare_partial).transpose()?
    } else {
        None
    };
    let mut messages = messages
        .into_iter()
        .map(|message| prepare_message(engine_message(message)))
        .collect::<Result<Vec<_>, _>>()?;
    let request = &request;

    // The template kwargs: the request's, with `reasoning_effort` moved to the
    // request effort, then what `reasoning` implies and the server's defaults.
    let mut kwargs = request["chat_template_kwargs"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let kwargs_effort = kwargs.remove("reasoning_effort").filter(|e| !e.is_null());
    if let Some(thinking) = requested_thinking(request) {
        kwargs.entry("thinking").or_insert(thinking.into());
    }
    for (key, value) in defaults {
        kwargs.entry(key).or_insert_with(|| value.clone());
    }
    // Kimi's `apply_chat_template` and `build_chat_segments` take these as their
    // own arguments: SGLang truncates or pads the ids, or fails on a duplicate argument.
    if TOKENIZER_ARGS.iter().any(|arg| kwargs.contains_key(*arg)) {
        return Err(RenderError::Declined(
            "Kimi K3 tokenizer arguments in chat_template_kwargs".into(),
        ));
    }
    let thinking = kwargs
        .get("thinking")
        .is_none_or(|thinking| minijinja::Value::from_serialize(thinking).is_true());
    let supported = |effort: &Value| {
        effort
            .as_str()
            .is_some_and(|effort| THINKING_EFFORTS.contains(&effort))
    };
    let effort = kwargs_effort
        .as_ref()
        .or_else(|| requested_effort(request))
        .or_else(|| defaults.get("reasoning_effort").filter(|e| !e.is_null()));
    // The tokenizer's default is `max`.
    let thinking_effort = match kwargs.get("thinking_effort") {
        Some(thinking_effort) => thinking_effort.clone(),
        None if continuing && thinking => match effort.and_then(Value::as_str) {
            // K3.1 has a native medium tier, while K3 maps medium to high.
            // Both share the same Rust formatter.
            Some("medium") => {
                return Err(RenderError::Declined(
                    "model-dependent K3 medium effort".into(),
                ));
            }
            Some("low" | "minimal") => "low".into(),
            Some("high") => "high".into(),
            Some("max" | "xhigh" | "ultra" | "none") | None => "max".into(),
            Some(other) => return Err(format!("unsupported thinking effort {other}").into()),
        },
        None => effort
            .filter(|effort| supported(effort))
            .cloned()
            .unwrap_or_else(|| "max".into()),
    };
    // `build_chat_segments` rejects other efforts; Dynamo cannot leave out a null one.
    if thinking && !supported(&thinking_effort) {
        return Err(format!("unsupported thinking_effort {thinking_effort}").into());
    }
    let tools = match request["tools"].as_array() {
        Some(tools) if !tools.is_empty() => {
            Some(tools.iter().map(tool_dump).collect::<Result<Value, _>>()?)
        }
        _ => None,
    };
    // `_effective_tools`: the request's and system turns' declarations.
    let has_tools = tools.is_some() || messages.iter().any(|m| m.get("tools").is_some());
    // `_validate_request` rejects a required choice without tools.
    if !has_tools
        && request["tool_choice"]
            .as_str()
            .is_some_and(|choice| choice.eq_ignore_ascii_case("required"))
    {
        return Err("tool_choice required needs tools".into());
    }
    // The encoder renders tool_choice="none" with or without tools, so a
    // client's explicit "none" reaches it either way. The "none" SGLang fills
    // in for a request without tools is never in the body, so it does not.
    let choice = &request["tool_choice"];
    let allowed = &choice["allowed_tools"];
    let prompt_choice = match choice.as_str() {
        Some("none") => Some("none"),
        Some("required") if has_tools => Some("required"),
        _ if allowed["tools"].as_array().is_some_and(Vec::is_empty) => Some("none"),
        _ if allowed["mode"] == "required" => Some("required"),
        _ => None,
    };
    if let Some(prompt_choice) = prompt_choice {
        kwargs
            .entry("tool_choice")
            .or_insert_with(|| prompt_choice.into());
    }
    let request_format = response_format_dump(&request["response_format"]);
    // `_validate_request` rejects a `json_schema` format without a schema.
    if request_format
        .as_ref()
        .is_some_and(|f| f["type"] == "json_schema" && f["json_schema"]["schema"].is_null())
    {
        return Err("json_schema response format requires a schema".into());
    }
    // The encoder also takes a bare type name.
    let mut response_format = match kwargs.get("response_format") {
        Some(Value::String(kind)) => Some(json!({ "type": kind })),
        Some(format) => Some(format.clone()),
        None => request_format,
    };
    if let (Some(format), Some(schema)) = (
        response_format.as_mut().and_then(Value::as_object_mut),
        kwargs.get("response_schema"),
    ) {
        format.insert("json_schema".into(), json!({ "schema": schema }));
    }

    // A forced tool call uses its own constraint. Otherwise a strict answer
    // schema must start with an empty response, even on a continued turn.
    if partial.as_ref().is_some_and(has_answer)
        && request["response_format"]["type"] == "json_schema"
        && request["response_format"]["json_schema"]["strict"] != false
        && choice != "required"
        && !choice["function"]["name"].is_string()
    {
        return Err(
            "To enforce a strict json_schema response format with Kimi K3, \
                    remove the assistant answer prefix. To keep the prefix with \
                    prompt-only schema guidance, set response_format.json_schema.strict to false."
                .into(),
        );
    }
    messages.extend(partial);
    let encoder_input = KimiRequest {
        messages,
        tools,
        // The encoder renders only these choices; a named one stays a constraint.
        tool_choice: kwargs
            .get("tool_choice")
            .filter(|choice| matches!(choice.as_str(), Some("required" | "none")))
            .cloned(),
        response_format,
        args: HashMap::from([
            ("thinking".into(), thinking.into()),
            ("thinking_effort".into(), thinking_effort),
        ]),
    };
    if (encoder_input.messages.iter())
        .chain(&encoder_input.tools)
        .chain(&encoder_input.response_format)
        .any(prints_unlike_python)
    {
        return Err(RenderError::Declined(
            "Kimi K3 numbers serde_json prints unlike Python".into(),
        ));
    }
    // SGLang renders every declared tool, whatever the tool_choice.
    let prompt = KimiK3Formatter::new(false)
        .render_prompt(&encoder_input)
        .map_err(|error| error.to_string())?;
    let prompt = match encoder_input.messages.last() {
        Some(message) if continuing && thinking => align_partial_thinking(prompt, message)?,
        _ => prompt,
    };
    Ok((prompt, String::new()))
}

fn has_answer(message: &Value) -> bool {
    match &message["content"] {
        Value::String(content) => !content.is_empty(),
        Value::Array(parts) => parts
            .iter()
            .any(|part| part["text"].as_str().is_some_and(|text| !text.is_empty())),
        _ => false,
    }
}

fn prepare_partial(message: Value) -> Result<Value, RenderError> {
    if message["tool_calls"]
        .as_array()
        .is_some_and(|calls| !calls.is_empty())
    {
        return Err("a partial assistant message must not have tool_calls".into());
    }
    if message["content"]
        .as_array()
        .is_some_and(|parts| parts.iter().any(|part| part["type"] != "text"))
    {
        return Err(RenderError::Declined(
            "non-text partial assistant message".into(),
        ));
    }
    if !has_answer(&message)
        && ["reasoning_content", "name"]
            .iter()
            .all(|key| message[*key].as_str().is_none_or(str::is_empty))
    {
        return Err("a partial assistant message must not be empty".into());
    }
    let mut message = prepare_message(engine_message(message))?;
    message["partial"] = true.into();
    Ok(message)
}

/// Python omits an empty think channel and leaves reasoning-only partials
/// open. Dynamo already preserves whitespace in the reasoning text.
fn align_partial_thinking(
    prompt: RenderedPrompt,
    message: &Value,
) -> Result<RenderedPrompt, RenderError> {
    let reasoning = message["reasoning_content"]
        .as_str()
        .filter(|text| !text.is_empty());
    if has_answer(message) && reasoning.is_some() {
        return Ok(prompt);
    }
    let mut segments = prompt
        .segments()
        .ok_or("K3 partial prompt must be segmented")?
        .to_vec();
    // Only rewrite the final turn, even if the formatter already omitted
    // its empty think channel and an earlier turn still has one.
    let start = segments
        .iter()
        .rposition(|s| s.allow_special && s.text == "<|end_of_msg|>")
        .map_or(0, |i| i + 1);
    let opener = |name: &str| {
        segments[start..]
            .windows(3)
            .rposition(|tag| channel_opener(tag) == Some(name))
            .map(|i| start + i)
    };
    match reasoning {
        None => {
            let response =
                opener("response").ok_or("missing response opener in K3 partial prompt")?;
            if let Some(think) = opener("think").filter(|i| *i < response) {
                segments.drain(think..response);
            }
        }
        Some(text) => {
            let think = opener("think").ok_or("missing think opener in K3 partial prompt")?;
            segments.truncate(think + 3);
            segments.push(RenderedSegment::new(text, false));
        }
    }
    Ok(RenderedPrompt::segmented(segments))
}

/// `_prepare_kimi_k3_messages` on one dumped message, after
/// `normalize_assistant_tool_call_arguments(strict=False)`.
fn prepare_message(mut message: Value) -> Result<Value, RenderError> {
    if let Some(parts) = message["content"].as_array_mut() {
        // Media expands into image tokens only on the engine.
        if parts.iter().any(|part| {
            matches!(
                part["type"].as_str(),
                Some("image_url" | "video_url" | "audio_url" | "input_audio")
            )
        }) {
            return Err(RenderError::Declined("Kimi K3 media".into()));
        }
        parts.retain(|part| part["type"] == "text");
    }
    neutralize(&mut message["content"]);
    if let Some(reasoning) = message.get_mut("reasoning_content") {
        neutralize(reasoning);
    }
    for arguments in tool_arguments(&mut message) {
        if let Some(object) = arguments
            .as_str()
            .and_then(|text| serde_json::from_str::<Value>(text).ok())
            .filter(Value::is_object)
        {
            *arguments = object;
        }
        // SGLang's encoder and Dynamo parse other text differently.
        if arguments.as_str().is_some_and(|text| !text.is_empty()) {
            return Err(RenderError::Declined("non-object tool arguments".into()));
        }
        neutralize(arguments);
    }
    if message["role"] == "developer" {
        message["role"] = "system".into();
    }
    // A system turn with tools renders only its declaration; Dynamo rejects
    // tools on other turns, which SGLang ignores.
    let tools = message.as_object_mut().and_then(|m| m.remove("tools"));
    if let Some(Value::Array(tools)) = tools.filter(|_| message["role"] == "system")
        && !tools.is_empty()
    {
        message["tools"] = tools.iter().map(tool_dump).collect::<Result<_, _>>()?;
        message["content"] = "".into();
    }
    Ok(message)
}

/// `neutralize_kimi_k3_image_placeholder_value`: text cannot spell the image placeholder.
fn neutralize(value: &mut Value) {
    match value {
        Value::String(text) if text.contains(IMAGE_PLACEHOLDER) => {
            *text = text.replace(IMAGE_PLACEHOLDER, "<| kimi_image_placeholder |>");
        }
        Value::Array(items) => items.iter_mut().for_each(neutralize),
        Value::Object(fields) => fields.values_mut().for_each(neutralize),
        _ => {}
    }
}

/// Whether `value` holds a number Dynamo's serde_json prints unlike Python's
/// `json.dumps`: floats in exponent notation (`1e-06`, `1e+16`), integers
/// beyond 64 bits, and negative zero, which serde_json also reads from `-0`.
fn prints_unlike_python(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64().is_some_and(|f| {
            let positive_zero = f == 0.0 && f.is_sign_positive();
            number.is_f64() && !positive_zero && !(1e-4..1e16).contains(&f.abs())
        }),
        Value::Array(items) => items.iter().any(prints_unlike_python),
        Value::Object(fields) => fields.values().any(prints_unlike_python),
        _ => false,
    }
}

/// `Tool.model_dump(exclude_unset=True)`: the fields the client set, coerced,
/// after `_validate_request` normalizes the schema types. The encoder sorts the keys.
fn tool_dump(tool: &Value) -> Result<Value, String> {
    let f = &tool["function"];
    f["name"].as_str().ok_or("tool function requires name")?;
    let mut function: Map<String, Value> = ["name", "description", "parameters"]
        .into_iter()
        .filter_map(|key| Some((key.into(), f.get(key)?.clone())))
        .collect();
    if let Some(parameters) = function.get_mut("parameters") {
        normalize_json_schema_types(parameters);
    }
    // `Function._serialize` drops an unset `strict`, null included.
    if let Some(strict) = f.get("strict").filter(|strict| !strict.is_null()) {
        function.insert("strict".into(), pydantic_bool(strict)?.into());
    }
    // `Tool._propagate_defer_loading`; `Function` drops an unset flag.
    if let Some(defer) = [f.get("defer_loading"), tool.get("defer_loading")]
        .into_iter()
        .flatten()
        .find(|v| !v.is_null())
    {
        function.insert("defer_loading".into(), pydantic_bool(defer)?.into());
    }
    let mut dump = Map::new();
    if let Some(kind) = tool.get("type") {
        dump.insert("type".into(), kind.clone());
    }
    dump.insert("function".into(), function.into());
    // `Tool._serialize` drops an unset `defer_loading`, null included.
    if let Some(defer) = tool.get("defer_loading").filter(|v| !v.is_null()) {
        dump.insert("defer_loading".into(), pydantic_bool(defer)?.into());
    }
    Ok(dump.into())
}

/// `ResponseFormat.model_dump(exclude_unset=True)`, after `set_json_schema`
/// lifts a legacy top-level `schema` without its `strict` property.
fn response_format_dump(format: &Value) -> Option<Value> {
    let kind = format.get("type")?;
    let json_schema = match (format.get("json_schema"), format.get("schema")) {
        (Some(Value::Object(json_schema)), _) if !json_schema.is_empty() => Some(
            json_schema
                .iter()
                .filter(|(key, _)| {
                    ["name", "description", "schema", "strict"].contains(&key.as_str())
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect::<Map<_, _>>()
                .into(),
        ),
        (_, Some(Value::Object(schema))) if kind == "json_schema" && !schema.is_empty() => {
            let mut schema = schema.clone();
            if let Some(Value::Object(properties)) = schema.get_mut("properties") {
                properties.remove("strict");
            }
            Some(json!({ "schema": schema }))
        }
        _ => None,
    };
    let mut dump = json!({ "type": kind });
    if let Some(json_schema) = json_schema {
        dump["json_schema"] = json_schema;
    }
    Some(dump)
}

/// The request Dynamo's formatter sees, built the way SGLang calls its encoder.
struct KimiRequest {
    messages: Vec<Value>,
    tools: Option<Value>,
    tool_choice: Option<Value>,
    response_format: Option<Value>,
    args: HashMap<String, Value>,
}

impl OAIChatLikeRequest for KimiRequest {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from_serialize(&self.messages)
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.as_ref().map(minijinja::Value::from_serialize)
    }

    fn tool_choice(&self) -> Option<minijinja::Value> {
        self.tool_choice
            .as_ref()
            .map(minijinja::Value::from_serialize)
    }

    fn response_format(&self) -> Option<minijinja::Value> {
        self.response_format
            .as_ref()
            .map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        true
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}
