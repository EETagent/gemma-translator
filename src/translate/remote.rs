use super::{SharedTranslator, TranslateError, TranslationInput, TranslationTask, Translator};
use futures_util::StreamExt;
use reqwest::header::{
    HeaderMap, HeaderName, HeaderValue, AUTHORIZATION, CONNECTION, CONTENT_LENGTH, HOST,
    RETRY_AFTER, TRANSFER_ENCODING,
};
use reqwest::{Client, StatusCode, Url};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::runtime::Runtime;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tokio::time::{sleep, timeout_at, Instant};

const DEFAULT_MODEL: &str = "gpt-4o-mini";
const MAX_ERROR_BODY_CHARS: usize = 1_000;
const MAX_RESPONSE_BODY_BYTES: usize = 1024 * 1024;
const PROMPT_TOKEN_RESERVE: u32 = 256;
const MAX_CONCURRENCY: usize = 256;
const MAX_CONTEXT_TOKENS: u32 = 1_000_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RemotePromptFormat {
    #[default]
    OpenAi,
    Vllm,
    Sglang,
}

impl RemotePromptFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
        }
    }
}

impl fmt::Display for RemotePromptFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for RemotePromptFormat {
    type Err = TranslateError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "openai" | "chat" => Ok(Self::OpenAi),
            "vllm" => Ok(Self::Vllm),
            "sglang" => Ok(Self::Sglang),
            _ => Err(TranslateError::InvalidRemoteConfig(format!(
                "unsupported prompt format {value:?}; expected openai, vllm, or sglang"
            ))),
        }
    }
}

#[derive(Clone, Default)]
pub enum RemoteAuth {
    #[default]
    None,
    Bearer(String),
    Modal {
        key: String,
        secret: String,
    },
}

impl fmt::Debug for RemoteAuth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => formatter.write_str("None"),
            Self::Bearer(_) => formatter.write_str("Bearer(<redacted>)"),
            Self::Modal { .. } => formatter.write_str("Modal(<redacted>)"),
        }
    }
}

#[derive(Clone)]
pub struct RemoteConfig {
    pub base_url: String,
    pub model: String,
    pub prompt_format: RemotePromptFormat,
    pub auth: RemoteAuth,
    pub extra_headers: Vec<(String, String)>,
    pub max_tokens: u32,
    pub context_tokens: u32,
    pub concurrency: usize,
    pub startup_timeout: Duration,
    pub request_timeout: Duration,
}

impl RemoteConfig {
    pub fn new(base_url: impl Into<String>, prompt_format: RemotePromptFormat) -> Self {
        Self {
            base_url: base_url.into(),
            model: DEFAULT_MODEL.to_string(),
            prompt_format,
            auth: RemoteAuth::None,
            extra_headers: Vec::new(),
            max_tokens: 512,
            context_tokens: 2_048,
            concurrency: 4,
            startup_timeout: Duration::from_secs(20 * 60),
            request_timeout: Duration::from_secs(10 * 60),
        }
    }
}

#[derive(Clone)]
struct RequestSettings {
    completion_url: Url,
    model: String,
    prompt_format: RemotePromptFormat,
    max_tokens: u32,
    context_tokens: u32,
    max_input_chars: usize,
    startup_timeout: Duration,
    concurrency: usize,
}

pub struct RemoteTranslator {
    settings: RequestSettings,
    client: Client,
    runtime: Runtime,
    semaphore: Arc<Semaphore>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkBoundary {
    None,
    Space,
    Newline,
}

#[derive(Clone, Debug)]
struct RemoteChunk {
    text: String,
    boundary_before: ChunkBoundary,
}

#[derive(Clone)]
struct RemoteRequest {
    task: TranslationTask,
    text: String,
    previous_context: Option<String>,
    next_context: Option<String>,
}

struct PendingRequest {
    input_index: usize,
    chunk_index: usize,
    boundary_before: ChunkBoundary,
    request: RemoteRequest,
}

#[derive(Clone)]
struct CompletedChunk {
    text: String,
    boundary_before: ChunkBoundary,
}

type RemoteJoinResult = Result<(usize, usize, ChunkBoundary, String), TranslateError>;

impl RemoteTranslator {
    pub fn new(config: RemoteConfig) -> Result<Self, TranslateError> {
        validate_config(&config)?;
        let base_url = Url::parse(config.base_url.trim()).map_err(|error| {
            TranslateError::InvalidRemoteConfig(format!("invalid endpoint URL: {error}"))
        })?;
        validate_url(&base_url, &config.auth, !config.extra_headers.is_empty())?;
        let completion_url = completion_url(&base_url)?;
        let headers = request_headers(&config)?;
        let client = Client::builder()
            .default_headers(headers)
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(60).min(config.request_timeout))
            .timeout(config.request_timeout)
            .build()?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .thread_name("gemma-api")
            .build()
            .map_err(|error| {
                TranslateError::InvalidRemoteConfig(format!(
                    "could not initialize HTTP runtime: {error}"
                ))
            })?;
        let settings = RequestSettings {
            completion_url,
            model: config.model.trim().to_string(),
            prompt_format: config.prompt_format,
            max_tokens: config.max_tokens,
            context_tokens: config.context_tokens,
            max_input_chars: estimated_max_input_chars(config.context_tokens, config.max_tokens),
            startup_timeout: config.startup_timeout,
            concurrency: config.concurrency,
        };

        Ok(Self {
            semaphore: Arc::new(Semaphore::new(config.concurrency)),
            settings,
            client,
            runtime,
        })
    }

    pub fn shared(config: RemoteConfig) -> Result<SharedTranslator, TranslateError> {
        Ok(Arc::new(Self::new(config)?))
    }
}

impl Translator for RemoteTranslator {
    fn translate(
        &self,
        task: TranslationTask,
        inputs: &[TranslationInput],
        source_locale: &str,
        target_locale: &str,
        cancel_flag: Option<&Arc<AtomicBool>>,
        on_completed: &mut dyn FnMut(usize, &str) -> bool,
    ) -> Result<Vec<String>, TranslateError> {
        if is_cancelled(cancel_flag) {
            return Err(TranslateError::Cancelled);
        }

        let mut outputs = vec![String::new(); inputs.len()];
        let mut pending = VecDeque::new();
        let mut chunk_results = (0..inputs.len())
            .map(|_| Vec::<Option<CompletedChunk>>::new())
            .collect::<Vec<_>>();
        for (index, input) in inputs.iter().enumerate() {
            if input.text.trim().is_empty() {
                outputs[index] = input.text.clone();
                if !on_completed(index, &outputs[index]) {
                    return Err(TranslateError::CompletionAborted);
                }
            } else {
                let chunks = split_remote_text(&input.text, self.settings.max_input_chars);
                chunk_results[index] = vec![None; chunks.len()];
                for (chunk_index, chunk) in chunks.into_iter().enumerate() {
                    pending.push_back(PendingRequest {
                        input_index: index,
                        chunk_index,
                        boundary_before: chunk.boundary_before,
                        request: RemoteRequest {
                            task,
                            text: chunk.text,
                            previous_context: input.previous_context.clone(),
                            next_context: input.next_context.clone(),
                        },
                    });
                }
            }
        }

        if pending.is_empty() {
            return Ok(outputs);
        }

        let client = self.client.clone();
        let settings = self.settings.clone();
        let semaphore = self.semaphore.clone();
        let source_locale = source_locale.to_string();
        let target_locale = target_locale.to_string();

        self.runtime.block_on(async {
            let mut tasks = JoinSet::new();
            while tasks.len() < settings.concurrency {
                let Some(request) = pending.pop_front() else {
                    break;
                };
                spawn_request(
                    &mut tasks,
                    client.clone(),
                    settings.clone(),
                    semaphore.clone(),
                    source_locale.clone(),
                    target_locale.clone(),
                    request,
                );
            }

            while !tasks.is_empty() {
                if is_cancelled(cancel_flag) {
                    tasks.abort_all();
                    return Err(TranslateError::Cancelled);
                }

                tokio::select! {
                    _ = sleep(Duration::from_millis(100)) => {}
                    joined = tasks.join_next() => {
                        let result = joined
                            .ok_or_else(|| TranslateError::RemoteTask("request set ended early".to_string()))?
                            .map_err(|error| TranslateError::RemoteTask(error.to_string()))??;
                        let (index, chunk_index, boundary_before, translated) = result;
                        if translated.trim().is_empty() {
                            tasks.abort_all();
                            return Err(TranslateError::EmptyModelOutput { text_index: index });
                        }
                        let chunks = chunk_results
                            .get_mut(index)
                            .ok_or(TranslateError::MissingModelOutput)?;
                        let slot = chunks
                            .get_mut(chunk_index)
                            .ok_or(TranslateError::MissingModelOutput)?;
                        *slot = Some(CompletedChunk {
                            text: translated,
                            boundary_before,
                        });
                        if chunks.iter().all(Option::is_some) {
                            outputs[index] = join_completed_chunks(chunks, &target_locale);
                            if !on_completed(index, &outputs[index]) {
                                tasks.abort_all();
                                return Err(TranslateError::CompletionAborted);
                            }
                        }

                        if let Some(request) = pending.pop_front() {
                            spawn_request(
                                &mut tasks,
                                client.clone(),
                                settings.clone(),
                                semaphore.clone(),
                                source_locale.clone(),
                                target_locale.clone(),
                                request,
                            );
                        }
                    }
                }
            }

            Ok(outputs)
        })
    }

    fn checkpoint_signature(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"remote-epub-v1\0");
        hasher.update(self.settings.completion_url.as_str().as_bytes());
        hasher.update(b"\0");
        hasher.update(self.settings.model.as_bytes());
        hasher.update(b"\0");
        hasher.update(self.settings.prompt_format.as_str().as_bytes());
        hasher.update(b"\0");
        hasher.update(self.settings.max_tokens.to_le_bytes());
        hasher.update(self.settings.context_tokens.to_le_bytes());
        format!("remote-v2|{:x}", hasher.finalize())
    }
}

fn spawn_request(
    tasks: &mut JoinSet<RemoteJoinResult>,
    client: Client,
    settings: RequestSettings,
    semaphore: Arc<Semaphore>,
    source_locale: String,
    target_locale: String,
    pending: PendingRequest,
) {
    tasks.spawn(async move {
        let permit = semaphore
            .acquire_owned()
            .await
            .map_err(|_| TranslateError::RemoteTask("request semaphore was closed".to_string()))?;
        let result = request_translation(
            &client,
            &settings,
            &source_locale,
            &target_locale,
            &pending.request,
            pending.input_index,
        )
        .await;
        drop(permit);
        result.map(|translation| {
            (
                pending.input_index,
                pending.chunk_index,
                pending.boundary_before,
                translation,
            )
        })
    });
}

async fn request_translation(
    client: &Client,
    settings: &RequestSettings,
    source_locale: &str,
    target_locale: &str,
    request: &RemoteRequest,
    input_index: usize,
) -> Result<String, TranslateError> {
    let payload = translation_payload(settings, source_locale, target_locale, request);
    let deadline = Instant::now()
        .checked_add(settings.startup_timeout)
        .ok_or_else(|| {
            TranslateError::InvalidRemoteConfig("startup timeout is too large".to_string())
        })?;
    let mut delay = Duration::from_secs(1);

    loop {
        if Instant::now() >= deadline {
            return Err(TranslateError::RemoteTimeout);
        }
        let response = timeout_at(
            deadline,
            client
                .post(settings.completion_url.clone())
                .json(&payload)
                .send(),
        )
        .await
        .map_err(|_| TranslateError::RemoteTimeout)?;

        match response {
            Ok(response) if response.status().is_success() => {
                let body = match timeout_at(deadline, read_response_body(response)).await {
                    Ok(Ok(body)) => body,
                    Ok(Err(TranslateError::Http(error))) if is_transient_request_error(&error) => {
                        sleep_before_retry(deadline, delay).await?;
                        delay = (delay * 2).min(Duration::from_secs(10));
                        continue;
                    }
                    Ok(Err(error)) => return Err(error),
                    Err(_) => return Err(TranslateError::RemoteTimeout),
                };
                let completion = extract_completion_content(&body)?;
                if completion.finish_reason.as_deref() == Some("length") {
                    return Err(TranslateError::OutputTokenLimit {
                        text_index: input_index,
                    });
                }
                return Ok(completion.content);
            }
            Ok(response) => {
                let status = response.status();
                let retry_delay = retry_after(&response).unwrap_or(delay);
                let body = match timeout_at(deadline, read_response_body(response)).await {
                    Ok(Ok(body)) => body,
                    Ok(Err(error)) if is_transient_status(status) => {
                        let _ = error;
                        String::new()
                    }
                    Ok(Err(error)) => return Err(error),
                    Err(_) => return Err(TranslateError::RemoteTimeout),
                };
                if is_transient_status(status) {
                    sleep_before_retry(deadline, retry_delay).await?;
                    delay = (delay * 2).min(Duration::from_secs(10));
                    continue;
                }
                return Err(TranslateError::HttpStatus {
                    status: status.as_u16(),
                    body: truncate(&body),
                });
            }
            Err(error) if is_transient_request_error(&error) => {
                sleep_before_retry(deadline, delay).await?;
                delay = (delay * 2).min(Duration::from_secs(10));
            }
            Err(error) => return Err(error.into()),
        }
    }
}

fn translation_payload(
    settings: &RequestSettings,
    source_locale: &str,
    target_locale: &str,
    request: &RemoteRequest,
) -> Value {
    let messages = match settings.prompt_format {
        RemotePromptFormat::OpenAi => openai_messages(source_locale, target_locale, request),
        RemotePromptFormat::Vllm => json!([{
            "role": "user",
            "content": format!(
                "<<<source>>>{source_locale}<<<target>>>{target_locale}<<<text>>>{}",
                request.text
            ),
        }]),
        RemotePromptFormat::Sglang => json!([{
            "role": "user",
            "content": [{
                "type": "text",
                "source_lang_code": source_locale,
                "target_lang_code": target_locale,
                "text": request.text,
            }],
        }]),
    };

    json!({
        "model": settings.model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": settings.max_tokens,
        "stream": false,
    })
}

fn openai_messages(source_locale: &str, target_locale: &str, request: &RemoteRequest) -> Value {
    let system = match request.task {
        TranslationTask::Epub => format!(
            "You are a professional translator from {source_locale} to {target_locale}. Return only the translated text. Preserve meaning, tone, paragraphs, and inline markup. Do not explain the translation."
        ),
        TranslationTask::Subtitle => format!(
            "You are a professional subtitle translator from {source_locale} to {target_locale}. Translate only the current cue. Preserve concise subtitle style, speaker markers, line breaks when natural, and inline markup. Use context only for disambiguation. Return only the translated current cue."
        ),
    };
    let user = match request.task {
        TranslationTask::Epub => request.text.clone(),
        TranslationTask::Subtitle => format!(
            "Previous context:\n{}\n\nCurrent cue:\n{}\n\nNext context:\n{}",
            request.previous_context.as_deref().unwrap_or(""),
            request.text,
            request.next_context.as_deref().unwrap_or("")
        ),
    };
    json!([
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ])
}

struct CompletionContent {
    content: String,
    finish_reason: Option<String>,
}

fn extract_completion_content(body: &str) -> Result<CompletionContent, TranslateError> {
    let body: Value = serde_json::from_str(body).map_err(|error| {
        TranslateError::InvalidRemoteResponse(format!("response is not valid JSON: {error}"))
    })?;
    if let Some(error) = body.get("error") {
        return Err(TranslateError::InvalidRemoteResponse(format!(
            "server returned an error: {}",
            truncate(&error.to_string())
        )));
    }
    let choice = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| TranslateError::InvalidRemoteResponse("missing choices[0]".to_string()))?;
    let content = choice
        .get("message")
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str)
        .map(|content| content.trim().to_string())
        .ok_or_else(|| {
            TranslateError::InvalidRemoteResponse(
                "missing string choices[0].message.content".to_string(),
            )
        })?;
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(str::to_string);
    Ok(CompletionContent {
        content,
        finish_reason,
    })
}

async fn read_response_body(response: reqwest::Response) -> Result<String, TranslateError> {
    if response
        .content_length()
        .is_some_and(|length| length > MAX_RESPONSE_BODY_BYTES as u64)
    {
        return Err(TranslateError::ResponseTooLarge {
            limit: MAX_RESPONSE_BODY_BYTES,
        });
    }
    let mut bytes = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if bytes.len().saturating_add(chunk.len()) > MAX_RESPONSE_BODY_BYTES {
            return Err(TranslateError::ResponseTooLarge {
                limit: MAX_RESPONSE_BODY_BYTES,
            });
        }
        bytes.extend_from_slice(&chunk);
    }
    String::from_utf8(bytes).map_err(|error| {
        TranslateError::InvalidRemoteResponse(format!("response is not UTF-8: {error}"))
    })
}

async fn sleep_before_retry(deadline: Instant, delay: Duration) -> Result<(), TranslateError> {
    let remaining = deadline
        .checked_duration_since(Instant::now())
        .ok_or(TranslateError::RemoteTimeout)?;
    sleep(delay.min(remaining)).await;
    if Instant::now() >= deadline {
        Err(TranslateError::RemoteTimeout)
    } else {
        Ok(())
    }
}

fn is_transient_request_error(error: &reqwest::Error) -> bool {
    error.is_connect() || error.is_timeout() || error.is_request() || error.is_body()
}

fn validate_config(config: &RemoteConfig) -> Result<(), TranslateError> {
    if config.base_url.trim().is_empty() {
        return Err(TranslateError::InvalidRemoteConfig(
            "endpoint URL must not be empty".to_string(),
        ));
    }
    if config.model.trim().is_empty() {
        return Err(TranslateError::InvalidRemoteConfig(
            "model name must not be empty".to_string(),
        ));
    }
    if config.max_tokens == 0 {
        return Err(TranslateError::InvalidRemoteConfig(
            "max tokens must be greater than zero".to_string(),
        ));
    }
    if config.context_tokens > MAX_CONTEXT_TOKENS {
        return Err(TranslateError::InvalidRemoteConfig(format!(
            "context size must not exceed {MAX_CONTEXT_TOKENS} tokens"
        )));
    }
    let minimum_context = config
        .max_tokens
        .checked_add(PROMPT_TOKEN_RESERVE + 64)
        .ok_or_else(|| {
            TranslateError::InvalidRemoteConfig("maximum tokens is too large".to_string())
        })?;
    if config.context_tokens < minimum_context {
        return Err(TranslateError::InvalidRemoteConfig(format!(
            "context size must be at least {minimum_context} tokens for this output limit"
        )));
    }
    if config.concurrency == 0 || config.concurrency > MAX_CONCURRENCY {
        return Err(TranslateError::InvalidRemoteConfig(format!(
            "concurrency must be between 1 and {MAX_CONCURRENCY}"
        )));
    }
    if config.startup_timeout.is_zero() || config.request_timeout.is_zero() {
        return Err(TranslateError::InvalidRemoteConfig(
            "timeouts must be greater than zero".to_string(),
        ));
    }
    if let RemoteAuth::Modal { key, secret } = &config.auth {
        if !key.starts_with("wk-") || !secret.starts_with("ws-") {
            return Err(TranslateError::InvalidRemoteConfig(
                "Modal Proxy Tokens must use wk- and ws- prefixes".to_string(),
            ));
        }
    }
    if let RemoteAuth::Bearer(token) = &config.auth {
        if token.trim().is_empty() {
            return Err(TranslateError::InvalidRemoteConfig(
                "bearer token must not be empty".to_string(),
            ));
        }
    }
    Ok(())
}

fn estimated_max_input_chars(context_tokens: u32, max_tokens: u32) -> usize {
    context_tokens
        .saturating_sub(max_tokens)
        .saturating_sub(PROMPT_TOKEN_RESERVE)
        .saturating_mul(4)
        .saturating_div(5)
        .max(64) as usize
}

fn validate_url(
    url: &Url,
    auth: &RemoteAuth,
    has_extra_headers: bool,
) -> Result<(), TranslateError> {
    if !url.username().is_empty() || url.password().is_some() {
        return Err(TranslateError::InvalidRemoteConfig(
            "endpoint URL must not contain user information".to_string(),
        ));
    }
    if !matches!(url.scheme(), "http" | "https") {
        return Err(TranslateError::InvalidRemoteConfig(
            "endpoint URL must use HTTP or HTTPS".to_string(),
        ));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(TranslateError::InvalidRemoteConfig(
            "endpoint URL must not contain a query or fragment".to_string(),
        ));
    }
    let host = url.host_str().unwrap_or_default().to_ascii_lowercase();
    let localhost = matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1");
    let has_credentials = !matches!(auth, RemoteAuth::None) || has_extra_headers;
    if has_credentials && url.scheme() != "https" && !localhost {
        return Err(TranslateError::InvalidRemoteConfig(
            "credentialed endpoints must use HTTPS".to_string(),
        ));
    }
    if matches!(auth, RemoteAuth::Modal { .. })
        && !(host.ends_with(".modal.direct") || host.ends_with(".modal.run"))
    {
        return Err(TranslateError::InvalidRemoteConfig(
            "refusing to send Modal credentials to a non-Modal host".to_string(),
        ));
    }
    Ok(())
}

fn completion_url(base_url: &Url) -> Result<Url, TranslateError> {
    let mut value = base_url.as_str().trim_end_matches('/').to_string();
    if value.ends_with("/v1/chat/completions") {
        return Url::parse(&value).map_err(|error| {
            TranslateError::InvalidRemoteConfig(format!("invalid completion URL: {error}"))
        });
    }
    if value.ends_with("/v1") {
        value.push_str("/chat/completions");
    } else {
        value.push_str("/v1/chat/completions");
    }
    Url::parse(&value).map_err(|error| {
        TranslateError::InvalidRemoteConfig(format!("invalid completion URL: {error}"))
    })
}

fn request_headers(config: &RemoteConfig) -> Result<HeaderMap, TranslateError> {
    let mut headers = HeaderMap::new();
    match &config.auth {
        RemoteAuth::None => {}
        RemoteAuth::Bearer(token) => {
            let mut value =
                HeaderValue::from_str(&format!("Bearer {}", token.trim())).map_err(|error| {
                    TranslateError::InvalidRemoteConfig(format!("invalid bearer token: {error}"))
                })?;
            value.set_sensitive(true);
            headers.insert(AUTHORIZATION, value);
        }
        RemoteAuth::Modal { key, secret } => {
            insert_sensitive_header(&mut headers, "modal-key", key)?;
            insert_sensitive_header(&mut headers, "modal-secret", secret)?;
        }
    }

    for (name, value) in &config.extra_headers {
        let name = HeaderName::from_str(name.trim()).map_err(|error| {
            TranslateError::InvalidRemoteConfig(format!("invalid header name {name:?}: {error}"))
        })?;
        if [HOST, CONTENT_LENGTH, TRANSFER_ENCODING, CONNECTION].contains(&name) {
            return Err(TranslateError::InvalidRemoteConfig(format!(
                "header {name} cannot be overridden"
            )));
        }
        let mut value = HeaderValue::from_str(value).map_err(|error| {
            TranslateError::InvalidRemoteConfig(format!("invalid value for header {name}: {error}"))
        })?;
        value.set_sensitive(true);
        headers.insert(name, value);
    }
    Ok(headers)
}

fn insert_sensitive_header(
    headers: &mut HeaderMap,
    name: &'static str,
    value: &str,
) -> Result<(), TranslateError> {
    let mut value = HeaderValue::from_str(value.trim()).map_err(|error| {
        TranslateError::InvalidRemoteConfig(format!("invalid {name} header: {error}"))
    })?;
    value.set_sensitive(true);
    headers.insert(HeaderName::from_static(name), value);
    Ok(())
}

fn is_transient_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::TOO_MANY_REQUESTS
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}

fn retry_after(response: &reqwest::Response) -> Option<Duration> {
    response
        .headers()
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_secs)
}

fn is_cancelled(cancel_flag: Option<&Arc<AtomicBool>>) -> bool {
    cancel_flag.is_some_and(|flag| !flag.load(Ordering::Relaxed))
}

fn split_remote_text(text: &str, max_chars: usize) -> Vec<RemoteChunk> {
    let chars = text.chars().collect::<Vec<_>>();
    if chars.len() <= max_chars {
        return vec![RemoteChunk {
            text: text.to_string(),
            boundary_before: ChunkBoundary::None,
        }];
    }

    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut boundary_before = ChunkBoundary::None;
    while start < chars.len() {
        let hard_end = (start + max_chars).min(chars.len());
        let mut end = hard_end;
        if hard_end < chars.len() {
            let soft_start = start + max_chars / 2;
            if let Some(position) = (soft_start..hard_end)
                .rev()
                .find(|&position| matches!(chars[position], '.' | '!' | '?' | '\n'))
            {
                end = position + 1;
            } else if let Some(position) = (soft_start..hard_end)
                .rev()
                .find(|&position| chars[position].is_whitespace())
            {
                end = position;
            }
        }

        let chunk = chars[start..end]
            .iter()
            .collect::<String>()
            .trim()
            .to_string();
        if !chunk.is_empty() {
            chunks.push(RemoteChunk {
                text: chunk,
                boundary_before,
            });
        }
        start = end;
        let mut skipped_whitespace = false;
        let mut skipped_newline = false;
        while start < chars.len() && chars[start].is_whitespace() {
            skipped_whitespace = true;
            skipped_newline |= chars[start] == '\n' || chars[start] == '\r';
            start += 1;
        }
        boundary_before = if skipped_newline {
            ChunkBoundary::Newline
        } else if skipped_whitespace {
            ChunkBoundary::Space
        } else {
            ChunkBoundary::None
        };
    }
    chunks
}

fn join_completed_chunks(chunks: &[Option<CompletedChunk>], target_locale: &str) -> String {
    let base_language = target_locale
        .split(['-', '_'])
        .next()
        .unwrap_or(target_locale)
        .to_ascii_lowercase();
    let omit_spaces = matches!(base_language.as_str(), "ja" | "zh");
    let mut output = String::new();
    for chunk in chunks.iter().flatten() {
        if !output.is_empty() {
            match chunk.boundary_before {
                ChunkBoundary::None => {}
                ChunkBoundary::Space if !omit_spaces => output.push(' '),
                ChunkBoundary::Space => {}
                ChunkBoundary::Newline => output.push('\n'),
            }
        }
        output.push_str(&chunk.text);
    }
    output
}

fn truncate(value: &str) -> String {
    let mut output = value.chars().take(MAX_ERROR_BODY_CHARS).collect::<String>();
    if value.chars().count() > MAX_ERROR_BODY_CHARS {
        output.push_str("...");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;

    fn settings(format: RemotePromptFormat) -> RequestSettings {
        RequestSettings {
            completion_url: Url::parse("https://example.com/v1/chat/completions").unwrap(),
            model: DEFAULT_MODEL.to_string(),
            prompt_format: format,
            max_tokens: 256,
            context_tokens: 2_048,
            max_input_chars: 1_200,
            startup_timeout: Duration::from_secs(1),
            concurrency: 4,
        }
    }

    fn request(task: TranslationTask, text: &str) -> RemoteRequest {
        RemoteRequest {
            task,
            text: text.to_string(),
            previous_context: None,
            next_context: None,
        }
    }

    fn spawn_test_server(delay: Duration) -> (String, mpsc::Receiver<String>) {
        spawn_test_server_with_response(
            delay,
            r#"{"choices":[{"message":{"content":"Přeloženo"},"finish_reason":"stop"}]}"#
                .to_string(),
        )
    }

    fn spawn_test_server_with_response(
        delay: Duration,
        response_body: String,
    ) -> (String, mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buffer = [0u8; 4096];
            let mut expected_len = None;
            loop {
                let read = stream.read(&mut buffer).unwrap();
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..read]);
                if expected_len.is_none() {
                    if let Some(header_end) =
                        request.windows(4).position(|part| part == b"\r\n\r\n")
                    {
                        let headers = String::from_utf8_lossy(&request[..header_end]);
                        let content_len = headers
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        expected_len = Some(header_end + 4 + content_len);
                    }
                }
                if expected_len.is_some_and(|length| request.len() >= length) {
                    break;
                }
            }
            let header_end = request
                .windows(4)
                .position(|part| part == b"\r\n\r\n")
                .unwrap();
            let body = String::from_utf8(request[header_end + 4..].to_vec()).unwrap();
            let _ = sender.send(body);
            thread::sleep(delay);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            let _ = stream.write_all(response.as_bytes());
        });
        (format!("http://{address}"), receiver)
    }

    #[test]
    fn vllm_payload_uses_delimiter_content() {
        let payload = translation_payload(
            &settings(RemotePromptFormat::Vllm),
            "cs",
            "de-DE",
            &request(TranslationTask::Epub, "Text"),
        );
        assert_eq!(
            payload["messages"][0]["content"],
            "<<<source>>>cs<<<target>>>de-DE<<<text>>>Text"
        );
        assert_eq!(payload["temperature"], 0);
        assert_eq!(payload["stream"], false);
    }

    #[test]
    fn sglang_payload_uses_structured_content() {
        let payload = translation_payload(
            &settings(RemotePromptFormat::Sglang),
            "en-US",
            "cs",
            &request(TranslationTask::Epub, "Hello"),
        );
        assert_eq!(payload["messages"][0]["content"][0]["type"], "text");
        assert_eq!(
            payload["messages"][0]["content"][0]["source_lang_code"],
            "en-US"
        );
        assert_eq!(payload["messages"][0]["content"][0]["text"], "Hello");
    }

    #[test]
    fn completion_url_accepts_base_v1_and_full_urls() {
        for (input, expected) in [
            (
                "https://example.com",
                "https://example.com/v1/chat/completions",
            ),
            (
                "https://example.com/v1",
                "https://example.com/v1/chat/completions",
            ),
            (
                "https://example.com/v1/chat/completions",
                "https://example.com/v1/chat/completions",
            ),
        ] {
            assert_eq!(
                completion_url(&Url::parse(input).unwrap())
                    .unwrap()
                    .as_str(),
                expected
            );
        }
    }

    #[test]
    fn response_parser_requires_chat_completion_content() {
        let completion = extract_completion_content(
            r#"{"choices":[{"message":{"content":" Ahoj "},"finish_reason":"stop"}]}"#,
        )
        .unwrap();
        assert_eq!(completion.content, "Ahoj");
        assert_eq!(completion.finish_reason.as_deref(), Some("stop"));
        assert!(extract_completion_content(r#"{"choices":[]}"#).is_err());
    }

    #[test]
    fn long_remote_text_splits_on_readable_boundaries() {
        let text = format!("{} End. {}", "a".repeat(700), "b".repeat(700));
        let chunks = split_remote_text(&text, 800);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].text.ends_with("End."));
        assert_eq!(chunks[1].boundary_before, ChunkBoundary::Space);
        assert!(chunks.iter().all(|chunk| chunk.text.chars().count() <= 800));
    }

    #[test]
    fn openai_subtitle_payload_includes_context_and_translation_rules() {
        let mut request = request(TranslationTask::Subtitle, "Current cue");
        request.previous_context = Some("Before".to_string());
        request.next_context = Some("After".to_string());
        let payload = translation_payload(
            &settings(RemotePromptFormat::OpenAi),
            "en-US",
            "cs",
            &request,
        );
        assert!(payload["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("Translate only the current cue"));
        let user = payload["messages"][1]["content"].as_str().unwrap();
        assert!(user.contains("Before"));
        assert!(user.contains("Current cue"));
        assert!(user.contains("After"));
    }

    #[test]
    fn chunk_join_preserves_newlines_and_omits_japanese_spaces() {
        let chunks = vec![
            Some(CompletedChunk {
                text: "最初。".to_string(),
                boundary_before: ChunkBoundary::None,
            }),
            Some(CompletedChunk {
                text: "次。".to_string(),
                boundary_before: ChunkBoundary::Space,
            }),
            Some(CompletedChunk {
                text: "最後。".to_string(),
                boundary_before: ChunkBoundary::Newline,
            }),
        ];
        assert_eq!(join_completed_chunks(&chunks, "ja"), "最初。次。\n最後。");
    }

    #[test]
    fn context_window_controls_the_remote_chunk_budget() {
        assert_eq!(estimated_max_input_chars(2_048, 512), 1_024);
        assert_eq!(estimated_max_input_chars(8_192, 512), 5_939);
        let mut config = RemoteConfig::new("https://example.com", RemotePromptFormat::OpenAi);
        config.context_tokens = 512;
        assert!(validate_config(&config).is_err());
    }

    #[test]
    fn modal_credentials_are_restricted_to_modal_hosts() {
        let auth = RemoteAuth::Modal {
            key: "wk-test".to_string(),
            secret: "ws-test".to_string(),
        };
        assert!(validate_url(&Url::parse("https://example.com").unwrap(), &auth, false).is_err());
        assert!(validate_url(
            &Url::parse("https://translator.modal.direct").unwrap(),
            &auth,
            false
        )
        .is_ok());
    }

    #[test]
    fn remote_subtitle_request_excludes_surrounding_context() {
        let (url, request_body) = spawn_test_server(Duration::ZERO);
        let translator =
            RemoteTranslator::new(RemoteConfig::new(url, RemotePromptFormat::Vllm)).unwrap();
        let inputs = [TranslationInput::subtitle(
            "Current cue",
            Some("Previous cue".to_string()),
            Some("Next cue".to_string()),
        )];
        let mut completed = Vec::new();
        let mut on_completed = |index: usize, text: &str| {
            completed.push((index, text.to_string()));
            true
        };
        let output = translator
            .translate(
                TranslationTask::Subtitle,
                &inputs,
                "en-US",
                "cs",
                None,
                &mut on_completed,
            )
            .unwrap();

        let body: Value = serde_json::from_str(&request_body.recv().unwrap()).unwrap();
        let content = body["messages"][0]["content"].as_str().unwrap();
        assert!(content.ends_with("<<<text>>>Current cue"));
        assert!(!content.contains("Previous cue"));
        assert!(!content.contains("Next cue"));
        assert_eq!(output, ["Přeloženo"]);
        assert_eq!(completed, [(0, "Přeloženo".to_string())]);
    }

    #[test]
    fn cancellation_aborts_an_in_flight_request() {
        let (url, _request_body) = spawn_test_server(Duration::from_secs(2));
        let mut config = RemoteConfig::new(url, RemotePromptFormat::Vllm);
        config.request_timeout = Duration::from_secs(5);
        let translator = RemoteTranslator::new(config).unwrap();
        let continue_flag = Arc::new(AtomicBool::new(true));
        let flag = continue_flag.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            flag.store(false, Ordering::SeqCst);
        });
        let started = std::time::Instant::now();
        let mut on_completed = |_: usize, _: &str| true;
        let result = translator.translate(
            TranslationTask::Epub,
            &[TranslationInput::text("Hello")],
            "en-US",
            "cs",
            Some(&continue_flag),
            &mut on_completed,
        );
        assert!(matches!(result, Err(TranslateError::Cancelled)));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn token_limited_response_is_not_reported_as_completed() {
        let response =
            r#"{"choices":[{"message":{"content":"Partial"},"finish_reason":"length"}]}"#;
        let (url, _request_body) =
            spawn_test_server_with_response(Duration::ZERO, response.to_string());
        let translator =
            RemoteTranslator::new(RemoteConfig::new(url, RemotePromptFormat::OpenAi)).unwrap();
        let mut callback_called = false;
        let mut on_completed = |_: usize, _: &str| {
            callback_called = true;
            true
        };
        let result = translator.translate(
            TranslationTask::Epub,
            &[TranslationInput::text("Hello")],
            "en-US",
            "cs",
            None,
            &mut on_completed,
        );
        assert!(matches!(
            result,
            Err(TranslateError::OutputTokenLimit { text_index: 0 })
        ));
        assert!(!callback_called);
    }
}
