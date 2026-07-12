use crate::locale::locale_to_lang;
use llama_cpp_2::context::kv_cache::KvCacheConversionError;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::{BatchAddError, LlamaBatch};
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::{
    DecodeError, LlamaContextLoadError, LlamaCppError, LlamaModelLoadError, StringToTokenError,
    TokenToStringError,
};
use std::collections::HashMap;
use std::env;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, UNIX_EPOCH};
use thiserror::Error;

mod remote;

pub use remote::{RemoteAuth, RemoteConfig, RemotePromptFormat, RemoteTranslator};

// translategemma-4b-it-q8_0.gguf
const MODEL_FILE: &str = "translategemma-12b-it.Q4_K_M.gguf";
// n_batch is the total logical prefill batch across every sequence, not the
// context allowance of one sequence. n_ubatch remains the physical chunk size.
const MAX_OUTPUT_TOKENS: usize = 512 * 2;
const MIN_OUTPUT_TOKENS: usize = 64;
const OUTPUT_TOKENS_RATIO_NUM: usize = 135;
const OUTPUT_TOKENS_RATIO_DEN: usize = 100;
const OUTPUT_TOKENS_PADDING: usize = 8;
const OUTPUT_TOKENS_BUCKETS: [usize; 13] = [
    64, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768, 896, 1024,
];
const SHORT_OUTPUT_TOKENS: usize = 16;
const SHORT_INPUT_TOKENS: usize = 4;
const MAX_OUTPUT_CAP_EXTENSIONS: u8 = 2;
const STOP_SEQUENCE: &str = "<end_of_turn>";
const SRT_STOP_SEQUENCE: &str = "</translated>";

const PROMPT_USER_TURN_PREFIX: &str = "<bos><start_of_turn>user\n";
const TRANSLATOR_ROLE_LAYER_TEMPLATE: &str = "You are a professional {SOURCE_LANG} ({SOURCE_CODE}) to {TARGET_LANG} ({TARGET_CODE}) translator. Your goal is to accurately convey the meaning and nuances of the original {SOURCE_LANG} text while adhering to {TARGET_LANG} grammar, vocabulary, and cultural sensitivities.\n";
const EPUB_TASK_LAYER_TEMPLATE: &str = "Produce only the {TARGET_LANG} translation, without any additional explanations or commentary. Please translate the following {SOURCE_LANG} text into {TARGET_LANG}:\n\n\n";
const SRT_TASK_LAYER_TEMPLATE: &str = "Translate subtitle cues from {SOURCE_LANG} ({SOURCE_CODE}) into {TARGET_LANG} ({TARGET_CODE}). Preserve meaning, subtitle style, and line breaks when possible. Use surrounding cue context when available.\nTranslate only the text inside <current>. Use <context_prev> and <context_next> only for disambiguation.\nReturn ONLY the translated current cue wrapped as:\n<translated>...your translation...</translated>\nDo not output any text outside this wrapper.\n\n";
const PROMPT_SUFFIX: &str = "<end_of_turn>\n<start_of_turn>model\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranslationTask {
    Epub,
    Subtitle,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranslationInput {
    pub text: String,
    pub previous_context: Option<String>,
    pub next_context: Option<String>,
}

impl TranslationInput {
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            previous_context: None,
            next_context: None,
        }
    }

    pub fn subtitle(
        text: impl Into<String>,
        previous_context: Option<String>,
        next_context: Option<String>,
    ) -> Self {
        Self {
            text: text.into(),
            previous_context,
            next_context,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemoryPreset {
    Sixteen,
    TwentyFour,
    #[default]
    ThirtyTwo,
    FortyEight,
}

impl MemoryPreset {
    pub const ALL: [Self; 4] = [
        Self::Sixteen,
        Self::TwentyFour,
        Self::ThirtyTwo,
        Self::FortyEight,
    ];

    pub const fn from_ram_gb(ram_gb: u64) -> Self {
        if ram_gb >= 48 {
            Self::FortyEight
        } else if ram_gb >= 32 {
            Self::ThirtyTwo
        } else if ram_gb >= 24 {
            Self::TwentyFour
        } else {
            Self::Sixteen
        }
    }

    pub const fn ram_gb(self) -> u32 {
        match self {
            Self::Sixteen => 16,
            Self::TwentyFour => 24,
            Self::ThirtyTwo => 32,
            Self::FortyEight => 48,
        }
    }

    pub const fn context_size(self) -> u32 {
        match self {
            Self::Sixteen => 2048 * 4,
            Self::TwentyFour => 2048 * 8,
            Self::ThirtyTwo => 2048 * 16,
            Self::FortyEight => 2048 * 32,
        }
    }

    pub const fn max_seq_batch(self) -> usize {
        match self {
            Self::Sixteen => 4,
            Self::TwentyFour => 8,
            Self::ThirtyTwo => 16,
            Self::FortyEight => 32,
        }
    }

    const fn n_batch(self) -> u32 {
        match self {
            Self::Sixteen => 2048,
            Self::TwentyFour | Self::ThirtyTwo => 4096,
            Self::FortyEight => 8192,
        }
    }
}

pub struct LlamaState {
    ctx: llama_cpp_2::context::LlamaContext<'static>,
    model: Box<LlamaModel>,
    #[allow(dead_code)]
    backend: LlamaBackend,
    max_seq_batch: usize,
    stop_tokens: Vec<LlamaToken>,
    srt_stop_tokens: Vec<LlamaToken>,
    cached_prefix: Option<String>,
    cached_prefix_len: usize,
    cached_prompt_suffix_len: usize,
    cached_prompt_suffix_tokens: Vec<LlamaToken>,
}

// SAFETY: llama.cpp contexts may be moved between threads when they are not
// used concurrently. Every public entry point requires Arc<Mutex<LlamaState>>
// and holds that mutex for the complete context operation. LlamaState is not
// declared Sync, so unguarded shared access remains impossible.
unsafe impl Send for LlamaState {}

pub trait Translator: Send + Sync {
    fn translate(
        &self,
        task: TranslationTask,
        inputs: &[TranslationInput],
        source_locale: &str,
        target_locale: &str,
        cancel_flag: Option<&Arc<AtomicBool>>,
        on_completed: &mut dyn FnMut(usize, &str) -> bool,
    ) -> Result<Vec<String>, TranslateError>;

    fn checkpoint_signature(&self) -> String;
}

pub type SharedTranslator = Arc<dyn Translator>;

pub struct LocalTranslator {
    state: Arc<Mutex<LlamaState>>,
}

type TranslateResult<T> = Result<T, TranslateError>;

#[derive(Debug, Error)]
pub enum TranslateError {
    #[error(transparent)]
    LlamaBackend(#[from] LlamaCppError),
    #[error(transparent)]
    ModelLoad(#[from] LlamaModelLoadError),
    #[error(transparent)]
    ContextLoad(#[from] LlamaContextLoadError),
    #[error(transparent)]
    Decode(#[from] DecodeError),
    #[error(transparent)]
    BatchAdd(#[from] BatchAddError),
    #[error(transparent)]
    KvCache(#[from] KvCacheConversionError),
    #[error(transparent)]
    TokenToString(#[from] TokenToStringError),
    #[error(transparent)]
    Tokenize(#[from] StringToTokenError),
    #[error("unsupported locale: {0}")]
    UnsupportedLocale(String),
    #[error("llama state lock poisoned")]
    StateLockPoisoned,
    #[error("translation cancelled")]
    Cancelled,
    #[error("translation completion callback aborted inference")]
    CompletionAborted,
    #[error("model produced no translation for input {text_index}")]
    EmptyModelOutput { text_index: usize },
    #[error("model reached the output-token limit for input {text_index}")]
    OutputTokenLimit { text_index: usize },
    #[error("model did not produce every requested translation")]
    MissingModelOutput,
    #[error("invalid remote translator configuration: {0}")]
    InvalidRemoteConfig(String),
    #[error("remote translation request failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("remote translation request failed with HTTP {status}: {body}")]
    HttpStatus { status: u16, body: String },
    #[error("invalid remote translation response: {0}")]
    InvalidRemoteResponse(String),
    #[error("remote translation task failed: {0}")]
    RemoteTask(String),
    #[error("remote translation request exceeded its retry deadline")]
    RemoteTimeout,
    #[error("remote translation response exceeded {limit} bytes")]
    ResponseTooLarge { limit: usize },
}

impl LocalTranslator {
    pub fn new(memory_preset: MemoryPreset) -> Result<Self, TranslateError> {
        Ok(Self {
            state: Arc::new(Mutex::new(create_state(memory_preset)?)),
        })
    }
}

impl Translator for LocalTranslator {
    fn translate(
        &self,
        task: TranslationTask,
        inputs: &[TranslationInput],
        source_locale: &str,
        target_locale: &str,
        cancel_flag: Option<&Arc<AtomicBool>>,
        on_completed: &mut dyn FnMut(usize, &str) -> bool,
    ) -> Result<Vec<String>, TranslateError> {
        let texts = match task {
            TranslationTask::Epub => inputs
                .iter()
                .map(|input| input.text.clone())
                .collect::<Vec<_>>(),
            TranslationTask::Subtitle => inputs
                .iter()
                .map(build_local_subtitle_payload)
                .collect::<Vec<_>>(),
        };
        let prompt_prefix = match task {
            TranslationTask::Epub => build_epub_prompt_prefix(source_locale, target_locale)?,
            TranslationTask::Subtitle => build_srt_prompt_prefix(source_locale, target_locale)?,
        };

        translate_texts_with_prefix_and_cancel(
            &self.state,
            &texts,
            &prompt_prefix,
            cancel_flag,
            task == TranslationTask::Subtitle,
            on_completed,
        )
    }

    fn checkpoint_signature(&self) -> String {
        local_checkpoint_signature()
    }
}

fn build_local_subtitle_payload(input: &TranslationInput) -> String {
    if input.text.trim().is_empty() {
        return input.text.clone();
    }

    if input.previous_context.is_some() || input.next_context.is_some() {
        let previous = input.previous_context.as_deref().unwrap_or("");
        let next = input.next_context.as_deref().unwrap_or("");
        format!(
            "<context_prev>\n{previous}\n</context_prev>\n<context_next>\n{next}\n</context_next>\n<current>\n{}\n</current>",
            input.text
        )
    } else {
        format!("<current>\n{}\n</current>", input.text)
    }
}

pub fn create_state(memory_preset: MemoryPreset) -> Result<LlamaState, TranslateError> {
    init_state(memory_preset)
}

pub struct BatchLimits {
    pub max_prompt_tokens: usize,
}

struct TextChunk {
    text: String,
    tokens: Vec<LlamaToken>,
    tokens_len: usize,
}

struct PreparedPrompt {
    key: PromptKey,
    prompt_tokens: Vec<LlamaToken>,
    output_cap: usize,
    hard_output_cap: usize,
}

#[derive(Clone, Copy, Debug)]
struct PromptKey {
    parent_index: usize,
    chunk_index: usize,
    is_single_word: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FinishReason {
    EndOfGeneration,
    StopSequence,
    OutputTokenLimit,
}

struct GeneratedText {
    text: String,
    finish_reason: FinishReason,
}

struct ActiveSequence {
    key: PromptKey,
    seq_id: i32,
    position: i32,
    logits_index: i32,
    output_tokens: Vec<LlamaToken>,
    output_cap: usize,
    hard_output_cap: usize,
    cap_extensions: u8,
}

fn translate_texts_with_prefix_and_cancel(
    state: &Arc<Mutex<LlamaState>>,
    texts: &[String],
    prompt_prefix: &str,
    cancel_flag: Option<&Arc<AtomicBool>>,
    use_srt_stop_sequence: bool,
    on_completed: &mut dyn FnMut(usize, &str) -> bool,
) -> Result<Vec<String>, TranslateError> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    if cancel_flag.is_some_and(|flag| !flag.load(Ordering::Relaxed)) {
        return Err(TranslateError::Cancelled);
    }

    let mut state = state
        .lock()
        .map_err(|_| TranslateError::StateLockPoisoned)?;
    if cancel_flag.is_some_and(|flag| !flag.load(Ordering::Relaxed)) {
        return Err(TranslateError::Cancelled);
    }

    let per_seq_capacity = (state.ctx.n_ctx() as usize) / state.max_seq_batch.max(1);
    let limits = BatchLimits {
        max_prompt_tokens: per_seq_capacity.saturating_sub(MAX_OUTPUT_TOKENS),
    };
    let mut outputs = vec![String::new(); texts.len()];
    let mut prompts: Vec<PreparedPrompt> = Vec::new();
    let mut chunk_results: Vec<Vec<Option<String>>> = vec![Vec::new(); texts.len()];
    let mut completion_emitted = vec![false; texts.len()];

    ensure_suffix_cached(&mut state)?;
    ensure_prefix_cached(&mut state, prompt_prefix)?;

    let stop_tokens = if use_srt_stop_sequence {
        vec![
            (state.srt_stop_tokens.clone(), false),
            (state.stop_tokens.clone(), true),
        ]
    } else {
        vec![(state.stop_tokens.clone(), true)]
    };

    for (index, text) in texts.iter().enumerate() {
        if text.trim().is_empty() {
            outputs[index] = text.to_string();
            completion_emitted[index] = true;
            if !on_completed(index, &outputs[index]) {
                return Err(TranslateError::CompletionAborted);
            }
            continue;
        }

        let chunks = split_text_to_fit(text, &state, &limits)?;
        if chunks.is_empty() {
            return Err(TranslateError::MissingModelOutput);
        }

        chunk_results[index] = vec![None; chunks.len()];
        for (chunk_index, chunk) in chunks.into_iter().enumerate() {
            let is_short_input = is_short_input_text_with_len(chunk.tokens_len);
            let is_single_word = is_single_word_input(&chunk.text);
            let output_cap = max_output_tokens_for_prompt(chunk.tokens_len, is_short_input);
            let mut prompt_tokens = chunk.tokens;
            prompt_tokens.extend_from_slice(&state.cached_prompt_suffix_tokens);
            let occupied_tokens = state.cached_prefix_len.saturating_add(prompt_tokens.len());
            let hard_output_cap = per_seq_capacity
                .saturating_sub(occupied_tokens)
                .min(MAX_OUTPUT_TOKENS)
                .max(output_cap);
            prompts.push(PreparedPrompt {
                key: PromptKey {
                    parent_index: index,
                    chunk_index,
                    is_single_word,
                },
                prompt_tokens,
                output_cap,
                hard_output_cap,
            });
        }
    }

    if prompts.is_empty() {
        return Ok(outputs);
    }

    run_batch_inference(
        &mut state,
        &prompts,
        &stop_tokens,
        cancel_flag,
        |key, generated| {
            if generated.finish_reason == FinishReason::OutputTokenLimit {
                return Err(TranslateError::OutputTokenLimit {
                    text_index: key.parent_index,
                });
            }

            let translated = if key.is_single_word {
                filter_single_word_output(&generated.text)
            } else {
                generated.text
            };
            if translated.trim().is_empty() {
                return Err(TranslateError::EmptyModelOutput {
                    text_index: key.parent_index,
                });
            }

            let completed_text = {
                let chunks = chunk_results
                    .get_mut(key.parent_index)
                    .ok_or(TranslateError::MissingModelOutput)?;
                let slot = chunks
                    .get_mut(key.chunk_index)
                    .ok_or(TranslateError::MissingModelOutput)?;
                *slot = Some(translated);

                if chunks.iter().all(Option::is_some) {
                    Some(
                        chunks
                            .iter()
                            .map(|chunk| chunk.as_deref().unwrap_or_default())
                            .collect::<Vec<_>>()
                            .join(" "),
                    )
                } else {
                    None
                }
            };

            if let Some(completed_text) = completed_text {
                outputs[key.parent_index] = completed_text;
                completion_emitted[key.parent_index] = true;
                if !on_completed(key.parent_index, &outputs[key.parent_index]) {
                    return Err(TranslateError::CompletionAborted);
                }
            }

            Ok(())
        },
    )?;

    if completion_emitted.iter().any(|emitted| !emitted) {
        return Err(TranslateError::MissingModelOutput);
    }

    Ok(outputs)
}

fn run_batch_inference<F>(
    state: &mut LlamaState,
    prompts: &[PreparedPrompt],
    stop_tokens: &[(Vec<LlamaToken>, bool)],
    cancel_flag: Option<&Arc<AtomicBool>>,
    mut on_result: F,
) -> TranslateResult<()>
where
    F: FnMut(PromptKey, GeneratedText) -> TranslateResult<()>,
{
    let max_batch = state.ctx.n_batch() as usize;
    let max_sequences = state.max_seq_batch.saturating_sub(1);
    let prefix_len = state.cached_prefix_len;
    let perf_enabled = env::var_os("GEMMA_TRANSLATOR_PERF").is_some();
    let started_at = Instant::now();
    let mut prompt_tokens_submitted = 0usize;
    let mut generated_tokens_sampled = 0usize;
    let mut decode_calls = 0usize;
    let mut active_sequence_steps = 0usize;
    let mut peak_active_sequences = 0usize;
    clear_transient_sequences(state)?;
    let inference_result = (|| {
        if max_sequences == 0 || max_batch == 0 {
            return Err(TranslateError::MissingModelOutput);
        }

        // Prompt order no longer determines output order (PromptKey does), so
        // group similarly-sized work to reduce ragged generation tails.
        let mut pending: Vec<usize> = (0..prompts.len()).collect();
        pending.sort_by_key(|&index| {
            (
                prompts[index].output_cap,
                prompts[index].prompt_tokens.len(),
            )
        });

        let mut slots: Vec<Option<ActiveSequence>> = (0..max_sequences).map(|_| None).collect();
        // Every token in this implementation belongs to one sequence. The
        // second LlamaBatch argument is sequence IDs *per token*, not total
        // parallel sequences.
        let mut batch = LlamaBatch::new(max_batch, 1);
        let mut sampler = LlamaSampler::greedy();

        loop {
            if cancel_flag.is_some_and(|flag| !flag.load(Ordering::Relaxed)) {
                return Err(TranslateError::Cancelled);
            }

            let mut continuing_tokens: Vec<(usize, LlamaToken)> = Vec::new();
            let mut finished: Vec<(usize, FinishReason)> = Vec::new();

            // Sample one token for every active sequence from the previous
            // decode. Finished slots are made available for new prompts below.
            for (slot_index, slot) in slots.iter_mut().enumerate() {
                let Some(active) = slot.as_mut() else {
                    continue;
                };

                let token = sampler.sample(&state.ctx, active.logits_index);
                if state.model.is_eog_token(token) {
                    finished.push((slot_index, FinishReason::EndOfGeneration));
                    continue;
                }

                generated_tokens_sampled += 1;
                active.output_tokens.push(token);
                let mut finish_reason = None;
                for (suffix, truncate_output) in stop_tokens {
                    if tokens_end_with(&active.output_tokens, suffix) {
                        if *truncate_output {
                            active
                                .output_tokens
                                .truncate(active.output_tokens.len().saturating_sub(suffix.len()));
                        }
                        finish_reason = Some(FinishReason::StopSequence);
                        break;
                    }
                }

                if finish_reason.is_none() && active.output_tokens.len() >= active.output_cap {
                    if let Some(extended_cap) = next_output_cap(
                        active.output_cap,
                        active.hard_output_cap,
                        active.cap_extensions,
                    ) {
                        active.output_cap = extended_cap;
                        active.cap_extensions += 1;
                    } else {
                        finish_reason = Some(FinishReason::OutputTokenLimit);
                    }
                }

                if let Some(reason) = finish_reason {
                    finished.push((slot_index, reason));
                } else {
                    continuing_tokens.push((slot_index, token));
                }
            }

            for (slot_index, finish_reason) in finished {
                let active = slots[slot_index]
                    .take()
                    .ok_or(TranslateError::MissingModelOutput)?;
                state
                    .ctx
                    .clear_kv_cache_seq(Some(active.seq_id as u32), None, None)?;
                let text = tokens_to_plaintext(state.model.as_ref(), &active.output_tokens)?;
                on_result(
                    active.key,
                    GeneratedText {
                        text,
                        finish_reason,
                    },
                )?;
            }

            batch.clear();

            // Advance existing sequences. The reusable batch removes an FFI
            // allocation/free pair from every generated-token step.
            for (slot_index, token) in continuing_tokens {
                let active = slots[slot_index]
                    .as_mut()
                    .ok_or(TranslateError::MissingModelOutput)?;
                let logits_index = batch.n_tokens();
                batch.add(token, active.position, &[active.seq_id], true)?;
                active.position += 1;
                active.logits_index = logits_index;
            }

            // Continuously refill free sequence IDs. Prompt prefill and the
            // next generated tokens of existing sequences share one logical
            // decode batch, keeping Metal work substantially fuller.
            while let Some(slot_index) = slots.iter().position(Option::is_none) {
                let used_tokens = batch.n_tokens() as usize;
                let remaining_tokens = max_batch.saturating_sub(used_tokens);
                let Some(pending_position) = pending.iter().position(|&prompt_index| {
                    let len = prompts[prompt_index].prompt_tokens.len();
                    len > 0 && len <= remaining_tokens
                }) else {
                    break;
                };

                let prompt_index = pending.remove(pending_position);
                let prompt = &prompts[prompt_index];
                prompt_tokens_submitted += prompt.prompt_tokens.len();
                let seq_id = slot_index as i32 + 1;
                state.ctx.copy_kv_cache_seq(0, seq_id, None, None)?;

                for (token_index, token) in prompt.prompt_tokens.iter().enumerate() {
                    let pos = prefix_len + token_index;
                    let is_last = token_index + 1 == prompt.prompt_tokens.len();
                    batch.add(*token, pos as i32, &[seq_id], is_last)?;
                }

                slots[slot_index] = Some(ActiveSequence {
                    key: prompt.key,
                    seq_id,
                    position: (prefix_len + prompt.prompt_tokens.len()) as i32,
                    logits_index: batch.n_tokens() - 1,
                    output_tokens: Vec::with_capacity(prompt.output_cap),
                    output_cap: prompt.output_cap,
                    hard_output_cap: prompt.hard_output_cap,
                    cap_extensions: 0,
                });
            }

            let active_count = slots.iter().flatten().count();
            if batch.n_tokens() == 0 {
                if active_count == 0 && pending.is_empty() {
                    break;
                }
                if active_count == 0 {
                    return Err(TranslateError::BatchAdd(BatchAddError::InsufficientSpace(
                        max_batch,
                    )));
                }
                return Err(TranslateError::MissingModelOutput);
            }

            active_sequence_steps += active_count;
            peak_active_sequences = peak_active_sequences.max(active_count);
            state.ctx.decode(&mut batch)?;
            decode_calls += 1;
        }

        Ok(())
    })();

    let cleanup_result = clear_transient_sequences(state);
    if perf_enabled {
        let elapsed = started_at.elapsed().as_secs_f64().max(f64::EPSILON);
        let average_active = if decode_calls == 0 {
            0.0
        } else {
            active_sequence_steps as f64 / decode_calls as f64
        };
        eprintln!(
            "Inference metrics: prompts={} generated={} elapsed={:.2}s generated_tok/s={:.2} decode_calls={} avg_active={:.2} peak_active={}",
            prompt_tokens_submitted,
            generated_tokens_sampled,
            elapsed,
            generated_tokens_sampled as f64 / elapsed,
            decode_calls,
            average_active,
            peak_active_sequences
        );
    }
    match inference_result {
        Ok(()) => cleanup_result,
        Err(err) => {
            let _ = cleanup_result;
            Err(err)
        }
    }
}

fn init_state(memory_preset: MemoryPreset) -> Result<LlamaState, TranslateError> {
    let backend = LlamaBackend::init()?;
    // Be explicit about full offload instead of depending on a llama.cpp
    // version-specific default. CPU fallback still works when no GPU exists.
    let model_params = LlamaModelParams::default().with_n_gpu_layers(u32::MAX);
    let model = LlamaModel::load_from_file(&backend, model_path(), &model_params)?;
    let model = Box::new(model);

    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(memory_preset.context_size()))
        .with_n_batch(memory_preset.n_batch())
        .with_n_ubatch(512)
        .with_n_seq_max(memory_preset.max_seq_batch() as u32)
        .with_flash_attention_policy(1);

    // TODO: The model is stored in the same struct as the context, so the model will outlive the context. We use unsafe to extend the lifetime.
    let model_ref: &'static LlamaModel = unsafe { &*(&*model as *const LlamaModel) };

    let ctx = model_ref.new_context(&backend, ctx_params)?;
    let stop_tokens = model_ref.str_to_token(STOP_SEQUENCE, AddBos::Never)?;
    let srt_stop_tokens = model_ref.str_to_token(SRT_STOP_SEQUENCE, AddBos::Never)?;

    Ok(LlamaState {
        backend,
        model,
        ctx,
        max_seq_batch: memory_preset.max_seq_batch(),
        stop_tokens,
        srt_stop_tokens,
        cached_prefix: None,
        cached_prefix_len: 0,
        cached_prompt_suffix_len: 0,
        cached_prompt_suffix_tokens: Vec::new(),
    })
}

fn ensure_suffix_cached(state: &mut LlamaState) -> TranslateResult<()> {
    if !state.cached_prompt_suffix_tokens.is_empty() {
        return Ok(());
    }

    let suffix_tokens = tokenize_text(state, PROMPT_SUFFIX)?;
    state.cached_prompt_suffix_len = suffix_tokens.len();
    state.cached_prompt_suffix_tokens = suffix_tokens;

    Ok(())
}

fn ensure_prefix_cached(state: &mut LlamaState, prompt_prefix: &str) -> TranslateResult<usize> {
    if state.cached_prefix.as_deref() == Some(prompt_prefix) {
        return Ok(state.cached_prefix_len);
    }

    state.ctx.clear_kv_cache();
    state.cached_prefix = None;
    state.cached_prefix_len = 0;

    let prefix_tokens = tokenize_text(state, prompt_prefix)?;
    let prefix_tokens_len = prefix_tokens.len();
    if prefix_tokens_len > 0 {
        let mut prefix_batch = LlamaBatch::new(prefix_tokens_len, 1);
        prefix_batch.add_sequence(&prefix_tokens, 0, false)?;
        state.ctx.decode(&mut prefix_batch)?;
    }

    state.cached_prefix = Some(prompt_prefix.to_string());
    state.cached_prefix_len = prefix_tokens_len;

    Ok(prefix_tokens_len)
}

fn clear_transient_sequences(state: &mut LlamaState) -> TranslateResult<()> {
    let max_sequences = state.max_seq_batch.saturating_sub(1);
    for seq_id in 1..=max_sequences {
        state
            .ctx
            .clear_kv_cache_seq(Some(seq_id as u32), None, None)?;
    }

    Ok(())
}

pub(crate) fn build_epub_prompt_prefix(
    source_locale: &str,
    target_locale: &str,
) -> Result<String, TranslateError> {
    build_prompt_prefix(source_locale, target_locale, TranslationTask::Epub)
}

pub(crate) fn build_srt_prompt_prefix(
    source_locale: &str,
    target_locale: &str,
) -> Result<String, TranslateError> {
    build_prompt_prefix(source_locale, target_locale, TranslationTask::Subtitle)
}

fn build_prompt_prefix(
    source_locale: &str,
    target_locale: &str,
    task_kind: TranslationTask,
) -> Result<String, TranslateError> {
    let role_layer = build_translator_role_layer(source_locale, target_locale)?;
    let task_layer = build_task_layer(source_locale, target_locale, task_kind)?;
    Ok(format!("{PROMPT_USER_TURN_PREFIX}{role_layer}{task_layer}"))
}

fn build_translator_role_layer(
    source_locale: &str,
    target_locale: &str,
) -> Result<String, TranslateError> {
    let (source_lang, source_code) = locale_to_lang(source_locale)?;
    let (target_lang, target_code) = locale_to_lang(target_locale)?;
    Ok(fill_language_placeholders(
        TRANSLATOR_ROLE_LAYER_TEMPLATE,
        source_lang.as_str(),
        source_code.as_str(),
        target_lang.as_str(),
        target_code.as_str(),
    ))
}

fn build_task_layer(
    source_locale: &str,
    target_locale: &str,
    task_kind: TranslationTask,
) -> Result<String, TranslateError> {
    let (source_lang, source_code) = locale_to_lang(source_locale)?;
    let (target_lang, target_code) = locale_to_lang(target_locale)?;
    let template = match task_kind {
        TranslationTask::Epub => EPUB_TASK_LAYER_TEMPLATE,
        TranslationTask::Subtitle => SRT_TASK_LAYER_TEMPLATE,
    };
    Ok(fill_language_placeholders(
        template,
        source_lang.as_str(),
        source_code.as_str(),
        target_lang.as_str(),
        target_code.as_str(),
    ))
}

fn fill_language_placeholders(
    template: &str,
    source_lang: &str,
    source_code: &str,
    target_lang: &str,
    target_code: &str,
) -> String {
    template
        .replace("{SOURCE_LANG}", source_lang)
        .replace("{SOURCE_CODE}", source_code)
        .replace("{TARGET_LANG}", target_lang)
        .replace("{TARGET_CODE}", target_code)
}

fn model_path() -> PathBuf {
    let model_name = Path::new(MODEL_FILE);
    if let Ok(exe_path) = env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            if let Some(contents_dir) = exe_dir.parent() {
                let resources_dir = contents_dir.join("Resources");
                let candidate = resources_dir.join(model_name);
                if candidate.exists() {
                    return candidate;
                }

                let models_candidate = resources_dir.join("models").join(model_name);
                if models_candidate.exists() {
                    return models_candidate;
                }
            }
        }
    }

    Path::new("models").join(model_name)
}

fn local_checkpoint_signature() -> String {
    const PIPELINE_VERSION: u32 = 2;
    let path = model_path();
    let metadata = std::fs::metadata(&path).ok();
    let size = metadata.as_ref().map_or(0, std::fs::Metadata::len);
    let modified = metadata
        .and_then(|metadata| metadata.modified().ok())
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |duration| duration.as_secs());
    format!("epub-v{PIPELINE_VERSION}|{MODEL_FILE}|{size}|{modified}")
}

fn split_into_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        current.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                sentences.push(trimmed.to_string());
            }
            current.clear();
        }
    }

    let trimmed = current.trim();
    if !trimmed.is_empty() {
        sentences.push(trimmed.to_string());
    }

    sentences
}

fn tokenize_text(state: &LlamaState, text: &str) -> TranslateResult<Vec<LlamaToken>> {
    if text.is_empty() {
        return Ok(Vec::new());
    }

    let tokens = state.model.str_to_token(text, AddBos::Never)?;
    Ok(tokens)
}

fn token_len_cached(
    state: &LlamaState,
    cache: &mut HashMap<String, usize>,
    text: &str,
) -> TranslateResult<usize> {
    if text.is_empty() {
        return Ok(0);
    }

    if let Some(&len) = cache.get(text) {
        return Ok(len);
    }

    let len = tokenize_text(state, text)?.len();
    cache.insert(text.to_string(), len);
    Ok(len)
}

fn split_text_to_fit(
    text: &str,
    state: &LlamaState,
    limits: &BatchLimits,
) -> TranslateResult<Vec<TextChunk>> {
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }

    let mut token_len_cache: HashMap<String, usize> = HashMap::new();

    let max_text_tokens = limits
        .max_prompt_tokens
        .saturating_sub(state.cached_prefix_len)
        .saturating_sub(state.cached_prompt_suffix_len);
    let full_tokens = tokenize_text(state, text)?;
    let full_len = full_tokens.len();
    if full_len <= max_text_tokens {
        return Ok(vec![TextChunk {
            text: text.to_string(),
            tokens: full_tokens,
            tokens_len: full_len,
        }]);
    }

    let mut sentences = Vec::new();
    let mut current = String::new();
    let mut current_len = 0usize;

    for part in split_into_sentences(text) {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }

        let sentence_len = token_len_cached(state, &mut token_len_cache, trimmed)?;
        let sentence_with_space_len = if current.is_empty() {
            sentence_len
        } else {
            let spaced = format!(" {}", trimmed);
            token_len_cached(state, &mut token_len_cache, &spaced)?
        };
        let candidate_len = current_len.saturating_add(sentence_with_space_len);

        let candidate = if current.is_empty() {
            trimmed.to_string()
        } else {
            format!("{} {}", current, trimmed)
        };

        if candidate_len <= max_text_tokens {
            current = candidate;
            current_len = candidate_len;
            continue;
        }

        if !current.is_empty() {
            let chunk_text = std::mem::take(&mut current);
            let chunk_tokens = tokenize_text(state, &chunk_text)?;
            sentences.push(TextChunk {
                text: chunk_text,
                tokens: chunk_tokens,
                tokens_len: current_len,
            });
            current_len = 0;
        }

        if sentence_len <= max_text_tokens {
            current = trimmed.to_string();
            current_len = sentence_len;
        } else {
            let mut remaining = trimmed.to_string();
            while !remaining.is_empty() {
                if max_text_tokens == 0 {
                    return Ok(Vec::new());
                }
                let chunk = trim_to_fit(&remaining, state, max_text_tokens)?
                    .unwrap_or_else(|| remaining.clone());
                let chunk = chunk.trim();
                if chunk.is_empty() {
                    break;
                }
                let chunk_len = token_len_cached(state, &mut token_len_cache, chunk)?;
                if chunk_len > max_text_tokens {
                    return Ok(Vec::new());
                }
                let chunk_tokens = tokenize_text(state, chunk)?;
                sentences.push(TextChunk {
                    text: chunk.to_string(),
                    tokens: chunk_tokens,
                    tokens_len: chunk_len,
                });
                remaining = remaining[chunk.len()..].trim_start().to_string();
            }
            current.clear();
        }
    }

    if !current.is_empty() {
        let current_tokens = tokenize_text(state, &current)?;
        sentences.push(TextChunk {
            text: current,
            tokens: current_tokens,
            tokens_len: current_len,
        });
    }

    if sentences.is_empty() {
        Ok(Vec::new())
    } else {
        Ok(sentences)
    }
}

fn trim_to_fit(
    text: &str,
    state: &LlamaState,
    max_text_tokens: usize,
) -> TranslateResult<Option<String>> {
    let candidate = text.trim().to_string();
    if candidate.is_empty() {
        return Ok(None);
    }

    let mut positions: Vec<usize> = candidate.char_indices().map(|(idx, _)| idx).collect();
    positions.push(candidate.len());
    let mut high = positions.len();
    let mut low = 1usize;
    let mut best = None;
    let mut token_len_cache: HashMap<String, usize> = HashMap::new();

    while low < high {
        let mid = (low + high) / 2;
        let slice_len = positions[mid];
        let slice = candidate[..slice_len].trim_end();
        if token_len_cached(state, &mut token_len_cache, slice)? <= max_text_tokens {
            best = Some(slice.to_string());
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    Ok(best)
}

fn is_short_input_text_with_len(tokens_len: usize) -> bool {
    tokens_len <= SHORT_INPUT_TOKENS
}

fn max_output_tokens_for_prompt(input_tokens_len: usize, is_short_input: bool) -> usize {
    if is_short_input {
        return SHORT_OUTPUT_TOKENS;
    }

    let scaled = input_tokens_len
        .saturating_mul(OUTPUT_TOKENS_RATIO_NUM)
        .saturating_add(OUTPUT_TOKENS_RATIO_DEN.saturating_sub(1))
        / OUTPUT_TOKENS_RATIO_DEN;
    let estimated = scaled.saturating_add(OUTPUT_TOKENS_PADDING);
    let clamped = estimated.clamp(MIN_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS);
    bucket_output_tokens(clamped)
}

fn next_output_cap(current: usize, hard_limit: usize, extensions: u8) -> Option<usize> {
    if extensions >= MAX_OUTPUT_CAP_EXTENSIONS || current >= hard_limit {
        return None;
    }
    let extended = current
        .saturating_mul(2)
        .max(current.saturating_add(MIN_OUTPUT_TOKENS))
        .min(hard_limit);
    (extended > current).then_some(extended)
}

fn bucket_output_tokens(output_tokens: usize) -> usize {
    for bucket in OUTPUT_TOKENS_BUCKETS {
        if output_tokens <= bucket {
            return bucket;
        }
    }

    MAX_OUTPUT_TOKENS
}

fn is_single_word_input(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }

    let mut words = trimmed.split_whitespace();
    if words.next().is_none() {
        return true;
    }

    words.next().is_none()
}

fn filter_single_word_output(output: &str) -> String {
    let first_line = output.lines().next().unwrap_or(output).trim();
    first_line.to_string()
}

fn tokens_to_plaintext(model: &LlamaModel, tokens: &[LlamaToken]) -> TranslateResult<String> {
    let mut bytes = Vec::with_capacity(tokens.len().saturating_mul(6));
    for &token in tokens {
        bytes.extend_from_slice(&token_bytes_resilient(model, token)?);
    }

    Ok(String::from_utf8_lossy(&bytes).trim().to_string())
}

fn token_bytes_resilient(model: &LlamaModel, token: LlamaToken) -> TranslateResult<Vec<u8>> {
    const INITIAL_BUFFER: usize = 16;
    const MAX_BUFFER: usize = 1 << 16;

    let mut buffer_size = INITIAL_BUFFER;
    for _ in 0..8 {
        match model.token_to_piece_bytes(token, buffer_size, false, None) {
            Ok(bytes) => return Ok(bytes),
            Err(TokenToStringError::InsufficientBufferSpace(required)) => {
                let required_abs = if required == i32::MIN {
                    buffer_size.saturating_mul(2)
                } else {
                    required.unsigned_abs() as usize
                };
                let next = required_abs.max(buffer_size.saturating_mul(2));
                if next <= buffer_size || next > MAX_BUFFER {
                    return Err(TokenToStringError::InsufficientBufferSpace(required).into());
                }
                buffer_size = next;
            }
            Err(err) => return Err(err.into()),
        }
    }

    model
        .token_to_piece_bytes(token, MAX_BUFFER, false, None)
        .map_err(TranslateError::from)
}

fn tokens_end_with(tokens: &[LlamaToken], suffix: &[LlamaToken]) -> bool {
    if suffix.is_empty() || tokens.len() < suffix.len() {
        return false;
    }

    let start = tokens.len() - suffix.len();
    tokens[start..] == *suffix
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_cap_uses_short_override() {
        assert_eq!(max_output_tokens_for_prompt(2, true), SHORT_OUTPUT_TOKENS);
    }

    #[test]
    fn output_cap_clamps_and_buckets_small_inputs() {
        assert_eq!(max_output_tokens_for_prompt(10, false), 64);
    }

    #[test]
    fn output_cap_scales_and_buckets_medium_inputs() {
        assert_eq!(max_output_tokens_for_prompt(100, false), 160);
    }

    #[test]
    fn output_cap_clamps_large_inputs() {
        assert_eq!(
            max_output_tokens_for_prompt(10_000, false),
            MAX_OUTPUT_TOKENS
        );
    }

    #[test]
    fn output_cap_can_expand_without_exceeding_context_limit() {
        assert_eq!(next_output_cap(64, 1024, 0), Some(128));
        assert_eq!(next_output_cap(128, 160, 1), Some(160));
        assert_eq!(next_output_cap(160, 160, 1), None);
        assert_eq!(next_output_cap(128, 1024, MAX_OUTPUT_CAP_EXTENSIONS), None);
    }

    #[test]
    fn memory_presets_keep_two_thousand_tokens_per_sequence() {
        for preset in MemoryPreset::ALL {
            assert_eq!(
                preset.context_size() as usize / preset.max_seq_batch(),
                2048
            );
        }
    }

    #[test]
    fn memory_preset_selection_never_exceeds_installed_ram() {
        assert_eq!(MemoryPreset::from_ram_gb(16), MemoryPreset::Sixteen);
        assert_eq!(MemoryPreset::from_ram_gb(23), MemoryPreset::Sixteen);
        assert_eq!(MemoryPreset::from_ram_gb(24), MemoryPreset::TwentyFour);
        assert_eq!(MemoryPreset::from_ram_gb(32), MemoryPreset::ThirtyTwo);
        assert_eq!(MemoryPreset::from_ram_gb(48), MemoryPreset::FortyEight);
        assert_eq!(MemoryPreset::from_ram_gb(64), MemoryPreset::FortyEight);
    }

    #[test]
    fn epub_prompt_prefix_matches_previous_template_exactly() {
        let expected = "<bos><start_of_turn>user\nYou are a professional English (en-US) to Czech (cs) translator. Your goal is to accurately convey the meaning and nuances of the original English text while adhering to Czech grammar, vocabulary, and cultural sensitivities.\nProduce only the Czech translation, without any additional explanations or commentary. Please translate the following English text into Czech:\n\n\n";
        let actual = build_epub_prompt_prefix("en-US", "cs").expect("epub prompt must build");
        assert_eq!(actual, expected);
    }

    #[test]
    fn srt_prompt_prefix_contains_translator_and_subtitle_rules() {
        let prompt = build_srt_prompt_prefix("en-US", "cs").expect("srt prompt must build");
        assert!(prompt.starts_with(PROMPT_USER_TURN_PREFIX));
        assert!(prompt.contains("You are a professional English (en-US) to Czech (cs) translator."));
        assert!(prompt.contains("Translate subtitle cues from English (en-US) into Czech (cs)."));
        assert!(prompt.contains("Return ONLY the translated current cue wrapped as:"));
        assert!(prompt.contains("<translated>...your translation...</translated>"));
        assert!(prompt.contains("Do not output any text outside this wrapper."));
        assert!(!prompt.contains("Produce only the Czech translation"));
    }

    #[test]
    fn local_subtitle_payload_keeps_context_outside_current_cue() {
        let input = TranslationInput::subtitle(
            "Current",
            Some("Before".to_string()),
            Some("After".to_string()),
        );
        let payload = build_local_subtitle_payload(&input);
        assert!(payload.contains("<context_prev>\nBefore\n</context_prev>"));
        assert!(payload.contains("<context_next>\nAfter\n</context_next>"));
        assert!(payload.ends_with("<current>\nCurrent\n</current>"));
    }

    #[test]
    #[ignore = "requires the local multi-gigabyte GGUF model"]
    fn local_model_continuous_batch_smoke_test() {
        let translator =
            LocalTranslator::new(MemoryPreset::default()).expect("local model should initialize");
        let inputs = (1..=17)
            .map(|index| TranslationInput::text(format!("This is test sentence number {index}.")))
            .collect::<Vec<_>>();
        let mut on_completed = |_: usize, _: &str| true;
        let outputs = translator
            .translate(
                TranslationTask::Epub,
                &inputs,
                "en-US",
                "cs",
                None,
                &mut on_completed,
            )
            .expect("continuous batch should translate");
        assert_eq!(outputs.len(), inputs.len());
        assert!(outputs.iter().all(|output| !output.trim().is_empty()));
    }
}
