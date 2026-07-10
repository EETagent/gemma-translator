use crate::processors::epub_rebuild::{output_path_with_locale, rebuild_epub_with, RebuildError};
use crate::translate::{
    checkpoint_signature, translate_texts_with_cancel_and_callback, LlamaState, TranslateError,
};
use lol_html::html_content::{ContentType, TextType};
use lol_html::{element, errors::RewritingError, text, HtmlRewriter, Settings};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;
use zip::ZipArchive;

#[derive(Debug, Error)]
pub enum ProcessError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Zip(#[from] zip::result::ZipError),
    #[error(transparent)]
    Rebuild(#[from] RebuildError),
    #[error(transparent)]
    Translate(#[from] TranslateError),
    #[error(transparent)]
    Html(#[from] RewritingError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("invalid translation checkpoint: {0}")]
    InvalidCheckpoint(String),
    #[error("translation {0} was not completed")]
    IncompleteTranslation(usize),
    #[error("translation cancelled")]
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct TextSegment {
    pub file_name: String,
    pub text: String,
}

pub struct ExtractionResult {
    pub segments: Vec<TextSegment>,
    pub total_words: usize,
}

const CHECKPOINT_SCHEMA_VERSION: u32 = 1;
const CHECKPOINT_SYNC_INTERVAL: usize = 16;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct CheckpointHeader {
    schema_version: u32,
    input_sha256: String,
    source_locale: String,
    target_locale: String,
    translator_signature: String,
    segment_count: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CheckpointSegment {
    index: usize,
    file_name: String,
    source_sha256: String,
    translation: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
enum CheckpointRecord {
    Header(CheckpointHeader),
    Segment(CheckpointSegment),
}

struct TranslationCheckpoint {
    writer: BufWriter<File>,
    records_since_sync: usize,
}

impl TranslationCheckpoint {
    fn open(
        path: PathBuf,
        expected_header: &CheckpointHeader,
        segments: &[TextSegment],
    ) -> Result<(Self, Vec<Option<String>>), ProcessError> {
        let mut restored = vec![None; segments.len()];
        let mut write_header = true;
        let mut truncate_to = None;

        if path.exists() {
            match read_checkpoint(&path) {
                Ok((header, saved_segments, valid_bytes)) if header == *expected_header => {
                    let mut checkpoint_valid = true;
                    for saved in saved_segments {
                        let Some(source) = segments.get(saved.index) else {
                            checkpoint_valid = false;
                            break;
                        };
                        if source.file_name != saved.file_name
                            || sha256_bytes(source.text.as_bytes()) != saved.source_sha256
                        {
                            checkpoint_valid = false;
                            break;
                        }
                        if !saved.translation.trim().is_empty() {
                            restored[saved.index] = Some(saved.translation);
                        }
                    }
                    if checkpoint_valid {
                        write_header = false;
                        truncate_to = Some(valid_bytes);
                    } else {
                        restored.fill(None);
                        rotate_stale_checkpoint(&path)?;
                    }
                }
                Ok(_) | Err(ProcessError::InvalidCheckpoint(_)) | Err(ProcessError::Json(_)) => {
                    rotate_stale_checkpoint(&path)?;
                }
                Err(err) => return Err(err),
            }
        }

        if let Some(valid_bytes) = truncate_to {
            OpenOptions::new()
                .write(true)
                .open(&path)?
                .set_len(valid_bytes as u64)?;
        }

        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let mut checkpoint = Self {
            writer: BufWriter::new(file),
            records_since_sync: 0,
        };

        if write_header {
            checkpoint.write_record(&CheckpointRecord::Header(expected_header.clone()), true)?;
        }

        Ok((checkpoint, restored))
    }

    fn append_segment(
        &mut self,
        index: usize,
        segment: &TextSegment,
        translation: &str,
    ) -> Result<(), ProcessError> {
        self.write_record(
            &CheckpointRecord::Segment(CheckpointSegment {
                index,
                file_name: segment.file_name.clone(),
                source_sha256: sha256_bytes(segment.text.as_bytes()),
                translation: translation.to_string(),
            }),
            false,
        )
    }

    fn write_record(
        &mut self,
        record: &CheckpointRecord,
        force_sync: bool,
    ) -> Result<(), ProcessError> {
        serde_json::to_writer(&mut self.writer, record)?;
        self.writer.write_all(b"\n")?;
        // Flushing each complete JSON line protects against an application
        // crash. Periodic sync_data also bounds loss during an OS/power crash
        // without stalling Metal after every short segment.
        self.writer.flush()?;
        self.records_since_sync += 1;
        if force_sync || self.records_since_sync >= CHECKPOINT_SYNC_INTERVAL {
            self.writer.get_ref().sync_data()?;
            self.records_since_sync = 0;
        }
        Ok(())
    }

    fn sync(&mut self) -> Result<(), ProcessError> {
        self.writer.flush()?;
        self.writer.get_ref().sync_data()?;
        self.records_since_sync = 0;
        Ok(())
    }
}

fn read_checkpoint(
    path: &Path,
) -> Result<(CheckpointHeader, Vec<CheckpointSegment>, usize), ProcessError> {
    let bytes = fs::read(path)?;
    let mut records = Vec::new();
    let mut valid_bytes = 0usize;

    for line in bytes.split_inclusive(|byte| *byte == b'\n') {
        // A crash can leave one partial record. Only newline-terminated records
        // are committed; the final partial line is deliberately ignored.
        if line.last() != Some(&b'\n') {
            break;
        }
        valid_bytes += line.len();
        let line = &line[..line.len() - 1];
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        records.push(serde_json::from_slice::<CheckpointRecord>(line)?);
    }

    let header = match records.first() {
        Some(CheckpointRecord::Header(header)) => header.clone(),
        Some(CheckpointRecord::Segment(_)) => {
            return Err(ProcessError::InvalidCheckpoint(
                "first record is not a checkpoint header".to_string(),
            ));
        }
        None => {
            return Err(ProcessError::InvalidCheckpoint(
                "missing checkpoint header".to_string(),
            ));
        }
    };

    let mut saved_segments = Vec::new();
    for record in records.into_iter().skip(1) {
        match record {
            CheckpointRecord::Segment(segment) => saved_segments.push(segment),
            CheckpointRecord::Header(_) => {
                return Err(ProcessError::InvalidCheckpoint(
                    "checkpoint contains more than one header".to_string(),
                ));
            }
        }
    }

    Ok((header, saved_segments, valid_bytes))
}

fn rotate_stale_checkpoint(path: &Path) -> Result<(), ProcessError> {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("translation.partial.jsonl");
    let stale_path = path.with_file_name(format!("{file_name}.stale.{timestamp}"));
    fs::rename(path, stale_path)?;
    Ok(())
}

fn checkpoint_path(output_path: &Path) -> PathBuf {
    let parent = output_path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = output_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("translated.epub");
    parent.join(format!(".{file_name}.translation.partial.jsonl"))
}

fn sha256_file(path: &Path) -> Result<String, std::io::Error> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex_digest(hasher.finalize().as_slice()))
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_digest(hasher.finalize().as_slice())
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

pub fn extract_text_segments<P: AsRef<Path>>(path: P) -> Result<ExtractionResult, ProcessError> {
    let input_file = File::open(path.as_ref())?;
    let mut archive = ZipArchive::new(input_file)?;
    let mut segments = Vec::new();
    let mut total_words = 0;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let name = entry.name().to_string();
        if entry.is_dir() || !is_html_name(&name) {
            continue;
        }

        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes)?;
        let texts = extract_text_from_html(&bytes)?;
        if texts.is_empty() {
            continue;
        }

        for text in texts {
            let text = text.trim();
            if text.is_empty() {
                continue;
            }

            let words = count_words(text);
            total_words += words;

            segments.push(TextSegment {
                file_name: name.clone(),
                text: text.to_string(),
            });
        }
    }

    Ok(ExtractionResult {
        segments,
        total_words,
    })
}

#[allow(dead_code)]
pub fn translate_epub_with_cancel<P, F>(
    state: &Arc<Mutex<LlamaState>>,
    input_path: P,
    source_locale: &str,
    target_locale: &str,
    on_progress: F,
    cancel_flag: Option<Arc<AtomicBool>>,
) -> Result<PathBuf, ProcessError>
where
    P: AsRef<Path>,
    F: FnMut(usize, usize),
{
    let input_path = input_path.as_ref();
    let extraction = extract_text_segments(input_path)?;
    translate_epub_with_extraction_and_cancel(
        state,
        input_path,
        extraction,
        source_locale,
        target_locale,
        on_progress,
        cancel_flag,
    )
}

pub fn translate_epub_with_extraction_and_cancel<P, F>(
    state: &Arc<Mutex<LlamaState>>,
    input_path: P,
    extraction: ExtractionResult,
    source_locale: &str,
    target_locale: &str,
    mut on_progress: F,
    cancel_flag: Option<Arc<AtomicBool>>,
) -> Result<PathBuf, ProcessError>
where
    P: AsRef<Path>,
    F: FnMut(usize, usize),
{
    let input_path = input_path.as_ref();
    let output_path = output_path_with_locale(input_path, target_locale);
    let total = extraction.segments.len();

    if total == 0 {
        rebuild_epub_with(input_path, &output_path, |_, _| Ok(None))?;
        return Ok(output_path);
    }

    let header = CheckpointHeader {
        schema_version: CHECKPOINT_SCHEMA_VERSION,
        input_sha256: sha256_file(input_path)?,
        source_locale: source_locale.to_string(),
        target_locale: target_locale.to_string(),
        translator_signature: checkpoint_signature(),
        segment_count: total,
    };
    let checkpoint_path = checkpoint_path(&output_path);
    let (mut checkpoint, mut translated_segments) =
        TranslationCheckpoint::open(checkpoint_path.clone(), &header, &extraction.segments)?;

    let mut completed = translated_segments.iter().flatten().count();
    if completed > 0 {
        on_progress(completed, total);
    }

    // Reuse exact translations already present in the checkpoint and collapse
    // identical pending source blocks into one deterministic greedy request.
    let mut translation_cache: HashMap<String, String> = HashMap::new();
    for (index, translated) in translated_segments.iter().enumerate() {
        if let Some(translated) = translated {
            translation_cache
                .entry(extraction.segments[index].text.clone())
                .or_insert_with(|| translated.clone());
        }
    }
    for (index, translated_slot) in translated_segments.iter_mut().enumerate() {
        if translated_slot.is_some() {
            continue;
        }
        if let Some(translated) = translation_cache
            .get(&extraction.segments[index].text)
            .cloned()
        {
            checkpoint.append_segment(index, &extraction.segments[index], &translated)?;
            *translated_slot = Some(translated);
            completed += 1;
            on_progress(completed, total);
        }
    }

    let mut group_by_text: HashMap<String, usize> = HashMap::new();
    let mut pending_groups: Vec<Vec<usize>> = Vec::new();
    for (index, translated) in translated_segments.iter().enumerate() {
        if translated.is_some() {
            continue;
        }
        let source = extraction.segments[index].text.clone();
        if let Some(&group_index) = group_by_text.get(&source) {
            pending_groups[group_index].push(index);
        } else {
            group_by_text.insert(source, pending_groups.len());
            pending_groups.push(vec![index]);
        }
    }

    let batch_size = 128;
    let mut start = 0usize;

    while start < pending_groups.len() {
        if cancel_flag
            .as_ref()
            .is_some_and(|flag| !flag.load(Ordering::Relaxed))
        {
            return Err(ProcessError::Cancelled);
        }

        let end = usize::min(start + batch_size, pending_groups.len());
        let groups = &pending_groups[start..end];
        let texts: Vec<String> = groups
            .iter()
            .map(|group| extraction.segments[group[0]].text.clone())
            .collect();
        let mut checkpoint_error = None;

        let translation_result = translate_texts_with_cancel_and_callback(
            state,
            &texts,
            source_locale,
            target_locale,
            cancel_flag.as_ref(),
            |offset, translated| {
                let Some(group) = groups.get(offset) else {
                    checkpoint_error = Some(ProcessError::InvalidCheckpoint(
                        "inference returned an invalid completion index".to_string(),
                    ));
                    return false;
                };

                for &index in group {
                    if let Err(err) =
                        checkpoint.append_segment(index, &extraction.segments[index], translated)
                    {
                        checkpoint_error = Some(err);
                        return false;
                    }
                    translated_segments[index] = Some(translated.to_string());
                    completed += 1;
                    on_progress(completed, total);
                }
                true
            },
        );

        if let Some(err) = checkpoint_error {
            return Err(err);
        }
        match translation_result {
            Ok(_) => {}
            Err(TranslateError::Cancelled) => return Err(ProcessError::Cancelled),
            Err(err) => return Err(err.into()),
        }

        start = end;
    }

    if cancel_flag
        .as_ref()
        .is_some_and(|flag| !flag.load(Ordering::Relaxed))
    {
        return Err(ProcessError::Cancelled);
    }

    checkpoint.sync()?;
    drop(checkpoint);

    let mut file_translations: HashMap<String, Vec<(String, String)>> = HashMap::new();
    for (idx, segment) in extraction.segments.iter().enumerate() {
        let translated = translated_segments
            .get(idx)
            .and_then(Option::as_ref)
            .cloned()
            .ok_or(ProcessError::IncompleteTranslation(idx))?;
        file_translations
            .entry(segment.file_name.clone())
            .or_default()
            .push((segment.text.clone(), translated));
    }

    let file_translations = Arc::new(file_translations);

    rebuild_epub_with(input_path, &output_path, |name, bytes| {
        let extracted = extract_text_from_html(bytes)
            .map_err(|err| RebuildError::Transform(format!("{name}: {err}")))?;

        let Some(expected_pairs) = file_translations.get(name) else {
            if extracted.is_empty() {
                return Ok(None);
            }
            return Err(RebuildError::Transform(format!(
                "translation mapping missing for {name}"
            )));
        };

        if expected_pairs.len() != extracted.len() {
            return Err(RebuildError::Transform(format!(
                "translation mapping count mismatch for {name}: expected {}, found {}",
                expected_pairs.len(),
                extracted.len()
            )));
        }

        let mut replacements = Vec::with_capacity(extracted.len());
        for (actual, (expected, translated)) in extracted.iter().zip(expected_pairs.iter()) {
            if actual != expected {
                return Err(RebuildError::Transform(format!(
                    "translation source mismatch for {name}"
                )));
            }
            replacements.push(translated.clone());
        }

        rewrite_html_with_translations(bytes, Arc::new(replacements))
            .map(Some)
            .map_err(|err| RebuildError::Transform(format!("{name}: {err}")))
    })?;

    // Failure to remove a completed checkpoint is harmless: its header and
    // source hashes make a future run safe, and it can rebuild without inference.
    let _ = fs::remove_file(checkpoint_path);

    Ok(output_path)
}

const BLOCK_TEXT_CONTAINERS: &str = "p,li,h1,h2,h3,h4,h5,h6,div";
const INLINE_TEXT_CONTAINERS: &str = "span";
const TRANSLATABLE_TEXT_CONTAINERS: &str = "p,li,h1,h2,h3,h4,h5,h6,div,span";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureKind {
    Block,
    Span,
}

#[derive(Debug)]
struct CaptureFrame {
    kind: CaptureKind,
    text: String,
    has_block_descendant: bool,
}

fn push_capture_frame(
    stack: &std::rc::Rc<std::cell::RefCell<Vec<CaptureFrame>>>,
    kind: CaptureKind,
) {
    let mut frames = stack.borrow_mut();
    if kind == CaptureKind::Block {
        if let Some(parent) = frames.last_mut() {
            if parent.kind == CaptureKind::Block {
                parent.has_block_descendant = true;
            }
        }
    }

    frames.push(CaptureFrame {
        kind,
        text: String::new(),
        has_block_descendant: false,
    });
}

fn pop_capture_frame(
    stack: &std::rc::Rc<std::cell::RefCell<Vec<CaptureFrame>>>,
) -> Option<(CaptureFrame, bool)> {
    let frame = stack.borrow_mut().pop()?;
    let has_block_ancestor = stack
        .borrow()
        .iter()
        .any(|ancestor| ancestor.kind == CaptureKind::Block);
    Some((frame, has_block_ancestor))
}

fn should_emit_frame(frame: &CaptureFrame, has_block_ancestor: bool) -> bool {
    match frame.kind {
        CaptureKind::Block => !frame.has_block_descendant,
        CaptureKind::Span => !has_block_ancestor,
    }
}

fn emitted_frame_text(frame: &CaptureFrame, has_block_ancestor: bool) -> Option<String> {
    if !should_emit_frame(frame, has_block_ancestor) {
        return None;
    }
    normalized_segment(&frame.text)
}

fn normalized_segment(content: &str) -> Option<String> {
    let normalized = content.replace("&nbsp;", " ");
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn translated_segment(content: &str, translated: &str) -> Option<String> {
    let normalized = content.replace("&nbsp;", " ");
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return None;
    }

    let leading_ws: String = normalized
        .chars()
        .take_while(|c| c.is_whitespace())
        .collect();
    let trailing_ws: String = normalized
        .chars()
        .rev()
        .take_while(|c| c.is_whitespace())
        .collect::<String>()
        .chars()
        .rev()
        .collect();

    Some(format!("{}{}{}", leading_ws, translated, trailing_ws))
}

fn extract_text_from_html(html: &[u8]) -> Result<Vec<String>, RewritingError> {
    let texts = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let stack = std::rc::Rc::new(std::cell::RefCell::new(Vec::<CaptureFrame>::new()));
    let stack_for_blocks = stack.clone();
    let stack_for_blocks_end = stack.clone();
    let texts_for_blocks_end = texts.clone();
    let stack_for_spans = stack.clone();
    let stack_for_spans_end = stack.clone();
    let texts_for_spans_end = texts.clone();
    let stack_for_text = stack.clone();

    let mut rewriter = HtmlRewriter::new(
        Settings {
            element_content_handlers: vec![
                element!(BLOCK_TEXT_CONTAINERS, move |el| {
                    push_capture_frame(&stack_for_blocks, CaptureKind::Block);
                    if let Some(handlers) = el.end_tag_handlers() {
                        let stack_for_end = stack_for_blocks_end.clone();
                        let texts_for_end = texts_for_blocks_end.clone();
                        handlers.push(Box::new(move |_end| {
                            if let Some((frame, has_block_ancestor)) =
                                pop_capture_frame(&stack_for_end)
                            {
                                if let Some(normalized) =
                                    emitted_frame_text(&frame, has_block_ancestor)
                                {
                                    texts_for_end.borrow_mut().push(normalized);
                                }
                            }
                            Ok(())
                        }));
                    } else {
                        let _ = pop_capture_frame(&stack_for_blocks);
                    }
                    Ok(())
                }),
                element!(INLINE_TEXT_CONTAINERS, move |el| {
                    let should_capture = {
                        let frames = stack_for_spans.borrow();
                        let has_block_ancestor =
                            frames.iter().any(|frame| frame.kind == CaptureKind::Block);
                        let has_span_ancestor =
                            frames.iter().any(|frame| frame.kind == CaptureKind::Span);
                        !has_block_ancestor && !has_span_ancestor
                    };

                    if should_capture {
                        push_capture_frame(&stack_for_spans, CaptureKind::Span);
                    }

                    if let Some(handlers) = el.end_tag_handlers() {
                        let stack_for_end = stack_for_spans_end.clone();
                        let texts_for_end = texts_for_spans_end.clone();
                        handlers.push(Box::new(move |_end| {
                            if should_capture {
                                if let Some((frame, has_block_ancestor)) =
                                    pop_capture_frame(&stack_for_end)
                                {
                                    if let Some(normalized) =
                                        emitted_frame_text(&frame, has_block_ancestor)
                                    {
                                        texts_for_end.borrow_mut().push(normalized);
                                    }
                                }
                            }
                            Ok(())
                        }));
                    } else if should_capture {
                        let _ = pop_capture_frame(&stack_for_spans);
                    }

                    Ok(())
                }),
                text!(TRANSLATABLE_TEXT_CONTAINERS, move |chunk| {
                    if chunk.text_type() == TextType::Data {
                        let text = chunk.as_str();
                        if !text.is_empty() {
                            let mut frames = stack_for_text.borrow_mut();
                            for frame in frames.iter_mut() {
                                frame.text.push_str(text);
                            }
                        }
                    }
                    Ok(())
                }),
            ],
            ..Settings::default()
        },
        |_: &[u8]| {},
    );

    rewriter.write(html)?;
    rewriter.end()?;

    Ok(texts.take())
}

fn rewrite_html_with_translations(
    bytes: &[u8],
    translations: Arc<Vec<String>>,
) -> Result<Vec<u8>, RewritingError> {
    let mut output = Vec::with_capacity(bytes.len());

    let stack = std::rc::Rc::new(std::cell::RefCell::new(Vec::<CaptureFrame>::new()));
    let stack_for_blocks = stack.clone();
    let stack_for_blocks_end = stack.clone();
    let translations_for_blocks_end = translations.clone();
    let stack_for_spans = stack.clone();
    let stack_for_spans_end = stack.clone();
    let translations_for_spans_end = translations.clone();
    let stack_for_text = stack.clone();
    let translation_index = std::rc::Rc::new(std::cell::Cell::new(0usize));
    let translation_index_for_blocks = translation_index.clone();
    let translation_index_for_spans = translation_index.clone();

    let mut rewriter = HtmlRewriter::new(
        Settings {
            element_content_handlers: vec![
                element!(BLOCK_TEXT_CONTAINERS, move |el| {
                    push_capture_frame(&stack_for_blocks, CaptureKind::Block);
                    if let Some(handlers) = el.end_tag_handlers() {
                        let stack_for_end = stack_for_blocks_end.clone();
                        let translations_for_end = translations_for_blocks_end.clone();
                        let translation_index_for_end = translation_index_for_blocks.clone();
                        handlers.push(Box::new(move |end| {
                            if let Some((frame, has_block_ancestor)) =
                                pop_capture_frame(&stack_for_end)
                            {
                                if emitted_frame_text(&frame, has_block_ancestor).is_some() {
                                    let idx = translation_index_for_end.get();
                                    let translated_text = translations_for_end
                                        .get(idx)
                                        .cloned()
                                        .ok_or_else(|| {
                                            std::io::Error::other(format!(
                                                "missing translation at segment {idx}"
                                            ))
                                        })?;
                                    translation_index_for_end.set(idx.saturating_add(1));
                                    if let Some(result) =
                                        translated_segment(&frame.text, translated_text.as_str())
                                    {
                                        end.before(&result, ContentType::Text);
                                    }
                                }
                            }
                            Ok(())
                        }));
                    } else {
                        let _ = pop_capture_frame(&stack_for_blocks);
                    }
                    Ok(())
                }),
                element!(INLINE_TEXT_CONTAINERS, move |el| {
                    let should_capture = {
                        let frames = stack_for_spans.borrow();
                        let has_block_ancestor =
                            frames.iter().any(|frame| frame.kind == CaptureKind::Block);
                        let has_span_ancestor =
                            frames.iter().any(|frame| frame.kind == CaptureKind::Span);
                        !has_block_ancestor && !has_span_ancestor
                    };

                    if should_capture {
                        push_capture_frame(&stack_for_spans, CaptureKind::Span);
                    }

                    if let Some(handlers) = el.end_tag_handlers() {
                        let stack_for_end = stack_for_spans_end.clone();
                        let translations_for_end = translations_for_spans_end.clone();
                        let translation_index_for_end = translation_index_for_spans.clone();
                        handlers.push(Box::new(move |end| {
                            if should_capture {
                                if let Some((frame, has_block_ancestor)) =
                                    pop_capture_frame(&stack_for_end)
                                {
                                    if emitted_frame_text(&frame, has_block_ancestor).is_some() {
                                        let idx = translation_index_for_end.get();
                                        let translated_text = translations_for_end
                                            .get(idx)
                                            .cloned()
                                            .ok_or_else(|| {
                                                std::io::Error::other(format!(
                                                    "missing translation at segment {idx}"
                                                ))
                                            })?;
                                        translation_index_for_end.set(idx.saturating_add(1));
                                        if let Some(result) = translated_segment(
                                            &frame.text,
                                            translated_text.as_str(),
                                        ) {
                                            end.before(&result, ContentType::Text);
                                        }
                                    }
                                }
                            }
                            Ok(())
                        }));
                    } else if should_capture {
                        let _ = pop_capture_frame(&stack_for_spans);
                    }

                    Ok(())
                }),
                text!(TRANSLATABLE_TEXT_CONTAINERS, move |chunk| {
                    if chunk.text_type() == TextType::Data {
                        let text = chunk.as_str();
                        let mut frames = stack_for_text.borrow_mut();
                        if !frames.is_empty() {
                            for frame in frames.iter_mut() {
                                frame.text.push_str(text);
                            }
                            chunk.replace("", ContentType::Text);
                        }
                    }
                    Ok(())
                }),
            ],
            ..Settings::default()
        },
        |c: &[u8]| output.extend_from_slice(c),
    );

    rewriter.write(bytes)?;
    rewriter.end()?;

    Ok(output)
}

fn is_html_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".html") || lower.ends_with(".xhtml") || lower.ends_with(".htm")
}

fn count_words(text: &str) -> usize {
    text.split_whitespace().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_directory(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock should be after epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gemma-translator-{label}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("test directory should be created");
        path
    }

    fn header() -> CheckpointHeader {
        CheckpointHeader {
            schema_version: CHECKPOINT_SCHEMA_VERSION,
            input_sha256: "input-hash".to_string(),
            source_locale: "en-US".to_string(),
            target_locale: "cs".to_string(),
            translator_signature: "model-and-prompt".to_string(),
            segment_count: 2,
        }
    }

    fn segments() -> Vec<TextSegment> {
        vec![
            TextSegment {
                file_name: "chapter.xhtml".to_string(),
                text: "First paragraph.".to_string(),
            },
            TextSegment {
                file_name: "chapter.xhtml".to_string(),
                text: "Second paragraph.".to_string(),
            },
        ]
    }

    #[test]
    fn html_extraction_and_rewrite_keep_segment_mapping() {
        let html = b"<html><body><div><p>Hello <em>world</em>.</p></div><span>Standalone</span></body></html>";
        let source = extract_text_from_html(html).expect("source HTML should parse");
        assert_eq!(source, vec!["Hello world.", "Standalone"]);

        let rewritten = rewrite_html_with_translations(
            html,
            Arc::new(vec!["Ahoj svete.".to_string(), "Samostatne".to_string()]),
        )
        .expect("HTML should rewrite");
        let translated = extract_text_from_html(&rewritten).expect("rewritten HTML should parse");
        assert_eq!(translated, vec!["Ahoj svete.", "Samostatne"]);
        assert!(!String::from_utf8_lossy(&rewritten).contains("Hello"));
    }

    #[test]
    fn whitespace_only_elements_do_not_consume_translation_indices() {
        let html = b"<html><body><p>First</p><p>  \n </p><div>&nbsp;</div><p>Second</p><span> </span><span>Third</span></body></html>";
        let source = extract_text_from_html(html).expect("source HTML should parse");
        assert_eq!(source, vec!["First", "Second", "Third"]);

        let rewritten = rewrite_html_with_translations(
            html,
            Arc::new(vec![
                "Prvni".to_string(),
                "Druhy".to_string(),
                "Treti".to_string(),
            ]),
        )
        .expect("empty elements must not shift translation indices");
        let translated = extract_text_from_html(&rewritten).expect("rewritten HTML should parse");
        assert_eq!(translated, vec!["Prvni", "Druhy", "Treti"]);
    }

    #[test]
    fn checkpoint_restores_records_and_ignores_partial_tail() {
        let directory = test_directory("checkpoint-resume");
        let path = directory.join("translation.partial.jsonl");
        let source_segments = segments();

        let (mut checkpoint, restored) =
            TranslationCheckpoint::open(path.clone(), &header(), &source_segments)
                .expect("checkpoint should be created");
        assert!(restored.iter().all(Option::is_none));
        checkpoint
            .append_segment(0, &source_segments[0], "Prvni odstavec.")
            .expect("segment should be appended");
        checkpoint.sync().expect("checkpoint should sync");
        drop(checkpoint);

        OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("checkpoint should reopen")
            .write_all(b"{\"kind\":\"segment\"")
            .expect("partial crash record should be written");

        let (mut checkpoint, restored) =
            TranslationCheckpoint::open(path, &header(), &source_segments)
                .expect("valid records should survive a partial tail");
        assert_eq!(restored[0].as_deref(), Some("Prvni odstavec."));
        assert!(restored[1].is_none());
        checkpoint
            .append_segment(1, &source_segments[1], "Druhy odstavec.")
            .expect("new records should follow the truncated partial tail");
        checkpoint.sync().expect("checkpoint should sync");
        drop(checkpoint);

        let (_checkpoint, restored) = TranslationCheckpoint::open(
            directory.join("translation.partial.jsonl"),
            &header(),
            &source_segments,
        )
        .expect("checkpoint should remain readable after appending");
        assert_eq!(restored[1].as_deref(), Some("Druhy odstavec."));
        fs::remove_dir_all(directory).expect("test directory should be removed");
    }

    #[test]
    fn changed_checkpoint_header_is_rotated_instead_of_reused() {
        let directory = test_directory("checkpoint-stale");
        let path = directory.join("translation.partial.jsonl");
        let source_segments = segments();
        let (mut checkpoint, _) =
            TranslationCheckpoint::open(path.clone(), &header(), &source_segments)
                .expect("checkpoint should be created");
        checkpoint
            .append_segment(0, &source_segments[0], "Prvni odstavec.")
            .expect("segment should be appended");
        checkpoint.sync().expect("checkpoint should sync");
        drop(checkpoint);

        let mut changed_header = header();
        changed_header.target_locale = "de".to_string();
        let (_checkpoint, restored) =
            TranslationCheckpoint::open(path, &changed_header, &source_segments)
                .expect("stale checkpoint should rotate");
        assert!(restored.iter().all(Option::is_none));
        assert!(fs::read_dir(&directory)
            .expect("test directory should list")
            .flatten()
            .any(|entry| entry.file_name().to_string_lossy().contains(".stale.")));
        fs::remove_dir_all(directory).expect("test directory should be removed");
    }
}
