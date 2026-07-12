use crate::translate::{TranslateError, TranslationInput, TranslationTask, Translator};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SrtProcessError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("invalid SRT format: {0}")]
    InvalidFormat(String),
    #[error(transparent)]
    Translate(#[from] crate::translate::TranslateError),
    #[error("subtitle index/timing row is malformed")]
    MalformedCue,
    #[error("translation cancelled")]
    Cancelled,
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("invalid translation checkpoint: {0}")]
    InvalidCheckpoint(String),
}

#[derive(Clone, Debug)]
struct SrtCue {
    index: String,
    timing: String,
    text_lines: Vec<String>,
}

#[derive(Clone, Debug)]
struct CueContext {
    cue_index: usize,
    text: String,
    needs_context: bool,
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
    cue_count: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CheckpointCue {
    index: usize,
    cue_index: usize,
    source_sha256: String,
    translated_lines: Vec<String>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
enum CheckpointRecord {
    Header(CheckpointHeader),
    Cue(CheckpointCue),
}

struct TranslationCheckpoint {
    writer: BufWriter<File>,
    records_since_sync: usize,
}

type RestoredCueLines = Vec<Option<Vec<String>>>;

impl TranslationCheckpoint {
    fn open(
        path: PathBuf,
        expected_header: &CheckpointHeader,
        contexts: &[CueContext],
    ) -> Result<(Self, RestoredCueLines), SrtProcessError> {
        let mut restored = vec![None; contexts.len()];
        let mut write_header = true;
        let mut truncate_to = None;

        if path.exists() {
            match read_checkpoint(&path) {
                Ok((header, saved_cues, valid_bytes)) if header == *expected_header => {
                    let mut valid = true;
                    for saved in saved_cues {
                        let Some(context) = contexts.get(saved.index) else {
                            valid = false;
                            break;
                        };
                        if context.cue_index != saved.cue_index
                            || sha256_bytes(context.text.as_bytes()) != saved.source_sha256
                            || saved.translated_lines.is_empty()
                        {
                            valid = false;
                            break;
                        }
                        restored[saved.index] = Some(saved.translated_lines);
                    }
                    if valid {
                        write_header = false;
                        truncate_to = Some(valid_bytes);
                    } else {
                        restored.fill(None);
                        rotate_stale_checkpoint(&path)?;
                    }
                }
                Ok(_)
                | Err(SrtProcessError::InvalidCheckpoint(_))
                | Err(SrtProcessError::Json(_)) => {
                    rotate_stale_checkpoint(&path)?;
                }
                Err(error) => return Err(error),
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

    fn append_cue(
        &mut self,
        index: usize,
        context: &CueContext,
        translated_lines: &[String],
    ) -> Result<(), SrtProcessError> {
        self.write_record(
            &CheckpointRecord::Cue(CheckpointCue {
                index,
                cue_index: context.cue_index,
                source_sha256: sha256_bytes(context.text.as_bytes()),
                translated_lines: translated_lines.to_vec(),
            }),
            false,
        )
    }

    fn write_record(
        &mut self,
        record: &CheckpointRecord,
        force_sync: bool,
    ) -> Result<(), SrtProcessError> {
        serde_json::to_writer(&mut self.writer, record)?;
        self.writer.write_all(b"\n")?;
        self.writer.flush()?;
        self.records_since_sync += 1;
        if force_sync || self.records_since_sync >= CHECKPOINT_SYNC_INTERVAL {
            self.writer.get_ref().sync_data()?;
            self.records_since_sync = 0;
        }
        Ok(())
    }

    fn sync(&mut self) -> Result<(), SrtProcessError> {
        self.writer.flush()?;
        self.writer.get_ref().sync_data()?;
        self.records_since_sync = 0;
        Ok(())
    }
}

fn read_checkpoint(
    path: &Path,
) -> Result<(CheckpointHeader, Vec<CheckpointCue>, usize), SrtProcessError> {
    let bytes = fs::read(path)?;
    let mut records = Vec::new();
    let mut valid_bytes = 0usize;
    for line in bytes.split_inclusive(|byte| *byte == b'\n') {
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
        Some(CheckpointRecord::Cue(_)) => {
            return Err(SrtProcessError::InvalidCheckpoint(
                "first record is not a checkpoint header".to_string(),
            ));
        }
        None => {
            return Err(SrtProcessError::InvalidCheckpoint(
                "missing checkpoint header".to_string(),
            ));
        }
    };
    let mut cues = Vec::new();
    for record in records.into_iter().skip(1) {
        match record {
            CheckpointRecord::Cue(cue) => cues.push(cue),
            CheckpointRecord::Header(_) => {
                return Err(SrtProcessError::InvalidCheckpoint(
                    "checkpoint contains more than one header".to_string(),
                ));
            }
        }
    }
    Ok((header, cues, valid_bytes))
}

fn checkpoint_path(output_path: &Path) -> PathBuf {
    let parent = output_path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = output_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("translated.srt");
    parent.join(format!(".{file_name}.translation.partial.jsonl"))
}

fn rotate_stale_checkpoint(path: &Path) -> Result<(), SrtProcessError> {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("translation.partial.jsonl");
    fs::rename(
        path,
        path.with_file_name(format!("{file_name}.stale.{timestamp}")),
    )?;
    Ok(())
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

pub fn translate_srt_with_cancel<P, F>(
    translator: &dyn Translator,
    input_path: P,
    source_locale: &str,
    target_locale: &str,
    mut on_progress: F,
    cancel_flag: Option<Arc<AtomicBool>>,
) -> Result<PathBuf, SrtProcessError>
where
    P: AsRef<Path>,
    F: FnMut(usize, usize),
{
    let input_path = input_path.as_ref();
    let content = fs::read_to_string(input_path)?;
    let mut cues = parse_srt(&content)?;

    let contexts = build_cue_contexts(&cues);
    let total = contexts.len();
    let output = output_path_with_locale(input_path, target_locale);
    if total == 0 {
        write_srt_atomically(&output, &content)?;
        return Ok(output);
    }

    let header = CheckpointHeader {
        schema_version: CHECKPOINT_SCHEMA_VERSION,
        input_sha256: sha256_file(input_path)?,
        source_locale: source_locale.to_string(),
        target_locale: target_locale.to_string(),
        translator_signature: translator.checkpoint_signature(),
        cue_count: total,
    };
    let checkpoint_path = checkpoint_path(&output);
    let (mut checkpoint, mut translated_cues) =
        TranslationCheckpoint::open(checkpoint_path.clone(), &header, &contexts)?;
    let mut done = translated_cues.iter().flatten().count();
    if done > 0 {
        on_progress(done, total);
    }

    let pending_indices = translated_cues
        .iter()
        .enumerate()
        .filter_map(|(index, translated)| translated.is_none().then_some(index))
        .collect::<Vec<_>>();
    let batch_size = 24;
    let mut start = 0usize;

    while start < pending_indices.len() {
        if is_cancelled(cancel_flag.as_ref()) {
            checkpoint.sync()?;
            return Err(SrtProcessError::Cancelled);
        }

        let end = usize::min(start + batch_size, pending_indices.len());
        let batch_indices = &pending_indices[start..end];
        let inputs: Vec<TranslationInput> = batch_indices
            .iter()
            .map(|&index| build_translation_input(&contexts[index], &contexts, index))
            .collect();

        let mut callback_error = None;
        let translation_result = {
            let mut on_completed = |offset: usize, raw: &str| {
                let result = (|| {
                    let index = *batch_indices.get(offset).ok_or_else(|| {
                        SrtProcessError::InvalidCheckpoint(
                            "translator returned an invalid completion index".to_string(),
                        )
                    })?;
                    let cue_context = &contexts[index];
                    let value = extract_current_translation(raw)
                        .ok_or(TranslateError::EmptyModelOutput { text_index: index })?;
                    let source_lines = cues[cue_context.cue_index].text_lines.clone();
                    let translated_lines = split_translated_lines(
                        &value,
                        cue_line_count(&cues[cue_context.cue_index]),
                    )
                    .map(|lines| apply_source_formatting(&source_lines, lines))
                    .ok_or(TranslateError::EmptyModelOutput { text_index: index })?;
                    checkpoint.append_cue(index, cue_context, &translated_lines)?;
                    translated_cues[index] = Some(translated_lines);
                    done += 1;
                    on_progress(done, total);
                    Ok::<(), SrtProcessError>(())
                })();
                if let Err(error) = result {
                    callback_error = Some(error);
                    false
                } else {
                    true
                }
            };
            translator.translate(
                TranslationTask::Subtitle,
                &inputs,
                source_locale,
                target_locale,
                cancel_flag.as_ref(),
                &mut on_completed,
            )
        };

        if let Some(error) = callback_error {
            return Err(error);
        }
        match translation_result {
            Ok(_) => {}
            Err(TranslateError::Cancelled) => {
                checkpoint.sync()?;
                return Err(SrtProcessError::Cancelled);
            }
            Err(error) => return Err(error.into()),
        }
        if batch_indices
            .iter()
            .any(|&index| translated_cues[index].is_none())
        {
            return Err(TranslateError::MissingModelOutput.into());
        }

        start = end;
    }

    checkpoint.sync()?;
    drop(checkpoint);
    apply_translations(&mut cues, &contexts, &translated_cues);
    let output_content = serialize_srt(&cues);
    write_srt_atomically(&output, &output_content)?;
    let _ = fs::remove_file(checkpoint_path);
    Ok(output)
}

fn parse_srt(content: &str) -> Result<Vec<SrtCue>, SrtProcessError> {
    let normalized = content.replace("\r\n", "\n");
    let blocks = split_srt_blocks(&normalized);
    let mut cues = Vec::new();

    for block in &blocks {
        let mut lines = block
            .lines()
            .map(str::trim_end)
            .collect::<Vec<_>>()
            .into_iter();

        let Some(index) = lines.next() else {
            continue;
        };
        let Some(timing) = lines.next() else {
            return Err(SrtProcessError::InvalidFormat(
                "Missing timing row in SRT block".to_string(),
            ));
        };

        if index.trim().is_empty() || !timing.contains("-->") {
            return Err(SrtProcessError::MalformedCue);
        }

        let text_lines: Vec<String> = lines.map(str::to_string).collect();

        cues.push(SrtCue {
            index: index.to_string(),
            timing: timing.to_string(),
            text_lines,
        });
    }

    if cues.is_empty() {
        return Err(SrtProcessError::InvalidFormat(
            "No subtitle cues found".to_string(),
        ));
    }

    Ok(cues)
}

fn serialize_srt(cues: &[SrtCue]) -> String {
    let mut out = String::new();
    for cue in cues {
        out.push_str(&cue.index);
        out.push('\n');
        out.push_str(&cue.timing);
        out.push('\n');
        for line in &cue.text_lines {
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
    }
    out
}

fn build_cue_contexts(cues: &[SrtCue]) -> Vec<CueContext> {
    cues.iter()
        .enumerate()
        .filter_map(|(cue_index, cue)| {
            let text = cue
                .text_lines
                .iter()
                .map(|line| line.trim())
                .filter(|line| !line.is_empty())
                .collect::<Vec<&str>>()
                .join("\n");
            if text.is_empty() {
                return None;
            }

            Some(CueContext {
                cue_index,
                needs_context: cue_needs_context(&text),
                text,
            })
        })
        .collect()
}

fn build_translation_input(
    unit: &CueContext,
    units: &[CueContext],
    unit_pos: usize,
) -> TranslationInput {
    if unit.needs_context {
        TranslationInput::subtitle(
            unit.text.clone(),
            unit_pos
                .checked_sub(1)
                .and_then(|index| units.get(index))
                .map(|context| context.text.clone()),
            units.get(unit_pos + 1).map(|context| context.text.clone()),
        )
    } else {
        TranslationInput::subtitle(unit.text.clone(), None, None)
    }
}

fn cue_needs_context(text: &str) -> bool {
    let visible = strip_html_tags(text);
    let word_count = visible.split_whitespace().count();
    if word_count <= 8 {
        return true;
    }

    word_count <= 16 && !ends_sentence(&visible)
}

fn ends_sentence(text: &str) -> bool {
    let trimmed = text.trim_end_matches(|character: char| {
        character.is_whitespace()
            || matches!(character, '"' | '\'' | ')' | ']' | '}' | '”' | '’' | '♪')
    });
    matches!(trimmed.chars().next_back(), Some('.' | '?' | '!' | '…'))
}

fn extract_current_translation(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let lower = trimmed.to_ascii_lowercase();
    if let Some(start) = lower.find("<translated>") {
        let value_start = start + "<translated>".len();
        if let Some(relative_end) = lower[value_start..].find("</translated>") {
            let value = trimmed[value_start..value_start + relative_end].trim();
            return extract_first_code_fence(value)
                .as_deref()
                .map(sanitize_model_output)
                .unwrap_or_else(|| sanitize_model_output(value));
        }
    }

    if let Some(code_block) = extract_first_code_fence(trimmed) {
        return sanitize_model_output(&code_block);
    }

    sanitize_model_output(trimmed)
}

fn extract_first_code_fence(raw: &str) -> Option<String> {
    let mut in_fence = false;
    let mut lines = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            if in_fence {
                let content = lines.join("\n").trim().to_string();
                if !content.is_empty() {
                    return Some(content);
                }
                in_fence = false;
                lines.clear();
                continue;
            }

            in_fence = true;
            continue;
        }

        if in_fence {
            lines.push(line.trim_end().to_string());
        }
    }

    if in_fence {
        let content = lines.join("\n").trim().to_string();
        if !content.is_empty() {
            return Some(content);
        }
    }

    None
}

fn sanitize_model_output(raw: &str) -> Option<String> {
    let mut lines = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("<context_")
            || lower.starts_with("</context_")
            || lower == "<current>"
            || lower == "</current>"
            || lower.starts_with("translate this")
            || lower.starts_with("translate subtitle cues")
            || lower.starts_with("translate only the text inside")
            || lower.starts_with("return only")
            || lower.starts_with("do not output any text outside")
            || lower.starts_with("you are translating")
            || lower == "<translated>"
            || lower == "</translated>"
            || trimmed.starts_with("```")
        {
            continue;
        }

        let without_control_tags = strip_control_tags(trimmed);
        let cleaned = strip_translation_label(without_control_tags.trim());
        if !cleaned.is_empty() {
            lines.push(cleaned.to_string());
        }
    }

    if lines.is_empty() {
        return None;
    }

    Some(lines.join("\n"))
}

fn strip_control_tags(line: &str) -> String {
    let mut cleaned = line.to_string();
    for tag in ["<translated>", "</translated>", "<current>", "</current>"] {
        while let Some(start) = cleaned.to_ascii_lowercase().find(tag) {
            cleaned.replace_range(start..start + tag.len(), "");
        }
    }
    cleaned
}

fn strip_translation_label(line: &str) -> &str {
    let lower = line.to_ascii_lowercase();
    for label in ["translation:", "translated:", "subtitle:"] {
        if lower.starts_with(label) {
            return line[label.len()..].trim_start();
        }
    }
    line
}

fn apply_source_formatting(source_lines: &[String], translated_lines: Vec<String>) -> Vec<String> {
    if source_lines.is_empty() {
        return translated_lines;
    }

    let mut aligned = translated_lines;

    for (idx, line) in aligned.iter_mut().enumerate() {
        let source = source_lines
            .get(idx)
            .map(String::as_str)
            .unwrap_or_else(|| source_lines.last().map(String::as_str).unwrap_or(""));
        *line = preserve_html_tags(source, line);
        *line = preserve_speaker_prefix(source, line);
    }

    let translated_line_count = aligned.len();
    if let Some(last_line) = aligned.last_mut() {
        for source in source_lines.iter().skip(translated_line_count) {
            *last_line = preserve_html_tags(source, last_line);
        }
    }

    aligned
}

fn preserve_speaker_prefix(source: &str, translated: &str) -> String {
    let source_visible = strip_html_tags(source);
    let translated_visible = strip_html_tags(translated);
    let Some(prefix) = speaker_prefix(source_visible.trim_start()) else {
        return translated.to_string();
    };
    if speaker_prefix(translated_visible.trim_start()).is_some() {
        return translated.to_string();
    }

    let insertion = leading_opening_tags_end(translated);
    format!(
        "{}{}{}",
        &translated[..insertion],
        prefix,
        translated[insertion..].trim_start()
    )
}

fn speaker_prefix(text: &str) -> Option<&str> {
    for marker in ["-", "–", "—"] {
        if let Some(rest) = text.strip_prefix(marker) {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                return Some(&text[..prefix_end(text, marker.len())]);
            }
        }
    }

    let colon = text.find(':')?;
    if colon == 0 || colon > 24 {
        return None;
    }
    let name = &text[..colon];
    let has_letter = name.chars().any(char::is_alphabetic);
    let looks_like_name = name
        .chars()
        .all(|character| !character.is_alphabetic() || character.is_uppercase());
    (has_letter && looks_like_name).then(|| &text[..prefix_end(text, colon + 1)])
}

fn prefix_end(text: &str, mut end: usize) -> usize {
    for character in text[end..].chars() {
        if !character.is_whitespace() {
            break;
        }
        end += character.len_utf8();
    }
    end
}

fn preserve_html_tags(source: &str, translated: &str) -> String {
    let source_tags = collect_html_tags(source);
    if source_tags.is_empty() {
        return translated.to_string();
    }

    let translated = restore_equivalent_html_tags(&source_tags, translated);
    let translated_tags = collect_html_tags(&translated);
    let mut consumed = vec![false; translated_tags.len()];
    let mut missing_opening = Vec::new();
    let mut missing_closing = Vec::new();

    for source_tag in source_tags {
        let identity = html_tag_identity(&source_tag);
        if let Some((idx, _)) = translated_tags.iter().enumerate().find(|(idx, tag)| {
            !consumed[*idx] && html_tag_identity(tag).eq_ignore_ascii_case(&identity)
        }) {
            consumed[idx] = true;
        } else if source_tag.starts_with("</") {
            missing_closing.push(source_tag);
        } else {
            missing_opening.push(source_tag);
        }
    }

    if missing_opening.is_empty() && missing_closing.is_empty() {
        return translated;
    }

    format!(
        "{}{}{}",
        missing_opening.concat(),
        translated,
        missing_closing.concat()
    )
}

fn restore_equivalent_html_tags(source_tags: &[String], translated: &str) -> String {
    let translated_tags = collect_html_tag_spans(translated);
    if source_tags.len() != translated_tags.len()
        || source_tags
            .iter()
            .zip(&translated_tags)
            .any(|(source, target)| {
                !html_tag_identity(source).eq_ignore_ascii_case(&html_tag_identity(&target.2))
            })
    {
        return translated.to_string();
    }

    let mut restored = String::with_capacity(translated.len());
    let mut previous_end = 0;
    for (source_tag, (start, end, _)) in source_tags.iter().zip(translated_tags) {
        restored.push_str(&translated[previous_end..start]);
        restored.push_str(source_tag);
        previous_end = end;
    }
    restored.push_str(&translated[previous_end..]);
    restored
}

fn collect_html_tags(text: &str) -> Vec<String> {
    collect_html_tag_spans(text)
        .into_iter()
        .map(|(_, _, tag)| tag)
        .collect()
}

fn collect_html_tag_spans(text: &str) -> Vec<(usize, usize, String)> {
    let mut tags = Vec::new();
    let mut offset = 0;
    while let Some(relative_start) = text[offset..].find('<') {
        let start = offset + relative_start;
        let candidate = &text[start..];
        if let Some(end) = html_tag_end(candidate) {
            tags.push((start, start + end, candidate[..end].to_string()));
            offset = start + end;
        } else {
            offset = start + 1;
        }
    }
    tags
}

fn html_tag_end(candidate: &str) -> Option<usize> {
    if !candidate.starts_with('<') {
        return None;
    }
    let inner_end = candidate.find('>')?;
    let inner = candidate[1..inner_end].trim_start_matches('/').trim_start();
    if !inner.starts_with(char::is_alphabetic) {
        return None;
    }
    Some(inner_end + 1)
}

fn html_tag_identity(tag: &str) -> String {
    let inner = tag.trim_start_matches('<').trim_end_matches('>').trim();
    let closing = inner.starts_with('/');
    let name = inner
        .trim_start_matches('/')
        .split(|character: char| character.is_whitespace() || character == '/')
        .next()
        .unwrap_or("");
    format!("{}{name}", if closing { "/" } else { "" })
}

fn strip_html_tags(text: &str) -> String {
    let mut visible = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('<') {
        visible.push_str(&rest[..start]);
        let candidate = &rest[start..];
        if let Some(end) = html_tag_end(candidate) {
            rest = &candidate[end..];
        } else {
            visible.push('<');
            rest = &candidate[1..];
        }
    }
    visible.push_str(rest);
    visible
}

fn leading_opening_tags_end(text: &str) -> usize {
    let mut offset = text.len() - text.trim_start().len();
    while let Some(end) = html_tag_end(&text[offset..]) {
        if text[offset..].starts_with("</") {
            break;
        }
        offset += end;
    }
    offset
}

fn apply_translations(
    cues: &mut [SrtCue],
    units: &[CueContext],
    translated_lines: &[Option<Vec<String>>],
) {
    for (idx, unit) in units.iter().enumerate() {
        let Some(translated) = translated_lines.get(idx).and_then(|v| v.as_ref()) else {
            continue;
        };

        if let Some(cue) = cues.get_mut(unit.cue_index) {
            cue.text_lines = translated.clone();
        }
    }
}

fn cue_line_count(cue: &SrtCue) -> usize {
    cue.text_lines
        .iter()
        .filter(|line| !line.trim().is_empty())
        .count()
        .max(1)
}

fn split_translated_lines(text: &str, max_lines: usize) -> Option<Vec<String>> {
    let lines = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect::<Vec<String>>();

    if lines.is_empty() {
        return None;
    }

    let max_lines = max_lines.max(1);
    if lines.len() == max_lines {
        return Some(lines);
    }

    let merged = lines.join(" ");
    Some(reflow_text(&merged, max_lines))
}

fn reflow_text(text: &str, max_lines: usize) -> Vec<String> {
    let words = text.split_whitespace().collect::<Vec<_>>();
    let dialogue_breaks = words
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(idx, word)| is_dialogue_marker(word).then_some(idx))
        .collect::<Vec<_>>();
    if !dialogue_breaks.is_empty() && dialogue_breaks.len() < max_lines {
        let mut lines = Vec::with_capacity(dialogue_breaks.len() + 1);
        let mut start = 0;
        for end in dialogue_breaks {
            lines.push(words[start..end].join(" "));
            start = end;
        }
        lines.push(words[start..].join(" "));
        return lines;
    }

    let visible_words = words
        .iter()
        .filter(|word| {
            let visible = strip_html_tags(word);
            !visible.is_empty() && !matches!(visible.as_str(), "-" | "–" | "—")
        })
        .count();
    let line_count = max_lines.min(visible_words.max(1));
    if line_count == 1 || words.len() <= 1 {
        return vec![words.join(" ")];
    }

    let mut lines = Vec::with_capacity(line_count);
    let mut start = 0;
    for line_index in 0..line_count - 1 {
        let lines_left = line_count - line_index;
        let max_end = words.len() - (lines_left - 1);
        let remaining_length = visible_text_length(&words[start..]);
        let target = remaining_length.div_ceil(lines_left);
        let mut end = start + 1;
        let mut current_length = visible_text_length(&words[start..end]);

        while end < max_end {
            let next_length = visible_text_length(&words[start..end + 1]);
            if current_length.abs_diff(target) <= next_length.abs_diff(target) {
                break;
            }
            end += 1;
            current_length = next_length;
        }

        lines.push(words[start..end].join(" "));
        start = end;
    }
    lines.push(words[start..].join(" "));
    lines
}

fn is_dialogue_marker(word: &str) -> bool {
    matches!(strip_html_tags(word).as_str(), "-" | "–" | "—")
}

fn visible_text_length(words: &[&str]) -> usize {
    words
        .iter()
        .map(|word| strip_html_tags(word).chars().count())
        .sum::<usize>()
        + words.len().saturating_sub(1)
}

fn split_srt_blocks(normalized: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut current = Vec::new();

    for line in normalized.lines() {
        if line.trim().is_empty() {
            if !current.is_empty() {
                blocks.push(current.join("\n"));
                current.clear();
            }
            continue;
        }
        current.push(line.to_string());
    }

    if !current.is_empty() {
        blocks.push(current.join("\n"));
    }

    blocks
}

fn is_cancelled(flag: Option<&Arc<AtomicBool>>) -> bool {
    flag.map(|f| !f.load(Ordering::SeqCst)).unwrap_or(false)
}

fn output_path_with_locale(input_path: &Path, target_locale: &str) -> PathBuf {
    let parent = input_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("subtitles");
    parent.join(format!("{stem}-{target_locale}.srt"))
}

fn write_srt_atomically(output_path: &Path, content: &str) -> Result<(), std::io::Error> {
    let parent = output_path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = output_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("translated.srt");
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let temporary_path = parent.join(format!(".{file_name}.tmp.{timestamp}"));
    let result = (|| {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary_path)?;
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        fs::rename(&temporary_path, output_path)?;
        if let Ok(directory) = File::open(parent) {
            let _ = directory.sync_all();
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary_path);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct FakeTranslator {
        cancel_after: Option<usize>,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl Translator for FakeTranslator {
        fn translate(
            &self,
            _task: TranslationTask,
            inputs: &[TranslationInput],
            _source_locale: &str,
            _target_locale: &str,
            _cancel_flag: Option<&Arc<AtomicBool>>,
            on_completed: &mut dyn FnMut(usize, &str) -> bool,
        ) -> Result<Vec<String>, TranslateError> {
            let mut outputs = Vec::with_capacity(inputs.len());
            for (index, input) in inputs.iter().enumerate() {
                self.seen.lock().unwrap().push(input.text.clone());
                let translated = format!("T: {}", input.text);
                if !on_completed(index, &translated) {
                    return Err(TranslateError::CompletionAborted);
                }
                outputs.push(translated);
                if self.cancel_after.is_some_and(|limit| index + 1 >= limit) {
                    return Err(TranslateError::Cancelled);
                }
            }
            Ok(outputs)
        }

        fn checkpoint_signature(&self) -> String {
            "fake-translator-v1".to_string()
        }
    }

    #[test]
    fn short_subtitle_input_carries_context_separately() {
        let contexts = vec![
            CueContext {
                cue_index: 0,
                text: "Before".to_string(),
                needs_context: false,
            },
            CueContext {
                cue_index: 1,
                text: "What?".to_string(),
                needs_context: true,
            },
            CueContext {
                cue_index: 2,
                text: "After".to_string(),
                needs_context: false,
            },
        ];

        let input = build_translation_input(&contexts[1], &contexts, 1);
        assert_eq!(input.text, "What?");
        assert_eq!(input.previous_context.as_deref(), Some("Before"));
        assert_eq!(input.next_context.as_deref(), Some("After"));
        assert!(!input.text.contains("<context_prev>"));
    }

    #[test]
    fn long_subtitle_input_does_not_attach_context() {
        let contexts = vec![CueContext {
            cue_index: 0,
            text: "This complete subtitle sentence clearly stands on its own.".to_string(),
            needs_context: false,
        }];
        let input = build_translation_input(&contexts[0], &contexts, 0);
        assert_eq!(input.previous_context, None);
        assert_eq!(input.next_context, None);
    }

    #[test]
    fn incomplete_cues_beyond_four_words_receive_context() {
        assert!(cue_needs_context("and then we went back to the old house"));
        assert!(!cue_needs_context(
            "This complete subtitle sentence clearly stands on its own."
        ));
    }

    #[test]
    fn cleanup_keeps_valid_subtitle_html() {
        let raw = "<translated>\n<i>Hola, <b>mundo</b>.</i>\n</translated>";
        assert_eq!(
            extract_current_translation(raw).as_deref(),
            Some("<i>Hola, <b>mundo</b>.</i>")
        );
    }

    #[test]
    fn cleanup_does_not_turn_empty_output_back_into_source() {
        assert_eq!(sanitize_model_output("```\n```"), None);
        assert_eq!(
            extract_current_translation("<translated></translated>"),
            None
        );
    }

    #[test]
    fn cleanup_removes_an_unclosed_model_wrapper_without_losing_text() {
        assert_eq!(
            extract_current_translation("<translated><i>Hola.</i>").as_deref(),
            Some("<i>Hola.</i>")
        );
    }

    #[test]
    fn reflow_preserves_every_translated_word() {
        let lines = split_translated_lines("Uno dos\ntres cuatro\ncinco seis", 2).unwrap();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines.join(" "), "Uno dos tres cuatro cinco seis");
        assert!(lines.iter().all(|line| !line.is_empty()));
    }

    #[test]
    fn single_line_translation_is_balanced_for_multiline_cue() {
        let lines = split_translated_lines("One two three four five six", 2).unwrap();
        assert_eq!(lines, vec!["One two three", "four five six"]);
    }

    #[test]
    fn merged_dialogue_is_reflowed_at_speaker_markers() {
        let lines = split_translated_lines("- Hello there - General Kenobi", 2).unwrap();
        assert_eq!(lines, vec!["- Hello there", "- General Kenobi"]);
    }

    #[test]
    fn multiline_dialogue_and_spanning_italics_are_restored() {
        let source = vec![
            "<i>- Hello there".to_string(),
            "- General Kenobi.</i>".to_string(),
        ];
        let translated = vec!["Hola.".to_string(), "General Kenobi.".to_string()];

        assert_eq!(
            apply_source_formatting(&source, translated),
            vec!["<i>- Hola.", "- General Kenobi.</i>"]
        );
    }

    #[test]
    fn spanning_tags_survive_a_shorter_translation() {
        let source = vec!["<i>Hello".to_string(), "world.</i>".to_string()];
        assert_eq!(
            apply_source_formatting(&source, vec!["Bonjour.".to_string()]),
            vec!["<i>Bonjour.</i>"]
        );
    }

    #[test]
    fn named_speaker_prefix_is_preserved_inside_tags() {
        let source = vec!["<i>ALICE: Hello.</i>".to_string()];
        let translated = vec!["Bonjour.".to_string()];
        assert_eq!(
            apply_source_formatting(&source, translated),
            vec!["<i>ALICE: Bonjour.</i>"]
        );
    }

    #[test]
    fn source_html_attributes_are_restored() {
        assert_eq!(
            preserve_html_tags(
                "<font color=\"yellow\">Hello.</font>",
                "<font>Bonjour.</font>"
            ),
            "<font color=\"yellow\">Bonjour.</font>"
        );
    }

    #[test]
    fn parser_and_serializer_keep_multiline_cues() {
        let input = "1\r\n00:00:01,000 --> 00:00:03,000\r\n<i>First line\r\nsecond line</i>\r\n";
        let cues = parse_srt(input).unwrap();
        assert_eq!(cues[0].text_lines, vec!["<i>First line", "second line</i>"]);
        assert!(serialize_srt(&cues).contains("<i>First line\nsecond line</i>\n"));
    }

    #[test]
    fn cancelled_translation_resumes_from_jsonl_checkpoint() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let input_path = std::env::temp_dir().join(format!("gemma-srt-resume-{nonce}.srt"));
        let source = "1\n00:00:01,000 --> 00:00:02,000\nHello.\n\n2\n00:00:03,000 --> 00:00:04,000\nHow are you?\n\n3\n00:00:05,000 --> 00:00:06,000\nGoodbye.\n";
        fs::write(&input_path, source).unwrap();
        let output_path = output_path_with_locale(&input_path, "cs");
        let partial_path = checkpoint_path(&output_path);

        let first_seen = Arc::new(Mutex::new(Vec::new()));
        let first = FakeTranslator {
            cancel_after: Some(1),
            seen: first_seen.clone(),
        };
        let result = translate_srt_with_cancel(
            &first,
            &input_path,
            "en-US",
            "cs",
            |_, _| {},
            Some(Arc::new(AtomicBool::new(true))),
        );
        assert!(matches!(result, Err(SrtProcessError::Cancelled)));
        assert_eq!(first_seen.lock().unwrap().as_slice(), ["Hello."]);
        assert!(partial_path.exists());

        let second_seen = Arc::new(Mutex::new(Vec::new()));
        let second = FakeTranslator {
            cancel_after: None,
            seen: second_seen.clone(),
        };
        let resumed_output = translate_srt_with_cancel(
            &second,
            &input_path,
            "en-US",
            "cs",
            |_, _| {},
            Some(Arc::new(AtomicBool::new(true))),
        )
        .unwrap();
        assert_eq!(resumed_output, output_path);
        assert_eq!(
            second_seen.lock().unwrap().as_slice(),
            ["How are you?", "Goodbye."]
        );
        let translated = fs::read_to_string(&output_path).unwrap();
        assert!(translated.contains("T: Hello."));
        assert!(translated.contains("T: How are you?"));
        assert!(translated.contains("T: Goodbye."));
        assert!(!partial_path.exists());

        let _ = fs::remove_file(input_path);
        let _ = fs::remove_file(output_path);
    }
}
