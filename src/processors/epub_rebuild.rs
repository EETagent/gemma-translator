use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;
use zip::write::FileOptions;
use zip::{ZipArchive, ZipWriter};

#[derive(Debug, Error)]
pub enum RebuildError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Zip(#[from] zip::result::ZipError),
    #[error("EPUB content transformation failed: {0}")]
    Transform(String),
}

pub fn rebuild_epub_with<I: AsRef<Path>, O: AsRef<Path>>(
    input_path: I,
    output_path: O,
    mut replace_html: impl FnMut(&str, &[u8]) -> Result<Option<Vec<u8>>, RebuildError>,
) -> Result<(), RebuildError> {
    let input_path = input_path.as_ref();
    let output_path = output_path.as_ref();

    let tmp_output_path = temporary_output_path(output_path);

    let input_file = File::open(input_path)?;
    let mut archive = ZipArchive::new(input_file)?;

    let write_result: Result<(), RebuildError> = (|| {
        let output_file = File::create(&tmp_output_path)?;
        let mut writer = ZipWriter::new(output_file);

        for i in 0..archive.len() {
            let mut file = archive.by_index(i)?;
            let name = file.name().to_string();

            if file.is_dir() {
                let mut options = FileOptions::default().last_modified_time(file.last_modified());
                if let Some(mode) = file.unix_mode() {
                    options = options.unix_permissions(mode);
                }
                writer.add_directory(&name, options)?;
                continue;
            }

            // Images, fonts, audio, and other unchanged resources can be copied in their
            // already-compressed form. This avoids both a large temporary allocation and an
            // unnecessary decompression/recompression cycle for media-heavy books.
            if !is_html_name(&name) {
                writer.raw_copy_file(file)?;
                continue;
            }

            let mut buffer = Vec::new();
            file.read_to_end(&mut buffer)?;

            let replacement = replace_html(&name, &buffer)?;
            let payload = replacement.as_deref().unwrap_or(&buffer);

            let mut options = FileOptions::default()
                .compression_method(file.compression())
                .last_modified_time(file.last_modified())
                .large_file(payload.len() > u32::MAX as usize);
            if let Some(mode) = file.unix_mode() {
                options = options.unix_permissions(mode);
            }

            writer.start_file(&name, options)?;
            writer.write_all(payload)?;
        }

        let output_file = writer.finish()?;
        output_file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_output_path);
        return Err(err);
    }

    // On macOS/POSIX, renaming a file from the same directory over an existing
    // destination is atomic. In particular, never remove the previous good EPUB
    // before the replacement is ready.
    if let Err(err) = fs::rename(&tmp_output_path, output_path) {
        let _ = fs::remove_file(&tmp_output_path);
        return Err(err.into());
    }

    Ok(())
}

fn is_html_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".html") || lower.ends_with(".xhtml") || lower.ends_with(".htm")
}

fn temporary_output_path(output_path: &Path) -> PathBuf {
    let parent = output_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    parent.join(format!(".{stem}.{pid}.{timestamp}.tmp.epub"))
}

pub fn output_path_with_locale(input_path: &Path, target_locale: &str) -> PathBuf {
    let parent = input_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("book");
    let file_name = format!("{stem}-{target_locale}.epub");
    parent.join(file_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use zip::CompressionMethod;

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

    fn create_epub(path: &Path) {
        let file = File::create(path).expect("test EPUB should be created");
        let mut writer = ZipWriter::new(file);
        writer
            .start_file(
                "mimetype",
                FileOptions::default().compression_method(CompressionMethod::Stored),
            )
            .expect("mimetype entry should start");
        writer
            .write_all(b"application/epub+zip")
            .expect("mimetype should be written");
        writer
            .start_file(
                "chapter.xhtml",
                FileOptions::default().compression_method(CompressionMethod::Deflated),
            )
            .expect("chapter entry should start");
        writer
            .write_all(b"<html><body><p>Hello</p></body></html>")
            .expect("chapter should be written");
        writer.finish().expect("test EPUB should finish");
    }

    #[test]
    fn transformation_failure_preserves_existing_output() {
        let directory = test_directory("rebuild-failure");
        let input = directory.join("input.epub");
        let output = directory.join("output.epub");
        create_epub(&input);
        fs::write(&output, b"previous-good-output").expect("existing output should be written");

        let result = rebuild_epub_with(&input, &output, |_, _| {
            Err(RebuildError::Transform("injected failure".to_string()))
        });

        assert!(matches!(result, Err(RebuildError::Transform(_))));
        assert_eq!(
            fs::read(&output).expect("existing output should remain readable"),
            b"previous-good-output"
        );
        fs::remove_dir_all(directory).expect("test directory should be removed");
    }

    #[test]
    fn successful_rebuild_atomically_replaces_html() {
        let directory = test_directory("rebuild-success");
        let input = directory.join("input.epub");
        let output = directory.join("output.epub");
        create_epub(&input);
        fs::write(&output, b"previous-good-output").expect("existing output should be written");

        rebuild_epub_with(&input, &output, |name, _| {
            assert_eq!(name, "chapter.xhtml");
            Ok(Some(b"<html><body><p>Dobry den</p></body></html>".to_vec()))
        })
        .expect("rebuild should succeed");

        let mut archive = ZipArchive::new(File::open(&output).expect("output should open"))
            .expect("output should be a ZIP");
        assert_eq!(
            archive
                .by_name("mimetype")
                .expect("mimetype should exist")
                .compression(),
            CompressionMethod::Stored
        );
        let mut chapter = String::new();
        archive
            .by_name("chapter.xhtml")
            .expect("chapter should exist")
            .read_to_string(&mut chapter)
            .expect("chapter should be readable");
        assert!(chapter.contains("Dobry den"));
        fs::remove_dir_all(directory).expect("test directory should be removed");
    }
}
