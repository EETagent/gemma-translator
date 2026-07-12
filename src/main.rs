mod credentials;
mod locale;
mod processors;
mod translate;
mod ui;

use clap::{Parser, ValueEnum};
use std::env;
use std::sync::Arc;
use std::time::Duration;

use crate::credentials::{
    read_preferred, BEARER_TOKEN_ENV, MODAL_KEY_ID_ENV, MODAL_TOKEN_SECRET_ENV,
};
use translate::{
    LocalTranslator, RemoteAuth, RemoteConfig, RemotePromptFormat, RemoteTranslator,
    SharedTranslator, TranslationInput, TranslationTask,
};

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() > 1 && args[1] == "--test" {
        match CliTestArgs::try_parse_from(
            std::iter::once("gemma-translator --test").chain(args[2..].iter().map(String::as_str)),
        ) {
            Ok(options) => {
                if let Err(error) = run_cli_test(options) {
                    eprintln!("error: {error}");
                    std::process::exit(1);
                }
                return;
            }
            Err(error) => {
                let code = error.exit_code();
                let _ = error.print();
                std::process::exit(code);
            }
        }
    }

    use cacao::appkit::App;
    App::new(
        "com.github.EETagent.gemma-translator",
        ui::app::TranslatorApp::new(),
    )
    .run();
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum CliBackend {
    #[default]
    Local,
    Openai,
    Vllm,
    Sglang,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum CliAuth {
    #[default]
    Auto,
    None,
    Bearer,
    Modal,
}

#[derive(Debug, Parser)]
#[command(about = "Test local or remote TranslateGemma inference")]
struct CliTestArgs {
    #[arg(long, value_enum, default_value_t)]
    backend: CliBackend,
    #[arg(long, help = "Remote base URL or /v1/chat/completions URL")]
    url: Option<String>,
    #[arg(long, value_enum, default_value_t, help = "Remote authentication mode")]
    auth: CliAuth,
    #[arg(
        long,
        help = "Served model name (backend-specific default when omitted)"
    )]
    model: Option<String>,
    #[arg(long, default_value = "en-US")]
    source: String,
    #[arg(long, default_value = "cs")]
    target: String,
    #[arg(long, default_value_t = 512)]
    max_tokens: u32,
    #[arg(
        long,
        default_value_t = 2048,
        help = "Backend context window in tokens"
    )]
    context_tokens: u32,
    #[arg(long, default_value_t = 4)]
    concurrency: usize,
    #[arg(long, default_value_t = 1200)]
    startup_timeout: u64,
    #[arg(long, default_value_t = 600)]
    request_timeout: u64,
    #[arg(long = "header", value_parser = parse_header, help = "Additional `Name: Value` header")]
    headers: Vec<(String, String)>,
    #[arg(trailing_var_arg = true)]
    text: Vec<String>,
}

fn run_cli_test(args: CliTestArgs) -> Result<(), String> {
    println!("=== Gemma Translator CLI Test ===\n");

    let translator: SharedTranslator = match args.backend {
        CliBackend::Local => {
            println!("Loading local model...");
            Arc::new(
                LocalTranslator::new(ui::app::preferred_memory_preset())
                    .map_err(|error| format!("failed to initialize local translator: {error}"))?,
            )
        }
        CliBackend::Openai | CliBackend::Vllm | CliBackend::Sglang => {
            let url = args.url.clone().ok_or_else(|| {
                format!("--url is required with --backend {:?}", args.backend).to_lowercase()
            })?;
            let format = match args.backend {
                CliBackend::Openai => RemotePromptFormat::OpenAi,
                CliBackend::Vllm => RemotePromptFormat::Vllm,
                CliBackend::Sglang => RemotePromptFormat::Sglang,
                CliBackend::Local => unreachable!(),
            };
            let mut config = RemoteConfig::new(url.clone(), format);
            config.model = args.model.clone().unwrap_or_else(|| match args.backend {
                CliBackend::Openai => "gpt-4o-mini".to_string(),
                CliBackend::Vllm | CliBackend::Sglang => "translategemma-27b-it".to_string(),
                CliBackend::Local => unreachable!(),
            });
            config.max_tokens = args.max_tokens;
            config.context_tokens = args.context_tokens;
            config.concurrency = args.concurrency;
            config.startup_timeout = Duration::from_secs(args.startup_timeout);
            config.request_timeout = Duration::from_secs(args.request_timeout);
            config.extra_headers = args.headers.clone();
            config.auth = remote_auth_from_environment(args.auth, &url)?;
            println!("Using remote {} endpoint...", format.as_str());
            RemoteTranslator::shared(config)
                .map_err(|error| format!("failed to initialize remote translator: {error}"))?
        }
    };
    println!("Translator ready.\n");

    let test_texts = if args.text.is_empty() {
        vec![
            "Hello, world!".to_string(),
            "The quick brown fox jumps over the lazy dog.".to_string(),
            "How are you today?".to_string(),
            "This is a test of the translation system.".to_string(),
        ]
    } else {
        vec![args.text.join(" ")]
    };
    let inputs = test_texts
        .iter()
        .cloned()
        .map(TranslationInput::text)
        .collect::<Vec<_>>();
    let mut on_completed = |_: usize, _: &str| true;
    let translated = translator
        .translate(
            TranslationTask::Epub,
            &inputs,
            &args.source,
            &args.target,
            None,
            &mut on_completed,
        )
        .map_err(|error| format!("translation failed: {error}"))?;

    for (text, translated) in test_texts.iter().zip(translated.iter()) {
        println!("Original: {}", text);
        println!("{}: {}\n", args.target, translated);
    }

    Ok(())
}

fn parse_header(value: &str) -> Result<(String, String), String> {
    let (name, value) = value
        .split_once(':')
        .ok_or_else(|| "header must use `Name: Value` format".to_string())?;
    let name = name.trim();
    let value = value.trim();
    if name.is_empty() || value.is_empty() {
        return Err("header name and value must not be empty".to_string());
    }
    Ok((name.to_string(), value.to_string()))
}

fn remote_auth_from_environment(mode: CliAuth, url: &str) -> Result<RemoteAuth, String> {
    let modal_key = read_preferred(MODAL_KEY_ID_ENV, credentials::MODAL_KEY_ID_KEY);
    let modal_secret = read_preferred(MODAL_TOKEN_SECRET_ENV, credentials::MODAL_TOKEN_SECRET_KEY);
    let bearer = read_preferred(BEARER_TOKEN_ENV, credentials::BEARER_TOKEN_KEY);
    let modal_host = reqwest::Url::parse(url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
        .is_some_and(|host| host.ends_with(".modal.direct") || host.ends_with(".modal.run"));

    match mode {
        CliAuth::None => Ok(RemoteAuth::None),
        CliAuth::Bearer => bearer
            .map(RemoteAuth::Bearer)
            .ok_or_else(|| "set OPENAI_API_KEY for bearer authentication".to_string()),
        CliAuth::Modal => match (modal_key, modal_secret) {
            (Some(key), Some(secret)) => Ok(RemoteAuth::Modal { key, secret }),
            _ => Err("set both MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET".to_string()),
        },
        CliAuth::Auto if modal_host => match (modal_key, modal_secret) {
            (Some(key), Some(secret)) => Ok(RemoteAuth::Modal { key, secret }),
            (Some(_), None) | (None, Some(_)) => {
                Err("set both MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET".to_string())
            }
            (None, None) => Ok(RemoteAuth::None),
        },
        CliAuth::Auto => Ok(bearer.map_or(RemoteAuth::None, RemoteAuth::Bearer)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_remote_backend_and_positional_text() {
        let args = CliTestArgs::try_parse_from([
            "test",
            "--backend",
            "sglang",
            "--url",
            "https://example.com",
            "Hello",
            "world",
        ])
        .unwrap();
        assert_eq!(args.backend, CliBackend::Sglang);
        assert_eq!(args.url.as_deref(), Some("https://example.com"));
        assert_eq!(args.text, ["Hello", "world"]);
    }

    #[test]
    fn header_parser_keeps_colons_in_the_value() {
        assert_eq!(
            parse_header("Authorization: Token:part").unwrap(),
            ("Authorization".to_string(), "Token:part".to_string())
        );
        assert!(parse_header("missing separator").is_err());
    }
}
