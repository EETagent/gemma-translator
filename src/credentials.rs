use std::env;

use keyring::Entry;

pub const SERVICE: &str = "com.github.EETagent.gemma-translator";

pub const MODAL_KEY_ID_KEY: &str = "remote.modal.token_id";
pub const MODAL_TOKEN_SECRET_KEY: &str = "remote.modal.token_secret";
pub const BEARER_TOKEN_KEY: &str = "remote.bearer.token";

pub const MODAL_KEY_ID_ENV: &str = "MODAL_PROXY_TOKEN_ID";
pub const MODAL_TOKEN_SECRET_ENV: &str = "MODAL_PROXY_TOKEN_SECRET";
pub const BEARER_TOKEN_ENV: &str = "OPENAI_API_KEY";

fn normalized(value: String) -> Option<String> {
    let value = value.trim().to_string();
    if value.is_empty() {
        None
    } else {
        Some(value)
    }
}

fn read_entry(name: &str) -> Option<Entry> {
    Entry::new(SERVICE, name).ok()
}

fn read_from_keyring(name: &str) -> Option<String> {
    read_entry(name)
        .and_then(|entry| entry.get_password().ok())
        .and_then(normalized)
}

fn read_from_environment(var_name: &str) -> Option<String> {
    env::var(var_name).ok().and_then(normalized)
}

pub fn read_preferred(var_name: &str, keyring_key: &str) -> Option<String> {
    read_from_environment(var_name).or_else(|| read_from_keyring(keyring_key))
}

pub fn resolve_credential_value(value: &str, var_name: &str, keyring_key: &str) -> Option<String> {
    let value = value.trim();
    if !value.is_empty() {
        return Some(value.to_string());
    }

    read_preferred(var_name, keyring_key)
}

pub fn read_modal_id() -> Option<String> {
    read_preferred(MODAL_KEY_ID_ENV, MODAL_KEY_ID_KEY)
}

pub fn read_modal_secret() -> Option<String> {
    read_preferred(MODAL_TOKEN_SECRET_ENV, MODAL_TOKEN_SECRET_KEY)
}

pub fn read_bearer_token() -> Option<String> {
    read_preferred(BEARER_TOKEN_ENV, BEARER_TOKEN_KEY)
}

pub fn has_modal_credentials() -> bool {
    read_modal_id().is_some() && read_modal_secret().is_some()
}

pub fn has_bearer_token() -> bool {
    read_bearer_token().is_some()
}

pub fn save_modal_id(value: &str) -> Result<(), String> {
    save_to_keyring(MODAL_KEY_ID_KEY, value)
}

pub fn save_modal_secret(value: &str) -> Result<(), String> {
    save_to_keyring(MODAL_TOKEN_SECRET_KEY, value)
}

pub fn save_bearer_token(value: &str) -> Result<(), String> {
    save_to_keyring(BEARER_TOKEN_KEY, value)
}

pub fn save_to_keyring(name: &str, value: &str) -> Result<(), String> {
    let value = value.trim();
    if value.is_empty() {
        return Ok(());
    }

    let entry = Entry::new(SERVICE, name)
        .map_err(|error| format!("failed to open keyring entry: {error}"))?;
    entry
        .set_password(value)
        .map_err(|error| format!("failed to store secret in keyring: {error}"))
}
