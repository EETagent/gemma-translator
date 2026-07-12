use cacao::appkit::menu::{Menu, MenuItem};
use cacao::appkit::window::Window;
use cacao::appkit::window::{WindowConfig, WindowDelegate, WindowStyle};
use cacao::appkit::SecureTextField;
use cacao::appkit::{App, AppDelegate};
use cacao::button::{BezelStyle, Button};
use cacao::color::Color;
use cacao::control::{Control, ControlSize};
use cacao::defaults::{UserDefaults, Value};
use cacao::events::EventModifierFlag;
use cacao::foundation::id;
use cacao::input::TextField;
use cacao::layout::{Layout, LayoutConstraint};
use cacao::notification_center::Dispatcher;
use cacao::objc::{class, msg_send};
use cacao::select::Select;
use cacao::text::{Font, Label};
use cacao::url::Url;
use cacao::view::View;
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::credentials::{
    has_bearer_token, has_modal_credentials, read_bearer_token, read_modal_id, read_modal_secret,
    resolve_credential_value, save_bearer_token, save_modal_id, save_modal_secret,
    BEARER_TOKEN_ENV, BEARER_TOKEN_KEY, MODAL_KEY_ID_ENV, MODAL_KEY_ID_KEY, MODAL_TOKEN_SECRET_ENV,
    MODAL_TOKEN_SECRET_KEY,
};
use crate::translate::{
    LocalTranslator, MemoryPreset, RemoteAuth, RemoteConfig, RemotePromptFormat, RemoteTranslator,
    SharedTranslator,
};
use crate::ui::mycacao::alert::Alert;
use crate::ui::mycacao::dock_progress::DockProgress;
use crate::ui::views::translation_view::TranslationView;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum BackendKind {
    #[default]
    Local,
    OpenAi,
    Vllm,
    Sglang,
}

impl BackendKind {
    const ALL: [Self; 4] = [Self::Local, Self::OpenAi, Self::Vllm, Self::Sglang];

    const fn label(self) -> &'static str {
        match self {
            Self::Local => "Local",
            Self::OpenAi => "OpenAI-compatible",
            Self::Vllm => "TranslateGemma (vLLM)",
            Self::Sglang => "TranslateGemma (SGLang)",
        }
    }

    const fn defaults_value(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::OpenAi => "openai",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum AuthKind {
    #[default]
    None,
    Modal,
    Bearer,
}

impl AuthKind {
    const ALL: [Self; 3] = [Self::None, Self::Modal, Self::Bearer];

    const fn label(self) -> &'static str {
        match self {
            Self::None => "No auth",
            Self::Modal => "Modal",
            Self::Bearer => "Bearer",
        }
    }

    const fn defaults_value(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Modal => "modal",
            Self::Bearer => "bearer",
        }
    }
}

#[derive(Clone)]
enum BackendLoadConfig {
    Local(MemoryPreset),
    Remote(RemoteConfig),
}

#[derive(Debug)]
pub enum AppMessage {
    ShowOpenPanel,
    OpenFile(PathBuf),
    TranslationProgress { completed: usize, total: usize },
    TranslationStarted,
    TranslationComplete(Result<PathBuf, String>),
    CancelTranslation,
    ModelLoaded,
    ModelLoadFailed(String),
    MemoryPresetChanged(MemoryPreset),
    BackendSelectionChanged(usize),
    AuthSelectionChanged(usize),
    ApplyBackendSettings,
    ContextSelectionChanged(usize),
    ShowSettings,
}

pub struct TranslatorApp {
    window: Window<AppWindowDelegate>,
    content_view: View,
    settings_window: Window,
    settings_view: View,
    translation_view: TranslationView,
    backend_label: Label,
    backend_select: Select,
    endpoint_field: TextField,
    model_field: TextField,
    auth_select: Select,
    auth_key_field: TextField,
    auth_secret_field: SecureTextField,
    apply_backend_button: Button,
    context_label: Label,
    context_select: Select,
    memory_label: Label,
    memory_select: Select,
    memory_detail: Label,
    memory_preset: Cell<MemoryPreset>,
    backend_kind: Cell<BackendKind>,
    active_backend_kind: Cell<Option<BackendKind>>,
    auth_kind: Cell<AuthKind>,
    context_tokens: Cell<u32>,
    translator_loading: Cell<bool>,
    load_generation: Arc<AtomicU64>,
    model_state: Arc<Mutex<Option<SharedTranslator>>>,
    dock_progress: RefCell<Option<DockProgress>>,
}

struct AppWindowDelegate {
    is_translating: Arc<AtomicBool>,
}

impl WindowDelegate for AppWindowDelegate {
    const NAME: &'static str = "TranslatorWindowDelegate";

    fn should_close(&self) -> bool {
        if !self.is_translating.load(Ordering::SeqCst) {
            return true;
        }

        let alert = Alert::new(
            "Translation in progress",
            "Closing the window will cancel translation. Completed units are saved for resume.",
        );
        let result = alert.show_with_cancel("Close", "Cancel");
        if result.confirmed {
            App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::CancelTranslation);
            true
        } else {
            false
        }
    }
}

impl TranslatorApp {
    pub fn new() -> Self {
        let content_view = View::new();
        let settings_view = View::new();
        let mut settings_config = WindowConfig::default();
        settings_config.set_initial_dimensions(180., 180., 700., 300.);
        settings_config.set_styles(&[WindowStyle::Closable, WindowStyle::Titled]);
        let settings_window = Window::new(settings_config);
        let translation_view = TranslationView::new();
        let backend_kind = preferred_backend_kind();
        let auth_kind = preferred_auth_kind();
        let backend_label = Label::default();
        let mut backend_select = Select::new();
        for backend in BackendKind::ALL {
            backend_select.add_item(backend.label());
        }
        backend_select.set_selected_index(backend_kind_index(backend_kind) as i64);
        backend_select.set_action(|sender| {
            let index: i64 = unsafe { msg_send![sender, indexOfSelectedItem] };
            if index >= 0 {
                App::<TranslatorApp, AppMessage>::dispatch_main(
                    AppMessage::BackendSelectionChanged(index as usize),
                );
            }
        });
        let endpoint_field = TextField::new();
        endpoint_field.set_uses_single_line(true);
        endpoint_field.set_placeholder_text("https://your-server.modal.direct");
        endpoint_field.set_text(&preferred_string(API_URL_DEFAULTS_KEY, ""));
        let model_field = TextField::new();
        model_field.set_uses_single_line(true);
        model_field.set_placeholder_text("Model");
        let default_model = match backend_kind {
            BackendKind::OpenAi => "gpt-4o-mini",
            BackendKind::Vllm | BackendKind::Sglang => "translategemma-27b-it",
            BackendKind::Local => "",
        };
        model_field.set_text(&preferred_string(API_MODEL_DEFAULTS_KEY, default_model));
        let mut auth_select = Select::new();
        for auth in AuthKind::ALL {
            auth_select.add_item(auth.label());
        }
        auth_select.set_selected_index(auth_kind_index(auth_kind) as i64);
        auth_select.set_action(|sender| {
            let index: i64 = unsafe { msg_send![sender, indexOfSelectedItem] };
            if index >= 0 {
                App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::AuthSelectionChanged(
                    index as usize,
                ));
            }
        });
        let auth_key_field = TextField::new();
        auth_key_field.set_uses_single_line(true);
        auth_key_field.set_placeholder_text("Modal key (wk-...)");
        let auth_secret_field = SecureTextField::new();
        auth_secret_field.set_uses_single_line(true);
        auth_secret_field.set_placeholder_text("Modal secret (ws-...)");
        if let Some(key) = read_modal_id() {
            auth_key_field.set_text(&key);
        }
        match auth_kind {
            AuthKind::Modal => {
                if let Some(secret) = read_modal_secret() {
                    auth_secret_field.set_text(&secret);
                }
            }
            AuthKind::Bearer => {
                if let Some(token) = read_bearer_token() {
                    auth_secret_field.set_text(&token);
                }
            }
            AuthKind::None => {}
        }
        let mut apply_backend_button = Button::new("Apply");
        apply_backend_button.set_bezel_style(BezelStyle::Rounded);
        apply_backend_button.set_action(|_| {
            App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::ApplyBackendSettings);
        });
        let context_tokens = preferred_context_tokens();
        let context_label = Label::default();
        let mut context_select = Select::new();
        for tokens in CONTEXT_TOKEN_OPTIONS {
            context_select.add_item(&format!("{}K", tokens / 1024));
        }
        context_select.set_selected_index(context_tokens_index(context_tokens) as i64);
        context_select.set_action(|sender| {
            let index: i64 = unsafe { msg_send![sender, indexOfSelectedItem] };
            if index >= 0 {
                App::<TranslatorApp, AppMessage>::dispatch_main(
                    AppMessage::ContextSelectionChanged(index as usize),
                );
            }
        });
        let memory_preset = preferred_memory_preset();
        let memory_label = Label::default();
        let mut memory_select = Select::new();
        let memory_detail = Label::default();
        for preset in MemoryPreset::ALL {
            memory_select.add_item(&format!("{} GB", preset.ram_gb()));
        }
        memory_select.set_selected_index(memory_preset_index(memory_preset) as i64);
        memory_select.set_action(|sender| {
            let index: i64 = unsafe { msg_send![sender, indexOfSelectedItem] };
            if let Some(preset) = MemoryPreset::ALL.get(index.max(0) as usize).copied() {
                App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::MemoryPresetChanged(
                    preset,
                ));
            }
        });
        let window_delegate = AppWindowDelegate {
            is_translating: translation_view.is_translating_flag(),
        };

        Self {
            window: Window::with(WindowConfig::default(), window_delegate),
            content_view,
            settings_window,
            settings_view,
            translation_view,
            backend_label,
            backend_select,
            endpoint_field,
            model_field,
            auth_select,
            auth_key_field,
            auth_secret_field,
            apply_backend_button,
            context_label,
            context_select,
            memory_label,
            memory_select,
            memory_detail,
            memory_preset: Cell::new(memory_preset),
            backend_kind: Cell::new(backend_kind),
            active_backend_kind: Cell::new(None),
            auth_kind: Cell::new(auth_kind),
            context_tokens: Cell::new(context_tokens),
            translator_loading: Cell::new(false),
            load_generation: Arc::new(AtomicU64::new(0)),
            model_state: Arc::new(Mutex::new(None)),
            dock_progress: RefCell::new(None),
        }
    }

    fn set_dock_progress(&self, progress: Option<f64>) {
        let dock_progress = self.dock_progress.borrow();
        let Some(dock_progress) = dock_progress.as_ref() else {
            return;
        };

        match progress {
            Some(progress) => dock_progress.set_progress(progress),
            None => dock_progress.hide(),
        }
    }

    fn update_memory_detail(&self) {
        let preset = self.memory_preset.get();
        self.memory_detail.set_text(format!(
            "{}K context, {} parallel translations",
            preset.context_size() / 1024,
            preset.max_seq_batch().saturating_sub(1)
        ));
    }

    fn is_translating(&self) -> bool {
        self.translation_view
            .is_translating_flag()
            .load(Ordering::SeqCst)
    }

    fn update_backend_controls(&self) {
        let available = !self.is_translating() && !self.translator_loading.get();
        let remote = self.backend_kind.get() != BackendKind::Local;
        self.backend_select.set_enabled(available);
        self.endpoint_field.set_enabled(available && remote);
        self.model_field.set_enabled(available && remote);
        self.auth_select.set_enabled(available && remote);
        self.context_select.set_enabled(available && remote);
        self.apply_backend_button.set_enabled(available);
        self.memory_select
            .set_enabled(available && self.backend_kind.get() == BackendKind::Local);

        let auth = self.auth_kind.get();
        self.auth_key_field
            .set_enabled(available && remote && auth == AuthKind::Modal);
        self.auth_secret_field
            .set_enabled(available && remote && auth != AuthKind::None);
        self.auth_key_field
            .set_placeholder_text("Modal key (wk-...)");
        self.auth_secret_field.set_placeholder_text(match auth {
            AuthKind::None => "No credentials",
            AuthKind::Modal => "Modal secret (ws-...)",
            AuthKind::Bearer => "Bearer token",
        });
    }

    fn selected_backend_config(&self) -> Result<BackendLoadConfig, String> {
        match self.backend_kind.get() {
            BackendKind::Local => Ok(BackendLoadConfig::Local(self.memory_preset.get())),
            BackendKind::OpenAi | BackendKind::Vllm | BackendKind::Sglang => {
                let url = self.endpoint_field.get_value().trim().to_string();
                let model = self.model_field.get_value().trim().to_string();
                if url.is_empty() {
                    return Err("API endpoint URL must not be empty".to_string());
                }
                if model.is_empty() {
                    return Err("API model name must not be empty".to_string());
                }
                let auth = match self.auth_kind.get() {
                    AuthKind::None => RemoteAuth::None,
                    AuthKind::Modal => {
                        let key = resolve_credential_value(
                            &self.auth_key_field.get_value(),
                            MODAL_KEY_ID_ENV,
                            MODAL_KEY_ID_KEY,
                        )
                        .ok_or_else(|| "Modal key is required".to_string())?;
                        let secret = resolve_credential_value(
                            &self.auth_secret_field.get_value(),
                            MODAL_TOKEN_SECRET_ENV,
                            MODAL_TOKEN_SECRET_KEY,
                        )
                        .ok_or_else(|| "Modal secret is required".to_string())?;
                        RemoteAuth::Modal { key, secret }
                    }
                    AuthKind::Bearer => {
                        let token = resolve_credential_value(
                            &self.auth_secret_field.get_value(),
                            BEARER_TOKEN_ENV,
                            BEARER_TOKEN_KEY,
                        )
                        .ok_or_else(|| "Bearer token is required".to_string())?;
                        RemoteAuth::Bearer(token)
                    }
                };
                let prompt_format = match self.backend_kind.get() {
                    BackendKind::OpenAi => RemotePromptFormat::OpenAi,
                    BackendKind::Vllm => RemotePromptFormat::Vllm,
                    BackendKind::Sglang => RemotePromptFormat::Sglang,
                    BackendKind::Local => unreachable!(),
                };
                let mut config = RemoteConfig::new(url, prompt_format);
                config.model = model;
                config.auth = auth;
                config.max_tokens = 512;
                config.context_tokens = self.context_tokens.get();
                config.concurrency = 4;
                config.startup_timeout = Duration::from_secs(20 * 60);
                config.request_timeout = Duration::from_secs(10 * 60);
                Ok(BackendLoadConfig::Remote(config))
            }
        }
    }

    fn apply_backend_settings(&self) {
        if self.is_translating() || self.translator_loading.get() {
            return;
        }
        let config = match self.selected_backend_config() {
            Ok(config) => config,
            Err(error) => {
                self.translation_view.set_translator_error(&error);
                return;
            }
        };
        if let BackendLoadConfig::Remote(ref remote_config) = config {
            if let Err(error) = save_remote_credentials(&remote_config.auth) {
                self.translation_view.set_translator_error(&error);
                return;
            }
        }
        save_backend_preferences(
            self.backend_kind.get(),
            self.auth_kind.get(),
            &self.endpoint_field.get_value(),
            &self.model_field.get_value(),
            self.context_tokens.get(),
        );
        self.load_translator(config);
    }

    fn unload_current_translator(&self) {
        self.translation_view.clear_model_state();
        if let Ok(mut state) = self.model_state.lock() {
            state.take();
        }
        self.active_backend_kind.set(None);
    }

    fn load_translator(&self, config: BackendLoadConfig) {
        if self.translator_loading.replace(true) {
            return;
        }
        self.update_backend_controls();
        self.translation_view.clear_model_state();
        let loading_message = match &config {
            BackendLoadConfig::Local(_) => "Loading local model...",
            BackendLoadConfig::Remote(_) => "Preparing remote API client...",
        };
        self.translation_view
            .set_loading_translator(loading_message);

        let previous_state = self
            .model_state
            .lock()
            .ok()
            .and_then(|mut state| state.take());
        let model_state_ref = self.model_state.clone();
        let load_generation = self.load_generation.clone();
        let generation = load_generation.fetch_add(1, Ordering::SeqCst) + 1;
        std::thread::spawn(move || {
            // Releasing a Metal context can be expensive, so keep it off the UI thread.
            drop(previous_state);
            let result: Result<SharedTranslator, String> = match config {
                BackendLoadConfig::Local(preset) => LocalTranslator::new(preset)
                    .map(|translator| Arc::new(translator) as SharedTranslator)
                    .map_err(|error| error.to_string()),
                BackendLoadConfig::Remote(config) => {
                    RemoteTranslator::shared(config).map_err(|error| error.to_string())
                }
            };
            if load_generation.load(Ordering::SeqCst) != generation {
                return;
            }
            match result {
                Ok(state) => {
                    *model_state_ref.lock().unwrap() = Some(state);
                    App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::ModelLoaded);
                }
                Err(err) => {
                    App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::ModelLoadFailed(
                        err.to_string(),
                    ));
                }
            }
        });
    }
}

impl AppDelegate for TranslatorApp {
    fn should_terminate_after_last_window_closed(&self) -> bool {
        true
    }

    fn did_finish_launching(&self) {
        App::set_menu(app_menus());
        App::activate();
        *self.dock_progress.borrow_mut() = Some(DockProgress::new());

        self.backend_label.set_text("Translation backend");
        self.backend_label.set_font(Font::bold_system(13.0));
        self.backend_select.set_control_size(ControlSize::Small);
        self.endpoint_field.set_control_size(ControlSize::Small);
        self.model_field.set_control_size(ControlSize::Small);
        self.auth_select.set_control_size(ControlSize::Small);
        self.auth_key_field.set_control_size(ControlSize::Small);
        self.auth_secret_field.set_control_size(ControlSize::Small);
        self.apply_backend_button
            .set_control_size(ControlSize::Small);
        self.context_label.set_text("API context window");
        self.context_label.set_font(Font::bold_system(13.0));
        self.context_select.set_control_size(ControlSize::Small);
        self.memory_label.set_text("Unified memory preset");
        self.memory_label.set_font(Font::bold_system(13.0));
        self.memory_detail.set_text_color(Color::LabelSecondary);
        self.memory_detail.set_font(Font::system(12.0));
        self.update_memory_detail();

        self.window.set_minimum_content_size(520., 620.);
        self.window.set_title("Gemma Translator");
        self.window.set_content_view(&self.content_view);
        self.window.set_content_size(680., 700.);
        self.settings_window.set_title("Gemma Translator Settings");
        self.settings_window.set_minimum_content_size(700., 280.);
        self.settings_window.set_content_view(&self.settings_view);
        self.settings_window.set_content_size(700., 280.);

        self.content_view.add_subview(self.translation_view.view());
        self.settings_view.add_subview(&self.backend_label);
        self.settings_view.add_subview(&self.backend_select);
        self.settings_view.add_subview(&self.apply_backend_button);
        self.settings_view.add_subview(&self.memory_label);
        self.settings_view.add_subview(&self.memory_select);
        self.settings_view.add_subview(&self.memory_detail);
        self.settings_view.add_subview(&self.endpoint_field);
        self.settings_view.add_subview(&self.model_field);
        self.settings_view.add_subview(&self.context_label);
        self.settings_view.add_subview(&self.context_select);
        self.settings_view.add_subview(&self.auth_select);
        self.settings_view.add_subview(&self.auth_key_field);
        self.settings_view.add_subview(&self.auth_secret_field);

        LayoutConstraint::activate(&[
            self.translation_view
                .view()
                .top
                .constraint_equal_to(&self.content_view.safe_layout_guide.top),
            self.translation_view
                .view()
                .leading
                .constraint_equal_to(&self.content_view.safe_layout_guide.leading),
            self.translation_view
                .view()
                .trailing
                .constraint_equal_to(&self.content_view.safe_layout_guide.trailing),
            self.translation_view
                .view()
                .bottom
                .constraint_equal_to(&self.content_view.safe_layout_guide.bottom),
            self.backend_label
                .top
                .constraint_equal_to(&self.settings_view.safe_layout_guide.top)
                .offset(20.),
            self.backend_label
                .leading
                .constraint_equal_to(&self.settings_view.safe_layout_guide.leading)
                .offset(20.),
            self.backend_select
                .leading
                .constraint_equal_to(&self.backend_label.trailing)
                .offset(10.),
            self.backend_select
                .center_y
                .constraint_equal_to(&self.backend_label.center_y),
            self.backend_select.width.constraint_equal_to_constant(210.),
            self.apply_backend_button
                .trailing
                .constraint_equal_to(&self.settings_view.safe_layout_guide.trailing)
                .offset(-20.),
            self.apply_backend_button
                .center_y
                .constraint_equal_to(&self.backend_label.center_y),
            self.memory_label
                .top
                .constraint_equal_to(&self.backend_label.bottom)
                .offset(8.),
            self.memory_label
                .leading
                .constraint_equal_to(&self.backend_label.leading),
            self.memory_select
                .leading
                .constraint_equal_to(&self.memory_label.trailing)
                .offset(10.),
            self.memory_select
                .center_y
                .constraint_equal_to(&self.memory_label.center_y),
            self.memory_select.width.constraint_equal_to_constant(96.),
            self.memory_detail
                .top
                .constraint_equal_to(&self.memory_label.bottom)
                .offset(3.),
            self.memory_detail
                .leading
                .constraint_equal_to(&self.memory_label.leading),
            self.memory_detail
                .trailing
                .constraint_less_than_or_equal_to(&self.settings_view.safe_layout_guide.trailing)
                .offset(-20.),
            self.endpoint_field
                .top
                .constraint_equal_to(&self.memory_detail.bottom)
                .offset(8.),
            self.endpoint_field
                .leading
                .constraint_equal_to(&self.backend_label.leading),
            self.endpoint_field
                .trailing
                .constraint_equal_to(&self.model_field.leading)
                .offset(-8.),
            self.model_field
                .center_y
                .constraint_equal_to(&self.endpoint_field.center_y),
            self.model_field
                .trailing
                .constraint_equal_to(&self.settings_view.safe_layout_guide.trailing)
                .offset(-20.),
            self.model_field.width.constraint_equal_to_constant(190.),
            self.context_label
                .top
                .constraint_equal_to(&self.endpoint_field.bottom)
                .offset(10.),
            self.context_label
                .leading
                .constraint_equal_to(&self.backend_label.leading),
            self.context_select
                .leading
                .constraint_equal_to(&self.context_label.trailing)
                .offset(10.),
            self.context_select
                .center_y
                .constraint_equal_to(&self.context_label.center_y),
            self.context_select.width.constraint_equal_to_constant(80.),
            self.auth_select
                .leading
                .constraint_equal_to(&self.context_select.trailing)
                .offset(20.),
            self.auth_select
                .center_y
                .constraint_equal_to(&self.context_label.center_y),
            self.auth_select.width.constraint_equal_to_constant(100.),
            self.auth_key_field
                .top
                .constraint_equal_to(&self.context_label.bottom)
                .offset(10.),
            self.auth_key_field
                .leading
                .constraint_equal_to(&self.backend_label.leading),
            self.auth_key_field.width.constraint_equal_to_constant(260.),
            self.auth_secret_field
                .leading
                .constraint_equal_to(&self.auth_key_field.trailing)
                .offset(8.),
            self.auth_secret_field
                .trailing
                .constraint_equal_to(&self.settings_view.safe_layout_guide.trailing)
                .offset(-20.),
            self.auth_secret_field
                .center_y
                .constraint_equal_to(&self.auth_key_field.center_y),
        ]);

        self.update_backend_controls();
        self.apply_backend_settings();
        self.window.show();
    }

    fn will_terminate(&self) {
        if let Some(dock_progress) = self.dock_progress.borrow().as_ref() {
            dock_progress.hide();
        }

        if self
            .translation_view
            .is_translating_flag()
            .load(Ordering::SeqCst)
        {
            self.translation_view.handle_cancel();
            std::thread::sleep(std::time::Duration::from_millis(750));
        }

        self.translation_view.clear_model_state();

        if let Ok(mut lock) = self.model_state.lock() {
            *lock = None;
        }

        //std::process::exit(0);
    }

    fn open_urls(&self, urls: Vec<Url>) {
        self.translation_view.open_urls(urls);
    }
}

impl Dispatcher for TranslatorApp {
    type Message = AppMessage;

    fn on_ui_message(&self, message: Self::Message) {
        match message {
            AppMessage::ShowOpenPanel => self.translation_view.present_open_panel(),
            AppMessage::OpenFile(path) => self.translation_view.handle_open_file(path),
            AppMessage::TranslationProgress { completed, total } => {
                let progress = if total > 0 {
                    completed as f64 / total as f64
                } else {
                    0.0
                };
                self.set_dock_progress(Some(progress));
                self.translation_view.handle_progress(completed, total);
            }
            AppMessage::TranslationStarted => {
                self.set_dock_progress(Some(0.0));
                self.update_backend_controls();
            }
            AppMessage::TranslationComplete(result) => {
                self.translation_view.handle_completion(result);
                self.set_dock_progress(None);
                self.update_backend_controls();
            }
            AppMessage::CancelTranslation => {
                self.translation_view.handle_cancel();
                self.set_dock_progress(None);
                self.update_backend_controls();
            }
            AppMessage::ModelLoaded => {
                self.translator_loading.set(false);
                self.active_backend_kind.set(Some(self.backend_kind.get()));
                if let Some(state) = self.model_state.lock().unwrap().clone() {
                    let status = match self.backend_kind.get() {
                        BackendKind::Local => "Local model loaded. Ready to translate.",
                        BackendKind::OpenAi => {
                            "OpenAI-compatible API ready. Translation starts on demand."
                        }
                        BackendKind::Vllm => "vLLM API ready. Translation starts on demand.",
                        BackendKind::Sglang => "SGLang API ready. Translation starts on demand.",
                    };
                    self.translation_view.set_model_state(state, status);
                }
                self.update_backend_controls();
            }
            AppMessage::ModelLoadFailed(err) => {
                self.translator_loading.set(false);
                self.active_backend_kind.set(None);
                self.translation_view.set_translator_error(&err);
                self.update_backend_controls();
            }
            AppMessage::MemoryPresetChanged(preset) => {
                if self.is_translating() {
                    self.memory_select
                        .set_selected_index(memory_preset_index(self.memory_preset.get()) as i64);
                    return;
                }
                if preset != self.memory_preset.get() {
                    self.memory_preset.set(preset);
                    save_memory_preset(preset);
                    self.update_memory_detail();
                    if self.backend_kind.get() == BackendKind::Local
                        && self.active_backend_kind.get() == Some(BackendKind::Local)
                    {
                        self.load_translator(BackendLoadConfig::Local(preset));
                    } else if self.backend_kind.get() == BackendKind::Local {
                        self.translation_view
                            .set_loading_translator("Apply backend settings to continue.");
                    }
                }
            }
            AppMessage::BackendSelectionChanged(index) => {
                if self.is_translating() || self.translator_loading.get() {
                    self.backend_select
                        .set_selected_index(backend_kind_index(self.backend_kind.get()) as i64);
                    return;
                }
                if let Some(backend) = BackendKind::ALL.get(index).copied() {
                    let current_model = self.model_field.get_value();
                    if current_model.trim().is_empty()
                        || matches!(
                            current_model.as_str(),
                            "gpt-4o-mini" | "translategemma-27b-it"
                        )
                    {
                        self.model_field.set_text(match backend {
                            BackendKind::OpenAi => "gpt-4o-mini",
                            BackendKind::Vllm | BackendKind::Sglang => "translategemma-27b-it",
                            BackendKind::Local => "",
                        });
                    }
                    let backend_changed = self.backend_kind.get() != backend;
                    self.backend_kind.set(backend);
                    if backend_changed {
                        self.unload_current_translator();
                    }
                    self.translation_view
                        .set_loading_translator("Apply backend settings to continue.");
                    self.update_backend_controls();
                }
            }
            AppMessage::AuthSelectionChanged(index) => {
                if self.is_translating() || self.translator_loading.get() {
                    self.auth_select
                        .set_selected_index(auth_kind_index(self.auth_kind.get()) as i64);
                    return;
                }
                if let Some(auth) = AuthKind::ALL.get(index).copied() {
                    if auth != self.auth_kind.get() {
                        self.auth_key_field.set_text("");
                        self.auth_secret_field.set_text("");
                        match auth {
                            AuthKind::Modal => {
                                if let Some(key) = read_modal_id() {
                                    self.auth_key_field.set_text(&key);
                                }
                                if let Some(secret) = read_modal_secret() {
                                    self.auth_secret_field.set_text(&secret);
                                }
                            }
                            AuthKind::Bearer => {
                                if let Some(token) = read_bearer_token() {
                                    self.auth_secret_field.set_text(&token);
                                }
                            }
                            AuthKind::None => {}
                        }
                    }
                    self.auth_kind.set(auth);
                    self.update_backend_controls();
                }
            }
            AppMessage::ApplyBackendSettings => self.apply_backend_settings(),
            AppMessage::ContextSelectionChanged(index) => {
                if self.is_translating() || self.translator_loading.get() {
                    self.context_select
                        .set_selected_index(context_tokens_index(self.context_tokens.get()) as i64);
                    return;
                }
                if let Some(tokens) = CONTEXT_TOKEN_OPTIONS.get(index).copied() {
                    self.context_tokens.set(tokens);
                }
            }
            AppMessage::ShowSettings => self.settings_window.show(),
        }
    }
}

const MEMORY_PRESET_DEFAULTS_KEY: &str = "unifiedMemoryPresetGb";
const BACKEND_DEFAULTS_KEY: &str = "translationBackend";
const AUTH_DEFAULTS_KEY: &str = "remoteAuthKind";
const API_URL_DEFAULTS_KEY: &str = "remoteApiUrl";
const API_MODEL_DEFAULTS_KEY: &str = "remoteApiModel";
const API_CONTEXT_DEFAULTS_KEY: &str = "remoteApiContextTokens";
const CONTEXT_TOKEN_OPTIONS: [u32; 7] = [2_048, 4_096, 8_192, 16_384, 32_768, 65_536, 131_072];

fn backend_kind_index(backend: BackendKind) -> usize {
    BackendKind::ALL
        .iter()
        .position(|candidate| *candidate == backend)
        .unwrap_or(0)
}

fn auth_kind_index(auth: AuthKind) -> usize {
    AuthKind::ALL
        .iter()
        .position(|candidate| *candidate == auth)
        .unwrap_or(0)
}

fn context_tokens_index(tokens: u32) -> usize {
    CONTEXT_TOKEN_OPTIONS
        .iter()
        .position(|candidate| *candidate == tokens)
        .unwrap_or(0)
}

fn preferred_context_tokens() -> u32 {
    UserDefaults::standard()
        .get(API_CONTEXT_DEFAULTS_KEY)
        .and_then(|value| value.as_i64())
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| CONTEXT_TOKEN_OPTIONS.contains(value))
        .unwrap_or(2_048)
}

fn preferred_backend_kind() -> BackendKind {
    match preferred_string(BACKEND_DEFAULTS_KEY, "local").as_str() {
        "openai" => BackendKind::OpenAi,
        "vllm" => BackendKind::Vllm,
        "sglang" => BackendKind::Sglang,
        _ => BackendKind::Local,
    }
}

fn preferred_auth_kind() -> AuthKind {
    match UserDefaults::standard()
        .get(AUTH_DEFAULTS_KEY)
        .and_then(|value| value.as_str().map(str::to_string))
        .as_deref()
    {
        Some("modal") => AuthKind::Modal,
        Some("bearer") => AuthKind::Bearer,
        Some(_) => AuthKind::None,
        None if has_modal_credentials() => AuthKind::Modal,
        None if has_bearer_token() => AuthKind::Bearer,
        None => AuthKind::None,
    }
}

fn preferred_string(key: &str, fallback: &str) -> String {
    UserDefaults::standard()
        .get(key)
        .and_then(|value| value.as_str().map(str::to_string))
        .unwrap_or_else(|| fallback.to_string())
}

fn save_backend_preferences(
    backend: BackendKind,
    auth: AuthKind,
    endpoint: &str,
    model: &str,
    context_tokens: u32,
) {
    let mut defaults = UserDefaults::standard();
    defaults.insert(
        BACKEND_DEFAULTS_KEY,
        Value::String(backend.defaults_value().to_string()),
    );
    defaults.insert(
        AUTH_DEFAULTS_KEY,
        Value::String(auth.defaults_value().to_string()),
    );
    defaults.insert(
        API_URL_DEFAULTS_KEY,
        Value::String(endpoint.trim().to_string()),
    );
    defaults.insert(
        API_MODEL_DEFAULTS_KEY,
        Value::String(model.trim().to_string()),
    );
    defaults.insert(
        API_CONTEXT_DEFAULTS_KEY,
        Value::Integer(context_tokens as i64),
    );
}

fn save_remote_credentials(auth: &RemoteAuth) -> Result<(), String> {
    match auth {
        RemoteAuth::Modal { key, secret } => {
            save_modal_id(key)?;
            save_modal_secret(secret)?;
        }
        RemoteAuth::Bearer(token) => {
            save_bearer_token(token)?;
        }
        RemoteAuth::None => {}
    }
    Ok(())
}

fn memory_preset_index(preset: MemoryPreset) -> usize {
    MemoryPreset::ALL
        .iter()
        .position(|candidate| *candidate == preset)
        .unwrap_or(0)
}

pub(crate) fn preferred_memory_preset() -> MemoryPreset {
    let defaults = UserDefaults::standard();
    if let Some(ram_gb) = defaults
        .get(MEMORY_PRESET_DEFAULTS_KEY)
        .and_then(|value| value.as_i64())
    {
        if let Some(preset) = MemoryPreset::ALL
            .into_iter()
            .find(|preset| preset.ram_gb() as i64 == ram_gb)
        {
            return preset;
        }
    }

    MemoryPreset::from_ram_gb(installed_memory_gb())
}

fn save_memory_preset(preset: MemoryPreset) {
    UserDefaults::standard().insert(
        MEMORY_PRESET_DEFAULTS_KEY,
        Value::Integer(preset.ram_gb() as i64),
    );
}

fn installed_memory_gb() -> u64 {
    let bytes: u64 = unsafe {
        let process_info: id = msg_send![class!(NSProcessInfo), processInfo];
        msg_send![process_info, physicalMemory]
    };
    const GIB: u64 = 1024 * 1024 * 1024;
    bytes.saturating_add(GIB - 1) / GIB
}

pub fn app_menus() -> Vec<Menu> {
    vec![
        Menu::new(
            "",
            vec![
                MenuItem::new("Settings...")
                    .key(",")
                    .modifiers(&[EventModifierFlag::Command])
                    .action(|| {
                        App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::ShowSettings);
                    }),
                MenuItem::Separator,
                MenuItem::Services,
                MenuItem::Separator,
                MenuItem::Hide,
                MenuItem::HideOthers,
                MenuItem::ShowAll,
                MenuItem::Separator,
                MenuItem::Quit,
            ],
        ),
        Menu::new(
            "File",
            vec![
                MenuItem::new("Open...")
                    .key("o")
                    .modifiers(&[EventModifierFlag::Command])
                    .action(|| {
                        App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::ShowOpenPanel);
                    }),
                MenuItem::Separator,
                MenuItem::CloseWindow,
            ],
        ),
        Menu::new(
            "Edit",
            vec![
                MenuItem::Undo,
                MenuItem::Redo,
                MenuItem::Separator,
                MenuItem::Cut,
                MenuItem::Copy,
                MenuItem::Paste,
                MenuItem::Separator,
                MenuItem::SelectAll,
            ],
        ),
        Menu::new("View", vec![MenuItem::EnterFullScreen]),
        Menu::new(
            "Window",
            vec![
                MenuItem::Minimize,
                MenuItem::Zoom,
                MenuItem::Separator,
                MenuItem::new("Bring All to Front"),
            ],
        ),
    ]
}
