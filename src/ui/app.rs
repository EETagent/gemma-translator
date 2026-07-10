use cacao::appkit::menu::{Menu, MenuItem};
use cacao::appkit::tabview::item::TabViewItem;
use cacao::appkit::tabview::traits::TabViewDelegate;
use cacao::appkit::tabview::TabView;
use cacao::appkit::window::Window;
use cacao::appkit::window::{WindowConfig, WindowDelegate};
use cacao::appkit::{App, AppDelegate};
use cacao::color::Color;
use cacao::control::Control;
use cacao::defaults::{UserDefaults, Value};
use cacao::events::EventModifierFlag;
use cacao::foundation::id;
use cacao::layout::{Layout, LayoutConstraint};
use cacao::notification_center::Dispatcher;
use cacao::objc::{class, msg_send};
use cacao::select::Select;
use cacao::text::{Font, Label};
use cacao::url::Url;
use cacao::view::View;
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::translate::{create_state, LlamaState, MemoryPreset};
use crate::ui::mycacao::alert::Alert;
use crate::ui::mycacao::dock_progress::DockProgress;
use crate::ui::views::epub_view::EpubView;
use crate::ui::views::srt_view::SrtView;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranslationKind {
    Epub,
    Srt,
}

#[derive(Debug)]
pub enum AppMessage {
    ShowOpenPanel(TranslationKind),
    OpenFile {
        kind: TranslationKind,
        path: PathBuf,
    },
    TranslationProgress {
        kind: TranslationKind,
        completed: usize,
        total: usize,
    },
    TranslationStarted(TranslationKind),
    TranslationComplete {
        kind: TranslationKind,
        result: Result<PathBuf, String>,
    },
    CancelTranslation(TranslationKind),
    ModelLoaded,
    ModelLoadFailed(String),
    MemoryPresetChanged(MemoryPreset),
}

pub struct TranslatorApp {
    window: Window<AppWindowDelegate>,
    content_view: View,
    tab_view: TabView,
    epub_view: EpubView,
    srt_view: SrtView,
    memory_label: Label,
    memory_select: Select,
    memory_detail: Label,
    memory_preset: Cell<MemoryPreset>,
    model_state: Arc<Mutex<Option<Arc<Mutex<LlamaState>>>>>,
    dock_progress: RefCell<Option<DockProgress>>,
    active_progress: Cell<[Option<f64>; 2]>,
}

struct AppWindowDelegate {
    is_translating_epub: Arc<AtomicBool>,
    is_translating_srt: Arc<AtomicBool>,
}

impl WindowDelegate for AppWindowDelegate {
    const NAME: &'static str = "TranslatorWindowDelegate";

    fn should_close(&self) -> bool {
        if !self.is_translating_epub.load(Ordering::SeqCst)
            && !self.is_translating_srt.load(Ordering::SeqCst)
        {
            return true;
        }

        let alert = Alert::new(
            "Translation in progress",
            "Closing the window will cancel translation. Completed EPUB blocks are saved for resume; unfinished SRT progress is not saved.",
        );
        let result = alert.show_with_cancel("Close", "Cancel");
        if result.confirmed {
            App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::CancelTranslation(
                TranslationKind::Epub,
            ));
            App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::CancelTranslation(
                TranslationKind::Srt,
            ));
            true
        } else {
            false
        }
    }
}

impl TranslatorApp {
    pub fn new() -> Self {
        let content_view = View::new();
        let tab_view = TabView::new();
        let epub_view = EpubView::new();
        let srt_view = SrtView::new();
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
            is_translating_epub: epub_view.is_translating_flag(),
            is_translating_srt: srt_view.is_translating_flag(),
        };

        let app = Self {
            window: Window::with(WindowConfig::default(), window_delegate),
            content_view,
            tab_view,
            epub_view,
            srt_view,
            memory_label,
            memory_select,
            memory_detail,
            memory_preset: Cell::new(memory_preset),
            model_state: Arc::new(Mutex::new(None)),
            dock_progress: RefCell::new(None),
            active_progress: Cell::new([None, None]),
        };

        app.tab_view.set_delegate(&app);
        app
    }

    fn setup_tabs(&self) {
        let mut epub_tab = TabViewItem::new("epub");
        epub_tab.set_label("EPUB");
        set_tab_view_item_view(&epub_tab, self.epub_view.view_id());

        let mut srt_tab = TabViewItem::new("srt");
        srt_tab.set_label("SRT");
        set_tab_view_item_view(&srt_tab, self.srt_view.view_id());

        self.tab_view.add_tab_view_item(epub_tab);
        self.tab_view.add_tab_view_item(srt_tab);

        self.tab_view.select_tab_view_item_with_identifier("epub");
    }

    fn set_dock_progress(&self, kind: TranslationKind, progress: Option<f64>) {
        let mut active_progress = self.active_progress.get();
        let index = match kind {
            TranslationKind::Epub => 0,
            TranslationKind::Srt => 1,
        };
        active_progress[index] = progress;
        self.active_progress.set(active_progress);

        let dock_progress = self.dock_progress.borrow();
        let Some(dock_progress) = dock_progress.as_ref() else {
            return;
        };

        let (sum, count) = active_progress
            .into_iter()
            .flatten()
            .fold((0.0, 0), |(sum, count), progress| {
                (sum + progress, count + 1)
            });
        if count == 0 {
            dock_progress.hide();
        } else {
            dock_progress.set_progress(sum / count as f64);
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
        self.epub_view.is_translating_flag().load(Ordering::SeqCst)
            || self.srt_view.is_translating_flag().load(Ordering::SeqCst)
    }

    fn update_memory_control_enabled(&self) {
        let model_loaded = self.model_state.lock().is_ok_and(|state| state.is_some());
        self.memory_select
            .set_enabled(model_loaded && !self.is_translating());
    }

    fn load_model(&self) {
        self.memory_select.set_enabled(false);
        self.epub_view.clear_model_state();
        self.srt_view.clear_model_state();
        self.epub_view.set_loading_model();
        self.srt_view.set_loading_model();

        let previous_state = self
            .model_state
            .lock()
            .ok()
            .and_then(|mut state| state.take());
        let model_state_ref = self.model_state.clone();
        let preset = self.memory_preset.get();
        std::thread::spawn(move || {
            // Releasing a Metal context can be expensive, so keep it off the UI thread.
            drop(previous_state);
            match create_state(preset) {
                Ok(state) => {
                    let state = Arc::new(Mutex::new(state));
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

impl TabViewDelegate for TranslatorApp {
    const NAME: &'static str = "TranslatorAppTabViewDelegate";

    fn did_select_tab_view_item(&self, _item: &TabViewItem) {}
}

impl AppDelegate for TranslatorApp {
    fn should_terminate_after_last_window_closed(&self) -> bool {
        true
    }

    fn did_finish_launching(&self) {
        App::set_menu(app_menus());
        App::activate();
        *self.dock_progress.borrow_mut() = Some(DockProgress::new());

        self.memory_label.set_text("Unified memory preset");
        self.memory_label.set_font(Font::bold_system(13.0));
        self.memory_detail.set_text_color(Color::LabelSecondary);
        self.memory_detail.set_font(Font::system(12.0));
        self.update_memory_detail();
        self.load_model();

        self.window.set_minimum_content_size(520., 720.);
        self.window.set_title("Gemma EPUB Translator");
        self.window.set_content_view(&self.content_view);

        self.content_view.add_subview(&self.memory_label);
        self.content_view.add_subview(&self.memory_select);
        self.content_view.add_subview(&self.memory_detail);
        self.content_view.add_subview(&self.tab_view);

        self.setup_tabs();

        LayoutConstraint::activate(&[
            self.memory_label
                .top
                .constraint_equal_to(&self.content_view.safe_layout_guide.top)
                .offset(10.),
            self.memory_label
                .leading
                .constraint_equal_to(&self.content_view.safe_layout_guide.leading)
                .offset(20.),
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
                .constraint_less_than_or_equal_to(&self.content_view.safe_layout_guide.trailing)
                .offset(-20.),
            self.tab_view
                .top
                .constraint_equal_to(&self.memory_detail.bottom)
                .offset(8.),
            self.tab_view
                .leading
                .constraint_equal_to(&self.content_view.safe_layout_guide.leading),
            self.tab_view
                .trailing
                .constraint_equal_to(&self.content_view.safe_layout_guide.trailing),
            self.tab_view
                .bottom
                .constraint_equal_to(&self.content_view.safe_layout_guide.bottom),
        ]);

        self.window.show();
    }

    fn will_terminate(&self) {
        if let Some(dock_progress) = self.dock_progress.borrow().as_ref() {
            dock_progress.hide();
        }

        if self.epub_view.is_translating_flag().load(Ordering::SeqCst)
            || self.srt_view.is_translating_flag().load(Ordering::SeqCst)
        {
            self.epub_view.handle_cancel();
            self.srt_view.handle_cancel();
            std::thread::sleep(std::time::Duration::from_millis(750));
        }

        self.epub_view.clear_model_state();
        self.srt_view.clear_model_state();

        if let Ok(mut lock) = self.model_state.lock() {
            *lock = None;
        }

        //std::process::exit(0);
    }

    fn open_urls(&self, urls: Vec<Url>) {
        self.epub_view.open_urls(urls.clone());
        self.srt_view.open_urls(urls);
    }
}

fn set_tab_view_item_view(item: &TabViewItem, view: id) {
    unsafe {
        let _: () = msg_send![&*item.objc, setView: view];
    }
}

impl Dispatcher for TranslatorApp {
    type Message = AppMessage;

    fn on_ui_message(&self, message: Self::Message) {
        match message {
            AppMessage::ShowOpenPanel(kind) => match kind {
                TranslationKind::Epub => self.epub_view.present_open_panel(),
                TranslationKind::Srt => self.srt_view.present_open_panel(),
            },
            AppMessage::OpenFile { kind, path } => match kind {
                TranslationKind::Epub => self.epub_view.handle_open_file(path),
                TranslationKind::Srt => self.srt_view.handle_open_file(path),
            },
            AppMessage::TranslationProgress {
                kind,
                completed,
                total,
            } => {
                let progress = if total > 0 {
                    completed as f64 / total as f64
                } else {
                    0.0
                };
                self.set_dock_progress(kind, Some(progress));
                match kind {
                    TranslationKind::Epub => self.epub_view.handle_progress(completed, total),
                    TranslationKind::Srt => self.srt_view.handle_progress(completed, total),
                }
            }
            AppMessage::TranslationStarted(kind) => {
                self.set_dock_progress(kind, Some(0.0));
                self.update_memory_control_enabled();
            }
            AppMessage::TranslationComplete { kind, result } => {
                match kind {
                    TranslationKind::Epub => self.epub_view.handle_completion(result),
                    TranslationKind::Srt => self.srt_view.handle_completion(result),
                }
                self.set_dock_progress(kind, None);
                self.update_memory_control_enabled();
            }
            AppMessage::CancelTranslation(kind) => {
                match kind {
                    TranslationKind::Epub => self.epub_view.handle_cancel(),
                    TranslationKind::Srt => self.srt_view.handle_cancel(),
                }
                self.set_dock_progress(kind, None);
                self.update_memory_control_enabled();
            }
            AppMessage::ModelLoaded => {
                if let Some(state) = self.model_state.lock().unwrap().clone() {
                    self.epub_view.set_model_state(state.clone());
                    self.srt_view.set_model_state(state);
                }
                self.update_memory_control_enabled();
            }
            AppMessage::ModelLoadFailed(err) => {
                self.epub_view.set_model_load_error(&err);
                self.srt_view.set_model_load_error(&err);
                self.memory_select.set_enabled(true);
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
                    self.load_model();
                }
            }
        }
    }
}

const MEMORY_PRESET_DEFAULTS_KEY: &str = "unifiedMemoryPresetGb";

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
                MenuItem::new("Open EPUB...")
                    .key("o")
                    .modifiers(&[EventModifierFlag::Command])
                    .action(|| {
                        App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::ShowOpenPanel(
                            TranslationKind::Epub,
                        ));
                    }),
                MenuItem::new("Open SRT...")
                    .key("o")
                    .modifiers(&[EventModifierFlag::Command, EventModifierFlag::Shift])
                    .action(|| {
                        App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::ShowOpenPanel(
                            TranslationKind::Srt,
                        ));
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
