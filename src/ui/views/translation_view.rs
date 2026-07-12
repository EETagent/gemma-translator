use cacao::appkit::App;
use cacao::button::{BezelStyle, Button};
use cacao::color::Color;
use cacao::dragdrop::{DragInfo, DragOperation};
use cacao::filesystem::FileSelectPanel;
use cacao::foundation::{nil, NSArray, NSString, NSURL};
use cacao::image::{Image, ImageView};
use cacao::layout::{Layout, LayoutConstraint};
use cacao::objc::msg_send;
use cacao::objc_access::ObjcAccess;
use cacao::pasteboard::PasteboardType;
use cacao::progress::ProgressIndicator;
use cacao::select::Select;
use cacao::text::{Font, Label, TextAlign};
use cacao::url::Url;
use cacao::view::{View, ViewDelegate};
use epub::doc::EpubDoc;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::locale::{SOURCE_LANGUAGES, TARGET_LANGUAGES};
use crate::processors::epub_processor::{
    extract_text_segments, translate_epub_with_extraction_and_cancel, ProcessError,
};
use crate::processors::srt_processor::{translate_srt_with_cancel, SrtProcessError};
use crate::translate::SharedTranslator;
use crate::ui::app::{AppMessage, TranslatorApp};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TranslationKind {
    Epub,
    Srt,
}

impl TranslationKind {
    fn from_path(path: &Path) -> Option<Self> {
        match path.extension().and_then(|extension| extension.to_str()) {
            Some(extension) if extension.eq_ignore_ascii_case("epub") => Some(Self::Epub),
            Some(extension) if extension.eq_ignore_ascii_case("srt") => Some(Self::Srt),
            _ => None,
        }
    }

    fn progress_units(self) -> &'static str {
        match self {
            Self::Epub => "segments",
            Self::Srt => "subtitle lines",
        }
    }
}

#[derive(Clone, Debug)]
struct QueuedTranslation {
    path: PathBuf,
    source_locale: String,
    target_locale: String,
}

struct SharedUi {
    content: View,
    label_title: Label,
    img_cover: ImageView,
    source_lang_select: Select,
    target_lang_select: Select,
    btn_open: Button,
    btn_cancel: Button,
    progress_bar: ProgressIndicator,
    status_label: Label,
    cover_image: Option<Image>,
    current_path: Option<PathBuf>,
    active_kind: Option<TranslationKind>,
    pending_paths: VecDeque<QueuedTranslation>,
    is_translating: Arc<AtomicBool>,
    translation_started_at: Option<Instant>,
    progress_is_indeterminate: bool,
    last_progress: Option<(usize, usize)>,
    model_state: Option<SharedTranslator>,
}

impl SharedUi {
    fn new() -> Self {
        Self {
            content: View::default(),
            label_title: Label::default(),
            img_cover: ImageView::default(),
            source_lang_select: Select::new(),
            target_lang_select: Select::new(),
            btn_open: Button::new("Open Files..."),
            btn_cancel: Button::new("Cancel"),
            progress_bar: ProgressIndicator::default(),
            status_label: Label::default(),
            cover_image: None,
            current_path: None,
            active_kind: None,
            pending_paths: VecDeque::new(),
            is_translating: Arc::new(AtomicBool::new(false)),
            translation_started_at: None,
            progress_is_indeterminate: false,
            last_progress: None,
            model_state: None,
        }
    }
}

pub struct TranslationView {
    view: View<ContentView>,
    ui: Rc<RefCell<SharedUi>>,
}

pub struct ContentView {
    ui: Rc<RefCell<SharedUi>>,
}

impl ContentView {
    fn paths_from_drag(info: &DragInfo) -> Vec<PathBuf> {
        let pasteboard = info.get_pasteboard();
        let Some(urls) = pasteboard.get_file_urls().ok() else {
            return Vec::new();
        };

        urls.into_iter()
            .map(|url| url.pathbuf())
            .filter(|path| TranslationKind::from_path(path).is_some())
            .collect()
    }
}

impl ViewDelegate for ContentView {
    const NAME: &'static str = "TranslationViewContent";

    fn did_load(&mut self, view: View) {
        view.register_for_dragged_types(&[PasteboardType::FileURL]);
        let mut ui = self.ui.borrow_mut();

        ui.content.set_background_color(Color::rgb(245, 244, 241));
        ui.img_cover.layer.set_corner_radius(12.0);
        ui.img_cover.set_background_color(Color::rgb(224, 223, 219));

        ui.label_title.set_text("Select EPUB or SRT files to begin");
        ui.label_title.set_text_alignment(TextAlign::Center);
        ui.label_title.set_font(Font::bold_system(18.0));
        ui.label_title.set_text_color(Color::Label);

        for &(name, _) in SOURCE_LANGUAGES {
            ui.source_lang_select.add_item(name);
        }
        ui.source_lang_select.set_selected_index(0);
        for &(name, _) in TARGET_LANGUAGES {
            ui.target_lang_select.add_item(name);
        }
        ui.target_lang_select.set_selected_index(0);

        ui.btn_open.set_bezel_style(BezelStyle::Rounded);
        ui.btn_open.set_action(|_| {
            App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::ShowOpenPanel);
        });

        ui.btn_cancel.set_bezel_style(BezelStyle::Rounded);
        ui.btn_cancel.set_hidden(true);
        ui.btn_cancel.set_action(|_| {
            App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::CancelTranslation);
        });

        ui.progress_bar.set_hidden(true);
        ui.progress_bar.set_indeterminate(false);
        ui.progress_bar.set_value(0.0);
        ui.status_label.set_text("");
        ui.status_label.set_text_alignment(TextAlign::Center);
        ui.status_label.set_text_color(Color::LabelSecondary);

        ui.content.add_subview(&ui.img_cover);
        ui.content.add_subview(&ui.label_title);
        ui.content.add_subview(&ui.source_lang_select);
        ui.content.add_subview(&ui.target_lang_select);
        ui.content.add_subview(&ui.btn_open);
        ui.content.add_subview(&ui.btn_cancel);
        ui.content.add_subview(&ui.progress_bar);
        ui.content.add_subview(&ui.status_label);
        view.add_subview(&ui.content);

        LayoutConstraint::activate(&[
            ui.img_cover
                .top
                .constraint_equal_to(&ui.content.safe_layout_guide.top)
                .offset(32.),
            ui.img_cover
                .center_x
                .constraint_equal_to(&ui.content.center_x),
            ui.img_cover.width.constraint_equal_to_constant(180.),
            ui.img_cover.height.constraint_equal_to_constant(240.),
            ui.label_title
                .top
                .constraint_equal_to(&ui.img_cover.bottom)
                .offset(18.),
            ui.label_title
                .leading
                .constraint_equal_to(&ui.content.leading)
                .offset(24.),
            ui.label_title
                .trailing
                .constraint_equal_to(&ui.content.trailing)
                .offset(-24.),
            ui.source_lang_select
                .top
                .constraint_equal_to(&ui.label_title.bottom)
                .offset(12.),
            ui.source_lang_select
                .center_x
                .constraint_equal_to(&ui.content.center_x),
            ui.target_lang_select
                .top
                .constraint_equal_to(&ui.source_lang_select.bottom)
                .offset(10.),
            ui.target_lang_select
                .center_x
                .constraint_equal_to(&ui.content.center_x),
            ui.btn_open
                .top
                .constraint_equal_to(&ui.target_lang_select.bottom)
                .offset(20.),
            ui.btn_open
                .center_x
                .constraint_equal_to(&ui.content.center_x),
            ui.btn_cancel
                .top
                .constraint_equal_to(&ui.btn_open.bottom)
                .offset(10.),
            ui.btn_cancel
                .center_x
                .constraint_equal_to(&ui.content.center_x),
            ui.progress_bar
                .top
                .constraint_equal_to(&ui.btn_cancel.bottom)
                .offset(24.),
            ui.progress_bar.width.constraint_equal_to_constant(240.),
            ui.progress_bar
                .center_x
                .constraint_equal_to(&ui.content.center_x),
            ui.status_label
                .top
                .constraint_equal_to(&ui.progress_bar.bottom)
                .offset(10.),
            ui.status_label
                .leading
                .constraint_equal_to(&ui.content.leading)
                .offset(24.),
            ui.status_label
                .trailing
                .constraint_equal_to(&ui.content.trailing)
                .offset(-24.),
            ui.content
                .top
                .constraint_equal_to(&view.safe_layout_guide.top),
            ui.content
                .leading
                .constraint_equal_to(&view.safe_layout_guide.leading),
            ui.content
                .trailing
                .constraint_equal_to(&view.safe_layout_guide.trailing),
            ui.content
                .bottom
                .constraint_equal_to(&view.safe_layout_guide.bottom),
        ]);
    }

    fn dragging_entered(&self, info: DragInfo) -> DragOperation {
        if Self::paths_from_drag(&info).is_empty() {
            DragOperation::None
        } else {
            DragOperation::Copy
        }
    }

    fn prepare_for_drag_operation(&self, info: DragInfo) -> bool {
        !Self::paths_from_drag(&info).is_empty()
    }

    fn perform_drag_operation(&self, info: DragInfo) -> bool {
        let paths = Self::paths_from_drag(&info);
        if paths.is_empty() {
            return false;
        }

        for path in paths {
            App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::OpenFile(path));
        }
        true
    }
}

impl TranslationView {
    pub fn new() -> Self {
        let ui = Rc::new(RefCell::new(SharedUi::new()));
        let view = View::with(ContentView { ui: ui.clone() });
        view.set_translates_autoresizing_mask_into_constraints(false);
        Self { view, ui }
    }

    pub fn view(&self) -> &View<ContentView> {
        &self.view
    }

    pub fn set_model_state(&self, state: SharedTranslator, status: &str) {
        let mut ui = self.ui.borrow_mut();
        ui.model_state = Some(state);
        ui.status_label.set_text(status);
    }

    pub fn clear_model_state(&self) {
        self.ui.borrow_mut().model_state = None;
    }

    pub fn set_loading_translator(&self, status: &str) {
        self.ui.borrow().status_label.set_text(status);
    }

    pub fn set_translator_error(&self, error: &str) {
        self.ui
            .borrow()
            .status_label
            .set_text(format!("Translator unavailable: {error}"));
    }

    pub fn is_translating_flag(&self) -> Arc<AtomicBool> {
        self.ui.borrow().is_translating.clone()
    }

    pub fn present_open_panel(&self) {
        let mut panel = FileSelectPanel::new();
        panel.set_message("Choose EPUB or SRT files");
        panel.set_allows_multiple_selection(true);
        panel.set_can_choose_directories(false);
        panel.set_can_choose_files(true);
        let epub = NSString::new("epub");
        let srt = NSString::new("srt");
        let allowed_types = NSArray::from(vec![&*epub, &*srt]);
        unsafe {
            let _: () = msg_send![&*panel.panel, setAllowedFileTypes: &*allowed_types.0];
        }
        panel.show(|urls| {
            for path in paths_from_nsurls(&urls) {
                App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::OpenFile(path));
            }
        });
    }

    pub fn open_urls(&self, urls: Vec<Url>) {
        for path in paths_from_urls(&urls) {
            App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::OpenFile(path));
        }
    }

    pub fn handle_open_file(&self, path: PathBuf) {
        if TranslationKind::from_path(&path).is_none() {
            self.ui
                .borrow()
                .status_label
                .set_text("Please select .epub or .srt files.");
            return;
        }

        if self.ui.borrow().is_translating.load(Ordering::SeqCst) {
            let mut ui = self.ui.borrow_mut();
            let (source_locale, target_locale) = selected_locales(&ui);
            ui.pending_paths.push_back(QueuedTranslation {
                path,
                source_locale,
                target_locale,
            });
            if let Some((completed, total)) = ui.last_progress {
                set_progress_status(&ui, completed, total);
            } else {
                let queued = ui.pending_paths.len();
                ui.status_label.set_text(format!(
                    "Waiting for the first result; a remote backend may still be starting - {queued} queued."
                ));
            }
            return;
        }

        let (source_locale, target_locale) = selected_locales(&self.ui.borrow());
        self.start_translation_for_path(path, source_locale, target_locale);
    }

    pub fn handle_progress(&self, completed: usize, total: usize) {
        let mut ui = self.ui.borrow_mut();
        if !ui.is_translating.load(Ordering::SeqCst) {
            return;
        }
        if ui.progress_is_indeterminate {
            ui.progress_bar.stop_animation();
            ui.progress_bar.set_indeterminate(false);
            ui.progress_is_indeterminate = false;
        }
        ui.last_progress = Some((completed, total));
        set_progress_status(&ui, completed, total);
    }

    pub fn handle_completion(&self, result: Result<PathBuf, String>) {
        let next = {
            let mut ui = self.ui.borrow_mut();
            ui.is_translating.store(false, Ordering::SeqCst);
            ui.active_kind = None;
            ui.btn_cancel.set_hidden(true);
            ui.progress_bar.stop_animation();
            ui.progress_bar.set_indeterminate(false);
            ui.progress_is_indeterminate = false;
            ui.last_progress = None;
            ui.progress_bar.set_value(100.0);
            ui.translation_started_at = None;
            match result {
                Ok(path) => ui
                    .status_label
                    .set_text(format!("Saved to {}", path.display())),
                Err(error) => ui.status_label.set_text(format!("Error: {error}")),
            }
            ui.pending_paths.pop_front()
        };

        if let Some(next) = next {
            self.start_translation_for_path(next.path, next.source_locale, next.target_locale);
        }
    }

    pub fn handle_cancel(&self) {
        let mut ui = self.ui.borrow_mut();
        ui.is_translating.store(false, Ordering::SeqCst);
        ui.active_kind = None;
        ui.btn_cancel.set_hidden(true);
        ui.progress_bar.stop_animation();
        ui.progress_bar.set_indeterminate(false);
        ui.progress_is_indeterminate = false;
        ui.last_progress = None;
        ui.progress_bar.set_hidden(true);
        ui.status_label
            .set_text("Translation cancelled. Completed units are saved for resume.");
        ui.pending_paths.clear();
        ui.translation_started_at = None;
    }

    fn start_translation_for_path(
        &self,
        path: PathBuf,
        source_locale: String,
        target_locale: String,
    ) {
        let Some(kind) = TranslationKind::from_path(&path) else {
            self.start_next_from_queue();
            return;
        };
        let Some(model_state) = self.ui.borrow().model_state.clone() else {
            self.ui
                .borrow()
                .status_label
                .set_text("Translator is not ready. Check backend settings.");
            return;
        };

        match kind {
            TranslationKind::Epub => {
                let mut doc = match EpubDoc::new(&path) {
                    Ok(doc) => doc,
                    Err(error) => {
                        self.ui
                            .borrow()
                            .status_label
                            .set_text(format!("Failed to open EPUB: {error}"));
                        self.start_next_from_queue();
                        return;
                    }
                };
                {
                    let mut ui = self.ui.borrow_mut();
                    ui.label_title.set_text(
                        doc.get_title()
                            .unwrap_or_else(|| "Untitled EPUB".to_string()),
                    );
                    clear_cover(&mut ui);
                    if let Some((cover_data, _)) = doc.get_cover() {
                        let image = Image::with_data(&cover_data);
                        ui.img_cover.set_image(&image);
                        ui.img_cover.set_background_color(Color::Clear);
                        ui.cover_image = Some(image);
                    }
                    ui.current_path = Some(path.clone());
                }

                let extraction = match extract_text_segments(&path) {
                    Ok(extraction) => extraction,
                    Err(error) => {
                        self.ui
                            .borrow()
                            .status_label
                            .set_text(format!("Failed to parse EPUB: {error:?}"));
                        self.start_next_from_queue();
                        return;
                    }
                };
                let segment_count = extraction.segments.len();
                let word_count = extraction.total_words;
                self.begin_translation(
                    kind,
                    format!(
                        "Found {segment_count} segments ({word_count} words). Starting translation..."
                    ),
                );

                let is_translating = self.is_translating_flag();
                let progress_flag = is_translating.clone();
                App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::TranslationStarted);
                std::thread::spawn(move || {
                    let cancel_flag = is_translating.clone();
                    let result = translate_epub_with_extraction_and_cancel(
                        model_state.as_ref(),
                        &path,
                        extraction,
                        &source_locale,
                        &target_locale,
                        move |completed, total| {
                            if progress_flag.load(Ordering::SeqCst) {
                                App::<TranslatorApp, AppMessage>::dispatch_main(
                                    AppMessage::TranslationProgress { completed, total },
                                );
                            }
                        },
                        Some(cancel_flag),
                    );

                    if !is_translating.load(Ordering::SeqCst) {
                        return;
                    }
                    let result = match result {
                        Ok(path) => Ok(path),
                        Err(ProcessError::Cancelled) => return,
                        Err(error) => Err(format!("{error:?}")),
                    };
                    App::<TranslatorApp, AppMessage>::dispatch_main(
                        AppMessage::TranslationComplete(result),
                    );
                });
            }
            TranslationKind::Srt => {
                let name = path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "subtitle.srt".to_string());
                {
                    let mut ui = self.ui.borrow_mut();
                    clear_cover(&mut ui);
                    ui.label_title.set_text(&name);
                    ui.current_path = Some(path.clone());
                }
                self.begin_translation(kind, format!("Starting translation of {name}..."));

                let is_translating = self.is_translating_flag();
                let progress_flag = is_translating.clone();
                App::<TranslatorApp, AppMessage>::dispatch_main(AppMessage::TranslationStarted);
                std::thread::spawn(move || {
                    let cancel_flag = is_translating.clone();
                    let result = translate_srt_with_cancel(
                        model_state.as_ref(),
                        &path,
                        &source_locale,
                        &target_locale,
                        move |completed, total| {
                            if progress_flag.load(Ordering::SeqCst) {
                                App::<TranslatorApp, AppMessage>::dispatch_main(
                                    AppMessage::TranslationProgress { completed, total },
                                );
                            }
                        },
                        Some(cancel_flag),
                    );

                    if !is_translating.load(Ordering::SeqCst) {
                        return;
                    }
                    let result = match result {
                        Ok(path) => Ok(path),
                        Err(SrtProcessError::Cancelled) => return,
                        Err(error) => Err(format!("{error:?}")),
                    };
                    App::<TranslatorApp, AppMessage>::dispatch_main(
                        AppMessage::TranslationComplete(result),
                    );
                });
            }
        }
    }

    fn begin_translation(&self, kind: TranslationKind, status: String) {
        let mut ui = self.ui.borrow_mut();
        ui.active_kind = Some(kind);
        ui.is_translating.store(true, Ordering::SeqCst);
        ui.translation_started_at = Some(Instant::now());
        ui.progress_bar.set_hidden(false);
        ui.progress_bar.set_indeterminate(true);
        ui.progress_bar.set_value(0.0);
        ui.progress_bar.start_animation();
        ui.progress_is_indeterminate = true;
        ui.last_progress = None;
        ui.btn_cancel.set_hidden(false);
        ui.status_label.set_text(format!(
            "{status} Waiting for the first result; a remote backend may still be starting."
        ));
    }

    fn start_next_from_queue(&self) {
        let next = self.ui.borrow_mut().pending_paths.pop_front();
        if let Some(next) = next {
            self.start_translation_for_path(next.path, next.source_locale, next.target_locale);
        }
    }
}

fn clear_cover(ui: &mut SharedUi) {
    ui.img_cover.with_backing_obj_mut(|image_view| unsafe {
        let _: () = msg_send![image_view, setImage: nil];
    });
    ui.cover_image = None;
    ui.img_cover.set_background_color(Color::rgb(224, 223, 219));
}

fn paths_from_urls(urls: &[Url]) -> Vec<PathBuf> {
    urls.iter()
        .filter_map(|url| url.to_file_path().ok())
        .filter(|path| TranslationKind::from_path(path).is_some())
        .collect()
}

fn paths_from_nsurls(urls: &[NSURL]) -> Vec<PathBuf> {
    urls.iter()
        .map(|url| url.pathbuf())
        .filter(|path| TranslationKind::from_path(path).is_some())
        .collect()
}

fn selected_locales(ui: &SharedUi) -> (String, String) {
    let source = SOURCE_LANGUAGES
        .get(ui.source_lang_select.get_selected_index())
        .map(|&(_, code)| code)
        .unwrap_or("en-US");
    let target = TARGET_LANGUAGES
        .get(ui.target_lang_select.get_selected_index())
        .map(|&(_, code)| code)
        .unwrap_or("cs");
    (source.to_string(), target.to_string())
}

fn set_progress_status(ui: &SharedUi, completed: usize, total: usize) {
    let percentage = if total > 0 {
        (completed as f64 / total as f64) * 100.0
    } else {
        0.0
    };
    let eta = if completed >= 5 {
        let elapsed = ui
            .translation_started_at
            .map(|start| start.elapsed().as_secs_f64())
            .unwrap_or_default();
        let per_unit = elapsed / completed as f64;
        let remaining = total.saturating_sub(completed) as f64 * per_unit;
        format!(" - ~{} min left", (remaining / 60.0).ceil().max(1.0) as u64)
    } else {
        String::new()
    };
    let queued = ui.pending_paths.len();
    let queued_text = if queued > 0 {
        format!(" - {queued} queued")
    } else {
        String::new()
    };
    let units = ui
        .active_kind
        .map(TranslationKind::progress_units)
        .unwrap_or("units");

    ui.progress_bar.set_value(percentage);
    ui.status_label.set_text(format!(
        "Translating... {completed}/{total} {units} ({percentage:.0}%){eta}{queued_text}"
    ));
}
