use std::cell::Cell;

use cacao::{
    core_graphics::geometry::{CGPoint, CGRect, CGSize},
    foundation::{id, NSInteger},
    objc::{
        class, msg_send, msg_send_id,
        rc::{Id, Owned},
        runtime::{Bool, Object},
    },
};

pub struct DockProgress {
    image_view: Id<Object, Owned>,
    previous_progress: Cell<Option<f64>>,
}

impl DockProgress {
    pub fn new() -> Self {
        let image_view = unsafe { msg_send_id![class!(NSImageView), new] };
        let progress = Self {
            image_view,
            previous_progress: Cell::new(None),
        };

        unsafe {
            let app: id = msg_send![class!(NSApplication), sharedApplication];
            let dock_tile: id = msg_send![app, dockTile];
            let _: () = msg_send![dock_tile, setContentView: &*progress.image_view];
        }
        progress.hide();
        progress
    }

    pub fn set_progress(&self, progress: f64) {
        let progress = progress.clamp(0.0, 1.0);
        if self
            .previous_progress
            .get()
            .is_some_and(|previous| (progress - previous).abs() <= 0.01)
        {
            return;
        }

        self.previous_progress.set(Some(progress));
        unsafe {
            let app_icon = application_icon();
            let icon = draw_progress(app_icon, progress);
            let _: () = msg_send![&*self.image_view, setImage: &*icon];
            display_dock_tile();
        }
    }

    pub fn hide(&self) {
        self.previous_progress.set(None);
        unsafe {
            let app_icon = application_icon();
            let _: () = msg_send![&*self.image_view, setImage: app_icon];
            display_dock_tile();
        }
    }
}

unsafe fn application_icon() -> id {
    let app: id = msg_send![class!(NSApplication), sharedApplication];
    msg_send![app, applicationIconImage]
}

unsafe fn display_dock_tile() {
    let app: id = msg_send![class!(NSApplication), sharedApplication];
    let dock_tile: id = msg_send![app, dockTile];
    let _: () = msg_send![dock_tile, display];
}

unsafe fn draw_progress(app_icon: id, progress: f64) -> Id<Object, Owned> {
    let size: CGSize = msg_send![app_icon, size];
    let image = msg_send_id![class!(NSImage), alloc];
    let image: Id<Object, Owned> = msg_send_id![image, initWithSize: size];

    let _: () = msg_send![&*image, lockFocusFlipped: Bool::NO];
    let context: id = msg_send![class!(NSGraphicsContext), currentContext];
    let _: () = msg_send![context, setImageInterpolation: 3 as NSInteger];

    let bounds = CGRect::new(&CGPoint::new(0.0, 0.0), &size);
    let _: () = msg_send![app_icon, drawInRect: bounds];
    draw_progress_bar(bounds, progress);
    let _: () = msg_send![&*image, unlockFocus];

    image
}

unsafe fn draw_progress_bar(bounds: CGRect, progress: f64) {
    let bar = CGRect::new(
        &CGPoint::new(0.0, 20.0),
        &CGSize::new(bounds.size.width, 10.0),
    );
    let background: id = msg_send![class!(NSColor), colorWithWhite: 1.0, alpha: 0.8];
    fill_rounded_rect(bar, background);

    let inner_background = inset(bar, 0.5, 0.5);
    let inner_color: id = msg_send![class!(NSColor), colorWithWhite: 0.0, alpha: 0.8];
    fill_rounded_rect(inner_background, inner_color);

    if progress > 0.0 {
        let mut progress_rect = inset(bar, 1.0, 1.0);
        progress_rect.size.width *= progress;
        let progress_color: id = msg_send![class!(NSColor), whiteColor];
        fill_rounded_rect(progress_rect, progress_color);
    }
}

unsafe fn fill_rounded_rect(rect: CGRect, color: id) {
    let radius = rect.size.height / 2.0;
    let _: () = msg_send![color, set];
    let path: id = msg_send![
        class!(NSBezierPath),
        bezierPathWithRoundedRect: rect,
        xRadius: radius,
        yRadius: radius
    ];
    let _: () = msg_send![path, fill];
}

fn inset(rect: CGRect, dx: f64, dy: f64) -> CGRect {
    CGRect::new(
        &CGPoint::new(rect.origin.x + dx, rect.origin.y + dy),
        &CGSize::new(rect.size.width - (2.0 * dx), rect.size.height - (2.0 * dy)),
    )
}
