// Added by ibis inc. for ibisOffice (2026-12-16): integration tests for CosmicTextSystem RTL glyph order,
// true UTF-8 indices, and LTR paragraph base direction (K0129, O13).
use anyhow::Result;
use gpui::{FontId, FontRun, GlyphId, PlatformTextSystem, font, px};
use gpui_wgpu::CosmicTextSystem;

fn system_font_id(ts: &CosmicTextSystem) -> Result<FontId> {
    for family in ["Arial", "DejaVu Sans", "Liberation Sans", "Noto Sans", "sans-serif"] {
        if let Ok(id) = ts.font_id(&font(family)) {
            return Ok(id);
        }
    }
    ts.font_id(&font("sans-serif"))
}

fn layout_line(ts: &CosmicTextSystem, fid: FontId, text: &str) -> gpui::LineLayout {
    ts.layout_line(text, px(40.0), &[FontRun { len: text.len(), font_id: fid }])
}

fn visual_glyph_ids(ts: &CosmicTextSystem, fid: FontId, text: &str) -> Vec<(FontId, GlyphId)> {
    let layout = layout_line(ts, fid, text);
    assert_eq!(layout.len, text.len(), "layout.len must match text.len() for {text:?}");
    let out: Vec<((FontId, GlyphId), f32)> = layout
        .runs
        .iter()
        .flat_map(|r| r.glyphs.iter().map(move |g| ((r.font_id, g.id), f32::from(g.position.x))))
        .collect();
    for pair in out.windows(2) {
        assert!(
            pair[0].1 <= pair[1].1 + 0.01,
            "{text:?}: glyphs must be ordered visually left-to-right: {out:?}"
        );
    }
    out.into_iter().map(|(id, _)| id).collect()
}

fn alone_glyph_ids(ts: &CosmicTextSystem, fid: FontId, seen: &str) -> Vec<(FontId, GlyphId)> {
    seen.chars()
        .flat_map(|c| visual_glyph_ids(ts, fid, &c.to_string()))
        .collect()
}

#[test]
fn k0129_o13_arabic_and_hebrew_words_and_ltr_base_lines() -> Result<()> {
    let ts = CosmicTextSystem::new("sans-serif");
    let fid = system_font_id(&ts)?;

    // O13 lines 1, 2, 3, 4, 5, 6, 7 from tasks/doc/test-design/K0129-rtl-glyph-order.md
    for (input, expected_visual) in [
        ("\u{627}\u{62f}\u{631}\u{648}", "\u{648}\u{631}\u{62f}\u{627}"),
        ("\u{5e9}\u{5dc}\u{5d5}\u{5dd}", "\u{5dd}\u{5d5}\u{5dc}\u{5e9}"),
        ("abc \u{5e9}\u{5dc}\u{5d5}\u{5dd} def", "abc \u{5dd}\u{5d5}\u{5dc}\u{5e9} def"),
        ("\u{5e9}\u{5dc}\u{5d5}\u{5dd} def", "\u{5dd}\u{5d5}\u{5dc}\u{5e9} def"),
        ("\u{5d0}\u{5d1} \u{5d2}\u{5d3}", "\u{5d3}\u{5d2} \u{5d1}\u{5d0}"),
        ("a \u{5d0}\u{5d1} 12", "a 12 \u{5d1}\u{5d0}"),
        ("a(\u{5d0}\u{5d1})b", "a(\u{5d1}\u{5d0})b"),
    ] {
        let got = visual_glyph_ids(&ts, fid, input);
        let want = alone_glyph_ids(&ts, fid, expected_visual);
        assert_eq!(
            got, want,
            "{input:?} must shape visually as {expected_visual:?} from left to right"
        );
    }

    Ok(())
}

#[test]
fn k0129_rtl_glyphs_keep_true_utf8_indices_and_strip_lrm_prefix() -> Result<()> {
    let ts = CosmicTextSystem::new("sans-serif");
    let fid = system_font_id(&ts)?;

    // Pure Arabic non-joining word: true descending UTF-8 byte indices [6, 4, 2, 0].
    let ar = layout_line(&ts, fid, "\u{627}\u{62f}\u{631}\u{648}");
    let ar_idx: Vec<usize> = ar.runs.iter().flat_map(|r| r.glyphs.iter().map(|g| g.index)).collect();
    assert_eq!(ar_idx, vec![6, 4, 2, 0]);

    // Leading Hebrew + trailing Latin: LTR paragraph base (Hebrew on left, Latin on right),
    // true indices inside Hebrew descending [6, 4, 2, 0] followed by " def" [8, 9, 10, 11],
    // with no leaked LRM prefix glyph or offset shift.
    let mixed = layout_line(&ts, fid, "\u{5e9}\u{5dc}\u{5d5}\u{5dd} def");
    let mixed_idx: Vec<usize> = mixed.runs.iter().flat_map(|r| r.glyphs.iter().map(|g| g.index)).collect();
    assert_eq!(mixed_idx, vec![6, 4, 2, 0, 8, 9, 10, 11]);
    assert_eq!(mixed.len, "\u{5e9}\u{5dc}\u{5d5}\u{5dd} def".len());

    // Lam-alef ligature must not be split into two isolated glyphs.
    let la_got = visual_glyph_ids(&ts, fid, "\u{644}\u{627}");
    let la_iso_rtl = alone_glyph_ids(&ts, fid, "\u{627}\u{644}");
    let la_iso_ltr = alone_glyph_ids(&ts, fid, "\u{644}\u{627}");
    assert!(
        la_got != la_iso_rtl && la_got != la_iso_ltr,
        "lam-alef must form a ligature, got {la_got:?}"
    );
    Ok(())
}
