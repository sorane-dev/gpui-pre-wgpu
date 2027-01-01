// SPDX-License-Identifier: Apache-2.0
// Pure-Rust line shaping & BiDi layout engine using unicode-bidi + unicode-script + harfrust 0.16.2.

use std::collections::HashMap;
use std::ops::Range;

use gpui::{FontId, FontRun, GlyphId, LineLayout, Pixels, ShapedGlyph, ShapedRun, point};
#[cfg(test)]
use gpui::SharedString;
use harfrust::{Buffer, Direction, Feature, Language, Script, ShapeOptions, ShapePlan, ShaperFont, Tag};
use smallvec::SmallVec;
use unicode_bidi::{BidiClass, BidiInfo, Level};
use unicode_script::{Script as UnicodeScriptKind, UnicodeScript as _};
#[cfg(test)]
use unicode_segmentation::UnicodeSegmentation;

use super::font_db::font_covers_char;

/// One contiguous slice of a `FontRun` mapped to a single slot (`None` = primary, `Some(ix)` = fallback_chain[ix]).
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RunSpan {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) slot: Option<usize>,
    pub(crate) font_id: FontId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ShapePlanCacheKey {
    pub(crate) font_id: FontId,
    pub(crate) is_rtl: bool,
    pub(crate) script: Option<Script>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ShapedRunCacheKey {
    font_id: FontId,
    is_rtl: bool,
    script: Option<Script>,
    text: String,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CachedGlyph {
    pub(crate) gid: u32,
    pub(crate) cluster: u32,
    pub(crate) x_advance: i32,
    pub(crate) x_offset: i32,
    pub(crate) y_offset: i32,
}

#[derive(Debug, Clone)]
pub(crate) struct CachedShapedRun {
    pub(crate) glyphs: SmallVec<[CachedGlyph; 16]>,
}

const MAX_SHAPE_PLANS: usize = 256;
const MAX_SHAPED_RUN_CACHE: usize = 4096;
const MAX_CACHED_RUN_BYTES: usize = 256;

pub(crate) struct ShapingCaches {
    plans: HashMap<ShapePlanCacheKey, ShapePlan>,
    runs: HashMap<ShapedRunCacheKey, CachedShapedRun>,
    buffer: Buffer,
}

impl Default for ShapingCaches {
    fn default() -> Self {
        Self {
            plans: HashMap::new(),
            runs: HashMap::new(),
            buffer: Buffer::new(),
        }
    }
}

impl ShapingCaches {
    pub(crate) fn clear(&mut self) {
        self.plans.clear();
        self.runs.clear();
    }

    pub(crate) fn shape_run(
        &mut self,
        font_id: FontId,
        font: &harfrust::Font,
        features: &[Feature],
        language: Option<&Language>,
        text: &str,
        is_rtl: bool,
        script: Option<Script>,
    ) -> CachedShapedRun {
        let cacheable = text.len() <= MAX_CACHED_RUN_BYTES;
        if cacheable {
            let key = ShapedRunCacheKey {
                font_id,
                is_rtl,
                script,
                text: text.to_string(),
            };
            if let Some(hit) = self.runs.get(&key) {
                return hit.clone();
            }
        }

        let direction = if is_rtl {
            Direction::RightToLeft
        } else {
            Direction::LeftToRight
        };

        let plan_key = ShapePlanCacheKey {
            font_id,
            is_rtl,
            script,
        };
        if self.plans.len() >= MAX_SHAPE_PLANS && !self.plans.contains_key(&plan_key) {
            self.plans.clear();
        }
        let plan = self.plans.entry(plan_key).or_insert_with(|| {
            ShapePlan::new(font, direction, script, language, features)
        });

        self.buffer.clear();
        self.buffer.set_direction(direction);
        if let Some(sc) = script {
            self.buffer.set_script(Some(sc));
        }
        if let Some(lang) = language {
            self.buffer.set_language(Some(lang.clone()));
        }
        self.buffer.push_str(text);
        if script.is_none() {
            self.buffer.guess_segment_properties();
        }

        let shaper = ShaperFont::new(font);
        let opts = ShapeOptions::new().features(features).plan(Some(plan));
        if harfrust::shape(&shaper, &mut self.buffer, opts).is_err() {
            // Fallback without pre-built plan if script/direction differed after guess.
            self.buffer.clear();
            self.buffer.set_direction(direction);
            self.buffer.push_str(text);
            self.buffer.guess_segment_properties();
            let _ = harfrust::shape(&shaper, &mut self.buffer, ShapeOptions::new().features(features));
        }

        let infos = self.buffer.glyph_infos();
        let positions = self.buffer.glyph_positions();
        let mut glyphs = SmallVec::with_capacity(infos.len());
        for (info, pos) in infos.iter().zip(positions.iter()) {
            glyphs.push(CachedGlyph {
                gid: info.glyph_id,
                cluster: info.cluster,
                x_advance: pos.x_advance,
                x_offset: pos.x_offset,
                y_offset: pos.y_offset,
            });
        }

        let result = CachedShapedRun { glyphs };
        if cacheable {
            if self.runs.len() >= MAX_SHAPED_RUN_CACHE {
                self.runs.clear();
            }
            self.runs.insert(
                ShapedRunCacheKey {
                    font_id,
                    is_rtl,
                    script,
                    text: text.to_string(),
                },
                result.clone(),
            );
        }
        result
    }
}

#[inline(always)]
pub(crate) fn is_paragraph_separator(character: char) -> bool {
    unicode_bidi::bidi_class(character) == BidiClass::B
}

pub(crate) fn contains_paragraph_separator(text: &str) -> bool {
    if text
        .bytes()
        .any(|byte| matches!(byte, b'\n' | b'\r' | 0x1c | 0x1d | 0x1e))
    {
        return true;
    }
    !text.is_ascii() && text.chars().any(is_paragraph_separator)
}

pub(crate) fn clip_font_runs(font_runs: &[FontRun], range: Range<usize>) -> SmallVec<[FontRun; 4]> {
    let mut clipped = SmallVec::new();
    let mut offs = 0;
    for run in font_runs {
        let run_start = offs;
        offs += run.len;
        if offs <= range.start {
            continue;
        }
        if run_start >= range.end {
            break;
        }
        let start = run_start.max(range.start);
        let end = offs.min(range.end);
        if start < end {
            clipped.push(FontRun {
                len: end - start,
                font_id: run.font_id,
            });
        }
    }
    clipped
}

/// Returns true if `ch` has a right-to-left or explicit BiDi-control class under UAX #9.
/// Any string with no such characters under LTR paragraph base direction (`Level::ltr()`)
/// is mathematically guaranteed to resolve to a single LTR visual run.
#[inline]
fn is_rtl_or_bidi_control(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0590..=0x08FF
            | 0x200F
            | 0x202A..=0x202E
            | 0x2066..=0x2069
            | 0xFB1D..=0xFDFF
            | 0xFE70..=0xFEFF
            | 0x10800..=0x10FFF
            | 0x1E800..=0x1EFFF
    )
}

/// Visual BiDi runs in left-to-right order with native LTR paragraph base direction (K0129).
/// Pure LTR text (ASCII, Latin, CJK, Kana, Hangul, Emoji without RTL/BiDi controls) skips
/// `BidiInfo` allocation completely.
pub(crate) fn visual_bidi_runs(text: &str) -> SmallVec<[(Range<usize>, bool); 4]> {
    let mut out = SmallVec::new();
    if text.is_empty() {
        return out;
    }
    if text.is_ascii() || !text.chars().any(is_rtl_or_bidi_control) {
        out.push((0..text.len(), false));
        return out;
    }
    let bidi_info = BidiInfo::new(text, Some(Level::ltr()));
    if let Some(para) = bidi_info.paragraphs.first() {
        let (levels, runs) = bidi_info.visual_runs(para, 0..text.len());
        for run in runs {
            if run.is_empty() {
                continue;
            }
            let is_rtl = levels.get(run.start).is_some_and(|l| l.is_rtl());
            out.push((run, is_rtl));
        }
    } else {
        out.push((0..text.len(), false));
    }
    out
}

#[cfg(test)]
pub(crate) fn slot_font_id(
    slot: Option<usize>,
    primary: FontId,
    fallback_chain: &[(FontId, SharedString)],
) -> FontId {
    match slot {
        None => primary,
        Some(ix) => fallback_chain[ix].0,
    }
}

#[cfg(test)]
pub(crate) fn pick_covering_slot(
    ch: char,
    current: Option<usize>,
    primary: FontId,
    fallback_chain: &[(FontId, SharedString)],
    covers: &impl Fn(FontId, char) -> bool,
) -> Option<usize> {
    if (ch as u32) <= 0x7F {
        return None;
    }
    if covers(primary, ch) {
        return None;
    }
    let current_id = slot_font_id(current, primary, fallback_chain);
    if covers(current_id, ch) {
        return current;
    }
    fallback_chain
        .iter()
        .position(|(fb_id, _)| covers(*fb_id, ch))
}

/// Walks `text[run_offset..run_offset + run_len]` by grapheme cluster so combining marks,
/// variation selectors (IVS), and emoji ZWJ sequences stay in the same span.
#[cfg(test)]
pub(crate) fn compute_run_spans(
    text: &str,
    run_offset: usize,
    run_len: usize,
    primary: FontId,
    fallback_chain: &[(FontId, SharedString)],
    covers: &impl Fn(FontId, char) -> bool,
) -> SmallVec<[RunSpan; 4]> {
    let mut spans = SmallVec::new();
    let run_end = run_offset + run_len;
    if run_end <= run_offset {
        return spans;
    }
    if fallback_chain.is_empty() {
        spans.push(RunSpan {
            start: run_offset,
            end: run_end,
            slot: None,
            font_id: primary,
        });
        return spans;
    }
    let run_text = &text[run_offset..run_end];
    let mut span_start = run_offset;
    let mut span_slot: Option<usize> = None;
    let mut span_font_id = primary;
    for (grapheme_idx, grapheme) in run_text.grapheme_indices(true) {
        let abs = run_offset + grapheme_idx;
        let ch = grapheme.chars().next().unwrap_or('\0');
        let next_slot = pick_covering_slot(ch, span_slot, primary, fallback_chain, covers);
        if next_slot == span_slot {
            continue;
        }
        if abs > span_start {
            spans.push(RunSpan {
                start: span_start,
                end: abs,
                slot: span_slot,
                font_id: span_font_id,
            });
        }
        span_start = abs;
        span_slot = next_slot;
        span_font_id = slot_font_id(next_slot, primary, fallback_chain);
    }
    if span_start < run_end {
        spans.push(RunSpan {
            start: span_start,
            end: run_end,
            slot: span_slot,
            font_id: span_font_id,
        });
    }
    spans
}

/// Extract base char + optional variation selector (IVS U+E0100..=U+E01EF or VS U+FE00..=U+FE0F)
/// from a grapheme cluster.
pub(crate) fn grapheme_base_and_vs(grapheme: &str) -> (char, Option<char>, bool) {
    let mut chars = grapheme.chars();
    let base = chars.next().unwrap_or('\0');
    let second = chars.next();
    let vs = second.filter(|&c| {
        matches!(c, '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}')
    });
    let prefer_emoji = second == Some('\u{FE0F}')
        || grapheme.contains('\u{200D}')
        || is_emoji_presentation_default(base);
    (base, vs, prefer_emoji)
}

fn is_emoji_presentation_default(ch: char) -> bool {
    matches!(
        ch as u32,
        0x1F300..=0x1F5FF
            | 0x1F600..=0x1F64F
            | 0x1F680..=0x1F6FF
            | 0x1F700..=0x1F77F
            | 0x1F900..=0x1F9FF
            | 0x1FA70..=0x1FAFF
            | 0x2600..=0x26FF
            | 0x2700..=0x27BF
    )
}

/// Checks whether a `skrifa::Font` covers all non-VS/non-ZWJ codepoints of a grapheme cluster
/// (evaluating `DMAP` -> `cmap` and `cmap 15` -> `14`).
pub(crate) fn font_covers_grapheme(font: &skrifa::Font, grapheme: &str) -> bool {
    let (base, vs, _) = grapheme_base_and_vs(grapheme);
    if !font_covers_char(font, base, vs) {
        return false;
    }
    for ch in grapheme.chars().skip(1) {
        if ch.is_control()
            || matches!(
                ch,
                '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}' | '\u{200C}' | '\u{200D}'
            )
        {
            continue;
        }
        if !font_covers_char(font, ch, None) {
            return false;
        }
    }
    true
}

/// Split a single-font text range into contiguous UAX #24 script runs (inheriting Common/Inherited
/// into the active strong script, or looking ahead for leading Common/Inherited characters).
pub(crate) fn split_by_script(
    text: &str,
    range: Range<usize>,
) -> SmallVec<[(Range<usize>, Option<Script>); 4]> {
    let mut out = SmallVec::new();
    if range.is_empty() {
        return out;
    }
    let slice = &text[range.clone()];
    if slice.is_ascii() {
        out.push((range, Some(Script::LATIN)));
        return out;
    }

    let mut cur_start = range.start;
    let mut cur_script: Option<UnicodeScriptKind> = None;

    for (rel_idx, ch) in slice.char_indices() {
        let sc = ch.script();
        if matches!(
            sc,
            UnicodeScriptKind::Common | UnicodeScriptKind::Inherited | UnicodeScriptKind::Unknown
        ) {
            continue;
        }
        match cur_script {
            None => {
                cur_script = Some(sc);
            }
            Some(prev) if prev == sc => {}
            Some(prev) => {
                let split_at = range.start + rel_idx;
                out.push((cur_start..split_at, to_harfrust_script(prev)));
                cur_start = split_at;
                cur_script = Some(sc);
            }
        }
    }
    if cur_start < range.end {
        let hr_script = cur_script
            .and_then(to_harfrust_script)
            .or(Some(Script::COMMON));
        out.push((cur_start..range.end, hr_script));
    }
    out
}

fn to_harfrust_script(sc: UnicodeScriptKind) -> Option<Script> {
    let tag = Tag::new_checked(sc.short_name().as_bytes()).ok()?;
    Script::from_iso15924_tag(tag)
}

/// Helper to push shaped glyphs from a `CachedShapedRun` into `runs` while tracking cursor & missing clusters.
pub(crate) fn emit_shaped_run(
    runs: &mut Vec<ShapedRun>,
    missing_indices: &mut Vec<usize>,
    font_id: FontId,
    is_emoji: bool,
    upem: f32,
    font_size: Pixels,
    sub_start: usize,
    cursor_x: &mut f32,
    shaped: &CachedShapedRun,
) {
    let scale = f32::from(font_size) / upem.max(1.0);
    for g in &shaped.glyphs {
        let abs_index = sub_start + g.cluster as usize;
        if g.gid == 0 {
            missing_indices.push(abs_index);
        }
        // Prevent crash caused by variation selectors in emoji fonts (matching CosmicTextSystem).
        if g.gid == 3 && is_emoji {
            *cursor_x += g.x_advance as f32 * scale;
            continue;
        }
        let shaped_glyph = ShapedGlyph {
            id: GlyphId(g.gid),
            position: point(
                (*cursor_x + g.x_offset as f32 * scale).into(),
                (-(g.y_offset as f32 * scale)).into(),
            ),
            index: abs_index,
            is_emoji,
        };
        *cursor_x += g.x_advance as f32 * scale;

        if let Some(last_run) = runs.last_mut().filter(|r| r.font_id == font_id) {
            last_run.glyphs.push(shaped_glyph);
        } else {
            runs.push(ShapedRun {
                font_id,
                glyphs: vec![shaped_glyph],
            });
        }
    }
}

pub(crate) fn merge_segment_into_layout(
    layout: &mut LineLayout,
    range_start: usize,
    mut segment: LineLayout,
) {
    for run in &mut segment.runs {
        for glyph in &mut run.glyphs {
            glyph.index += range_start;
            glyph.position.x += layout.width;
        }
    }
    for mut run in segment.runs {
        if let Some(same_run) = layout
            .runs
            .last_mut()
            .filter(|last| last.font_id == run.font_id)
        {
            same_run.glyphs.append(&mut run.glyphs);
        } else {
            layout.runs.push(run);
        }
    }
    layout.width += segment.width;
    layout.ascent = layout.ascent.max(segment.ascent);
    layout.descent = layout.descent.max(segment.descent);
}
