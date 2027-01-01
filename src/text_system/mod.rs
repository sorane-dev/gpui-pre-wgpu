// SPDX-License-Identifier: Apache-2.0
// Unified Pure-Rust PlatformTextSystem for ISO/IEC 14496-22:2026 (Open Font Format 5th ed.).
// Replaces cosmic-text + swash + fontdb with read-fonts 0.47 + skrifa 0.50 + harfrust 0.16.2 + zeno 0.3 + unicode-bidi.

mod font_db;
mod raster;
mod shaping;

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use anyhow::{Context as _, Result};
use collections::HashMap;
use gpui::{
    Bounds, DevicePixels, FallbackFontClass, Font, FontFallbacks, FontFeatures, FontId,
    FontMetrics, FontRun, GlyphId, IsZero as _, LineLayout, MissingGlyph, MissingGlyphSink, Pixels,
    PlatformTextSystem, RenderGlyphParams, ShapedRun, SharedString, Size, TextRenderingMode, point,
    size,
};
use harfrust::{Feature, Language, Tag};
use parking_lot::RwLock;
use skrifa::Font as SkrifaFont;
use smallvec::SmallVec;
use unicode_segmentation::UnicodeSegmentation;

use self::font_db::{FaceId, FaceStyle, FontRegistry, check_is_known_emoji_font};
pub use self::raster::EmojiRasterizer;
use self::raster::{GlyphImage, ImageContent, RasterCache};
use self::shaping::{
    ShapingCaches, clip_font_runs, contains_paragraph_separator, emit_shaped_run,
    font_covers_grapheme, grapheme_base_and_vs, is_paragraph_separator, merge_segment_into_layout,
    split_by_script, visual_bidi_runs,
};
#[cfg(test)]
use self::shaping::{RunSpan, compute_run_spans, pick_covering_slot, slot_font_id};

/// Unified Pure-Rust text system supporting ISO/IEC 14496-22:2026 across all platforms.
pub struct UnifiedTextSystem(RwLock<TextSystemState>);

/// Source-compatible alias for existing callers (`gpui-pre-linux`, `gpui-pre-web`, `gpui-ios`, `gpui-android`).
pub type CosmicTextSystem = UnifiedTextSystem;

/// Serif (mincho) or sans (gothic) design of a face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceClass {
    Serif,
    Sans,
}

/// Class from the OS/2 table of the face `index` of an sfnt/ttc file (supports TTC v1.0/1.1/2.0/2.1).
pub fn os2_face_class(data: &[u8], index: u32) -> Option<FaceClass> {
    let be16 = |at: usize| data.get(at..at + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize);
    let be32 = |at: usize| {
        data.get(at..at + 4)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let base = ttc_face_offset(data, index)?;
    let tables = be16(base + 4)?;
    let os2 = (0..tables).find_map(|i| {
        let record = base + 12 + 16 * i;
        (data.get(record..record + 4)? == b"OS/2").then(|| be32(record + 8))?
    })?;
    let class = *data.get(os2 + 30)?;
    match class {
        1..=5 | 7 => return Some(FaceClass::Serif),
        8 => return Some(FaceClass::Sans),
        _ => {}
    }
    if *data.get(os2 + 32)? != 2 {
        return None;
    }
    match *data.get(os2 + 33)? {
        3..=10 => Some(FaceClass::Serif),
        11..=14 | 16 => Some(FaceClass::Sans),
        _ => None,
    }
}

/// Returns the byte offset of face `index` in a single SFNT or TTC v1.0/1.1/2.0/2.1 collection.
fn ttc_face_offset(data: &[u8], index: u32) -> Option<usize> {
    if data.get(0..4)? != b"ttcf" {
        return (index == 0).then_some(0);
    }
    let be16 = |at: usize| data.get(at..at + 2).map(|b| u16::from_be_bytes([b[0], b[1]]));
    let be32 = |at: usize| {
        data.get(at..at + 4)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let major = be16(4)?;
    let minor = be16(6)?;
    let legacy_count = be32(8)?;
    let idx = index as usize;
    if matches!(major, 1 | 2) && minor >= 1 {
        // ISO/IEC 14496-22:2026 TTC 1.1 / 2.1 extended directory list.
        let legacy_end = 12usize.checked_add(legacy_count.checked_mul(4)?)?;
        let count_pos = legacy_end.checked_add(if major == 2 { 12 } else { 0 })?;
        let ext_count = be32(count_pos)?;
        if idx >= ext_count {
            return None;
        }
        be32(count_pos.checked_add(4)?.checked_add(idx.checked_mul(4)?)?)
    } else {
        if idx >= legacy_count {
            return None;
        }
        be32(12usize.checked_add(idx.checked_mul(4)?)?)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FontKey {
    family: SharedString,
    features: FontFeatures,
    fallbacks: Option<FontFallbacks>,
}

impl FontKey {
    fn new(family: SharedString, features: FontFeatures, fallbacks: Option<FontFallbacks>) -> Self {
        Self {
            family,
            features,
            fallbacks,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LoadedFontKey {
    face_id: FaceId,
    font: FontKey,
    variable_weight: Option<u16>,
}

struct LoadedFont {
    face_id: FaceId,
    /// `skrifa::Font` == `harfrust::Font` (already instantiated with `variations`, sharing all tables zero-copy).
    font: SkrifaFont,
    features: SmallVec<[Feature; 4]>,
    is_known_emoji_font: bool,
    weight: u16,
    variations: SmallVec<[([u8; 4], f32); 2]>,
    user_fallback_chain: Arc<[(FontId, SharedString)]>,
    synthetic_bold: bool,
    synthetic_italic: bool,
}

struct TextSystemState {
    registry: FontRegistry,
    raster: RasterCache,
    shaping: ShapingCaches,
    pending_glyph_images: HashMap<RenderGlyphParams, GlyphImage>,
    loaded_fonts: Vec<LoadedFont>,
    loaded_font_ids_by_key: HashMap<LoadedFontKey, FontId>,
    font_ids_by_family_cache: HashMap<FontKey, SmallVec<[FontId; 4]>>,
    /// Cache for implicit fallback `FaceId` + `weight` -> `FontId`.
    fallback_font_ids: HashMap<(FaceId, u16), FontId>,
    /// Cache for synthetic bold/italic copies of an existing `FontId`.
    synthetic_font_ids: HashMap<(FontId, bool, bool), FontId>,
    system_font_fallback: String,
    missing_glyph_sink: Option<Arc<dyn MissingGlyphSink>>,
    shaping_language: Option<Language>,
    rendering_mode: TextRenderingMode,
    synthetic_styles_enabled: bool,
}

impl UnifiedTextSystem {
    pub fn new(system_font_fallback: &str) -> Self {
        let registry = FontRegistry::new(true);
        let shaping_language = registry.han_locale.parse::<Language>().ok();
        Self(RwLock::new(TextSystemState {
            registry,
            raster: RasterCache::default(),
            shaping: ShapingCaches::default(),
            pending_glyph_images: HashMap::default(),
            loaded_fonts: Vec::new(),
            loaded_font_ids_by_key: HashMap::default(),
            font_ids_by_family_cache: HashMap::default(),
            fallback_font_ids: HashMap::default(),
            synthetic_font_ids: HashMap::default(),
            system_font_fallback: system_font_fallback.to_string(),
            missing_glyph_sink: None,
            shaping_language,
            rendering_mode: TextRenderingMode::Subpixel,
            synthetic_styles_enabled: false,
        }))
    }

    pub fn new_without_system_fonts(system_font_fallback: &str) -> Self {
        let registry = FontRegistry::new(false);
        Self(RwLock::new(TextSystemState {
            registry,
            raster: RasterCache::default(),
            shaping: ShapingCaches::default(),
            pending_glyph_images: HashMap::default(),
            loaded_fonts: Vec::new(),
            loaded_font_ids_by_key: HashMap::default(),
            font_ids_by_family_cache: HashMap::default(),
            fallback_font_ids: HashMap::default(),
            synthetic_font_ids: HashMap::default(),
            system_font_fallback: system_font_fallback.to_string(),
            missing_glyph_sink: None,
            shaping_language: None,
            rendering_mode: TextRenderingMode::Subpixel,
            synthetic_styles_enabled: false,
        }))
    }

    /// Adds the font file at `path` via read-only mmap without copying into RAM (K0066).
    pub fn add_font_file(&self, path: &std::path::Path) -> Result<()> {
        self.0.write().add_font_file(path)
    }

    /// Registers an OS-discovered system font file via read-only mmap (deduplicated by canonical path).
    pub fn add_system_font_file(&self, path: &std::path::Path) -> Result<()> {
        self.0.write().add_system_font_file(path)
    }

    /// Registers a platform family alias (e.g. `.SystemUIFont` -> `SF Pro` or `Segoe UI`).
    pub fn register_family_alias(&self, alias: &str, target: &str) {
        let mut state = self.0.write();
        state.font_ids_by_family_cache.clear();
        state.registry.register_family_alias(alias, target);
    }

    /// Installs an optional platform emoji rasterizer callback (e.g. CoreText for macOS `emjc` bitmaps).
    pub fn set_emoji_rasterizer(&self, hook: EmojiRasterizer) {
        self.0.write().raster.set_emoji_rasterizer(hook);
    }

    /// Sets the `TextRenderingMode` reported by `PlatformTextSystem::recommended_rendering_mode`.
    pub fn set_rendering_mode(&self, mode: TextRenderingMode) {
        self.0.write().rendering_mode = mode;
    }

    /// Enables or disables synthetic bold/italic synthesis when a requested weight/style has no matching face.
    pub fn set_synthetic_styles_enabled(&self, enabled: bool) {
        let mut state = self.0.write();
        state.synthetic_styles_enabled = enabled;
        state.font_ids_by_family_cache.clear();
    }

    /// Returns the selected face's weight and style, which may differ from the request.
    pub fn font_weight_and_style(
        &self,
        font_id: FontId,
    ) -> Result<(gpui::FontWeight, gpui::FontStyle)> {
        let state = self.0.read();
        let loaded = state
            .loaded_fonts
            .get(font_id.0)
            .context("invalid font ID")?;
        let face = state
            .registry
            .face(loaded.face_id)
            .context("font face not found")?;
        Ok((gpui::FontWeight(loaded.weight as f32), face.style.into()))
    }

    /// Whether `face` belongs to the families `requested` asked for (its own family or one of its fallbacks).
    pub fn face_in_requested_families(&self, requested: FontId, face: FontId) -> bool {
        self.0.read().face_in_requested_families(requested, face)
    }

    /// The class of a loaded face (`OS/2` `sFamilyClass`, else PANOSE), or `None`.
    pub fn face_class(&self, font_id: FontId) -> Option<FaceClass> {
        let state = self.0.read();
        let loaded = state.loaded_fonts.get(font_id.0)?;
        state.registry.face(loaded.face_id)?.face_class
    }

    /// Builds reports for unresolved source indices after an outer text system has applied its own fallback.
    pub fn missing_glyphs(
        &self,
        text: &str,
        font_runs: &[FontRun],
        missing_text_indices: impl IntoIterator<Item = usize>,
    ) -> Vec<MissingGlyph> {
        self.0
            .read()
            .missing_glyphs(text, font_runs, missing_text_indices)
    }
}

impl PlatformTextSystem for UnifiedTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.0.write().add_fonts(fonts)
    }

    fn set_missing_glyph_sink(&self, sink: Option<Arc<dyn MissingGlyphSink>>) {
        self.0.write().missing_glyph_sink = sink;
    }

    fn all_font_names(&self) -> Vec<String> {
        self.0.read().registry.all_font_names()
    }

    fn font_id(&self, font: &Font) -> Result<FontId> {
        let mut state = self.0.write();
        let key = FontKey::new(
            font.family.clone(),
            font.features.clone(),
            font.fallbacks.clone(),
        );
        let candidates = if let Some(font_ids) = state.font_ids_by_family_cache.get(&key) {
            font_ids.clone()
        } else {
            let font_ids =
                state.load_family(&font.family, &font.features, font.fallbacks.as_ref())?;
            state
                .font_ids_by_family_cache
                .insert(key.clone(), font_ids.clone());
            font_ids
        };

        let ix = find_best_match(font, &candidates, &state)?;
        let base_id = candidates[ix];
        let resolved = state.resolve_variable_weight(base_id, &key, font.weight)?;
        Ok(state.resolve_synthetic_style(resolved, font))
    }

    fn prewarm_fonts(&self, font_ids: &[FontId]) {
        let state = self.0.read();
        for &font_id in font_ids {
            if let Some(loaded) = state.loaded_fonts.get(font_id.0) {
                let _ = harfrust::ShaperFont::new(&loaded.font);
            }
        }
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        let state = self.0.read();
        let loaded = state.loaded_font(font_id);
        let m = loaded.font.metrics();
        let sm = loaded.font.style_metrics();
        let line = if m.use_typo_metrics {
            m.typo_line.or(m.hhea_line)
        } else {
            m.hhea_line.or(m.typo_line)
        }
        .unwrap_or_default();
        let ascent = line.ascender.to_f32();
        let descent = line.descender.to_f32(); // negative in read-fonts LineBox, matching GPUI FontMetrics
        let line_gap = line.line_gap.to_f32();
        let underline_position = sm.underline.map_or(0.0, |u| u.position.to_f32());
        let underline_thickness = sm.underline.map_or(0.0, |u| u.thickness.to_f32());
        let cap_height = m.cap_height.map_or(0.0, |v| v.to_f32());
        let x_height = m.x_height.map_or(0.0, |v| v.to_f32());
        let max_width = m.max_h_advance.map_or(0.0, |v| v.to_f32());

        FontMetrics {
            units_per_em: u32::from(m.units_per_em),
            ascent,
            descent,
            line_gap,
            underline_position,
            underline_thickness,
            cap_height,
            x_height,
            bounding_box: Bounds {
                origin: point(0.0, 0.0),
                size: size(max_width, ascent - descent),
            },
        }
    }

    fn font_data(&self, font_id: FontId) -> Option<(Arc<Vec<u8>>, u32)> {
        let mut state = self.0.write();
        let face_id = state.loaded_fonts.get(font_id.0)?.face_id;
        let face = state.registry.face(face_id)?;
        let index = face.index;
        let ptr_key = face.backing.ptr_key();
        let bytes = face.backing.bytes().to_vec();
        let data = state
            .registry
            .font_files
            .entry(ptr_key)
            .or_insert_with(|| Arc::new(bytes))
            .clone();
        Some((data, index))
    }

    fn font_tables(&self, font_id: FontId, tags: &[[u8; 4]]) -> Option<(Arc<Vec<u8>>, u32)> {
        let state = self.0.read();
        let face_id = state.loaded_fonts.get(font_id.0)?.face_id;
        let face = state.registry.face(face_id)?;
        let bytes = face.backing.bytes();
        sfnt_of_tables(
            &|at, len| bytes.get(at..at.checked_add(len)?).map(<[u8]>::to_vec),
            face.index,
            tags,
        )
        .map(|data| (Arc::new(data), 0))
    }

    fn font_file(&self, font_id: FontId) -> Option<(std::path::PathBuf, u32)> {
        #[cfg(not(target_family = "wasm"))]
        {
            let state = self.0.read();
            let face_id = state.loaded_fonts.get(font_id.0)?.face_id;
            let face = state.registry.face(face_id)?;
            Some((face.backing.path()?.clone(), face.index))
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = font_id;
            None
        }
    }

    fn font_variations(&self, font_id: FontId) -> Vec<([u8; 4], f32)> {
        self.0
            .read()
            .loaded_fonts
            .get(font_id.0)
            .map(|loaded| loaded.variations.to_vec())
            .unwrap_or_default()
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        let state = self.0.read();
        let loaded = state.loaded_font(font_id);
        let gm = loaded.font.glyph_metrics();
        let gid = skrifa::GlyphId::new(glyph_id.0);
        Ok(Bounds {
            origin: point(0.0, 0.0),
            size: size(gm.h_advance(gid), gm.v_advance(gid)),
        })
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        let state = self.0.read();
        let loaded = state.loaded_font(font_id);
        let gm = loaded.font.glyph_metrics();
        let gid = skrifa::GlyphId::new(glyph_id.0);
        Ok(Size {
            width: gm.h_advance(gid),
            height: gm.v_advance(gid),
        })
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        let state = self.0.read();
        let loaded = state.loaded_fonts.get(font_id.0)?;
        let gid = loaded.font.charmap().map_unicode(ch)?.to_u32();
        (gid != 0).then_some(GlyphId(gid))
    }

    fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        self.0.write().raster_bounds(params)
    }

    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        self.0.write().rasterize_glyph(params, raster_bounds)
    }

    fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
        self.0.write().layout_line(text, font_size, runs)
    }

    fn synthetic_style(&self, font_id: FontId) -> (bool, bool) {
        self.0
            .read()
            .loaded_fonts
            .get(font_id.0)
            .map_or((false, false), |loaded| {
                (loaded.synthetic_bold, loaded.synthetic_italic)
            })
    }

    fn recommended_rendering_mode(
        &self,
        _font_id: FontId,
        _font_size: Pixels,
    ) -> TextRenderingMode {
        self.0.read().rendering_mode
    }
}

impl TextSystemState {
    fn loaded_font(&self, font_id: FontId) -> &LoadedFont {
        &self.loaded_fonts[font_id.0]
    }

    fn family_names(&self, font_id: FontId) -> Vec<String> {
        self.loaded_fonts
            .get(font_id.0)
            .and_then(|loaded| self.registry.face(loaded.face_id))
            .map(|face| face.families.to_vec())
            .unwrap_or_default()
    }

    fn face_in_requested_families(&self, requested: FontId, face: FontId) -> bool {
        if requested == face {
            return true;
        }
        let face_names = self.family_names(face);
        let is_requested = |name: &str| face_names.iter().any(|n| n.eq_ignore_ascii_case(name));
        if self.family_names(requested).iter().any(|n| is_requested(n)) {
            return true;
        }
        let Some(loaded) = self.loaded_fonts.get(requested.0) else {
            return false;
        };
        loaded.user_fallback_chain.iter().any(|(id, name)| {
            *id == face
                || is_requested(name)
                || self.family_names(*id).iter().any(|n| is_requested(n))
        })
    }

    fn add_font_file(&mut self, path: &std::path::Path) -> Result<()> {
        self.font_ids_by_family_cache.clear();
        self.shaping.clear();
        self.registry.add_font_file(path, true)?;
        Ok(())
    }

    fn add_system_font_file(&mut self, path: &std::path::Path) -> Result<()> {
        let added = self.registry.add_font_file(path, false)?;
        if !added.is_empty() {
            self.font_ids_by_family_cache.clear();
            self.shaping.clear();
        }
        Ok(())
    }

    fn resolve_synthetic_style(&mut self, base_id: FontId, requested: &Font) -> FontId {
        if !self.synthetic_styles_enabled {
            return base_id;
        }
        let Some(base) = self.loaded_fonts.get(base_id.0) else {
            return base_id;
        };
        let face_style = self
            .registry
            .face(base.face_id)
            .map_or(FaceStyle::Normal, |f| f.style);
        let want_bold = requested.weight.0 >= 600.0;
        let want_italic = requested.style != gpui::FontStyle::Normal;
        let synthetic_bold = want_bold && base.weight < 600;
        let synthetic_italic = want_italic && face_style == FaceStyle::Normal;
        if !synthetic_bold && !synthetic_italic {
            return base_id;
        }
        let key = (base_id, synthetic_bold, synthetic_italic);
        if let Some(&cached) = self.synthetic_font_ids.get(&key) {
            return cached;
        }
        let synth = LoadedFont {
            face_id: base.face_id,
            font: base.font.clone(),
            features: base.features.clone(),
            is_known_emoji_font: base.is_known_emoji_font,
            weight: base.weight,
            variations: base.variations.clone(),
            user_fallback_chain: Arc::clone(&base.user_fallback_chain),
            synthetic_bold,
            synthetic_italic,
        };
        let id = FontId(self.loaded_fonts.len());
        self.loaded_fonts.push(synth);
        self.synthetic_font_ids.insert(key, id);
        id
    }

    #[profiling::function]
    fn add_fonts(&mut self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.font_ids_by_family_cache.clear();
        self.shaping.clear();
        for bytes in fonts {
            self.registry.add_memory_font(bytes, true);
        }
        Ok(())
    }

    #[profiling::function]
    fn load_family(
        &mut self,
        name: &str,
        features: &FontFeatures,
        fallbacks: Option<&FontFallbacks>,
    ) -> Result<SmallVec<[FontId; 4]>> {
        let loaded_font_key = FontKey::new(
            SharedString::from(name.to_owned()),
            features.clone(),
            fallbacks.cloned(),
        );

        let user_fallback_chain: Arc<[(FontId, SharedString)]> = match fallbacks {
            Some(fallbacks) if !fallbacks.fallback_list().is_empty() => {
                let mut chain: Vec<(FontId, SharedString)> = Vec::new();
                for fallback_name in fallbacks.fallback_list() {
                    let fb_key = FontKey::new(
                        SharedString::from(fallback_name.clone()),
                        features.clone(),
                        None,
                    );
                    let fb_ids = if let Some(cached) = self.font_ids_by_family_cache.get(&fb_key) {
                        cached.clone()
                    } else {
                        let loaded = self.load_family(fallback_name, features, None)?;
                        self.font_ids_by_family_cache
                            .insert(fb_key.clone(), loaded.clone());
                        loaded
                    };
                    let Some(&fb_id) = fb_ids.first() else {
                        continue;
                    };
                    let face_id = self.loaded_fonts[fb_id.0].face_id;
                    if let Some(face) = self.registry.face(face_id)
                        && let Some(family) = face.families.first()
                    {
                        chain.push((fb_id, SharedString::from(family.clone())));
                    }
                }
                Arc::from(chain)
            }
            _ => Arc::from(Vec::new()),
        };

        let resolved_name = gpui::font_name_with_fallbacks(name, &self.system_font_fallback);
        let effective_name = self.registry.resolve_family_name(&resolved_name).into_owned();
        let face_ids = self.registry.face_ids_for_family(&effective_name);
        let hr_features = parse_harfrust_features(features)?;

        let mut loaded_font_ids = SmallVec::new();
        for face_id in face_ids {
            let key = LoadedFontKey {
                face_id,
                font: loaded_font_key.clone(),
                variable_weight: None,
            };
            if let Some(&font_id) = self.loaded_font_ids_by_key.get(&key) {
                self.loaded_fonts[font_id.0].user_fallback_chain = Arc::clone(&user_fallback_chain);
                loaded_font_ids.push(font_id);
                continue;
            }

            let (postscript_name, face_weight, added_by_app, is_colour, font_opt) = {
                let Some(entry) = self.registry.face_mut(face_id) else {
                    continue;
                };
                let ps = entry.postscript_name.clone();
                let w = entry.weight;
                let added = entry.added_by_app;
                let colour = entry.is_colour;
                let f = entry.get_or_load_font();
                (ps, w, added, colour, f)
            };
            let Some(mut font) = font_opt else {
                continue;
            };

            let allowed_bad_font_names = ["SegoeFluentIcons", "Segoe Fluent Icons"];
            let has_m = font
                .charmap()
                .map_unicode('m')
                .is_some_and(|g| g.to_u32() != 0);
            if !has_m
                && !allowed_bad_font_names.contains(&postscript_name.as_str())
                && !added_by_app
                && !is_colour
            {
                self.registry.remove_face(face_id);
                continue;
            }

            let (weight, variations) = match wght_axis_range(&font) {
                Some((min_w, default_w, max_w)) => {
                    let (w, val) = clamp_wght_variation(default_w, min_w, default_w, max_w);
                    if (val - default_w).abs() > f32::EPSILON {
                        font = font
                            .instance_builder()
                            .variations([("wght", val)])
                            .build();
                    }
                    (w, smallvec::smallvec![(*b"wght", val)])
                }
                None => (face_weight, SmallVec::new()),
            };

            let font_id = FontId(self.loaded_fonts.len());
            loaded_font_ids.push(font_id);
            self.loaded_fonts.push(LoadedFont {
                face_id,
                font,
                features: hr_features.clone(),
                is_known_emoji_font: check_is_known_emoji_font(&postscript_name),
                weight,
                variations,
                user_fallback_chain: Arc::clone(&user_fallback_chain),
                synthetic_bold: false,
                synthetic_italic: false,
            });
            self.loaded_font_ids_by_key.insert(key, font_id);
        }

        Ok(loaded_font_ids)
    }

    fn resolve_fallback_chain_weight(
        &mut self,
        chain: &Arc<[(FontId, SharedString)]>,
        features: &FontFeatures,
        font_weight: gpui::FontWeight,
    ) -> Result<Arc<[(FontId, SharedString)]>> {
        if chain.is_empty() {
            return Ok(Arc::clone(chain));
        }
        let mut resolved: Vec<(FontId, SharedString)> = Vec::with_capacity(chain.len());
        let mut changed = false;
        for (fb_id, fb_family) in chain.iter() {
            let fb_key = FontKey::new(fb_family.clone(), features.clone(), None);
            let next_id = self.resolve_variable_weight(*fb_id, &fb_key, font_weight)?;
            if next_id != *fb_id {
                changed = true;
            }
            resolved.push((next_id, fb_family.clone()));
        }
        if !changed {
            return Ok(Arc::clone(chain));
        }
        Ok(Arc::from(resolved))
    }

    fn resolve_variable_weight(
        &mut self,
        base_id: FontId,
        key: &FontKey,
        font_weight: gpui::FontWeight,
    ) -> Result<FontId> {
        let (face_id, base_weight, range, base_chain) = {
            let base = self.loaded_font(base_id);
            (
                base.face_id,
                base.weight,
                wght_axis_range(&base.font),
                Arc::clone(&base.user_fallback_chain),
            )
        };
        let user_fallback_chain =
            self.resolve_fallback_chain_weight(&base_chain, &key.features, font_weight)?;
        let chain_changed = user_fallback_chain.len() != base_chain.len()
            || user_fallback_chain
                .iter()
                .zip(base_chain.iter())
                .any(|(a, b)| a.0 != b.0);

        let (cache_weight, target_weight, varied_value) = match range {
            Some((min_w, default_w, max_w)) => {
                let (tw, val) = clamp_wght_variation(font_weight.0, min_w, default_w, max_w);
                if base_weight == tw && !chain_changed {
                    return Ok(base_id);
                }
                (tw, tw, Some(val))
            }
            None => {
                if !chain_changed {
                    return Ok(base_id);
                }
                let requested = font_weight.0.round().clamp(1.0, 1000.0) as u16;
                (requested, base_weight, None)
            }
        };

        let var_key = LoadedFontKey {
            face_id,
            font: key.clone(),
            variable_weight: Some(cache_weight),
        };
        if let Some(&cached_id) = self.loaded_font_ids_by_key.get(&var_key) {
            return Ok(cached_id);
        }

        let (features, is_known_emoji_font, base_font, base_variations) = {
            let base = self.loaded_font(base_id);
            (
                base.features.clone(),
                base.is_known_emoji_font,
                base.font.clone(),
                base.variations.clone(),
            )
        };
        let (varied_font, variations) = match varied_value {
            Some(val) => {
                let inst = base_font
                    .default_instance()
                    .instance_builder()
                    .variations([("wght", val)])
                    .build();
                (inst, smallvec::smallvec![(*b"wght", val)])
            }
            None => (base_font, base_variations),
        };
        let font_id = FontId(self.loaded_fonts.len());
        self.loaded_fonts.push(LoadedFont {
            face_id,
            font: varied_font,
            features,
            is_known_emoji_font,
            weight: target_weight,
            variations,
            user_fallback_chain,
            synthetic_bold: false,
            synthetic_italic: false,
        });
        self.loaded_font_ids_by_key.insert(var_key, font_id);
        Ok(font_id)
    }

    fn font_id_for_fallback_face(
        &mut self,
        face_id: FaceId,
        requested_weight: u16,
    ) -> Option<FontId> {
        let key = (face_id, requested_weight);
        if let Some(&id) = self.fallback_font_ids.get(&key) {
            return Some(id);
        }
        let (postscript_name, face_weight, base_font) = {
            let entry = self.registry.face_mut(face_id)?;
            (
                entry.postscript_name.clone(),
                entry.weight,
                entry.get_or_load_font()?,
            )
        };
        let (weight, variations, font) = match wght_axis_range(&base_font) {
            Some((min_w, default_w, max_w)) => {
                let (w, val) = clamp_wght_variation(requested_weight as f32, min_w, default_w, max_w);
                let inst = base_font
                    .instance_builder()
                    .variations([("wght", val)])
                    .build();
                (w, smallvec::smallvec![(*b"wght", val)], inst)
            }
            None => (face_weight, SmallVec::new(), base_font),
        };
        let font_id = FontId(self.loaded_fonts.len());
        self.loaded_fonts.push(LoadedFont {
            face_id,
            font,
            features: SmallVec::new(),
            is_known_emoji_font: check_is_known_emoji_font(&postscript_name),
            weight,
            variations,
            user_fallback_chain: Arc::from(Vec::new()),
            synthetic_bold: false,
            synthetic_italic: false,
        });
        self.fallback_font_ids.insert(key, font_id);
        Some(font_id)
    }

    fn raster_bounds(&mut self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        let image = self.render_glyph_image(params)?;
        let bounds = Bounds {
            origin: point(image.placement.left.into(), (-image.placement.top).into()),
            size: size(image.placement.width.into(), image.placement.height.into()),
        };
        if !bounds.is_zero() {
            self.pending_glyph_images.insert(params.clone(), image);
        }
        Ok(bounds)
    }

    #[profiling::function]
    fn rasterize_glyph(
        &mut self,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        if glyph_bounds.size.width.0 == 0 || glyph_bounds.size.height.0 == 0 {
            anyhow::bail!("glyph bounds are empty");
        }
        let mut image = match self.pending_glyph_images.remove(params) {
            Some(image) => image,
            None => self.render_glyph_image(params)?,
        };
        let bitmap_size = glyph_bounds.size;
        match image.content {
            ImageContent::Color | ImageContent::SubpixelMask => {
                // Convert RGBA -> BGRA for GPUI's atlas textures.
                for pixel in image.data.chunks_exact_mut(4) {
                    pixel.swap(0, 2);
                }
                Ok((bitmap_size, image.data))
            }
            ImageContent::Mask => {
                if params.subpixel_rendering {
                    let expanded = image.data.iter().flat_map(|&a| [a, a, a, a]).collect();
                    Ok((bitmap_size, expanded))
                } else {
                    Ok((bitmap_size, image.data))
                }
            }
        }
    }

    fn render_glyph_image(&mut self, params: &RenderGlyphParams) -> Result<GlyphImage> {
        let loaded = self
            .loaded_fonts
            .get(params.font_id.0)
            .context("invalid font ID")?;
        let ps_name = self
            .registry
            .face(loaded.face_id)
            .map(|f| f.postscript_name.as_str())
            .unwrap_or("");
        self.raster.render_glyph(
            &loaded.font,
            ps_name,
            params,
            loaded.synthetic_bold,
            loaded.synthetic_italic,
        )
    }

    #[profiling::function]
    fn layout_line(&mut self, text: &str, font_size: Pixels, font_runs: &[FontRun]) -> LineLayout {
        if contains_paragraph_separator(text) {
            self.layout_line_with_separators(text, font_size, font_runs)
        } else {
            self.layout_line_no_separators(text, font_size, font_runs)
        }
    }

    fn layout_line_with_separators(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> LineLayout {
        let mut layout = LineLayout {
            font_size,
            len: text.len(),
            ligatures: Vec::new(),
            bidi: Vec::new(),
            ..Default::default()
        };
        let mut paragraph_start = 0;

        for (separator_start, separator) in text
            .char_indices()
            .filter(|(_, character)| is_paragraph_separator(*character))
        {
            let separator_end = separator_start + separator.len_utf8();
            self.shape_segment(
                text,
                paragraph_start..separator_start,
                font_size,
                font_runs,
                &mut layout,
            );
            self.shape_segment(
                text,
                separator_start..separator_end,
                font_size,
                font_runs,
                &mut layout,
            );
            paragraph_start = separator_end;
        }

        self.shape_segment(
            text,
            paragraph_start..text.len(),
            font_size,
            font_runs,
            &mut layout,
        );

        layout
    }

    fn shape_segment(
        &mut self,
        text: &str,
        range: Range<usize>,
        font_size: Pixels,
        font_runs: &[FontRun],
        layout: &mut LineLayout,
    ) {
        if range.is_empty() {
            return;
        }
        let segment_font_runs = clip_font_runs(font_runs, range.clone());
        let segment =
            self.layout_line_no_separators(&text[range.clone()], font_size, &segment_font_runs);
        merge_segment_into_layout(layout, range.start, segment);
    }

    fn layout_line_no_separators(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> LineLayout {
        if text.is_empty() || font_runs.is_empty() {
            return LineLayout {
                font_size,
                width: Pixels::ZERO,
                ascent: Pixels::ZERO,
                descent: Pixels::ZERO,
                runs: Vec::new(),
                len: text.len(),
                ligatures: Vec::new(),
                bidi: Vec::new(),
            };
        }

        // Compute logical byte ranges for each input FontRun once.
        let mut run_ranges: SmallVec<[(Range<usize>, FontId); 8]> = SmallVec::new();
        let mut offs = 0usize;
        for run in font_runs {
            let end = (offs + run.len).min(text.len());
            if offs < end {
                run_ranges.push((offs..end, run.font_id));
            }
            offs += run.len;
        }

        let bidi_runs = visual_bidi_runs(text);
        let mut out_runs: Vec<ShapedRun> = Vec::new();
        let mut missing_indices: Vec<usize> = Vec::new();
        let mut cursor_x = 0.0f32;
        let mut max_ascent = 0.0f32;
        let mut max_descent = 0.0f32;

        for (bidi_range, is_rtl) in bidi_runs {
            // Collect resolved (byte_range, FontId, script) pieces in logical order within this BiDi run.
            let mut pieces: SmallVec<[(Range<usize>, FontId, Option<harfrust::Script>); 8]> =
                SmallVec::new();

            for &(ref fr_range, primary_id) in &run_ranges {
                let start = bidi_range.start.max(fr_range.start);
                let end = bidi_range.end.min(fr_range.end);
                if start >= end {
                    continue;
                }
                let resolved_spans = self.resolve_font_spans(text, start..end, primary_id);
                for (span_range, fid) in resolved_spans {
                    for (script_range, script) in split_by_script(text, span_range) {
                        pieces.push((script_range, fid, script));
                    }
                }
            }

            // Inside an RTL visual run, pieces appear visually right-to-left (reverse of logical order).
            if is_rtl && pieces.len() > 1 {
                pieces.reverse();
            }

            for (sub_range, fid, script) in pieces {
                let (font, features, is_emoji, upem, ascent_px, descent_px) = {
                    let loaded = self.loaded_font(fid);
                    let m = loaded.font.metrics();
                    let upem = f32::from(m.units_per_em.max(1));
                    let line = if m.use_typo_metrics {
                        m.typo_line.or(m.hhea_line)
                    } else {
                        m.hhea_line.or(m.typo_line)
                    }
                    .unwrap_or_default();
                    let scale = f32::from(font_size) / upem;
                    (
                        loaded.font.clone(),
                        loaded.features.clone(),
                        loaded.is_known_emoji_font,
                        upem,
                        line.ascender.to_f32() * scale,
                        (-line.descender.to_f32()).max(0.0) * scale,
                    )
                };
                max_ascent = max_ascent.max(ascent_px);
                max_descent = max_descent.max(descent_px);

                let shaped = self.shaping.shape_run(
                    fid,
                    &font,
                    &features,
                    self.shaping_language.as_ref(),
                    &text[sub_range.clone()],
                    is_rtl,
                    script,
                );
                emit_shaped_run(
                    &mut out_runs,
                    &mut missing_indices,
                    fid,
                    is_emoji,
                    upem,
                    font_size,
                    sub_range.start,
                    &mut cursor_x,
                    &shaped,
                );
            }
        }

        if let Some(sink) = self.missing_glyph_sink.clone() {
            let missing = self.missing_glyphs(text, font_runs, missing_indices);
            if !missing.is_empty() {
                sink.report(missing);
            }
        }

        LineLayout {
            font_size,
            width: cursor_x.max(0.0).into(),
            ascent: max_ascent.into(),
            descent: max_descent.into(),
            runs: out_runs,
            len: text.len(),
            ligatures: Vec::new(),
            bidi: Vec::new(),
        }
    }

    /// Resolves `text[range]` through primary -> user_fallback_chain -> system fallback,
    /// coalescing contiguous graphemes that map to the same `FontId`.
    fn resolve_font_spans(
        &mut self,
        text: &str,
        range: Range<usize>,
        primary_id: FontId,
    ) -> SmallVec<[(Range<usize>, FontId); 4]> {
        let mut out: SmallVec<[(Range<usize>, FontId); 4]> = SmallVec::new();
        if range.is_empty() {
            return out;
        }
        let slice = &text[range.clone()];

        // Fast path: if all characters are ASCII and primary covers ASCII (or no fallback chain & primary covers them).
        let (primary_font, fallback_chain, pref_weight, pref_style, pref_class) = {
            let loaded = self.loaded_font(primary_id);
            let face = self.registry.face(loaded.face_id);
            (
                loaded.font.clone(),
                Arc::clone(&loaded.user_fallback_chain),
                loaded.weight,
                face.map_or(FaceStyle::Normal, |f| f.style),
                face.and_then(|f| f.face_class),
            )
        };

        if slice.is_ascii()
            && slice.bytes().all(|b| {
                (b < 0x20 && fallback_chain.is_empty())
                    || primary_font
                        .charmap()
                        .map_unicode(b as char)
                        .is_some_and(|g| g.to_u32() != 0)
            })
        {
            out.push((range, primary_id));
            return out;
        }

        let mut cur_start = range.start;
        let mut cur_fid: Option<FontId> = None;

        for (rel_idx, grapheme) in slice.grapheme_indices(true) {
            let abs = range.start + rel_idx;
            let chosen_fid = self.pick_font_for_grapheme(
                grapheme,
                primary_id,
                &primary_font,
                &fallback_chain,
                cur_fid,
                pref_weight,
                pref_style,
                pref_class,
            );
            if grapheme.chars().nth(1).is_some()
                && !font_covers_grapheme(&self.loaded_font(chosen_fid).font, grapheme)
            {
                let mut iter = grapheme.char_indices().peekable();
                while let Some((sub_rel, ch)) = iter.next() {
                    let mut sub_end = sub_rel + ch.len_utf8();
                    if let Some(&(_, next_ch)) = iter.peek()
                        && matches!(next_ch, '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}')
                    {
                        sub_end += next_ch.len_utf8();
                        iter.next();
                    }
                    let sub_slice = &grapheme[sub_rel..sub_end];
                    let sub_fid = self.pick_font_for_grapheme(
                        sub_slice,
                        primary_id,
                        &primary_font,
                        &fallback_chain,
                        cur_fid,
                        pref_weight,
                        pref_style,
                        pref_class,
                    );
                    let sub_abs = abs + sub_rel;
                    match cur_fid {
                        None => cur_fid = Some(sub_fid),
                        Some(prev) if prev == sub_fid => {}
                        Some(prev) => {
                            if sub_abs > cur_start {
                                out.push((cur_start..sub_abs, prev));
                            }
                            cur_start = sub_abs;
                            cur_fid = Some(sub_fid);
                        }
                    }
                }
                continue;
            }
            match cur_fid {
                None => {
                    cur_fid = Some(chosen_fid);
                }
                Some(prev) if prev == chosen_fid => {}
                Some(prev) => {
                    if abs > cur_start {
                        out.push((cur_start..abs, prev));
                    }
                    cur_start = abs;
                    cur_fid = Some(chosen_fid);
                }
            }
        }
        if cur_start < range.end {
            out.push((cur_start..range.end, cur_fid.unwrap_or(primary_id)));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_font_for_grapheme(
        &mut self,
        grapheme: &str,
        primary_id: FontId,
        primary_font: &SkrifaFont,
        fallback_chain: &[(FontId, SharedString)],
        current_fid: Option<FontId>,
        pref_weight: u16,
        pref_style: FaceStyle,
        pref_class: Option<FaceClass>,
    ) -> FontId {
        let (base, vs, prefer_emoji) = grapheme_base_and_vs(grapheme);

        // 1. Primary font (including DMAP + cmap 15 IVS).
        if !prefer_emoji && font_covers_grapheme(primary_font, grapheme) {
            return primary_id;
        }
        if prefer_emoji
            && self.loaded_font(primary_id).is_known_emoji_font
            && font_covers_grapheme(primary_font, grapheme)
        {
            return primary_id;
        }

        // 2. Current active fallback font (keeps adjacent fallback runs contiguous).
        if let Some(cur) = current_fid
            && cur != primary_id
            && fallback_chain.iter().any(|(id, _)| *id == cur)
            && font_covers_grapheme(&self.loaded_font(cur).font, grapheme)
        {
            return cur;
        }

        // 3. Explicit user fallback chain in order (e.g. Bunsen OTC GJ/EX or web font blocks).
        for &(fb_id, _) in fallback_chain {
            if font_covers_grapheme(&self.loaded_font(fb_id).font, grapheme) {
                return fb_id;
            }
        }

        // Control chars that neither primary nor explicit fallbacks map stay in the active span
        // without triggering system-font scanning.
        if base.is_control() {
            return current_fid.unwrap_or(primary_id);
        }

        // If primary covers an emoji codepoint with a monochrome outline, try system colour emoji first.
        if let Some(fb_face) = self.registry.find_system_fallback(
            base,
            vs,
            pref_weight,
            pref_style,
            pref_class,
            prefer_emoji,
        ) {
            if let Some(fb_fid) = self.font_id_for_fallback_face(fb_face, pref_weight) {
                return fb_fid;
            }
        }

        // Fallback to primary (even if monochrome emoji or .notdef so missing_glyph_sink sees it).
        primary_id
    }

    fn missing_glyphs(
        &self,
        text: &str,
        font_runs: &[FontRun],
        missing_text_indices: impl IntoIterator<Item = usize>,
    ) -> Vec<MissingGlyph> {
        let mut missing_text_indices = missing_text_indices.into_iter().peekable();
        if missing_text_indices.peek().is_none() {
            return Vec::new();
        }
        let mut missing_text_indices = missing_text_indices.collect::<Vec<_>>();
        missing_text_indices.sort_unstable();
        missing_text_indices.dedup();

        let mut font_run_index = 0;
        let mut font_run_end = font_runs.first().map_or(0, |font_run| font_run.len);
        let mut missing_glyphs = Vec::new();
        let mut missing_index = 0;
        for (grapheme_start, grapheme) in text.grapheme_indices(true) {
            let grapheme_end = grapheme_start + grapheme.len();
            while missing_text_indices
                .get(missing_index)
                .is_some_and(|text_index| *text_index < grapheme_start)
            {
                missing_index += 1;
            }
            let Some(&text_index) = missing_text_indices.get(missing_index) else {
                break;
            };
            if text_index >= grapheme_end {
                continue;
            }

            while font_run_end <= text_index && font_run_index + 1 < font_runs.len() {
                font_run_index += 1;
                let Some(font_run) = font_runs.get(font_run_index) else {
                    break;
                };
                font_run_end += font_run.len;
            }
            let font_class = self.fallback_font_class(
                font_runs
                    .get(font_run_index)
                    .or_else(|| font_runs.last())
                    .map(|font_run| font_run.font_id),
            );
            missing_glyphs.push(MissingGlyph::new(grapheme.into(), font_class));
            while missing_text_indices
                .get(missing_index)
                .is_some_and(|text_index| *text_index < grapheme_end)
            {
                missing_index += 1;
            }
        }
        missing_glyphs
    }

    fn fallback_font_class(&self, font_id: Option<FontId>) -> FallbackFontClass {
        let Some(font_id) = font_id else {
            return FallbackFontClass::Proportional;
        };
        let face_id = self.loaded_font(font_id).face_id;
        let is_monospace = self
            .registry
            .face(face_id)
            .is_some_and(|face| face.monospaced);
        if is_monospace {
            FallbackFontClass::Monospace
        } else {
            FallbackFontClass::Proportional
        }
    }
}

fn find_best_match(
    font: &Font,
    candidates: &[FontId],
    state: &TextSystemState,
) -> Result<usize> {
    if candidates.is_empty() {
        anyhow::bail!("requested font family contains no font matching the other parameters");
    }
    if candidates.len() == 1 {
        return Ok(0);
    }

    let target_weight = font.weight.0;
    let target_italic = matches!(
        font.style,
        gpui::FontStyle::Italic | gpui::FontStyle::Oblique
    );

    let mut best_index = 0;
    let mut best_score = u32::MAX;

    for (index, font_id) in candidates.iter().enumerate() {
        let face_id = state.loaded_font(*font_id).face_id;
        let face_info = state
            .registry
            .face(face_id)
            .context("font face not found in registry")?;

        let is_italic = matches!(face_info.style, FaceStyle::Italic | FaceStyle::Oblique);
        let style_penalty: u32 = if is_italic == target_italic { 0 } else { 1000 };
        let weight_diff = (face_info.weight as i32 - target_weight as i32).unsigned_abs();
        let stretch_penalty = (face_info.stretch - 100.0).abs().round() as u32;
        let score = style_penalty + weight_diff + stretch_penalty;

        if score < best_score {
            best_score = score;
            best_index = index;
        }
    }

    Ok(best_index)
}

fn parse_harfrust_features(features: &FontFeatures) -> Result<SmallVec<[Feature; 4]>> {
    let mut out = SmallVec::new();
    for (name, value) in features.0.iter() {
        let name_bytes: [u8; 4] = name
            .as_bytes()
            .try_into()
            .context("Incorrect feature flag format")?;
        out.push(Feature::new(Tag::new(&name_bytes), *value, ..));
    }
    Ok(out)
}

/// The `(min, default, max)` range of an OpenType `wght` variation axis (standard 1..=1000 scale),
/// or `None` for static fonts or AAT-scale axes (K0192).
fn wght_axis_range(font: &SkrifaFont) -> Option<(f32, f32, f32)> {
    let axis = font
        .axes()
        .iter()
        .find(|a| a.tag() == skrifa::raw::types::Tag::new(b"wght"))?;
    let (min, default, max) = (axis.min_value(), axis.default_value(), axis.max_value());
    if !min.is_finite() || !default.is_finite() || !max.is_finite() || min > max || max < 100.0 {
        return None;
    }
    Some((min, default.clamp(min, max), max))
}

fn clamp_wght_variation(requested: f32, min_w: f32, default_w: f32, max_w: f32) -> (u16, f32) {
    let raw = if requested.is_finite() {
        requested
    } else {
        default_w
    };
    let clamped = raw.clamp(min_w, max_w);
    let weight_u16 = clamped.round().clamp(1.0, 1000.0) as u16;
    (weight_u16, (weight_u16 as f32).clamp(min_w, max_w))
}

/// A font file (the `index`th font when it is a TTC v1.0/1.1/2.0/2.1 collection) reduced to the requested tables.
fn sfnt_of_tables(
    read: &dyn Fn(usize, usize) -> Option<Vec<u8>>,
    index: u32,
    tags: &[[u8; 4]],
) -> Option<Vec<u8>> {
    let u16_of = |b: &[u8], at: usize| b.get(at..at + 2).map(|b| u16::from_be_bytes([b[0], b[1]]));
    let u32_of = |b: &[u8], at: usize| {
        b.get(at..at + 4)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    };
    let head = read(0, 12)?;
    let face = if head.starts_with(b"ttcf") {
        let major = u16_of(&head, 4)?;
        let minor = u16_of(&head, 6)?;
        let legacy_count = u32_of(&head, 8)? as usize;
        if matches!(major, 1 | 2) && minor >= 1 {
            let legacy_end = 12usize.checked_add(legacy_count.checked_mul(4)?)?;
            let count_pos = legacy_end.checked_add(if major == 2 { 12 } else { 0 })?;
            let ext_count = u32_of(&read(count_pos, 4)?, 0)?;
            if index >= ext_count {
                return None;
            }
            u32_of(&read(count_pos + 4 + 4 * index as usize, 4)?, 0)? as usize
        } else {
            if index as usize >= legacy_count {
                return None;
            }
            u32_of(&read(12 + 4 * index as usize, 4)?, 0)? as usize
        }
    } else {
        0
    };
    let header = read(face, 12)?;
    let count = u16::from_be_bytes([header[4], header[5]]) as usize;
    let records = read(face + 12, 16 * count)?;
    let mut found: Vec<([u8; 4], u32, Vec<u8>)> = Vec::new();
    for tag in tags {
        let Some(record) = (0..count)
            .map(|i| &records[16 * i..16 * i + 16])
            .find(|r| &r[..4] == tag)
        else {
            continue;
        };
        let (checksum, offset, length) = (
            u32_of(record, 4)?,
            u32_of(record, 8)? as usize,
            u32_of(record, 12)? as usize,
        );
        if length >= 64 << 20 {
            continue;
        }
        found.push((*tag, checksum, read(offset, length)?));
    }
    found.sort_by_key(|(tag, _, _)| *tag);
    let directory_end = 12 + 16 * found.len();
    let mut out = Vec::new();
    out.extend_from_slice(&header[..4]);
    out.extend_from_slice(&(found.len() as u16).to_be_bytes());
    out.extend_from_slice(&[0; 6]);
    let mut body_at = directory_end;
    for (tag, checksum, bytes) in &found {
        out.extend_from_slice(tag);
        out.extend_from_slice(&checksum.to_be_bytes());
        out.extend_from_slice(&(body_at as u32).to_be_bytes());
        out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
        body_at += bytes.len().div_ceil(4) * 4;
    }
    for (_, _, bytes) in &found {
        out.extend_from_slice(bytes);
        out.resize(out.len().div_ceil(4) * 4, 0);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::RefCell, rc::Rc};

    #[test]
    fn all_font_names_tracks_available_families() -> Result<()> {
        let text_system = gpui::TextSystem::new(Arc::new(
            CosmicTextSystem::new_without_system_fonts("IBM Plex Sans"),
        ));
        assert!(text_system.all_font_names().is_empty());

        text_system.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../../../assets/fonts/lilex/Lilex-Regular.ttf"
        ))])?;
        assert_eq!(text_system.all_font_names(), ["Lilex"]);

        text_system.add_fonts(vec![
            Cow::Borrowed(IBM_PLEX),
            Cow::Borrowed(include_bytes!(
                "../../../../assets/fonts/lilex/Lilex-Bold.ttf"
            )),
        ])?;
        assert_eq!(text_system.all_font_names(), ["IBM Plex Sans", "Lilex"]);
        Ok(())
    }

    fn fid(i: usize) -> FontId {
        FontId(i)
    }

    fn chain(ids: &[usize]) -> SmallVec<[(FontId, SharedString); 4]> {
        ids.iter()
            .map(|&i| (fid(i), SharedString::from(format!("fb{i}"))))
            .collect()
    }

    fn span(start: usize, end: usize, slot: Option<usize>, font_id: FontId) -> RunSpan {
        RunSpan {
            start,
            end,
            slot,
            font_id,
        }
    }

    const IBM_PLEX: &[u8] =
        include_bytes!("../../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf");
    const LILEX: &[u8] = include_bytes!("../../../../assets/fonts/lilex/Lilex-Regular.ttf");

    const SEPARATORS: &[char] = &[
        '\u{000a}', '\u{000d}', '\u{001c}', '\u{001d}', '\u{001e}', '\u{0085}', '\u{2029}',
    ];

    fn text_system() -> Result<CosmicTextSystem> {
        let text_system = CosmicTextSystem::new_without_system_fonts("IBM Plex Sans");
        text_system.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;
        Ok(text_system)
    }

    #[test]
    fn font_properties_describe_the_selected_face() -> Result<()> {
        let text_system = text_system()?;
        let regular = gpui::font("IBM Plex Sans");
        let regular_id = text_system.font_id(&regular)?;
        for (weight, style) in [
            (gpui::FontWeight::MEDIUM, gpui::FontStyle::Normal),
            (gpui::FontWeight::BOLD, gpui::FontStyle::Italic),
            (gpui::FontWeight::NORMAL, gpui::FontStyle::Oblique),
        ] {
            let requested = Font {
                weight,
                style,
                ..regular.clone()
            };
            let font_id = text_system.font_id(&requested)?;
            assert_eq!(font_id, regular_id);
            assert_eq!(
                text_system.font_weight_and_style(font_id)?,
                (gpui::FontWeight::NORMAL, gpui::FontStyle::Normal)
            );
        }
        Ok(())
    }

    fn layout_text(text_system: &CosmicTextSystem, text: &str) -> Result<LineLayout> {
        let font_id = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let runs = [FontRun {
            len: text.len(),
            font_id,
        }];
        Ok(text_system.layout_line(text, gpui::px(14.0), &runs))
    }

    #[test]
    fn shape_text_with_mixed_direction_paragraphs() -> Result<()> {
        let platform_text_system = Arc::new(text_system()?);
        let text_system = Arc::new(gpui::TextSystem::new(platform_text_system));
        let window_text_system = gpui::WindowTextSystem::new(text_system);

        let text: SharedString = "first line\n\u{05d0}\u{001c}A".into();
        let runs = [gpui::TextRun {
            len: text.len(),
            font: gpui::font("IBM Plex Sans"),
            ..Default::default()
        }];

        let lines = window_text_system.shape_text(text, gpui::px(14.0), &runs, None, None)?;

        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1].len(), "\u{05d0}\u{001c}A".len());
        assert!(lines[1].width() > Pixels::ZERO);
        Ok(())
    }

    #[test]
    fn reports_graphemes_that_exhaust_font_fallback() -> Result<()> {
        let platform_text_system = Arc::new(text_system()?);
        let dispatcher = gpui::TestDispatcher::new(0);
        let cx =
            gpui::TestAppContext::build_with_text_system(dispatcher, None, platform_text_system);
        let observed = Rc::new(RefCell::new(Vec::new()));
        let _subscription = cx.update(|cx| {
            let observed = observed.clone();
            cx.on_missing_glyphs(move |missing_glyphs, _| {
                observed.borrow_mut().extend_from_slice(missing_glyphs);
            })
        });
        let text: SharedString = "界".into();

        cx.update(|cx| {
            let text_system = gpui::WindowTextSystem::new(cx.text_system().clone());
            let runs = [gpui::TextRun {
                len: text.len(),
                font: gpui::font("IBM Plex Sans"),
                ..Default::default()
            }];
            text_system.shape_line(text, gpui::px(14.0), &runs, None);
        });
        cx.run_until_parked();

        let observed = observed.borrow();
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].grapheme(), "界");
        assert_eq!(
            observed[0].font_class(),
            gpui::FallbackFontClass::Proportional
        );
        Ok(())
    }

    #[test]
    fn requested_families_tell_a_named_face_from_an_implicit_one() -> Result<()> {
        let text_system = CosmicTextSystem::new_without_system_fonts("IBM Plex Sans");
        text_system.add_fonts(vec![Cow::Borrowed(IBM_PLEX), Cow::Borrowed(LILEX)])?;
        let plain = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let mono = text_system.font_id(&gpui::font("Lilex"))?;
        assert!(text_system.face_in_requested_families(plain, plain));
        assert!(!text_system.face_in_requested_families(plain, mono));
        let mut with_fallback = gpui::font("IBM Plex Sans");
        with_fallback.fallbacks = Some(gpui::FontFallbacks::from_fonts(vec!["Lilex".to_string()]));
        let chained = text_system.font_id(&with_fallback)?;
        assert!(text_system.face_in_requested_families(chained, mono));
        Ok(())
    }

    fn sfnt_with_os2(class: u8, panose_family: u8, panose_serif: u8) -> Vec<u8> {
        let mut data = vec![0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
        data.extend_from_slice(b"OS/2");
        data.extend_from_slice(&[0; 4]);
        data.extend_from_slice(&28u32.to_be_bytes());
        data.extend_from_slice(&96u32.to_be_bytes());
        data.resize(28 + 96, 0);
        data[28 + 30] = class;
        data[28 + 32] = panose_family;
        data[28 + 33] = panose_serif;
        data
    }

    #[test]
    fn face_class_reads_os2_family_class_then_panose() {
        assert_eq!(os2_face_class(&sfnt_with_os2(2, 0, 0), 0), Some(FaceClass::Serif));
        assert_eq!(os2_face_class(&sfnt_with_os2(8, 2, 3), 0), Some(FaceClass::Sans));
        assert_eq!(os2_face_class(&sfnt_with_os2(0, 2, 9), 0), Some(FaceClass::Serif));
        assert_eq!(os2_face_class(&sfnt_with_os2(0, 2, 11), 0), Some(FaceClass::Sans));
        assert_eq!(os2_face_class(&sfnt_with_os2(0, 3, 9), 0), None);
        assert_eq!(os2_face_class(&[0; 8], 0), None);
    }

    #[test]
    fn bundled_faces_are_sans() -> Result<()> {
        let text_system = text_system()?;
        let plex = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        assert_eq!(text_system.face_class(plex), Some(FaceClass::Sans));
        Ok(())
    }

    #[test]
    fn combines_missing_glyphs_from_one_grapheme() -> Result<()> {
        let text_system = text_system()?;
        let font_id = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let text = "x\u{0301}";
        let runs = [FontRun {
            len: text.len(),
            font_id,
        }];

        let missing_glyphs = text_system
            .0
            .read()
            .missing_glyphs(text, &runs, [0, "x".len()]);

        assert_eq!(missing_glyphs.len(), 1);
        assert_eq!(missing_glyphs[0].grapheme(), text);
        Ok(())
    }

    #[test]
    fn adding_fonts_invalidates_cached_line_layouts() -> Result<()> {
        let platform_text_system = Arc::new(text_system()?);
        let text_system = Arc::new(gpui::TextSystem::new(platform_text_system.clone()));
        let window_text_system = gpui::WindowTextSystem::new(text_system.clone());
        let text: SharedString = "cached text".into();
        let runs = [gpui::TextRun {
            len: text.len(),
            font: gpui::font("IBM Plex Sans"),
            ..Default::default()
        }];

        let first_layout = window_text_system.shape_line(text.clone(), gpui::px(14.0), &runs, None);
        let cached_layout =
            window_text_system.shape_line(text.clone(), gpui::px(14.0), &runs, None);
        assert!(std::ptr::eq::<LineLayout>(
            &**first_layout,
            &**cached_layout
        ));
        let loaded_font_count = platform_text_system.0.read().loaded_fonts.len();

        text_system.add_fonts(vec![Cow::Borrowed(LILEX)])?;

        let refreshed_layout = window_text_system.shape_line(text, gpui::px(14.0), &runs, None);
        assert!(!std::ptr::eq::<LineLayout>(
            &**first_layout,
            &**refreshed_layout
        ));
        assert_eq!(
            platform_text_system.0.read().loaded_fonts.len(),
            loaded_font_count
        );
        Ok(())
    }

    #[test]
    fn layout_line_with_mixed_direction_paragraphs() -> Result<()> {
        let text_system = text_system()?;
        for separator in SEPARATORS {
            for text in [
                format!("\u{05d0}{separator}A"),
                format!("A{separator}\u{05d0}"),
            ] {
                let layout = layout_text(&text_system, &text)?;
                assert_eq!(layout.len, text.len(), "{text:?}");
                assert!(layout.width > Pixels::ZERO, "{text:?}");
                assert!(
                    layout.runs.iter().any(|run| !run.glyphs.is_empty()),
                    "{text:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn layout_line_with_separators_at_line_edges() -> Result<()> {
        let text_system = text_system()?;
        for text in [
            "\u{001c}",
            "\u{001c}\u{001c}",
            "\u{001c}\u{05d0}",
            "\u{05d0}\u{001c}",
            "\u{05d0}\u{001c}\u{001c}A",
            "\u{001c}\u{05d0}\u{001c}A\u{001c}",
        ] {
            let layout = layout_text(&text_system, text)?;
            assert_eq!(layout.len, text.len(), "{text:?}");
        }
        Ok(())
    }

    #[test]
    fn layout_line_keeps_indices_and_positions_ordered_across_paragraphs() -> Result<()> {
        let text_system = text_system()?;
        let text = "ab\u{001c}cd\u{2029}ef";
        let layout = layout_text(&text_system, text)?;

        let glyphs: Vec<_> = layout.runs.iter().flat_map(|run| &run.glyphs).collect();
        assert!(!glyphs.is_empty());

        for glyph in &glyphs {
            assert!(glyph.index < text.len(), "{:?}", glyph.index);
            assert!(text.is_char_boundary(glyph.index), "{:?}", glyph.index);
        }
        for pair in glyphs.windows(2) {
            assert!(pair[0].index < pair[1].index);
            assert!(pair[0].position.x <= pair[1].position.x);
        }
        assert!(layout.width > layout_text(&text_system, "ab")?.width);
        Ok(())
    }

    #[test]
    fn layout_line_with_font_run_straddling_a_separator() -> Result<()> {
        let text_system = text_system()?;
        let font_id = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let text = "ab\u{001c}\u{05d0}\u{05d1}";
        let runs = [
            FontRun {
                len: "ab\u{001c}\u{05d0}".len(),
                font_id,
            },
            FontRun {
                len: "\u{05d1}".len(),
                font_id,
            },
        ];
        let layout = text_system.layout_line(text, gpui::px(14.0), &runs);
        assert_eq!(layout.len, text.len());
        assert!(layout.width > Pixels::ZERO);
        Ok(())
    }

    #[test]
    fn layout_line_without_separators_takes_fast_path() -> Result<()> {
        let text_system = text_system()?;
        for text in ["hello world", "\u{05d0}\u{05d1}\u{05d2}", "mixed \u{05d0}\u{05d1}"] {
            assert!(!contains_paragraph_separator(text), "{text:?}");
            let layout = layout_text(&text_system, text)?;
            assert_eq!(layout.len, text.len(), "{text:?}");
            assert!(layout.width > Pixels::ZERO, "{text:?}");
        }
        Ok(())
    }

    #[test]
    fn paragraph_separator_detection() {
        for separator in SEPARATORS {
            assert!(is_paragraph_separator(*separator), "{separator:?}");
            assert!(contains_paragraph_separator(&format!("a{separator}b")));
        }
        for text in ["", "plain ascii", "\u{05d0}", "tab\there", "emoji \u{1f600}"] {
            assert!(!contains_paragraph_separator(text), "{text:?}");
        }
    }

    #[test]
    fn font_runs_are_clipped_to_segment() {
        let runs = [
            FontRun { len: 3, font_id: fid(1) },
            FontRun { len: 4, font_id: fid(2) },
        ];
        assert_eq!(clip_font_runs(&runs, 0..7).as_slice(), &runs);
        assert_eq!(
            clip_font_runs(&runs, 2..5).as_slice(),
            &[
                FontRun { len: 1, font_id: fid(1) },
                FontRun { len: 2, font_id: fid(2) },
            ]
        );
        assert_eq!(
            clip_font_runs(&runs, 3..7).as_slice(),
            &[FontRun { len: 4, font_id: fid(2) }]
        );
        assert!(clip_font_runs(&runs, 5..5).is_empty());
    }

    #[test]
    fn primary_wins_over_current_fallback_when_primary_covers() {
        let primary = fid(0);
        let fb = chain(&[1, 2]);
        let covers = |id: FontId, _: char| id == fid(0) || id == fid(1);
        assert_eq!(pick_covering_slot('a', Some(0), primary, &fb, &covers), None);
    }

    #[test]
    fn primary_preferred_over_fallback_when_both_cover() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |_: FontId, _: char| true;
        assert_eq!(pick_covering_slot('a', None, primary, &fb, &covers), None);
    }

    #[test]
    fn falls_through_chain_in_order() {
        let primary = fid(0);
        let fb = chain(&[1, 2, 3]);
        let covers = |id: FontId, _: char| id == fid(2);
        assert_eq!(pick_covering_slot('字', None, primary, &fb, &covers), Some(1));
    }

    #[test]
    fn no_coverage_returns_primary() {
        let primary = fid(0);
        let fb = chain(&[1, 2]);
        let covers = |_: FontId, _: char| false;
        assert_eq!(pick_covering_slot('\u{1F600}', Some(1), primary, &fb, &covers), None);
    }

    #[test]
    fn empty_chain_always_returns_primary() {
        let primary = fid(0);
        let fb: SmallVec<[(FontId, SharedString); 4]> = SmallVec::new();
        let covers = |_: FontId, _: char| false;
        assert_eq!(pick_covering_slot('a', None, primary, &fb, &covers), None);
    }

    #[test]
    fn slot_font_id_resolution() {
        let primary = fid(7);
        let fb = chain(&[10, 20]);
        assert_eq!(slot_font_id(None, primary, &fb), fid(7));
        assert_eq!(slot_font_id(Some(0), primary, &fb), fid(10));
        assert_eq!(slot_font_id(Some(1), primary, &fb), fid(20));
    }

    #[test]
    fn run_spans_with_no_chain_emit_one_primary_span() {
        let primary = fid(0);
        let fb: SmallVec<[(FontId, SharedString); 4]> = SmallVec::new();
        let covers = |_: FontId, _: char| false;
        let text = "hello";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), None, primary)]);
    }

    #[test]
    fn run_spans_use_byte_offsets_for_multibyte_chars() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |id: FontId, ch: char| if id == primary { ch.is_ascii() } else { !ch.is_ascii() };
        let text = "a字b";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(
            spans.as_slice(),
            &[
                span(0, 1, None, primary),
                span(1, 4, Some(0), fid(1)),
                span(4, 5, None, primary),
            ]
        );
    }

    #[test]
    fn run_spans_respect_run_offset() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |id: FontId, ch: char| if id == primary { ch.is_ascii() } else { !ch.is_ascii() };
        let text = "xx字y";
        let run_offset = 2;
        let run_len = text.len() - run_offset;
        let spans = compute_run_spans(text, run_offset, run_len, primary, &fb, &covers);
        assert_eq!(
            spans.as_slice(),
            &[span(2, 5, Some(0), fid(1)), span(5, 6, None, primary)]
        );
    }

    #[test]
    fn run_spans_keep_combining_marks_with_base_in_fallback() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |id: FontId, ch: char| if id == primary { ch.is_ascii() } else { ch == '\u{0905}' };
        let text = "\u{0905}\u{0902}";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), Some(0), fid(1))]);
    }

    #[test]
    fn run_spans_keep_zwj_inside_emoji_cluster() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |id: FontId, ch: char| id == fid(1) && ch != '\u{200D}';
        let text = "\u{1F469}\u{200D}\u{1F467}";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), Some(0), fid(1))]);
    }

    #[test]
    fn run_spans_collapse_adjacent_same_slot() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |id: FontId, ch: char| if id == primary { ch.is_ascii() } else { !ch.is_ascii() };
        let text = "字字字";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), Some(0), fid(1))]);
    }

    #[test]
    fn run_spans_empty_run_returns_no_spans() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |_: FontId, _: char| true;
        let spans = compute_run_spans("anything", 3, 0, primary, &fb, &covers);
        assert!(spans.is_empty());
    }
}

#[cfg(test)]
mod no_m_tests {
    use super::*;

    const COLOUR: &[u8] = include_bytes!("../../tests/fonts/colour_no_m.ttf");
    const SYMBOL: &[u8] = include_bytes!("../../tests/fonts/symbol_no_m.ttf");

    fn with_system_font(bytes: &'static [u8], family: &str) -> usize {
        let text_system = CosmicTextSystem::new_without_system_fonts("IBM Plex Sans");
        text_system
            .0
            .write()
            .registry
            .add_memory_font(Cow::Borrowed(bytes), false);
        let loaded = text_system
            .0
            .write()
            .load_family(family, &FontFeatures::default(), None)
            .unwrap();
        loaded.len()
    }

    #[test]
    fn a_system_colour_font_without_an_m_is_kept() {
        assert_eq!(with_system_font(COLOUR, "Ibis Colour Test"), 1);
    }

    #[test]
    fn a_system_symbol_font_without_an_m_is_still_dropped() {
        assert_eq!(with_system_font(SYMBOL, "Ibis Symbol Test"), 0);
    }
}

#[cfg(test)]
mod han_locale_tests {
    use super::han_locale;

    #[test]
    fn languages_with_a_region_are_given_alone() {
        assert_eq!(han_locale("ja-JP").as_deref(), Some("ja"));
        assert_eq!(han_locale("ja_JP.UTF-8").as_deref(), Some("ja"));
        assert_eq!(han_locale("ja"), None);
        assert_eq!(han_locale("ko-KR").as_deref(), Some("ko"));
        assert_eq!(han_locale("zh-Hant-TW").as_deref(), Some("zh-TW"));
        assert_eq!(han_locale("zh-HK"), None);
        assert_eq!(han_locale("zh-CN"), None);
        assert_eq!(han_locale("en-US"), None);
    }
}
