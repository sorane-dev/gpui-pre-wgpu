// SPDX-License-Identifier: Apache-2.0
// Unified Pure-Rust font registry & OS font discovery for ISO/IEC 14496-22:2026 (OFF 5th ed.).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use skrifa::font::attribute::{Style as FontStyleAttr, Width as FontWidthAttr};
use skrifa::font::{Blob, Font};
use skrifa::raw::{
    FileRef, TableProvider as _,
    types::{NameId, Tag},
};
use smallvec::SmallVec;

use super::FaceClass;

/// Zero-copy identifier for a single face within the font registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct FaceId(pub(crate) usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum FaceStyle {
    Normal,
    Italic,
    Oblique,
}

impl From<FaceStyle> for gpui::FontStyle {
    fn from(style: FaceStyle) -> Self {
        match style {
            FaceStyle::Normal => gpui::FontStyle::Normal,
            FaceStyle::Italic => gpui::FontStyle::Italic,
            FaceStyle::Oblique => gpui::FontStyle::Oblique,
        }
    }
}

/// Backing storage for font file bytes (static slice, owned buffer, or OS mmap).
#[derive(Clone)]
pub(crate) enum FontDataBacking {
    Blob(Blob),
    #[cfg(not(target_family = "wasm"))]
    Mmap {
        path: PathBuf,
        blob: Blob,
    },
}

impl FontDataBacking {
    pub(crate) fn blob(&self) -> &Blob {
        match self {
            Self::Blob(b) => b,
            #[cfg(not(target_family = "wasm"))]
            Self::Mmap { blob, .. } => blob,
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        self.blob().as_ref()
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn path(&self) -> Option<&PathBuf> {
        match self {
            Self::Mmap { path, .. } => Some(path),
            Self::Blob(_) => None,
        }
    }

    pub(crate) fn ptr_key(&self) -> usize {
        self.bytes().as_ptr() as usize
    }
}

pub(crate) struct FaceEntry {
    #[allow(dead_code)]
    pub(crate) id: FaceId,
    pub(crate) backing: FontDataBacking,
    pub(crate) index: u32,
    /// Family names (English primary first, followed by typographic/legacy/localized aliases).
    pub(crate) families: SmallVec<[String; 4]>,
    pub(crate) postscript_name: String,
    pub(crate) weight: u16,
    pub(crate) style: FaceStyle,
    /// Percentage width (100.0 = Normal), matching OpenType `usWidthClass` / `fvar` `wdth`.
    pub(crate) stretch: f32,
    pub(crate) monospaced: bool,
    pub(crate) is_colour: bool,
    pub(crate) is_known_emoji: bool,
    pub(crate) face_class: Option<FaceClass>,
    pub(crate) added_by_app: bool,
    pub(crate) removed: bool,
    /// Cached default-location `skrifa::Font` (= `harfrust::Font`), created lazily zero-copy.
    cached_font: Option<Font>,
}

impl FaceEntry {
    pub(crate) fn get_or_load_font(&mut self) -> Option<Font> {
        if let Some(ref font) = self.cached_font {
            return Some(font.clone());
        }
        let font = Font::new(self.backing.blob().clone(), self.index)?;
        self.cached_font = Some(font.clone());
        Some(font)
    }
}

pub(crate) struct FontRegistry {
    faces: Vec<FaceEntry>,
    /// Lowercased family name -> list of `FaceId`s (preserves registration order).
    by_family_lower: HashMap<String, SmallVec<[FaceId; 4]>>,
    /// Lowercased alias family name -> target family name (e.g. `.SystemUIFont` -> `SF Pro`).
    family_aliases: HashMap<String, String>,
    /// Canonicalized file paths already registered via `add_font_file` (prevents duplicates when
    /// OS font APIs like CTFontCollection or IDWriteFontSet report files already scanned).
    #[cfg(not(target_family = "wasm"))]
    seen_paths: HashSet<PathBuf>,
    /// Normalized system Han locale (`ja`, `ko`, `zh-TW`, `zh-HK`, `zh-CN`, or empty).
    pub(crate) han_locale: String,
    /// Cached deduplicated font copies for `PlatformTextSystem::font_data`.
    pub(crate) font_files: HashMap<usize, Arc<Vec<u8>>>,
}

impl FontRegistry {
    pub(crate) fn new(load_system: bool) -> Self {
        let locale = detect_han_locale();
        let mut reg = Self {
            faces: Vec::new(),
            by_family_lower: HashMap::new(),
            family_aliases: HashMap::new(),
            #[cfg(not(target_family = "wasm"))]
            seen_paths: HashSet::new(),
            han_locale: locale,
            font_files: HashMap::new(),
        };
        if load_system {
            reg.load_system_fonts();
        }
        reg
    }

    pub(crate) fn register_family_alias(&mut self, alias: &str, target: &str) {
        if !alias.is_empty() && !target.is_empty() {
            self.family_aliases
                .insert(alias.to_ascii_lowercase(), target.to_string());
        }
    }

    pub(crate) fn face(&self, id: FaceId) -> Option<&FaceEntry> {
        self.faces.get(id.0).filter(|f| !f.removed)
    }

    pub(crate) fn face_mut(&mut self, id: FaceId) -> Option<&mut FaceEntry> {
        self.faces.get_mut(id.0).filter(|f| !f.removed)
    }

    pub(crate) fn remove_face(&mut self, id: FaceId) {
        if let Some(entry) = self.faces.get_mut(id.0) {
            entry.removed = true;
            entry.cached_font = None;
        }
    }

    pub(crate) fn faces(&self) -> impl Iterator<Item = &FaceEntry> {
        self.faces.iter().filter(|f| !f.removed)
    }

    pub(crate) fn face_ids_for_family(&self, name: &str) -> SmallVec<[FaceId; 4]> {
        let exact = name;
        let mut out = SmallVec::new();
        // Fast lookup by lowercased family index, then verify exact match first (matching fontdb/cosmic-text).
        let lower = name.to_ascii_lowercase();
        if let Some(ids) = self.by_family_lower.get(&lower) {
            for &id in ids {
                if let Some(entry) = self.face(id)
                    && entry.families.iter().any(|f| f == exact)
                {
                    out.push(id);
                }
            }
            if !out.is_empty() {
                return out;
            }
            // Fallback to ASCII case-insensitive match if no exact-case match exists.
            for &id in ids {
                if self.face(id).is_some() {
                    out.push(id);
                }
            }
        }
        out
    }

    /// Resolve explicit platform aliases (e.g. `.SystemUIFont`) and generic CSS/GPUI family names
    /// (`sans-serif`, `serif`, `monospace`, etc.) to an installed family name.
    pub(crate) fn resolve_family_name<'a>(&self, name: &'a str) -> Cow<'a, str> {
        if !self.face_ids_for_family(name).is_empty() {
            return Cow::Borrowed(name);
        }
        let lower = name.to_ascii_lowercase();
        if let Some(target) = self.family_aliases.get(&lower)
            && !self.face_ids_for_family(target).is_empty()
        {
            return Cow::Owned(target.clone());
        }
        let candidates: &[&str] = match name.to_ascii_lowercase().as_str() {
            "sans-serif" | "system-ui" | ".systemuifont" => &[
                "Noto Sans",
                "Liberation Sans",
                "DejaVu Sans",
                "Helvetica Neue",
                "Segoe UI",
                "Arial",
                "IBM Plex Sans",
                "Ubuntu",
                "Cantarell",
            ],
            "serif" => &[
                "Noto Serif",
                "Liberation Serif",
                "DejaVu Serif",
                "Times New Roman",
                "Georgia",
            ],
            "monospace" => &[
                "DejaVu Sans Mono",
                "Liberation Mono",
                "Noto Sans Mono",
                "Menlo",
                "Consolas",
                "Lilex",
                "Courier New",
            ],
            "emoji" => &[
                "Noto Color Emoji",
                "Apple Color Emoji",
                "Segoe UI Emoji",
            ],
            _ => return Cow::Borrowed(name),
        };
        for &cand in candidates {
            if !self.face_ids_for_family(cand).is_empty() {
                return Cow::Borrowed(cand);
            }
        }
        // Final generic fallback: first available face in registry.
        if let Some(first) = self.faces().find_map(|f| f.families.first()) {
            return Cow::Owned(first.clone());
        }
        Cow::Borrowed(name)
    }

    pub(crate) fn all_font_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .faces()
            .filter_map(|f| f.families.first().cloned())
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    pub(crate) fn add_memory_font(
        &mut self,
        bytes: Cow<'static, [u8]>,
        added_by_app: bool,
    ) -> SmallVec<[FaceId; 4]> {
        let blob = match bytes {
            Cow::Borrowed(slice) => Blob::Static(slice),
            Cow::Owned(vec) => Blob::Shared(Arc::new(vec)),
        };
        self.register_backing(FontDataBacking::Blob(blob), added_by_app)
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn add_font_file(
        &mut self,
        path: &std::path::Path,
        added_by_app: bool,
    ) -> Result<SmallVec<[FaceId; 4]>> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if !added_by_app && self.seen_paths.contains(&canonical) {
            return Ok(SmallVec::new());
        }
        let file = std::fs::File::open(path)?;
        // SAFETY: Read-only memory mapping of a font file; standard practice matching fontdb/mmap.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let blob = Blob::Shared(Arc::new(mmap));
        let backing = FontDataBacking::Mmap {
            path: path.to_path_buf(),
            blob,
        };
        let added = self.register_backing(backing, added_by_app);
        self.seen_paths.insert(canonical);
        Ok(added)
    }

    #[cfg(target_family = "wasm")]
    pub(crate) fn add_font_file(
        &mut self,
        _path: &std::path::Path,
        _added_by_app: bool,
    ) -> Result<SmallVec<[FaceId; 4]>> {
        anyhow::bail!("add_font_file is not supported on wasm32")
    }

    fn register_backing(
        &mut self,
        backing: FontDataBacking,
        added_by_app: bool,
    ) -> SmallVec<[FaceId; 4]> {
        let mut added = SmallVec::new();
        let face_count: u32 = match FileRef::new(backing.bytes()) {
            Ok(FileRef::Collection(coll)) => coll.len(),
            Ok(FileRef::Font(_)) => 1,
            Err(_) => return added,
        };
        for index in 0..face_count {
            if let Some(id) = self.register_single_face(backing.clone(), index, added_by_app) {
                added.push(id);
            }
        }
        added
    }

    fn register_single_face(
        &mut self,
        backing: FontDataBacking,
        index: u32,
        added_by_app: bool,
    ) -> Option<FaceId> {
        let font = Font::new(backing.blob().clone(), index)?;
        let families = extract_family_names(&font);
        if families.is_empty() {
            return None;
        }
        let postscript_name = font
            .names()
            .get(NameId::POSTSCRIPT_NAME)
            .and_then(|n| n.english_or_first())
            .map(|l| l.name().to_string())
            .unwrap_or_default();

        let attrs = font.default_attributes();
        let weight = attrs.weight.value().round().clamp(1.0, 1000.0) as u16;
        let style = match attrs.style {
            FontStyleAttr::Normal => FaceStyle::Normal,
            FontStyleAttr::Italic => FaceStyle::Italic,
            FontStyleAttr::Oblique(_) => FaceStyle::Oblique,
        };
        let stretch = width_to_percent(attrs.width);

        let raw_ref = skrifa::raw::FontRef::from_index(backing.bytes(), index).ok();
        let monospaced = raw_ref.as_ref().is_some_and(|r| {
            r.post().is_ok_and(|p| p.is_fixed_pitch() != 0)
                || r.os2().is_ok_and(|o| {
                    let panose = o.panose_10();
                    panose.first() == Some(&2) && panose.get(3) == Some(&9)
                })
        });
        let is_colour = raw_ref.as_ref().is_some_and(|r| {
            [b"CBDT", b"COLR", b"sbix", b"SVG "]
                .iter()
                .any(|tag| r.table_data(Tag::new(tag)).is_some())
        });
        let is_known_emoji = check_is_known_emoji_font(&postscript_name);
        let face_class = super::os2_face_class(backing.bytes(), index);

        let id = FaceId(self.faces.len());
        for fam in &families {
            self.by_family_lower
                .entry(fam.to_ascii_lowercase())
                .or_default()
                .push(id);
        }
        self.faces.push(FaceEntry {
            id,
            backing,
            index,
            families,
            postscript_name,
            weight,
            style,
            stretch,
            monospaced,
            is_colour,
            is_known_emoji,
            face_class,
            added_by_app,
            removed: false,
            // Defer keeping parsed tables in RAM for unused system faces; retain for app-added faces.
            cached_font: if added_by_app { Some(font) } else { None },
        });
        Some(id)
    }

    /// Find the best system fallback face that covers `ch` (or IVS `(ch, vs)`),
    /// preferring faces matching script/locale/class/weight/style.
    pub(crate) fn find_system_fallback(
        &mut self,
        ch: char,
        vs: Option<char>,
        preferred_weight: u16,
        preferred_style: FaceStyle,
        preferred_class: Option<FaceClass>,
        prefer_emoji: bool,
    ) -> Option<FaceId> {
        // 1. Check prioritized script/locale family hints first (fast path for CJK / Arabic / Hebrew / Emoji).
        let hints = fallback_family_hints(ch, &self.han_locale, preferred_class, prefer_emoji);
        for hint_family in hints {
            let candidates = self.face_ids_for_family(hint_family);
            if let Some(best) = self.pick_covering_candidate(
                &candidates,
                ch,
                vs,
                preferred_weight,
                preferred_style,
            ) {
                return Some(best);
            }
        }

        // 2. Scan remaining registered faces, preferring matching colour/class/weight/style.
        let mut best_id: Option<FaceId> = None;
        let mut best_score: u32 = u32::MAX;
        let total = self.faces.len();
        for idx in 0..total {
            let entry = &mut self.faces[idx];
            if entry.removed {
                continue;
            }
            if prefer_emoji && !entry.is_colour && !entry.is_known_emoji {
                // Keep non-colour as lower priority if no colour emoji font covers it.
            }
            let weight = entry.weight;
            let style = entry.style;
            let class = entry.face_class;
            let is_colour = entry.is_colour;
            let is_emoji = entry.is_known_emoji;
            let Some(font) = entry.get_or_load_font() else {
                continue;
            };
            if !font_covers_char(&font, ch, vs) {
                continue;
            }
            let mut score: u32 = (weight as i32 - preferred_weight as i32).unsigned_abs();
            if style != preferred_style {
                score += 1000;
            }
            if let (Some(want), Some(have)) = (preferred_class, class)
                && want != have
            {
                score += 2000;
            }
            if prefer_emoji {
                if !is_emoji && !is_colour {
                    score += 5000;
                }
            } else if is_emoji {
                score += 5000;
            }
            if score < best_score {
                best_score = score;
                best_id = Some(FaceId(idx));
                if score == 0 {
                    break;
                }
            }
        }
        best_id
    }

    fn pick_covering_candidate(
        &mut self,
        candidates: &[FaceId],
        ch: char,
        vs: Option<char>,
        preferred_weight: u16,
        preferred_style: FaceStyle,
    ) -> Option<FaceId> {
        let mut best: Option<(FaceId, u32)> = None;
        for &id in candidates {
            let Some(entry) = self.faces.get_mut(id.0) else {
                continue;
            };
            if entry.removed {
                continue;
            }
            let score = (entry.weight as i32 - preferred_weight as i32).unsigned_abs()
                + if entry.style == preferred_style { 0 } else { 1000 };
            if best.is_some_and(|(_, bs)| score >= bs) {
                continue;
            }
            let Some(font) = entry.get_or_load_font() else {
                continue;
            };
            if font_covers_char(&font, ch, vs) {
                best = Some((id, score));
            }
        }
        best.map(|(id, _)| id)
    }

    #[cfg(target_family = "wasm")]
    fn load_system_fonts(&mut self) {}

    #[cfg(not(target_family = "wasm"))]
    fn load_system_fonts(&mut self) {
        let mut dirs: Vec<PathBuf> = Vec::new();
        #[cfg(target_os = "linux")]
        {
            dirs.push(PathBuf::from("/usr/share/fonts"));
            dirs.push(PathBuf::from("/usr/local/share/fonts"));
            if let Ok(home) = std::env::var("HOME") {
                dirs.push(PathBuf::from(&home).join(".local/share/fonts"));
                dirs.push(PathBuf::from(&home).join(".fonts"));
            }
            if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
                dirs.push(PathBuf::from(xdg).join("fonts"));
            }
        }
        #[cfg(target_os = "macos")]
        {
            dirs.push(PathBuf::from("/System/Library/Fonts"));
            dirs.push(PathBuf::from("/Library/Fonts"));
            if let Ok(home) = std::env::var("HOME") {
                dirs.push(PathBuf::from(home).join("Library/Fonts"));
            }
        }
        #[cfg(target_os = "windows")]
        {
            if let Ok(windir) = std::env::var("WINDIR") {
                dirs.push(PathBuf::from(windir).join("Fonts"));
            }
            if let Ok(local) = std::env::var("LOCALAPPDATA") {
                dirs.push(PathBuf::from(local).join("Microsoft/Windows/Fonts"));
            }
        }
        #[cfg(target_os = "android")]
        {
            dirs.push(PathBuf::from("/system/fonts"));
            dirs.push(PathBuf::from("/product/fonts"));
        }

        let mut seen = HashSet::new();
        for dir in dirs {
            self.scan_font_dir(&dir, &mut seen);
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn scan_font_dir(&mut self, dir: &std::path::Path, seen: &mut HashSet<PathBuf>) {
        let Ok(read_dir) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<PathBuf> = read_dir
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                self.scan_font_dir(&path, seen);
                continue;
            }
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            if !matches!(
                ext.to_ascii_lowercase().as_str(),
                "ttf" | "otf" | "ttc" | "otc"
            ) {
                continue;
            }
            if !seen.insert(path.clone()) {
                continue;
            }
            let _ = self.add_font_file(&path, false);
        }
    }
}

pub(crate) fn font_covers_char(font: &Font, ch: char, vs: Option<char>) -> bool {
    let charmap = font.charmap();
    if let Some(selector) = vs
        && let Some(gid) = charmap.map_unicode_variant(ch, selector)
        && gid.to_u32() != 0
    {
        return true;
    }
    charmap.map_unicode(ch).is_some_and(|gid| gid.to_u32() != 0)
}

fn extract_family_names(font: &Font) -> SmallVec<[String; 4]> {
    let mut out: SmallVec<[String; 4]> = SmallVec::new();
    let mut push_unique = |s: String| {
        if !s.is_empty() && !out.iter().any(|existing| existing == &s) {
            out.push(s);
        }
    };
    let names = font.names();
    // Prefer Typographic Family (Name ID 16) English primary first (matching fontdb/CSS), then Legacy Family (Name ID 1).
    for id in [NameId::TYPOGRAPHIC_FAMILY_NAME, NameId::FAMILY_NAME] {
        if let Some(name) = names.get(id) {
            if let Some(primary) = name.english_or_first() {
                push_unique(primary.name().to_string());
            }
            for loc in name.iter() {
                push_unique(loc.name().to_string());
            }
        }
    }
    out
}

fn width_to_percent(width: FontWidthAttr) -> f32 {
    width.percentage()
}

pub(crate) fn check_is_known_emoji_font(postscript_name: &str) -> bool {
    matches!(
        postscript_name,
        "NotoColorEmoji" | "AppleColorEmoji" | "SegoeUIEmoji"
    )
}

/// Normalizes a locale tag to the Han variant (`ja`, `ko`, `zh-HK`, `zh-TW`), or `None`.
pub(crate) fn han_locale(locale: &str) -> Option<String> {
    let normalized = locale.split('.').next().unwrap_or(locale).replace('_', "-");
    let mut parts = normalized.split('-');
    let language = parts.next().unwrap_or("").to_ascii_lowercase();
    let region = parts.last().unwrap_or("").to_ascii_uppercase();
    let wanted = match (language.as_str(), region.as_str()) {
        ("ja", _) => "ja",
        ("ko", _) => "ko",
        ("zh", "HK" | "MO") => "zh-HK",
        ("zh", "TW") => "zh-TW",
        _ => return None,
    };
    (locale != wanted).then(|| wanted.to_string())
}

fn detect_han_locale() -> String {
    #[cfg(not(target_family = "wasm"))]
    {
        if let Some(locale) = sys_locale::get_locale() {
            return han_locale(&locale).unwrap_or(locale);
        }
    }
    "en-US".to_string()
}

fn fallback_family_hints(
    ch: char,
    locale: &str,
    preferred_class: Option<FaceClass>,
    prefer_emoji: bool,
) -> &'static [&'static str] {
    if prefer_emoji {
        return &["Noto Color Emoji", "Apple Color Emoji", "Segoe UI Emoji"];
    }
    use unicode_script::{Script, UnicodeScript};
    match ch.script() {
        Script::Arabic => &[
            "Noto Sans Arabic",
            "Noto Naskh Arabic",
            "DejaVu Sans",
            "FreeSans",
            "Arial",
            "Geeza Pro",
        ],
        Script::Hebrew => &[
            "Noto Sans Hebrew",
            "DejaVu Sans",
            "FreeSans",
            "Arial",
            "Arial Hebrew",
        ],
        Script::Han | Script::Hiragana | Script::Katakana | Script::Bopomofo => {
            let is_serif = preferred_class == Some(FaceClass::Serif);
            match (locale, is_serif) {
                ("ja", true) => &[
                    "Noto Serif CJK JP",
                    "Noto Serif JP",
                    "IPAmjMincho",
                    "IPAexMincho",
                    "Hiragino Mincho ProN",
                    "Yu Mincho",
                ],
                ("ja", false) => &[
                    "Noto Sans CJK JP",
                    "Noto Sans JP",
                    "IPAexGothic",
                    "Hiragino Sans",
                    "Yu Gothic",
                ],
                ("ko", true) => &["Noto Serif CJK KR", "Noto Serif KR", "Batang"],
                ("ko", false) => &["Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic"],
                ("zh-TW" | "zh-HK", true) => &["Noto Serif CJK TC", "Noto Serif TC"],
                ("zh-TW" | "zh-HK", false) => &["Noto Sans CJK TC", "Noto Sans TC"],
                (_, true) => &["Noto Serif CJK JP", "Noto Serif CJK SC", "Noto Serif CJK TC"],
                (_, false) => &["Noto Sans CJK JP", "Noto Sans CJK SC", "Noto Sans CJK TC"],
            }
        }
        Script::Hangul => &["Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic", "Apple SD Gothic Neo"],
        _ => &["DejaVu Sans", "Liberation Sans", "Noto Sans", "FreeSans", "Arial"],
    }
}
