// SPDX-License-Identifier: Apache-2.0
// Pure-Rust glyph rasterizer backed by skrifa 0.50 + zeno 0.3 + tiny-skia 0.11 + png 0.18.
// Supports 24-bit GIDs, VARC, GLYF cubics, GVAR, avar2, CFF2, COLR v0/v1 (PaintGlyph2),
// CBDT/sbix/EBDT bitmaps, and the iOS Apple Color Emoji `emjc` CoreText hook.

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

use anyhow::{Context as _, Result};
use gpui::{FontId, RenderGlyphParams, SUBPIXEL_VARIANTS_X, SUBPIXEL_VARIANTS_Y};
use skrifa::raw::model::glyph::bitmap::{Origin as BitmapOrigin, Pixels as BitmapPixels};
use skrifa::raw::model::glyph::color::{
    Brush, CompositeMode, Extend, PaintSink,
};
use skrifa::raw::types::{BoundingBox, Matrix};
use skrifa::{DrawMemory, Font, GlyphId, HintOptions, PathSink, RasterTarget, ScalerFont};
use zeno::{Command, Format, Mask, Origin, Placement, Scratch, Stroke, Style, Transform, Vector};

/// Optional platform callback for private color-emoji bitmap formats (e.g. Apple `emjc` inside `sbix` on macOS).
/// Signature: `(postscript_name, glyph_id, ppem) -> Option<(left, top, width, height, rgba_bytes)>`.
pub type EmojiRasterizer =
    Arc<dyn Fn(&str, u32, f32) -> Option<(i32, i32, u32, u32, Vec<u8>)> + Send + Sync>;

/// Horizontal shear factor for synthetic italic (~11.3°, matching Word/CoreText oblique).
const SYNTHETIC_SLANT: f32 = 0.2;
/// Stroke width in ems for synthetic bold (matching macOS fork's `SYNTHETIC_BOLD_STROKE`).
const SYNTHETIC_BOLD_STROKE: f32 = 0.035;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageContent {
    /// 8-bit grayscale alpha coverage (1 byte per pixel).
    Mask,
    /// 32-bit subpixel RGBA coverage (4 bytes per pixel, swapped to BGRA on upload).
    SubpixelMask,
    /// 32-bit straight RGBA color bitmap (4 bytes per pixel, swapped to BGRA on upload).
    Color,
}

#[derive(Debug, Clone)]
pub(crate) struct GlyphImage {
    pub(crate) content: ImageContent,
    pub(crate) placement: Placement,
    pub(crate) data: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ScalerKey {
    font_id: FontId,
    ppem_bits: u32,
    subpixel: bool,
}

struct ScalerEntry {
    scaler: ScalerFont,
    has_bitmaps: bool,
}

pub(crate) struct RasterCache {
    scalers: HashMap<ScalerKey, ScalerEntry>,
    zeno_scratch: Scratch,
    cmd_buf: Vec<Command>,
    draw_buf: Vec<u8>,
    emoji_rasterizer: Option<EmojiRasterizer>,
}

impl Default for RasterCache {
    fn default() -> Self {
        Self {
            scalers: HashMap::new(),
            zeno_scratch: Scratch::new(),
            cmd_buf: Vec::with_capacity(128),
            draw_buf: Vec::new(),
            emoji_rasterizer: None,
        }
    }
}

impl RasterCache {
    pub(crate) fn set_emoji_rasterizer(&mut self, hook: EmojiRasterizer) {
        self.emoji_rasterizer = Some(hook);
    }

    pub(crate) fn render_glyph(
        &mut self,
        font: &Font,
        postscript_name: &str,
        params: &RenderGlyphParams,
        synthetic_bold: bool,
        synthetic_italic: bool,
    ) -> Result<GlyphImage> {
        let ppem = f32::from(params.font_size) * params.scale_factor;
        let gid = GlyphId::new(params.glyph_id.0);

        if params.is_emoji {
            // Optional platform hook (e.g. macOS CoreText for Apple Color Emoji `emjc` inside `sbix`).
            if let Some(ref hook) = self.emoji_rasterizer {
                if let Some((left, top, width, height, data)) =
                    hook(postscript_name, params.glyph_id.0, ppem)
                {
                    if width > 0 && height > 0 {
                        return Ok(GlyphImage {
                            content: ImageContent::Color,
                            placement: Placement {
                                left,
                                top,
                                width,
                                height,
                            },
                            data,
                        });
                    }
                }
            }

            // On iOS, Apple Color Emoji stores bitmaps in Apple's private `emjc` format inside `sbix`.
            #[cfg(target_os = "ios")]
            if let Ok(gid16) = u16::try_from(params.glyph_id.0) {
                if let Some(image) = coretext_emoji_image(postscript_name, gid16, ppem) {
                    return Ok(image);
                }
            }

            // 1. COLR v0 / v1 (supports PaintGlyph2 24-bit GIDs & variable color fonts).
            if let Some(img) = render_colr_glyph(font, gid, ppem) {
                return Ok(img);
            }
            // 2. CBDT / sbix PNG / BGRA color bitmaps.
            if let Some(img) = render_bitmap_glyph(font, gid, ppem, true) {
                return Ok(img);
            }
        }
        let _ = postscript_name;

        // 3. Vector outline (VARC / GLYF 2次・3次 / glyf / GVAR / CFF2 / CFF) via skrifa 0.50 + zeno,
        //    with exact-size EBDT bitmap check only when the font actually has bitmap strikes.
        self.render_outline_glyph(font, gid, ppem, params, synthetic_bold, synthetic_italic)
    }

    fn render_outline_glyph(
        &mut self,
        font: &Font,
        gid: GlyphId,
        ppem: f32,
        params: &RenderGlyphParams,
        synthetic_bold: bool,
        synthetic_italic: bool,
    ) -> Result<GlyphImage> {
        let key = ScalerKey {
            font_id: params.font_id,
            ppem_bits: ppem.to_bits(),
            subpixel: params.subpixel_rendering,
        };
        if self.scalers.len() > 256 && !self.scalers.contains_key(&key) {
            self.scalers.clear();
        }
        let entry = self.scalers.entry(key).or_insert_with(|| {
            let has_bitmaps = !font.bitmap_strikes().is_empty();
            let scaler = if ppem > 0.0 {
                let target = if params.subpixel_rendering {
                    RasterTarget::Lcd
                } else {
                    RasterTarget::Normal
                };
                let opts = HintOptions::auto_fallback().with_target(target);
                ScalerFont::hinted(font.clone(), ppem, opts)
            } else {
                ScalerFont::unhinted(font.clone(), None)
            };
            ScalerEntry {
                scaler,
                has_bitmaps,
            }
        });

        if !params.is_emoji && !synthetic_bold && !synthetic_italic && entry.has_bitmaps {
            if let Some(img) = render_bitmap_glyph(font, gid, ppem, false) {
                return Ok(img);
            }
        }

        self.cmd_buf.clear();
        let mut sink = ZenoPathSink(&mut self.cmd_buf);
        if let Some(outline) = entry.scaler.outline(gid) {
            let needed = outline.required_memory_size();
            let mem = if needed > 0 {
                if self.draw_buf.len() < needed {
                    self.draw_buf.resize(needed, 0);
                }
                DrawMemory::Buffer(&mut self.draw_buf[..needed])
            } else {
                DrawMemory::Scratch
            };
            outline
                .draw(mem, &mut sink)
                .with_context(|| format!("skrifa outline draw failed for {params:?}"))?;
        }

        if self.cmd_buf.is_empty() {
            return Ok(GlyphImage {
                content: if params.subpixel_rendering {
                    ImageContent::SubpixelMask
                } else {
                    ImageContent::Mask
                },
                placement: Placement {
                    left: 0,
                    top: 0,
                    width: 0,
                    height: 0,
                },
                data: Vec::new(),
            });
        }

        let subpixel_offset = Vector::new(
            params.subpixel_variant.x as f32 / SUBPIXEL_VARIANTS_X as f32 / params.scale_factor,
            params.subpixel_variant.y as f32 / SUBPIXEL_VARIANTS_Y as f32 / params.scale_factor,
        );
        let format = if params.subpixel_rendering {
            Format::subpixel_bgra()
        } else {
            Format::Alpha
        };
        let transform = synthetic_italic.then_some(Transform::new(
            1.0,
            0.0,
            SYNTHETIC_SLANT,
            1.0,
            0.0,
            0.0,
        ));
        let (fill_data, fill_place) = Mask::with_scratch(&self.cmd_buf, &mut self.zeno_scratch)
            .origin(Origin::BottomLeft)
            .format(format)
            .offset(subpixel_offset)
            .transform(transform)
            .render();

        let (data, placement) = if synthetic_bold && ppem > 0.0 {
            let stroke_w = (ppem * SYNTHETIC_BOLD_STROKE).max(0.5);
            let (stroke_data, stroke_place) =
                Mask::with_scratch(&self.cmd_buf, &mut self.zeno_scratch)
                    .origin(Origin::BottomLeft)
                    .format(format)
                    .offset(subpixel_offset)
                    .transform(transform)
                    .style(Style::Stroke(Stroke::new(stroke_w)))
                    .render();
            let bpp = if params.subpixel_rendering { 4 } else { 1 };
            merge_masks_max(
                &fill_data,
                fill_place,
                &stroke_data,
                stroke_place,
                bpp,
            )
        } else {
            (fill_data, fill_place)
        };

        Ok(GlyphImage {
            content: if params.subpixel_rendering {
                ImageContent::SubpixelMask
            } else {
                ImageContent::Mask
            },
            placement,
            data,
        })
    }
}

/// Composites two `Origin::BottomLeft` masks using per-channel maximum (used for synthetic bold fill+stroke).
fn merge_masks_max(
    a: &[u8],
    pa: Placement,
    b: &[u8],
    pb: Placement,
    bpp: usize,
) -> (Vec<u8>, Placement) {
    if pa.width == 0 || pa.height == 0 {
        return (b.to_vec(), pb);
    }
    if pb.width == 0 || pb.height == 0 {
        return (a.to_vec(), pa);
    }
    let left = pa.left.min(pb.left);
    let top = pa.top.max(pb.top);
    let right = (pa.left + pa.width as i32).max(pb.left + pb.width as i32);
    let bottom = (pa.top - pa.height as i32).min(pb.top - pb.height as i32);
    let width = (right - left).max(0) as u32;
    let height = (top - bottom).max(0) as u32;
    let mut out = vec![0u8; width as usize * height as usize * bpp];

    let blit_max = |dst: &mut [u8], src: &[u8], p: Placement| {
        let x_off = (p.left - left) as usize;
        let y_off = (top - p.top) as usize;
        for row in 0..p.height as usize {
            let dst_row = ((y_off + row) * width as usize + x_off) * bpp;
            let src_row = row * p.width as usize * bpp;
            let row_bytes = p.width as usize * bpp;
            for i in 0..row_bytes {
                let v = src[src_row + i];
                if v > dst[dst_row + i] {
                    dst[dst_row + i] = v;
                }
            }
        }
    };
    blit_max(&mut out, a, pa);
    blit_max(&mut out, b, pb);
    (
        out,
        Placement {
            left,
            top,
            width,
            height,
        },
    )
}

struct ZenoPathSink<'a>(&'a mut Vec<Command>);

impl PathSink for ZenoPathSink<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.push(Command::MoveTo(Vector::new(x, y)));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.push(Command::LineTo(Vector::new(x, y)));
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.0
            .push(Command::QuadTo(Vector::new(cx0, cy0), Vector::new(x, y)));
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.0.push(Command::CurveTo(
            Vector::new(cx0, cy0),
            Vector::new(cx1, cy1),
            Vector::new(x, y),
        ));
    }
    fn close(&mut self) {
        self.0.push(Command::Close);
    }
}

// ---------------------------------------------------------------------------
// Embedded bitmap strikes (sbix PNG, CBDT PNG/BGRA, EBDT mask)
// ---------------------------------------------------------------------------

fn render_bitmap_glyph(font: &Font, gid: GlyphId, ppem: f32, allow_scale: bool) -> Option<GlyphImage> {
    let strikes = font.bitmap_strikes();
    if strikes.is_empty() {
        return None;
    }
    let bitmap = strikes.select_bitmap(gid, Some(ppem))?;
    let strike_ppem = bitmap.ppem() as f32;
    if strike_ppem <= 0.0 {
        return None;
    }
    if !allow_scale && (strike_ppem - ppem).abs() > 0.5 {
        return None;
    }

    let scale = if allow_scale {
        ppem / strike_ppem
    } else {
        1.0
    };
    let upem = f32::from(font.units_per_em().max(1));
    let outer_x = bitmap.x_bearing() as f32 * ppem / upem;
    let outer_y = bitmap.y_bearing() as f32 * ppem / upem;

    let (src_w, src_h, mut rgba) = match bitmap.pixels() {
        BitmapPixels::Png(png_bytes) => decode_png_rgba(png_bytes)?,
        BitmapPixels::Bgra(bgra) => {
            let w = bgra.width();
            let h = bgra.height();
            // Convert premultiplied BGRA -> straight RGBA.
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for chunk in bgra.data().chunks_exact(4) {
                let (b, g, r, a) = (chunk[0], chunk[1], chunk[2], chunk[3]);
                let (r, g, b) = unpremultiply_rgb(r, g, b, a);
                out.extend_from_slice(&[r, g, b, a]);
            }
            (w, h, out)
        }
        BitmapPixels::Mask(mask) => {
            if allow_scale {
                return None;
            }
            let w = mask.width();
            let h = mask.height();
            let mut alpha = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    alpha.push(mask.pixel(x, y).unwrap_or(0));
                }
            }
            let top = match bitmap.origin() {
                BitmapOrigin::TopLeft => bitmap.inner_y_bearing(),
                BitmapOrigin::BottomLeft => bitmap.inner_y_bearing() + h as i32,
            };
            return Some(GlyphImage {
                content: ImageContent::Mask,
                placement: Placement {
                    left: bitmap.inner_x_bearing(),
                    top,
                    width: w,
                    height: h,
                },
                data: alpha,
            });
        }
    };

    if src_w == 0 || src_h == 0 {
        return None;
    }

    let inner_top = match bitmap.origin() {
        BitmapOrigin::TopLeft => bitmap.inner_y_bearing() as f32,
        BitmapOrigin::BottomLeft => (bitmap.inner_y_bearing() + src_h as i32) as f32,
    };
    let left = (outer_x + bitmap.inner_x_bearing() as f32 * scale).round() as i32;
    let top = (outer_y + inner_top * scale).round() as i32;

    let (dst_w, dst_h) = if (scale - 1.0).abs() > 0.01 {
        let nw = ((src_w as f32 * scale).round().max(1.0)) as u32;
        let nh = ((src_h as f32 * scale).round().max(1.0)) as u32;
        rgba = resize_rgba(&rgba, src_w, src_h, nw, nh)?;
        (nw, nh)
    } else {
        (src_w, src_h)
    };

    Some(GlyphImage {
        content: ImageContent::Color,
        placement: Placement {
            left,
            top,
            width: dst_w,
            height: dst_h,
        },
        data: rgba,
    })
}

fn decode_png_rgba(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    let src = &buf[..info.buffer_size()];
    let (w, h) = (info.width, info.height);
    let rgba = match info.color_type {
        png::ColorType::Rgba => src.to_vec(),
        png::ColorType::Rgb => src
            .chunks_exact(3)
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        png::ColorType::GrayscaleAlpha => src
            .chunks_exact(2)
            .flat_map(|c| [c[0], c[0], c[0], c[1]])
            .collect(),
        png::ColorType::Grayscale => src.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::Indexed => return None,
    };
    Some((w, h, rgba))
}

fn resize_rgba(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Option<Vec<u8>> {
    let mut premul = Vec::with_capacity(src.len());
    for p in src.chunks_exact(4) {
        let a = p[3] as u16;
        premul.push(((p[0] as u16 * a + 127) / 255) as u8);
        premul.push(((p[1] as u16 * a + 127) / 255) as u8);
        premul.push(((p[2] as u16 * a + 127) / 255) as u8);
        premul.push(p[3]);
    }
    let src_pm = tiny_skia::PixmapRef::from_bytes(&premul, src_w, src_h)?;
    let mut dst_pm = tiny_skia::Pixmap::new(dst_w, dst_h)?;
    let sx = dst_w as f32 / src_w as f32;
    let sy = dst_h as f32 / src_h as f32;
    dst_pm.draw_pixmap(
        0,
        0,
        src_pm,
        &tiny_skia::PixmapPaint {
            quality: tiny_skia::FilterQuality::Bilinear,
            ..Default::default()
        },
        tiny_skia::Transform::from_scale(sx, sy),
        None,
    );
    Some(pixmap_to_straight_rgba(&dst_pm))
}

fn unpremultiply_rgb(r: u8, g: u8, b: u8, a: u8) -> (u8, u8, u8) {
    if a == 0 || a == 255 {
        return (r, g, b);
    }
    let inv = 255.0 / a as f32;
    (
        (r as f32 * inv).round().min(255.0) as u8,
        (g as f32 * inv).round().min(255.0) as u8,
        (b as f32 * inv).round().min(255.0) as u8,
    )
}

fn pixmap_to_straight_rgba(pm: &tiny_skia::Pixmap) -> Vec<u8> {
    let mut out = Vec::with_capacity(pm.data().len());
    for p in pm.data().chunks_exact(4) {
        let (r, g, b) = unpremultiply_rgb(p[0], p[1], p[2], p[3]);
        out.extend_from_slice(&[r, g, b, p[3]]);
    }
    out
}

// ---------------------------------------------------------------------------
// COLR v0 / v1 color glyph rasterizer (PaintSink -> tiny-skia)
// ---------------------------------------------------------------------------

fn render_colr_glyph(font: &Font, gid: GlyphId, ppem: f32) -> Option<GlyphImage> {
    let color_glyph = font.color_glyphs().get(gid)?;
    let upem = f32::from(font.units_per_em().max(1));
    let scale = ppem / upem;
    if !(scale.is_finite() && scale > 0.0) {
        return None;
    }

    let extents = color_glyph.extents().ok()?;
    let min_x = (extents.x_bearing * scale).floor();
    let max_x = ((extents.x_bearing + extents.width) * scale).ceil();
    let max_y = (extents.y_bearing * scale).ceil();
    let min_y = ((extents.y_bearing - extents.height) * scale).floor();

    let width = (max_x - min_x).max(0.0) as u32;
    let height = (max_y - min_y).max(0.0) as u32;
    if width == 0 || height == 0 || width > 4096 || height > 4096 {
        return None;
    }

    let palette: Vec<[u8; 4]> = font
        .palettes()
        .get(0)
        .map(|p| {
            p.colors()
                .iter()
                .map(|c| [c.red, c.green, c.blue, c.alpha])
                .collect()
        })
        .unwrap_or_default();

    // Base transform: font units (Y-up) -> pixmap pixels (Y-down, origin at (min_x, max_y)).
    let base_ts = tiny_skia::Transform::from_row(scale, 0.0, 0.0, -scale, -min_x, max_y);
    let root_pm = tiny_skia::Pixmap::new(width, height)?;
    let scaler = ScalerFont::unhinted(font.clone(), None);

    let mut painter = TinySkiaColrPainter {
        scaler,
        palette,
        layers: vec![(root_pm, CompositeMode::SrcOver)],
        transforms: vec![base_ts],
        clips: Vec::new(),
        width,
        height,
    };
    color_glyph.paint(&mut painter).ok()?;
    let (final_pm, _) = painter.layers.pop()?;
    Some(GlyphImage {
        content: ImageContent::Color,
        placement: Placement {
            left: min_x as i32,
            top: max_y as i32,
            width,
            height,
        },
        data: pixmap_to_straight_rgba(&final_pm),
    })
}

struct TinySkiaColrPainter {
    scaler: ScalerFont,
    palette: Vec<[u8; 4]>,
    layers: Vec<(tiny_skia::Pixmap, CompositeMode)>,
    transforms: Vec<tiny_skia::Transform>,
    clips: Vec<Option<tiny_skia::Mask>>,
    width: u32,
    height: u32,
}

impl TinySkiaColrPainter {
    fn current_transform(&self) -> tiny_skia::Transform {
        *self.transforms.last().unwrap()
    }

    fn palette_color(&self, palette_index: u16, alpha: f32) -> tiny_skia::Color {
        let [r, g, b, a] = if palette_index == 0xFFFF {
            [0, 0, 0, 255]
        } else {
            self.palette
                .get(usize::from(palette_index))
                .copied()
                .unwrap_or([0, 0, 0, 255])
        };
        let eff_a = (a as f32 / 255.0 * alpha).clamp(0.0, 1.0);
        tiny_skia::Color::from_rgba(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, eff_a)
            .unwrap_or(tiny_skia::Color::TRANSPARENT)
    }

    fn build_glyph_path(&self, gid: GlyphId) -> Option<tiny_skia::Path> {
        let mut pb = tiny_skia::PathBuilder::new();
        let mut sink = TinySkiaPathSink(&mut pb);
        if let Some(outline) = self.scaler.outline(gid) {
            let _ = outline.draw(DrawMemory::Scratch, &mut sink);
        }
        pb.finish()
    }

    fn push_clip_path(&mut self, path: &tiny_skia::Path) {
        let mut mask = match self.clips.last().and_then(|c| c.as_ref()) {
            Some(prev) => prev.clone(),
            None => {
                let Some(mut m) = tiny_skia::Mask::new(self.width, self.height) else {
                    self.clips.push(None);
                    return;
                };
                m.data_mut().fill(255);
                m
            }
        };
        let Some(mut layer_mask) = tiny_skia::Mask::new(self.width, self.height) else {
            self.clips.push(Some(mask));
            return;
        };
        layer_mask.fill_path(path, tiny_skia::FillRule::Winding, true, self.current_transform());
        for (dst, &src) in mask.data_mut().iter_mut().zip(layer_mask.data().iter()) {
            *dst = ((*dst as u16 * src as u16 + 127) / 255) as u8;
        }
        self.clips.push(Some(mask));
    }
}

struct TinySkiaPathSink<'a>(&'a mut tiny_skia::PathBuilder);

impl PathSink for TinySkiaPathSink<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to(x, y);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.line_to(x, y);
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.0.quad_to(cx0, cy0, x, y);
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.0.cubic_to(cx0, cy0, cx1, cy1, x, y);
    }
    fn close(&mut self) {
        self.0.close();
    }
}

impl PaintSink for TinySkiaColrPainter {
    fn push_transform(&mut self, transform: Matrix<f32>) {
        let next = tiny_skia::Transform::from_row(
            transform.xx,
            transform.yx,
            transform.xy,
            transform.yy,
            transform.dx,
            transform.dy,
        );
        let combined = self.current_transform().pre_concat(next);
        self.transforms.push(combined);
    }

    fn pop_transform(&mut self) {
        if self.transforms.len() > 1 {
            self.transforms.pop();
        }
    }

    fn push_clip_glyph(&mut self, glyph: GlyphId) {
        if let Some(path) = self.build_glyph_path(glyph) {
            self.push_clip_path(&path);
        } else {
            self.clips.push(tiny_skia::Mask::new(self.width, self.height));
        }
    }

    fn push_clip_box(&mut self, clip_box: BoundingBox<f32>) {
        if let Some(rect) = tiny_skia::Rect::from_ltrb(
            clip_box.x_min,
            clip_box.y_min,
            clip_box.x_max,
            clip_box.y_max,
        ) {
            let path = tiny_skia::PathBuilder::from_rect(rect);
            self.push_clip_path(&path);
        } else {
            self.clips.push(tiny_skia::Mask::new(self.width, self.height));
        }
    }

    fn pop_clip(&mut self) {
        self.clips.pop();
    }

    fn fill(&mut self, brush: Brush<'_>) {
        let ts = self.current_transform();
        let mut paint = tiny_skia::Paint {
            anti_alias: true,
            ..Default::default()
        };
        let to_spread = |ext: Extend| match ext {
            Extend::Pad => tiny_skia::SpreadMode::Pad,
            Extend::Repeat => tiny_skia::SpreadMode::Repeat,
            Extend::Reflect => tiny_skia::SpreadMode::Reflect,
            _ => tiny_skia::SpreadMode::Pad,
        };
        match brush {
            Brush::Solid {
                palette_index,
                alpha,
            } => {
                paint.set_color(self.palette_color(palette_index, alpha));
            }
            Brush::LinearGradient {
                p0,
                p1,
                color_stops,
                extend,
            } => {
                let stops: Vec<tiny_skia::GradientStop> = color_stops
                    .iter()
                    .map(|s| {
                        tiny_skia::GradientStop::new(
                            s.offset.clamp(0.0, 1.0),
                            self.palette_color(s.palette_index, s.alpha),
                        )
                    })
                    .collect();
                if let Some(shader) = tiny_skia::LinearGradient::new(
                    tiny_skia::Point::from_xy(p0.x, p0.y),
                    tiny_skia::Point::from_xy(p1.x, p1.y),
                    stops,
                    to_spread(extend),
                    ts,
                ) {
                    paint.shader = shader;
                } else if let Some(first) = color_stops.first() {
                    paint.set_color(self.palette_color(first.palette_index, first.alpha));
                }
            }
            Brush::RadialGradient {
                c0,
                r0: _,
                c1,
                r1,
                color_stops,
                extend,
            } => {
                let stops: Vec<tiny_skia::GradientStop> = color_stops
                    .iter()
                    .map(|s| {
                        tiny_skia::GradientStop::new(
                            s.offset.clamp(0.0, 1.0),
                            self.palette_color(s.palette_index, s.alpha),
                        )
                    })
                    .collect();
                if let Some(shader) = tiny_skia::RadialGradient::new(
                    tiny_skia::Point::from_xy(c0.x, c0.y),
                    tiny_skia::Point::from_xy(c1.x, c1.y),
                    r1.max(0.001),
                    stops,
                    to_spread(extend),
                    ts,
                ) {
                    paint.shader = shader;
                } else if let Some(first) = color_stops.first() {
                    paint.set_color(self.palette_color(first.palette_index, first.alpha));
                }
            }
            Brush::SweepGradient { color_stops, .. } => {
                // Fallback to first stop for sweep gradients (rare in emoji).
                if let Some(first) = color_stops.first() {
                    paint.set_color(self.palette_color(first.palette_index, first.alpha));
                }
            }
        }
        let Some(rect) = tiny_skia::Rect::from_xywh(0.0, 0.0, self.width as f32, self.height as f32)
        else {
            return;
        };
        let mask = self.clips.last().and_then(|c| c.as_ref());
        if let Some((pm, _)) = self.layers.last_mut() {
            pm.fill_rect(rect, &paint, tiny_skia::Transform::identity(), mask);
        }
    }

    fn push_layer(&mut self, composite_mode: CompositeMode) {
        if let Some(pm) = tiny_skia::Pixmap::new(self.width, self.height) {
            self.layers.push((pm, composite_mode));
        }
    }

    fn pop_layer(&mut self) {
        if self.layers.len() <= 1 {
            return;
        }
        let Some((src, mode)) = self.layers.pop() else {
            return;
        };
        let blend = match mode {
            CompositeMode::Clear => tiny_skia::BlendMode::Clear,
            CompositeMode::Src => tiny_skia::BlendMode::Source,
            CompositeMode::Dest => tiny_skia::BlendMode::Destination,
            CompositeMode::SrcOver => tiny_skia::BlendMode::SourceOver,
            CompositeMode::DestOver => tiny_skia::BlendMode::DestinationOver,
            CompositeMode::SrcIn => tiny_skia::BlendMode::SourceIn,
            CompositeMode::DestIn => tiny_skia::BlendMode::DestinationIn,
            CompositeMode::SrcOut => tiny_skia::BlendMode::SourceOut,
            CompositeMode::DestOut => tiny_skia::BlendMode::DestinationOut,
            CompositeMode::SrcAtop => tiny_skia::BlendMode::SourceAtop,
            CompositeMode::DestAtop => tiny_skia::BlendMode::DestinationAtop,
            CompositeMode::Xor => tiny_skia::BlendMode::Xor,
            CompositeMode::Plus => tiny_skia::BlendMode::Plus,
            CompositeMode::Screen => tiny_skia::BlendMode::Screen,
            CompositeMode::Overlay => tiny_skia::BlendMode::Overlay,
            CompositeMode::Darken => tiny_skia::BlendMode::Darken,
            CompositeMode::Lighten => tiny_skia::BlendMode::Lighten,
            CompositeMode::ColorDodge => tiny_skia::BlendMode::ColorDodge,
            CompositeMode::ColorBurn => tiny_skia::BlendMode::ColorBurn,
            CompositeMode::HardLight => tiny_skia::BlendMode::HardLight,
            CompositeMode::SoftLight => tiny_skia::BlendMode::SoftLight,
            CompositeMode::Difference => tiny_skia::BlendMode::Difference,
            CompositeMode::Exclusion => tiny_skia::BlendMode::Exclusion,
            CompositeMode::Multiply => tiny_skia::BlendMode::Multiply,
            CompositeMode::HslHue => tiny_skia::BlendMode::Hue,
            CompositeMode::HslSaturation => tiny_skia::BlendMode::Saturation,
            CompositeMode::HslColor => tiny_skia::BlendMode::Color,
            CompositeMode::HslLuminosity => tiny_skia::BlendMode::Luminosity,
            _ => tiny_skia::BlendMode::SourceOver,
        };
        let mask = self.clips.last().and_then(|c| c.as_ref());
        if let Some((dst, _)) = self.layers.last_mut() {
            dst.draw_pixmap(
                0,
                0,
                src.as_ref(),
                &tiny_skia::PixmapPaint {
                    blend_mode: blend,
                    ..Default::default()
                },
                tiny_skia::Transform::identity(),
                mask,
            );
        }
    }
}

/// Apple Color Emoji (`emjc` inside `sbix`) CoreText hook on iOS.
#[cfg(target_os = "ios")]
fn coretext_emoji_image(postscript_name: &str, glyph_id: u16, pixel_size: f32) -> Option<GlyphImage> {
    unsafe extern "C" {
        fn ibis_ios_raster_glyph(
            name: *const std::ffi::c_char,
            glyph: u16,
            px: f32,
            left: *mut i32,
            top: *mut i32,
            width: *mut u32,
            height: *mut u32,
        ) -> *mut u8;
        fn ibis_ios_free_bytes(bytes: *mut u8);
    }
    let name = std::ffi::CString::new(postscript_name).ok()?;
    let (mut left, mut top, mut width, mut height) = (0i32, 0i32, 0u32, 0u32);
    let bytes = unsafe {
        ibis_ios_raster_glyph(
            name.as_ptr(),
            glyph_id,
            pixel_size,
            &mut left,
            &mut top,
            &mut width,
            &mut height,
        )
    };
    if bytes.is_null() || width == 0 || height == 0 {
        return None;
    }
    let data =
        unsafe { std::slice::from_raw_parts(bytes, width as usize * height as usize * 4) }.to_vec();
    unsafe { ibis_ios_free_bytes(bytes) };
    Some(GlyphImage {
        content: ImageContent::Color,
        placement: Placement {
            left,
            top,
            width,
            height,
        },
        data,
    })
}
