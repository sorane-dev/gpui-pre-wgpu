// Added by ibis inc. for ibisOffice (2026-12-15): unit/integration tests for `CosmicTextSystem::font_variations` (K0192).
use anyhow::Result;
use gpui::{Font, FontId, FontRun, FontWeight, PlatformTextSystem, RenderGlyphParams};
use gpui_wgpu::CosmicTextSystem;
use std::borrow::Cow;

const STATIC_TTF: &[u8] = include_bytes!("fonts/colour_no_m.ttf");

/// Appends a valid OpenType `fvar` table with a single `wght` axis to an sfnt TTF in memory.
fn sfnt_with_fvar(src: &[u8], min_w: f32, default_w: f32, max_w: f32) -> Vec<u8> {
    let count = u16::from_be_bytes([src[4], src[5]]) as usize;
    let mut tables: Vec<([u8; 4], u32, Vec<u8>)> = Vec::with_capacity(count + 1);
    for i in 0..count {
        let rec = 12 + 16 * i;
        let tag = [src[rec], src[rec + 1], src[rec + 2], src[rec + 3]];
        if &tag == b"fvar" {
            continue;
        }
        let checksum = u32::from_be_bytes([src[rec + 4], src[rec + 5], src[rec + 6], src[rec + 7]]);
        let offset = u32::from_be_bytes([src[rec + 8], src[rec + 9], src[rec + 10], src[rec + 11]]) as usize;
        let length = u32::from_be_bytes([src[rec + 12], src[rec + 13], src[rec + 14], src[rec + 15]]) as usize;
        tables.push((tag, checksum, src[offset..offset + length].to_vec()));
    }
    let fixed = |v: f32| (v * 65536.0).round() as i32;
    let mut fvar = Vec::with_capacity(36);
    fvar.extend_from_slice(&1u16.to_be_bytes()); // majorVersion
    fvar.extend_from_slice(&0u16.to_be_bytes()); // minorVersion
    fvar.extend_from_slice(&16u16.to_be_bytes()); // axesArrayOffset
    fvar.extend_from_slice(&2u16.to_be_bytes()); // reserved
    fvar.extend_from_slice(&1u16.to_be_bytes()); // axisCount
    fvar.extend_from_slice(&20u16.to_be_bytes()); // axisSize
    fvar.extend_from_slice(&0u16.to_be_bytes()); // instanceCount
    fvar.extend_from_slice(&8u16.to_be_bytes()); // instanceSize
    fvar.extend_from_slice(b"wght");
    fvar.extend_from_slice(&fixed(min_w).to_be_bytes());
    fvar.extend_from_slice(&fixed(default_w).to_be_bytes());
    fvar.extend_from_slice(&fixed(max_w).to_be_bytes());
    fvar.extend_from_slice(&0u16.to_be_bytes()); // flags
    fvar.extend_from_slice(&256u16.to_be_bytes()); // axisNameID
    tables.push((*b"fvar", 0, fvar));
    tables.sort_by_key(|(tag, _, _)| *tag);

    let num_tables = tables.len() as u16;
    let max_pow2 = num_tables.next_power_of_two() >> if num_tables.is_power_of_two() { 0 } else { 1 };
    let search_range = max_pow2 * 16;
    let entry_selector = max_pow2.trailing_zeros() as u16;
    let range_shift = num_tables * 16 - search_range;

    let mut out = Vec::new();
    out.extend_from_slice(&src[..4]);
    out.extend_from_slice(&num_tables.to_be_bytes());
    out.extend_from_slice(&search_range.to_be_bytes());
    out.extend_from_slice(&entry_selector.to_be_bytes());
    out.extend_from_slice(&range_shift.to_be_bytes());
    let mut body_offset = 12 + 16 * tables.len();
    for (tag, checksum, bytes) in &tables {
        out.extend_from_slice(tag);
        out.extend_from_slice(&checksum.to_be_bytes());
        out.extend_from_slice(&(body_offset as u32).to_be_bytes());
        out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
        body_offset += bytes.len().div_ceil(4) * 4;
    }
    for (_, _, bytes) in &tables {
        out.extend_from_slice(bytes);
        out.resize(out.len().div_ceil(4) * 4, 0);
    }
    out
}

#[test]
fn static_font_returns_empty_variations_and_invalid_id_is_safe() -> Result<()> {
    let ts = CosmicTextSystem::new_without_system_fonts("Ibis Colour Test");
    ts.add_fonts(vec![Cow::Borrowed(STATIC_TTF)])?;
    let reg = ts.font_id(&gpui::font("Ibis Colour Test"))?;
    let bold = ts.font_id(&Font {
        weight: FontWeight::BOLD,
        ..gpui::font("Ibis Colour Test")
    })?;
    assert_eq!(reg, bold);
    assert!(ts.font_variations(reg).is_empty());
    assert!(ts.font_variations(FontId(999_999)).is_empty());
    Ok(())
}

#[test]
fn variable_font_resolves_distinct_weights_and_clamps_out_of_range() -> Result<()> {
    let var_ttf = sfnt_with_fvar(STATIC_TTF, 300.0, 400.0, 800.0);
    let ts = CosmicTextSystem::new_without_system_fonts("Ibis Colour Test");
    ts.add_fonts(vec![Cow::Owned(var_ttf)])?;

    let reg = ts.font_id(&gpui::font("Ibis Colour Test"))?;
    let bold = ts.font_id(&Font {
        weight: FontWeight::BOLD,
        ..gpui::font("Ibis Colour Test")
    })?;
    assert_ne!(reg, bold);
    assert_eq!(ts.font_variations(reg), vec![(*b"wght", 400.0)]);
    assert_eq!(ts.font_variations(bold), vec![(*b"wght", 700.0)]);
    assert_eq!(ts.font_weight_and_style(bold)?.0, FontWeight::BOLD);

    // Out-of-range weights clamp cleanly and reuse the same FontId.
    let too_light = ts.font_id(&Font {
        weight: FontWeight(50.0),
        ..gpui::font("Ibis Colour Test")
    })?;
    let min_exact = ts.font_id(&Font {
        weight: FontWeight(300.0),
        ..gpui::font("Ibis Colour Test")
    })?;
    assert_eq!(too_light, min_exact);
    assert_eq!(ts.font_variations(too_light), vec![(*b"wght", 300.0)]);

    let too_heavy = ts.font_id(&Font {
        weight: FontWeight(1200.0),
        ..gpui::font("Ibis Colour Test")
    })?;
    let max_exact = ts.font_id(&Font {
        weight: FontWeight(800.0),
        ..gpui::font("Ibis Colour Test")
    })?;
    assert_eq!(too_heavy, max_exact);
    assert_eq!(ts.font_variations(too_heavy), vec![(*b"wght", 800.0)]);

    // Shaping preserves the Bold FontId on the output run.
    let text = " ";
    let layout = ts.layout_line(
        text,
        gpui::px(16.0),
        &[FontRun {
            len: text.len(),
            font_id: bold,
        }],
    );
    assert_eq!(layout.runs.len(), 1);
    assert_eq!(layout.runs[0].font_id, bold);
    Ok(())
}

#[test]
fn aat_scale_wght_axis_is_ignored_without_clamping_to_max() -> Result<()> {
    let aat_ttf = sfnt_with_fvar(STATIC_TTF, 0.48, 1.0, 3.2);
    let ts = CosmicTextSystem::new_without_system_fonts("Ibis Colour Test");
    ts.add_fonts(vec![Cow::Owned(aat_ttf)])?;
    let bold = ts.font_id(&Font {
        weight: FontWeight::BOLD,
        ..gpui::font("Ibis Colour Test")
    })?;
    assert!(ts.font_variations(bold).is_empty());
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn real_variable_ttf_bold_raster_ink_exceeds_regular() -> Result<()> {
    let path = std::path::Path::new("/System/Library/Fonts/Supplemental/STIXTwoText.ttf");
    let Ok(bytes) = std::fs::read(path) else {
        return Ok(());
    };
    let ts = CosmicTextSystem::new_without_system_fonts("STIX Two Text");
    ts.add_fonts(vec![Cow::Owned(bytes)])?;

    let reg = ts.font_id(&gpui::font("STIX Two Text"))?;
    let bold = ts.font_id(&Font {
        weight: FontWeight::BOLD,
        ..gpui::font("STIX Two Text")
    })?;
    assert_ne!(reg, bold);
    assert_eq!(ts.font_variations(reg), vec![(*b"wght", 400.0)]);
    assert_eq!(ts.font_variations(bold), vec![(*b"wght", 700.0)]);
    assert_eq!(ts.font_weight_and_style(bold)?.0, FontWeight::BOLD);

    let layout = ts.layout_line(
        "Hello",
        gpui::px(24.0),
        &[FontRun {
            len: 5,
            font_id: bold,
        }],
    );
    assert!(!layout.runs.is_empty());
    assert_eq!(layout.runs[0].font_id, bold);

    let glyph_id = ts.glyph_for_char(reg, 'H').expect("glyph for H");
    let ink_sum = |font_id: FontId| -> Result<u64> {
        let params = RenderGlyphParams {
            font_id,
            glyph_id,
            font_size: gpui::px(32.0),
            subpixel_variant: gpui::Point { x: 0, y: 0 },
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering: false,
            dilation: 0,
        };
        let bounds = ts.glyph_raster_bounds(&params)?;
        let (_, bitmap) = ts.rasterize_glyph(&params, bounds)?;
        Ok(bitmap.iter().map(|&b| b as u64).sum())
    };
    let reg_ink = ink_sum(reg)?;
    let bold_ink = ink_sum(bold)?;
    assert!(
        bold_ink > reg_ink,
        "expected Bold raster ink ({bold_ink}) > Regular raster ink ({reg_ink})"
    );
    Ok(())
}
