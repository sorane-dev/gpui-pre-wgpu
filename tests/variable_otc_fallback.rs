use gpui::{FontFallbacks, FontRun, FontWeight, PlatformTextSystem, font, px};
use gpui_wgpu::CosmicTextSystem;
use std::borrow::Cow;

fn sfnt_checksum(data: &[u8]) -> u32 {
    let mut sum = 0u32;
    for chunk in data.chunks(4) {
        let mut b = [0u8; 4];
        b[..chunk.len()].copy_from_slice(chunk);
        sum = sum.wrapping_add(u32::from_be_bytes(b));
    }
    sum
}

fn build_name_table(family: &str, ps_name: &str) -> Vec<u8> {
    let entries: &[(u16, &str)] = &[
        (1, family),
        (2, "Regular"),
        (4, &format!("{family} Regular")),
        (6, ps_name),
        (16, family),
        (17, "Regular"),
    ];
    let mut strings = Vec::new();
    let mut records = Vec::new();
    for &(name_id, text) in entries {
        let encoded: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
        let offset = strings.len() as u16;
        let len = encoded.len() as u16;
        strings.extend_from_slice(&encoded);
        records.extend_from_slice(&3u16.to_be_bytes()); // platform Windows
        records.extend_from_slice(&1u16.to_be_bytes()); // encoding Unicode BMP
        records.extend_from_slice(&0x0409u16.to_be_bytes()); // en-US
        records.extend_from_slice(&name_id.to_be_bytes());
        records.extend_from_slice(&len.to_be_bytes());
        records.extend_from_slice(&offset.to_be_bytes());
    }
    let storage_offset = (6 + records.len()) as u16;
    let mut out = Vec::new();
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_be_bytes());
    out.extend_from_slice(&storage_offset.to_be_bytes());
    out.extend_from_slice(&records);
    out.extend_from_slice(&strings);
    out
}

fn build_cmap_format12(codepoint: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&3u16.to_be_bytes());
    out.extend_from_slice(&10u16.to_be_bytes());
    out.extend_from_slice(&12u32.to_be_bytes());
    out.extend_from_slice(&12u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&28u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(&codepoint.to_be_bytes());
    out.extend_from_slice(&codepoint.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());
    out
}

fn build_fvar_wght(min: i32, default: i32, max: i32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&16u16.to_be_bytes());
    out.extend_from_slice(&2u16.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&20u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(b"wght");
    out.extend_from_slice(&(min << 16).to_be_bytes());
    out.extend_from_slice(&(default << 16).to_be_bytes());
    out.extend_from_slice(&(max << 16).to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&256u16.to_be_bytes());
    out
}

fn make_synth_ttf(family: &str, ps_name: &str, codepoint: char, variable: bool) -> Vec<u8> {
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());

    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[4..6].copy_from_slice(&880i16.to_be_bytes());
    hhea[6..8].copy_from_slice(&(-120i16).to_be_bytes());
    hhea[34..36].copy_from_slice(&2u16.to_be_bytes());

    let mut maxp = vec![0u8; 32];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&2u16.to_be_bytes());

    let mut os2 = vec![0u8; 96];
    os2[0..2].copy_from_slice(&4u16.to_be_bytes());
    os2[4..6].copy_from_slice(&400u16.to_be_bytes());
    os2[6..8].copy_from_slice(&5u16.to_be_bytes());
    os2[62..64].copy_from_slice(&0x0040u16.to_be_bytes());
    os2[68..70].copy_from_slice(&880i16.to_be_bytes());
    os2[70..72].copy_from_slice(&(-120i16).to_be_bytes());
    os2[74..76].copy_from_slice(&880u16.to_be_bytes());
    os2[76..78].copy_from_slice(&120u16.to_be_bytes());

    let mut hmtx = Vec::new();
    hmtx.extend_from_slice(&500u16.to_be_bytes());
    hmtx.extend_from_slice(&0i16.to_be_bytes());
    hmtx.extend_from_slice(&1000u16.to_be_bytes());
    hmtx.extend_from_slice(&0i16.to_be_bytes());

    let loca = vec![0u8; 6];
    let glyf = vec![0u8; 4];
    let mut post = vec![0u8; 32];
    post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());

    let mut tables: Vec<([u8; 4], Vec<u8>)> = vec![
        (*b"OS/2", os2),
        (*b"cmap", build_cmap_format12(codepoint as u32)),
        (*b"glyf", glyf),
        (*b"head", head),
        (*b"hhea", hhea),
        (*b"hmtx", hmtx),
        (*b"loca", loca),
        (*b"maxp", maxp),
        (*b"name", build_name_table(family, ps_name)),
        (*b"post", post),
    ];
    if variable {
        tables.push((*b"fvar", build_fvar_wght(300, 400, 700)));
    }
    tables.sort_by_key(|(tag, _)| *tag);

    let num_tables = tables.len() as u16;
    let mut out = Vec::new();
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    out.extend_from_slice(&num_tables.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());

    let mut offset = 12 + tables.len() * 16;
    let mut body = Vec::new();
    for (tag, data) in &tables {
        let len = data.len() as u32;
        out.extend_from_slice(tag);
        out.extend_from_slice(&sfnt_checksum(data).to_be_bytes());
        out.extend_from_slice(&(offset as u32).to_be_bytes());
        out.extend_from_slice(&len.to_be_bytes());
        body.extend_from_slice(data);
        while body.len() % 4 != 0 {
            body.push(0);
        }
        offset = 12 + tables.len() * 16 + body.len();
    }
    out.extend_from_slice(&body);
    out
}

fn pack_otc(faces: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"ttcf");
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    out.extend_from_slice(&(faces.len() as u32).to_be_bytes());
    let mut cursor = 12 + faces.len() * 4;
    let mut offsets = Vec::with_capacity(faces.len());
    for face in faces {
        offsets.push(cursor as u32);
        cursor += face.len();
        cursor = cursor.div_ceil(4) * 4;
    }
    for off in &offsets {
        out.extend_from_slice(&off.to_be_bytes());
    }
    for (face, &base) in faces.iter().zip(&offsets) {
        let mut patched = face.clone();
        let num_tables = u16::from_be_bytes([patched[4], patched[5]]) as usize;
        for t in 0..num_tables {
            let pos = 12 + t * 16 + 8;
            let old = u32::from_be_bytes(patched[pos..pos + 4].try_into().unwrap());
            patched[pos..pos + 4].copy_from_slice(&(old + base).to_be_bytes());
        }
        out.extend_from_slice(&patched);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }
    out
}

#[test]
fn single_otc_loads_both_faces_and_syncs_variable_weight_to_gj_fallback() {
    let mj = make_synth_ttf("Bunsen Test", "BunsenTest-Regular", 'A', true);
    let gj = make_synth_ttf("Bunsen Test GJ Face", "BunsenTestGJFace-Regular", '\u{100000}', true);
    let otc = pack_otc(&[mj, gj]);

    let ts = CosmicTextSystem::new_without_system_fonts("Bunsen Test");
    // Single zero-copy OTC input must load both MJ (face 0) and GJ (face 1).
    ts.add_fonts(vec![Cow::Owned(otc)]).unwrap();
    let names = ts.all_font_names();
    assert!(names.iter().any(|n| n == "Bunsen Test"), "names={names:?}");
    assert!(names.iter().any(|n| n == "Bunsen Test GJ Face"), "names={names:?}");

    let text = "A\u{100000}";
    for w in [300.0f32, 400.0f32, 700.0f32] {
        let mut f = font("Bunsen Test");
        f.weight = FontWeight(w);
        f.fallbacks = Some(FontFallbacks::from_fonts(vec![
            "Bunsen Test GJ Face".to_string(),
        ]));
        let fid = ts.font_id(&f).unwrap();
        let layout = ts.layout_line(
            text,
            px(16.0),
            &[FontRun {
                font_id: fid,
                len: text.len(),
            }],
        );
        assert_eq!(layout.runs.len(), 2, "expected MJ run + GJ fallback run at wght={w}");
        let mj_run = &layout.runs[0];
        let gj_run = &layout.runs[1];
        assert_ne!(mj_run.font_id, gj_run.font_id);
        assert_eq!(ts.font_variations(mj_run.font_id), vec![(*b"wght", w)]);
        assert_eq!(
            ts.font_variations(gj_run.font_id),
            vec![(*b"wght", w)],
            "GJ fallback face must inherit primary wght={w}"
        );
    }
}

#[test]
fn static_primary_bold_propagates_weight_to_variable_fallback() {
    let static_primary = make_synth_ttf("Static Primary", "StaticPrimary-Regular", 'A', false);
    let var_gj = make_synth_ttf("Var GJ Face", "VarGJFace-Regular", '\u{100000}', true);
    let otc = pack_otc(&[static_primary, var_gj]);

    let ts = CosmicTextSystem::new_without_system_fonts("Static Primary");
    ts.add_fonts(vec![Cow::Owned(otc)]).unwrap();

    let mut f = font("Static Primary");
    f.weight = FontWeight::BOLD;
    f.fallbacks = Some(FontFallbacks::from_fonts(vec!["Var GJ Face".to_string()]));
    let fid = ts.font_id(&f).unwrap();

    let text = "A\u{100000}";
    let layout = ts.layout_line(
        text,
        px(16.0),
        &[FontRun {
            font_id: fid,
            len: text.len(),
        }],
    );
    assert_eq!(layout.runs.len(), 2);
    assert!(ts.font_variations(layout.runs[0].font_id).is_empty());
    assert_eq!(
        ts.font_variations(layout.runs[1].font_id),
        vec![(*b"wght", 700.0)],
        "variable fallback must pick up requested Bold weight even when primary is static"
    );
}
