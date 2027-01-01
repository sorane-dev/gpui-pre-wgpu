//! End-to-end integration tests for ISO/IEC 14496-22:2026 (Open Font Format 5th ed.)
//! through `gpui_wgpu::UnifiedTextSystem`.
//!
//! Uses pure-Rust in-memory synthetic fonts (no binary fixtures committed) to verify:
//! 1. Beyond 64K (`MAXP` 66,000 glyphs, `GLYF`/`LOCA`, `HHEA`/`HMTX`, `cmap` 12 + `cmap` 15 24-bit UVS, `GSUB` 1.2)
//! 2. `VARC` (Variable Composite with `MultiItemVariationStore` + `ConditionList` + per-component transform)
//! 3. `GLYF` mixed cubic Bézier outlines (`CurvePoint::off_curve_cubic`)
//! 4. `avar` v2 (many-to-many axis remapping via `ItemVariationStore`: `wght` -> `wdth` -> `gvar`)
//! 5. `FeatureVariations` 1.1 (`ConditionFormat3` AND + `ConditionFormat5` NEGATE matching at default location)
//! 6. `TTC 2.1` + `DMAP` (2-face collection with extended directory + `DMAP` override + GID-0 fallback)

use anyhow::Result;
use gpui::{
    Font, FontFeatures, FontId, FontRun, FontWeight, GlyphId as GpuiGlyphId, PlatformTextSystem,
    Point, RenderGlyphParams, px,
};
use gpui_wgpu::UnifiedTextSystem;
use std::borrow::Cow;
use std::sync::Arc;

use skrifa::GlyphId;
use skrifa::raw::tables::glyf::CurvePoint;
use skrifa::raw::types::Tag;
use write_fonts::tables::avar::{Avar, AxisValueMap, SegmentMaps};
use write_fonts::tables::cmap::{
    Cmap, CmapSubtable, Dmap, EncodingRecord, NonDefaultUvs24, PlatformId, SequentialMapGroup,
    UvsMapping24, VariationSelector15,
};
use write_fonts::tables::fvar::{AxisInstanceArrays, Fvar, VariationAxisRecord};
use write_fonts::tables::glyf::{Bbox, Contour, GlyfLocaBuilder, SimpleGlyph};
use write_fonts::tables::gsub::{
    Gsub, SingleSubst, SingleSubstFormat1, SingleSubstFormat3, SingleSubstFormat4,
    SubstitutionLookup, SubstitutionLookupList,
};
use write_fonts::tables::gvar::{GlyphDelta, GlyphDeltas, GlyphVariations, Gvar, Tent};
use write_fonts::tables::head::{Flags as HeadFlags, Head, MacStyle};
use write_fonts::tables::hhea::{Hhea, HheaExtended};
use write_fonts::tables::hmtx::{Hmtx, HmtxExtended};
use write_fonts::tables::layout::{
    Condition, ConditionFormat1, ConditionFormat3, ConditionFormat5, ConditionSet,
    CoverageFormat1, CoverageFormat3, CoverageTable, Feature, FeatureList, FeatureRecord,
    FeatureTableSubstitution, FeatureTableSubstitutionRecord, FeatureVariationRecord,
    FeatureVariations, LangSys, LookupFlag, Script, ScriptList, ScriptRecord,
};
use write_fonts::tables::maxp::{Maxp, MaxpExtended};
use write_fonts::tables::name::{Name, NameRecord};
use write_fonts::tables::os2::{Os2, SelectionFlags};
use write_fonts::tables::post::Post;
use write_fonts::tables::varc::{
    DecomposedTransform, VarComponent, VarCompositeGlyph, Varc, VarcVariationIndex,
};
use write_fonts::tables::variations::mivs_builder::{MultiItemVariationStoreBuilder, SparseRegion};
use write_fonts::tables::variations::{
    ItemVariationData, ItemVariationStore, RegionAxisCoordinates, VariationRegion,
    VariationRegionList,
};
use write_fonts::tables::vmtx::LongMetric;
use write_fonts::types::{
    F2Dot14, FWord, Fixed, GlyphId16, GlyphId24, Int24, LongDateTime, NameId, UfWord, Uint24,
};
use write_fonts::{FontBuilder, dump_table};

fn rect_glyph(x0: i16, y0: i16, x1: i16, y1: i16) -> SimpleGlyph {
    let contour = Contour::from(vec![
        CurvePoint::on_curve(x0, y0),
        CurvePoint::on_curve(x0, y1),
        CurvePoint::on_curve(x1, y1),
        CurvePoint::on_curve(x1, y0),
    ]);
    SimpleGlyph {
        bbox: Bbox {
            x_min: x0,
            y_min: y0,
            x_max: x1,
            y_max: y1,
        },
        contours: vec![contour],
        instructions: Vec::new(),
        overlaps: false,
    }
}

fn cubic_curve_glyph() -> SimpleGlyph {
    let contour = Contour::from(vec![
        CurvePoint::on_curve(100, 0),
        CurvePoint::off_curve_cubic(100, 600),
        CurvePoint::off_curve_cubic(700, 600),
        CurvePoint::on_curve(700, 0),
    ]);
    SimpleGlyph {
        bbox: Bbox {
            x_min: 100,
            y_min: 0,
            x_max: 700,
            y_max: 600,
        },
        contours: vec![contour],
        instructions: Vec::new(),
        overlaps: false,
    }
}

fn make_head(is_long_loca: bool) -> Head {
    Head {
        font_revision: Fixed::from_f64(1.0),
        checksum_adjustment: 0,
        magic_number: 0x5F0F3CF5,
        flags: HeadFlags::BASELINE_AT_Y_0 | HeadFlags::LSB_AT_X_0,
        units_per_em: 1000,
        created: LongDateTime::new(0),
        modified: LongDateTime::new(0),
        x_min: 0,
        y_min: -200,
        x_max: 1000,
        y_max: 800,
        mac_style: MacStyle::empty(),
        lowest_rec_ppem: 8,
        font_direction_hint: 2,
        index_to_loc_format: if is_long_loca { 1 } else { 0 },
    }
}

fn make_name(family: &str, ps_name: &str) -> Name {
    let mut records = Vec::new();
    for (id, val) in [
        (NameId::FAMILY_NAME, family),
        (NameId::SUBFAMILY_NAME, "Regular"),
        (NameId::FULL_NAME, family),
        (NameId::POSTSCRIPT_NAME, ps_name),
    ] {
        records.push(NameRecord::new(3, 1, 0x0409, id, val.to_string().into()));
    }
    Name::new(records)
}

fn make_os2() -> Os2 {
    Os2 {
        x_avg_char_width: 600,
        us_weight_class: 400,
        us_width_class: 5,
        fs_type: 0,
        y_subscript_x_size: 650,
        y_subscript_y_size: 600,
        y_subscript_x_offset: 0,
        y_subscript_y_offset: 75,
        y_superscript_x_size: 650,
        y_superscript_y_size: 600,
        y_superscript_x_offset: 0,
        y_superscript_y_offset: 350,
        y_strikeout_size: 50,
        y_strikeout_position: 300,
        s_family_class: 0,
        panose_10: [0; 10],
        ul_unicode_range_1: 1,
        ul_unicode_range_2: 0,
        ul_unicode_range_3: 0,
        ul_unicode_range_4: 0,
        ach_vend_id: Tag::new(b"SRNE"),
        fs_selection: SelectionFlags::REGULAR | SelectionFlags::USE_TYPO_METRICS,
        us_first_char_index: 0x0020,
        us_last_char_index: 0xFFFF,
        s_typo_ascender: 800,
        s_typo_descender: -200,
        s_typo_line_gap: 0,
        us_win_ascent: 800,
        us_win_descent: 200,
        ul_code_page_range_1: Some(1),
        ul_code_page_range_2: Some(0),
        sx_height: Some(500),
        s_cap_height: Some(700),
        us_default_char: Some(0),
        us_break_char: Some(0x20),
        us_max_context: Some(2),
        us_lower_optical_point_size: None,
        us_upper_optical_point_size: None,
    }
}

fn make_standard_base_tables(
    builder: &mut FontBuilder,
    num_glyphs: u16,
    is_long_loca: bool,
    lsb: i16,
    family: &str,
    ps_name: &str,
) {
    let hhea = Hhea {
        ascender: FWord::new(800),
        descender: FWord::new(-200),
        line_gap: FWord::new(0),
        advance_width_max: UfWord::new(1000),
        min_left_side_bearing: FWord::new(0),
        min_right_side_bearing: FWord::new(0),
        x_max_extent: FWord::new(900),
        caret_slope_rise: 1,
        caret_slope_run: 0,
        caret_offset: 0,
        number_of_h_metrics: num_glyphs,
    };
    let hmtx = Hmtx {
        h_metrics: vec![LongMetric::new(600, lsb); usize::from(num_glyphs)],
        left_side_bearings: Vec::new(),
    };
    let maxp = Maxp {
        num_glyphs,
        max_points: Some(16),
        max_contours: Some(4),
        max_composite_points: Some(16),
        max_composite_contours: Some(4),
        max_zones: Some(1),
        max_twilight_points: Some(0),
        max_storage: Some(0),
        max_function_defs: Some(0),
        max_instruction_defs: Some(0),
        max_stack_elements: Some(0),
        max_size_of_instructions: Some(0),
        max_component_elements: Some(4),
        max_component_depth: Some(2),
    };
    builder.add_table(&make_head(is_long_loca)).unwrap();
    builder.add_table(&hhea).unwrap();
    builder.add_table(&hmtx).unwrap();
    builder.add_table(&maxp).unwrap();
    builder.add_table(&make_os2()).unwrap();
    builder
        .add_table(&Post::new(
            Fixed::ZERO,
            FWord::new(-100),
            FWord::new(50),
            0,
            0,
            0,
            0,
            0,
        ))
        .unwrap();
    builder.add_table(&make_name(family, ps_name)).unwrap();
}

const GID_HIGH_A: u32 = 65_600;
const GID_HIGH_B: u32 = 65_601;
const GID_HIGH_IVS: u32 = 65_700;
const GID_HIGH_VERT: u32 = 65_800;
const GID_HIGH_SALT: u32 = 65_900;

fn build_beyond_64k_font() -> Vec<u8> {
    const NUM_GLYPHS: u32 = 66_000;

    let mut glyf_bytes = Vec::new();
    let mut loca_offsets: Vec<u32> = Vec::with_capacity(NUM_GLYPHS as usize + 1);
    let g_notdef = dump_table(&rect_glyph(50, 0, 450, 700)).unwrap();
    let g_a = dump_table(&rect_glyph(50, 0, 550, 700)).unwrap();
    let g_b = dump_table(&rect_glyph(50, 0, 600, 720)).unwrap();
    let g_ivs = dump_table(&rect_glyph(100, 0, 850, 750)).unwrap();
    let g_vert = dump_table(&rect_glyph(150, -100, 450, 850)).unwrap();
    let g_salt = dump_table(&rect_glyph(80, 0, 780, 680)).unwrap();
    let pad4 = |buf: &mut Vec<u8>| {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };
    for gid in 0..NUM_GLYPHS {
        loca_offsets.push(glyf_bytes.len() as u32);
        let blob: Option<&[u8]> = match gid {
            0 => Some(&g_notdef),
            GID_HIGH_A => Some(&g_a),
            GID_HIGH_B => Some(&g_b),
            GID_HIGH_IVS => Some(&g_ivs),
            GID_HIGH_VERT => Some(&g_vert),
            GID_HIGH_SALT => Some(&g_salt),
            _ => None,
        };
        if let Some(b) = blob {
            glyf_bytes.extend_from_slice(b);
            pad4(&mut glyf_bytes);
        }
    }
    loca_offsets.push(glyf_bytes.len() as u32);
    let mut loca_bytes = Vec::with_capacity(loca_offsets.len() * 4);
    for off in loca_offsets {
        loca_bytes.extend_from_slice(&off.to_be_bytes());
    }

    let maxp_ext = MaxpExtended {
        num_glyphs: Uint24::new(NUM_GLYPHS),
        max_points: Some(8),
        max_contours: Some(2),
        max_composite_points: Some(0),
        max_composite_contours: Some(0),
        max_zones: Some(1),
        max_twilight_points: Some(0),
        max_storage: Some(0),
        max_function_defs: Some(0),
        max_instruction_defs: Some(0),
        max_stack_elements: Some(0),
        max_size_of_instructions: Some(0),
        max_component_elements: Some(0),
        max_component_depth: Some(0),
    };
    let hhea_ext = HheaExtended {
        ascender: FWord::new(800),
        descender: FWord::new(-200),
        line_gap: FWord::new(0),
        advance_width_max: UfWord::new(1000),
        min_left_side_bearing: FWord::new(0),
        min_right_side_bearing: FWord::new(0),
        x_max_extent: FWord::new(900),
        caret_slope_rise: 1,
        caret_slope_run: 0,
        caret_offset: 0,
        number_of_h_metrics: NUM_GLYPHS,
    };
    let mut h_metrics = vec![LongMetric::new(600, 50); NUM_GLYPHS as usize];
    h_metrics[GID_HIGH_A as usize] = LongMetric::new(650, 50);
    h_metrics[GID_HIGH_B as usize] = LongMetric::new(700, 50);
    h_metrics[GID_HIGH_IVS as usize] = LongMetric::new(950, 100);
    h_metrics[GID_HIGH_VERT as usize] = LongMetric::new(620, 150);
    h_metrics[GID_HIGH_SALT as usize] = LongMetric::new(860, 80);
    let hmtx_ext = HmtxExtended {
        h_metrics,
        left_side_bearings: Vec::new(),
    };

    let cmap = Cmap::new(vec![
        EncodingRecord::new(
            PlatformId::Unicode,
            5,
            CmapSubtable::format_15(vec![VariationSelector15::new(
                Uint24::new(0xE0100),
                None,
                Some(NonDefaultUvs24::new(vec![UvsMapping24::new(
                    Uint24::new(0x845B),
                    Uint24::new(GID_HIGH_IVS),
                )])),
            )]),
        ),
        EncodingRecord::new(
            PlatformId::Windows,
            10,
            CmapSubtable::format_12(
                0,
                vec![
                    SequentialMapGroup::new(0x0041, 0x0042, GID_HIGH_A),
                    SequentialMapGroup::new(0x845B, 0x845B, GID_HIGH_A),
                ],
            ),
        ),
    ]);

    let lookup_vert = SubstitutionLookup::Single(write_fonts::tables::layout::Lookup::new(
        LookupFlag::empty(),
        vec![SingleSubst::Format3(SingleSubstFormat3::new(
            CoverageTable::Format3(CoverageFormat3::new(vec![GlyphId24::new(GID_HIGH_A)])),
            Int24::new(200),
        ))],
    ));
    let lookup_salt = SubstitutionLookup::Single(write_fonts::tables::layout::Lookup::new(
        LookupFlag::empty(),
        vec![SingleSubst::Format4(SingleSubstFormat4::new(
            CoverageTable::Format3(CoverageFormat3::new(vec![GlyphId24::new(GID_HIGH_B)])),
            vec![GlyphId24::new(GID_HIGH_SALT)],
        ))],
    ));
    let gsub = Gsub::new(
        ScriptList::new(vec![ScriptRecord::new(
            Tag::new(b"DFLT"),
            Script::new(Some(LangSys::new(vec![0, 1])), Vec::new()),
        )]),
        FeatureList::new(vec![
            FeatureRecord::new(Tag::new(b"salt"), Feature::new(None, vec![1])),
            FeatureRecord::new(Tag::new(b"vert"), Feature::new(None, vec![0])),
        ]),
        SubstitutionLookupList::new(vec![lookup_vert, lookup_salt]),
    );

    let mut builder = FontBuilder::new();
    builder.add_table(&make_head(true)).unwrap();
    builder.add_table(&maxp_ext).unwrap();
    builder.add_table(&hhea_ext).unwrap();
    builder.add_table(&hmtx_ext).unwrap();
    builder.add_raw(Tag::new(b"GLYF"), glyf_bytes);
    builder.add_raw(Tag::new(b"LOCA"), loca_bytes);
    builder.add_table(&cmap).unwrap();
    builder.add_table(&gsub).unwrap();
    builder.add_table(&make_os2()).unwrap();
    builder
        .add_table(&Post::new(
            Fixed::ZERO,
            FWord::new(-100),
            FWord::new(50),
            0,
            0,
            0,
            0,
            0,
        ))
        .unwrap();
    builder
        .add_table(&make_name("OFF2026 Beyond64K", "OFF2026-Beyond64K"))
        .unwrap();
    builder.build()
}

fn build_varc_font() -> Vec<u8> {
    let mut glyf_builder = GlyfLocaBuilder::new();
    glyf_builder.add_glyph(&rect_glyph(0, 0, 200, 500)).unwrap();
    glyf_builder.add_glyph(&rect_glyph(0, 0, 150, 600)).unwrap();
    glyf_builder
        .add_glyph(&write_fonts::tables::glyf::Glyph::Empty)
        .unwrap();
    let (glyf, loca, loca_fmt) = glyf_builder.build();
    let is_long = matches!(loca_fmt, write_fonts::tables::loca::LocaFormat::Long);

    let mut fvar = Fvar::default();
    *fvar.axis_instance_arrays = AxisInstanceArrays::new(
        vec![VariationAxisRecord {
            axis_tag: Tag::new(b"wght"),
            min_value: Fixed::from_i32(400),
            default_value: Fixed::from_i32(400),
            max_value: Fixed::from_i32(700),
            axis_name_id: NameId::new(256),
            ..Default::default()
        }],
        Vec::new(),
    );

    let mut mivs = MultiItemVariationStoreBuilder::new();
    let region_bold = SparseRegion::new(vec![(
        0,
        F2Dot14::from_f32(0.0),
        F2Dot14::from_f32(1.0),
        F2Dot14::from_f32(1.0),
    )]);
    let tx_var_idx = mivs.add_deltas(vec![(region_bold, vec![300])]).unwrap();

    let comp_primary = VarComponent {
        reset_unspecified_axes: false,
        gid: GlyphId::new(1),
        condition_index: None,
        axis_values: None,
        axis_values_var_index: None,
        transform: DecomposedTransform {
            translate_x: Some(100.0),
            ..Default::default()
        },
        transform_var_index: Some(VarcVariationIndex::PendingVariationIndex(tx_var_idx)),
    };
    let comp_conditional = VarComponent {
        reset_unspecified_axes: false,
        gid: GlyphId::new(1),
        condition_index: Some(VarcVariationIndex::VariationIndex(0)),
        axis_values: None,
        axis_values_var_index: None,
        transform: DecomposedTransform {
            translate_x: Some(600.0),
            ..Default::default()
        },
        transform_var_index: None,
    };
    let conditions = vec![Condition::Format1AxisRange(ConditionFormat1::new(
        0,
        F2Dot14::from_f32(0.5),
        F2Dot14::from_f32(1.0),
    ))];
    let varc = Varc::new_from_composite_glyphs(
        CoverageTable::Format1(CoverageFormat1::new(vec![GlyphId16::new(2)])),
        mivs,
        conditions,
        vec![VarCompositeGlyph(vec![comp_primary, comp_conditional])],
    );

    let cmap = Cmap::new(vec![EncodingRecord::new(
        PlatformId::Windows,
        10,
        CmapSubtable::format_12(0, vec![SequentialMapGroup::new(0x41, 0x41, 2)]),
    )]);

    let mut builder = FontBuilder::new();
    make_standard_base_tables(&mut builder, 3, is_long, 0, "OFF2026 VARC", "OFF2026-VARC");
    builder.add_table(&glyf).unwrap();
    builder.add_table(&loca).unwrap();
    builder.add_table(&fvar).unwrap();
    builder.add_table(&varc).unwrap();
    builder.add_table(&cmap).unwrap();
    builder.build()
}

fn build_cubic_glyf_font() -> Vec<u8> {
    let mut glyf_builder = GlyfLocaBuilder::new();
    glyf_builder.add_glyph(&rect_glyph(50, 0, 450, 700)).unwrap();
    glyf_builder.add_glyph(&cubic_curve_glyph()).unwrap();
    let (glyf, loca, loca_fmt) = glyf_builder.build();
    let is_long = matches!(loca_fmt, write_fonts::tables::loca::LocaFormat::Long);

    let cmap = Cmap::new(vec![EncodingRecord::new(
        PlatformId::Windows,
        10,
        CmapSubtable::format_12(0, vec![SequentialMapGroup::new(0x41, 0x41, 1)]),
    )]);

    let mut builder = FontBuilder::new();
    make_standard_base_tables(
        &mut builder,
        2,
        is_long,
        100,
        "OFF2026 CubicGLYF",
        "OFF2026-CubicGLYF",
    );
    builder.add_table(&glyf).unwrap();
    builder.add_table(&loca).unwrap();
    builder.add_table(&cmap).unwrap();
    builder.build()
}

/// `avar` v2 font: `wght` (axis 0) -> `wdth` (axis 1) many-to-many remap via `ItemVariationStore`.
/// `gvar` ONLY moves glyph 1 along axis 1 (`wdth`), so setting `wght=700` via `FontWeight::BOLD`
/// widens the glyph ONLY if `avar` v2 is evaluated!
fn build_avar2_wght_to_wdth_font() -> Vec<u8> {
    let base_glyph = rect_glyph(0, 0, 300, 700);
    let mut glyf_builder = GlyfLocaBuilder::new();
    glyf_builder.add_glyph(&rect_glyph(0, 0, 300, 700)).unwrap();
    glyf_builder.add_glyph(&base_glyph).unwrap();
    let (glyf, loca, loca_fmt) = glyf_builder.build();
    let is_long = matches!(loca_fmt, write_fonts::tables::loca::LocaFormat::Long);

    let mut fvar = Fvar::default();
    *fvar.axis_instance_arrays = AxisInstanceArrays::new(
        vec![
            VariationAxisRecord {
                axis_tag: Tag::new(b"wght"),
                min_value: Fixed::from_i32(400),
                default_value: Fixed::from_i32(400),
                max_value: Fixed::from_i32(700),
                axis_name_id: NameId::new(256),
                ..Default::default()
            },
            VariationAxisRecord {
                axis_tag: Tag::new(b"wdth"),
                min_value: Fixed::from_i32(100),
                default_value: Fixed::from_i32(100),
                max_value: Fixed::from_i32(200),
                axis_name_id: NameId::new(257),
                ..Default::default()
            },
        ],
        Vec::new(),
    );

    // gvar: at normalized wdth=1.0 (axis 1), expand x_max of glyph 1 by +400 units.
    let deltas = vec![
        GlyphDelta::required(0, 0),
        GlyphDelta::required(0, 0),
        GlyphDelta::required(400, 0),
        GlyphDelta::required(400, 0),
        GlyphDelta::required(0, 0),
        GlyphDelta::required(400, 0),
        GlyphDelta::required(0, 0),
        GlyphDelta::required(0, 0),
    ];
    let gvar = Gvar::new(
        vec![
            GlyphVariations::new(GlyphId::new(0), Vec::new()),
            GlyphVariations::new(
                GlyphId::new(1),
                vec![GlyphDeltas::new(
                    vec![
                        Tent::new(F2Dot14::from_f32(0.0), None),
                        Tent::new(F2Dot14::from_f32(1.0), None),
                    ],
                    deltas,
                )],
            ),
        ],
        2,
    )
    .unwrap();

    // avar v2: when wght=1.0 (axis 0), add +1.0 (16384 in F2Dot14) to axis 1 (wdth).
    let identity_seg = SegmentMaps::new(vec![
        AxisValueMap::new(F2Dot14::from_f32(-1.0), F2Dot14::from_f32(-1.0)),
        AxisValueMap::new(F2Dot14::from_f32(0.0), F2Dot14::from_f32(0.0)),
        AxisValueMap::new(F2Dot14::from_f32(1.0), F2Dot14::from_f32(1.0)),
    ]);
    let region_wght = VariationRegion::new(vec![
        RegionAxisCoordinates::new(
            F2Dot14::from_f32(0.0),
            F2Dot14::from_f32(1.0),
            F2Dot14::from_f32(1.0),
        ),
        RegionAxisCoordinates::new(
            F2Dot14::from_f32(-1.0),
            F2Dot14::from_f32(0.0),
            F2Dot14::from_f32(1.0),
        ),
    ]);
    let plus_one = 16384i16.to_be_bytes();
    let ivd = ItemVariationData::new(2, 1, vec![0], vec![0, 0, plus_one[0], plus_one[1]]);
    let var_store =
        ItemVariationStore::new(VariationRegionList::new(2, vec![region_wght]), vec![Some(ivd)]);
    let avar = Avar {
        axis_segment_maps: vec![identity_seg.clone(), identity_seg],
        axis_index_map: Default::default(),
        var_store: Some(var_store).into(),
    };

    let cmap = Cmap::new(vec![EncodingRecord::new(
        PlatformId::Windows,
        10,
        CmapSubtable::format_12(0, vec![SequentialMapGroup::new(0x41, 0x41, 1)]),
    )]);

    let mut builder = FontBuilder::new();
    make_standard_base_tables(&mut builder, 2, is_long, 0, "OFF2026 Avar2", "OFF2026-Avar2");
    builder.add_table(&glyf).unwrap();
    builder.add_table(&loca).unwrap();
    builder.add_table(&fvar).unwrap();
    builder.add_table(&avar).unwrap();
    builder.add_table(&gvar).unwrap();
    builder.add_table(&cmap).unwrap();
    builder.build()
}

fn build_feature_variations_11_font() -> Vec<u8> {
    let mut glyf_builder = GlyfLocaBuilder::new();
    glyf_builder.add_glyph(&rect_glyph(50, 0, 450, 700)).unwrap();
    glyf_builder.add_glyph(&rect_glyph(50, 0, 450, 700)).unwrap(); // GID 1 (narrow)
    glyf_builder.add_glyph(&rect_glyph(50, 0, 850, 700)).unwrap(); // GID 2 (wide)
    let (glyf, loca, loca_fmt) = glyf_builder.build();
    let is_long = matches!(loca_fmt, write_fonts::tables::loca::LocaFormat::Long);

    let mut fvar = Fvar::default();
    *fvar.axis_instance_arrays = AxisInstanceArrays::new(
        vec![VariationAxisRecord {
            axis_tag: Tag::new(b"wght"),
            min_value: Fixed::from_i32(400),
            default_value: Fixed::from_i32(400),
            max_value: Fixed::from_i32(700),
            axis_name_id: NameId::new(256),
            ..Default::default()
        }],
        Vec::new(),
    );

    let lookup0 = SubstitutionLookup::Single(write_fonts::tables::layout::Lookup::new(
        LookupFlag::empty(),
        vec![SingleSubst::Format1(SingleSubstFormat1::new(
            CoverageTable::Format1(CoverageFormat1::new(vec![GlyphId16::new(1)])),
            1,
        ))],
    ));

    let cond_neg = Condition::Format5Negate(ConditionFormat5::new(Condition::Format1AxisRange(
        ConditionFormat1::new(0, F2Dot14::from_f32(0.5), F2Dot14::from_f32(1.0)),
    )));
    let cond_and = Condition::Format3And(ConditionFormat3::new(1, vec![cond_neg]));
    let fv_record = FeatureVariationRecord::new(
        Some(ConditionSet::new(vec![cond_and])),
        Some(FeatureTableSubstitution::new(vec![
            FeatureTableSubstitutionRecord::new(0, Feature::new(None, vec![0])),
        ])),
    );
    let mut gsub = Gsub::new(
        ScriptList::new(vec![ScriptRecord::new(
            Tag::new(b"DFLT"),
            Script::new(Some(LangSys::new(vec![0])), Vec::new()),
        )]),
        FeatureList::new(vec![FeatureRecord::new(
            Tag::new(b"rvrn"),
            Feature::new(None, Vec::new()),
        )]),
        SubstitutionLookupList::new(vec![lookup0]),
    );
    gsub.feature_variations = Some(FeatureVariations::new(vec![fv_record])).into();

    let cmap = Cmap::new(vec![EncodingRecord::new(
        PlatformId::Windows,
        10,
        CmapSubtable::format_12(0, vec![SequentialMapGroup::new(0x41, 0x41, 1)]),
    )]);

    let mut builder = FontBuilder::new();
    make_standard_base_tables(&mut builder, 3, is_long, 50, "OFF2026 FV11", "OFF2026-FV11");
    builder.add_table(&glyf).unwrap();
    builder.add_table(&loca).unwrap();
    builder.add_table(&fvar).unwrap();
    builder.add_table(&gsub).unwrap();
    builder.add_table(&cmap).unwrap();
    builder.build()
}

fn build_ttc21_dmap_collection() -> Vec<u8> {
    let mut glyf_builder = GlyfLocaBuilder::new();
    glyf_builder.add_glyph(&rect_glyph(50, 0, 450, 700)).unwrap();
    glyf_builder.add_glyph(&rect_glyph(50, 0, 400, 700)).unwrap(); // GID 1 ('A' face 0)
    glyf_builder.add_glyph(&rect_glyph(50, 0, 500, 700)).unwrap(); // GID 2 ('B' shared)
    glyf_builder.add_glyph(&rect_glyph(50, 0, 900, 700)).unwrap(); // GID 3 ('A' face 1 via DMAP)
    let (glyf, loca, loca_fmt) = glyf_builder.build();
    let is_long = matches!(loca_fmt, write_fonts::tables::loca::LocaFormat::Long);

    let cmap = Cmap::new(vec![EncodingRecord::new(
        PlatformId::Windows,
        10,
        CmapSubtable::format_12(0, vec![SequentialMapGroup::new(0x41, 0x42, 1)]),
    )]);

    let mut b0 = FontBuilder::new();
    make_standard_base_tables(
        &mut b0,
        4,
        is_long,
        50,
        "OFF2026 TTC Face0",
        "OFF2026-TTC-Face0",
    );
    b0.add_table(&glyf).unwrap();
    b0.add_table(&loca).unwrap();
    b0.add_table(&cmap).unwrap();
    let face0 = b0.build();

    let dmap = Dmap::new(vec![EncodingRecord::new(
        PlatformId::Windows,
        10,
        CmapSubtable::format_12(
            0,
            vec![
                SequentialMapGroup::new(0x41, 0x41, 3), // override 'A' -> GID 3
                SequentialMapGroup::new(0x42, 0x42, 0), // GID 0 -> fallback to cmap ('B' -> GID 2)
            ],
        ),
    )]);
    let mut b1 = FontBuilder::new();
    make_standard_base_tables(
        &mut b1,
        4,
        is_long,
        50,
        "OFF2026 TTC Face1",
        "OFF2026-TTC-Face1",
    );
    b1.add_table(&glyf).unwrap();
    b1.add_table(&loca).unwrap();
    b1.add_table(&cmap).unwrap();
    b1.add_table(&dmap).unwrap();
    let face1 = b1.build();

    let faces: [&[u8]; 2] = [&face0, &face1];
    let legacy_count = 1u32;
    let ext_count = faces.len() as u32;
    let header_len = 12 + 4 * legacy_count as usize + 12 + 4 + 4 * ext_count as usize;
    let mut out = Vec::new();
    out.extend_from_slice(b"ttcf");
    out.extend_from_slice(&2u16.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&legacy_count.to_be_bytes());
    let mut cursor = header_len;
    let mut offsets = Vec::new();
    for f in &faces {
        offsets.push(cursor as u32);
        cursor += (f.len() + 3) & !3;
    }
    out.extend_from_slice(&offsets[0].to_be_bytes());
    out.extend_from_slice(&[0u8; 12]);
    out.extend_from_slice(&ext_count.to_be_bytes());
    for off in &offsets {
        out.extend_from_slice(&off.to_be_bytes());
    }
    for (face, &base_off) in faces.iter().zip(&offsets) {
        let mut patched = face.to_vec();
        let num_tables = u16::from_be_bytes([patched[4], patched[5]]) as usize;
        for i in 0..num_tables {
            let rec_off = 12 + i * 16 + 8;
            let rel = u32::from_be_bytes(patched[rec_off..rec_off + 4].try_into().unwrap());
            patched[rec_off..rec_off + 4].copy_from_slice(&(rel + base_off).to_be_bytes());
        }
        out.extend_from_slice(&patched);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }
    out
}

fn raster_ink_and_width(
    ts: &UnifiedTextSystem,
    font_id: FontId,
    glyph_id: GpuiGlyphId,
    font_size_px: f32,
) -> Result<(u64, i32)> {
    let params = RenderGlyphParams {
        font_id,
        glyph_id,
        font_size: px(font_size_px),
        subpixel_variant: Point { x: 0, y: 0 },
        scale_factor: 1.0,
        is_emoji: false,
        subpixel_rendering: false,
        dilation: 0,
    };
    let bounds = ts.glyph_raster_bounds(&params)?;
    let (size, bitmap) = ts.rasterize_glyph(&params, bounds)?;
    let ink: u64 = bitmap.iter().map(|&b| u64::from(b)).sum();
    Ok((ink, size.width.0))
}

#[test]
fn off2026_beyond_64k_cmap15_and_gsub12_end_to_end() -> Result<()> {
    let ts = UnifiedTextSystem::new_without_system_fonts("OFF2026 Beyond64K");
    ts.add_fonts(vec![Cow::Owned(build_beyond_64k_font())])?;

    let fid = ts.font_id(&gpui::font("OFF2026 Beyond64K"))?;
    assert_eq!(ts.glyph_for_char(fid, 'A'), Some(GpuiGlyphId(GID_HIGH_A)));
    assert_eq!(ts.glyph_for_char(fid, 'B'), Some(GpuiGlyphId(GID_HIGH_B)));

    // Shape plain 'A' + IVS (U+845B U+E0100 via cmap format 15) + 'B'
    let text = "A\u{845B}\u{E0100}B";
    let line = ts.layout_line(
        text,
        px(32.0),
        &[FontRun {
            len: text.len(),
            font_id: fid,
        }],
    );
    let gids: Vec<u32> = line
        .runs
        .iter()
        .flat_map(|r| r.glyphs.iter().map(|g| g.id.0))
        .collect();
    assert_eq!(
        gids,
        vec![GID_HIGH_A, GID_HIGH_IVS, GID_HIGH_B],
        "Beyond 64K + cmap 15 24-bit UVS must survive shaping intact"
    );

    // GSUB 1.2: vert=1 -> SingleSubstFormat3 (65_600 + 200 = 65_800), salt=1 -> SingleSubstFormat4 (65_601 -> 65_900)
    let fid_feat = ts.font_id(&Font {
        features: FontFeatures(Arc::new(vec![
            ("vert".to_string(), 1),
            ("salt".to_string(), 1),
        ])),
        ..gpui::font("OFF2026 Beyond64K")
    })?;
    let line_feat = ts.layout_line(
        "AB",
        px(32.0),
        &[FontRun {
            len: 2,
            font_id: fid_feat,
        }],
    );
    let feat_gids: Vec<u32> = line_feat
        .runs
        .iter()
        .flat_map(|r| r.glyphs.iter().map(|g| g.id.0))
        .collect();
    assert_eq!(
        feat_gids,
        vec![GID_HIGH_VERT, GID_HIGH_SALT],
        "GSUB 1.2 24-bit SingleSubstFormat3/4 must produce 24-bit GIDs"
    );

    // Rasterize 24-bit GIDs (GLYF/LOCA > 65535)
    for &gid in &[GID_HIGH_A, GID_HIGH_IVS, GID_HIGH_VERT, GID_HIGH_SALT] {
        let (ink, width) = raster_ink_and_width(&ts, fid, GpuiGlyphId(gid), 32.0)?;
        assert!(ink > 0 && width > 0, "GID {gid} must rasterize non-empty ink");
    }
    Ok(())
}

#[test]
fn off2026_varc_variable_composite_rasterization() -> Result<()> {
    let ts = UnifiedTextSystem::new_without_system_fonts("OFF2026 VARC");
    ts.add_fonts(vec![Cow::Owned(build_varc_font())])?;

    let reg = ts.font_id(&gpui::font("OFF2026 VARC"))?;
    let bold = ts.font_id(&Font {
        weight: FontWeight::BOLD,
        ..gpui::font("OFF2026 VARC")
    })?;
    assert_ne!(reg, bold);

    let gid = ts.glyph_for_char(reg, 'A').expect("VARC glyph for 'A'");
    let (reg_ink, reg_w) = raster_ink_and_width(&ts, reg, gid, 48.0)?;
    let (bold_ink, bold_w) = raster_ink_and_width(&ts, bold, gid, 48.0)?;
    assert!(reg_ink > 0, "VARC default glyph must rasterize non-empty ink");
    assert!(
        bold_ink > reg_ink && bold_w > reg_w,
        "VARC at wght=700 adds conditional 2nd component: expected bold ({bold_ink}, w={bold_w}) > reg ({reg_ink}, w={reg_w})"
    );
    Ok(())
}

#[test]
fn off2026_cubic_glyf_rasterization() -> Result<()> {
    let ts = UnifiedTextSystem::new_without_system_fonts("OFF2026 CubicGLYF");
    ts.add_fonts(vec![Cow::Owned(build_cubic_glyf_font())])?;

    let fid = ts.font_id(&gpui::font("OFF2026 CubicGLYF"))?;
    let gid = ts.glyph_for_char(fid, 'A').expect("cubic glyph for 'A'");
    let (ink, width) = raster_ink_and_width(&ts, fid, gid, 48.0)?;
    assert!(
        ink > 0 && width > 10,
        "GLYF cubic Bézier outline must rasterize non-empty ink (ink={ink}, w={width})"
    );
    Ok(())
}

#[test]
fn off2026_avar2_many_to_many_remapping() -> Result<()> {
    let ts = UnifiedTextSystem::new_without_system_fonts("OFF2026 Avar2");
    ts.add_fonts(vec![Cow::Owned(build_avar2_wght_to_wdth_font())])?;

    let reg = ts.font_id(&gpui::font("OFF2026 Avar2"))?;
    let bold = ts.font_id(&Font {
        weight: FontWeight::BOLD,
        ..gpui::font("OFF2026 Avar2")
    })?;
    let gid = ts.glyph_for_char(reg, 'A').expect("avar2 glyph for 'A'");
    let (reg_ink, reg_w) = raster_ink_and_width(&ts, reg, gid, 48.0)?;
    let (bold_ink, bold_w) = raster_ink_and_width(&ts, bold, gid, 48.0)?;
    assert!(
        bold_ink > reg_ink && bold_w > reg_w,
        "avar2 wght->wdth remapping must widen glyph at Bold: reg=({reg_ink}, w={reg_w}), bold=({bold_ink}, w={bold_w})"
    );
    Ok(())
}

#[test]
fn off2026_feature_variations_11_default_and_bold() -> Result<()> {
    let ts = UnifiedTextSystem::new_without_system_fonts("OFF2026 FV11");
    ts.add_fonts(vec![Cow::Owned(build_feature_variations_11_font())])?;

    let reg = ts.font_id(&gpui::font("OFF2026 FV11"))?;
    let bold = ts.font_id(&Font {
        weight: FontWeight::BOLD,
        ..gpui::font("OFF2026 FV11")
    })?;

    let line_reg = ts.layout_line(
        "A",
        px(32.0),
        &[FontRun {
            len: 1,
            font_id: reg,
        }],
    );
    let line_bold = ts.layout_line(
        "A",
        px(32.0),
        &[FontRun {
            len: 1,
            font_id: bold,
        }],
    );
    let reg_gid = line_reg.runs[0].glyphs[0].id;
    let bold_gid = line_bold.runs[0].glyphs[0].id;
    assert_eq!(
        reg_gid,
        GpuiGlyphId(2),
        "FeatureVariations 1.1 NEGATE must fire at default location (wght=400)"
    );
    assert_eq!(
        bold_gid,
        GpuiGlyphId(1),
        "FeatureVariations 1.1 NEGATE must be false at bold (wght=700)"
    );

    let (reg_ink, reg_w) = raster_ink_and_width(&ts, reg, reg_gid, 32.0)?;
    let (bold_ink, bold_w) = raster_ink_and_width(&ts, bold, bold_gid, 32.0)?;
    assert!(
        reg_ink > bold_ink && reg_w > bold_w,
        "Substituted wide glyph at default must have more ink than narrow glyph at bold"
    );
    Ok(())
}

#[test]
fn off2026_ttc21_and_dmap_end_to_end() -> Result<()> {
    let ts = UnifiedTextSystem::new_without_system_fonts("OFF2026 TTC Face0");
    ts.add_fonts(vec![Cow::Owned(build_ttc21_dmap_collection())])?;

    let f0 = ts.font_id(&gpui::font("OFF2026 TTC Face0"))?;
    let f1 = ts.font_id(&gpui::font("OFF2026 TTC Face1"))?;
    assert_ne!(f0, f1);

    let line0 = ts.layout_line(
        "AB",
        px(32.0),
        &[FontRun {
            len: 2,
            font_id: f0,
        }],
    );
    let line1 = ts.layout_line(
        "AB",
        px(32.0),
        &[FontRun {
            len: 2,
            font_id: f1,
        }],
    );
    let gids0: Vec<u32> = line0
        .runs
        .iter()
        .flat_map(|r| r.glyphs.iter().map(|g| g.id.0))
        .collect();
    let gids1: Vec<u32> = line1
        .runs
        .iter()
        .flat_map(|r| r.glyphs.iter().map(|g| g.id.0))
        .collect();
    assert_eq!(gids0, vec![1, 2], "TTC 2.1 Face 0 uses base cmap");
    assert_eq!(
        gids1,
        vec![3, 2],
        "TTC 2.1 Face 1 DMAP overrides 'A'->3 and falls back 'B'->0->cmap(2)"
    );

    let (ink0, w0) = raster_ink_and_width(&ts, f0, GpuiGlyphId(gids0[0]), 32.0)?;
    let (ink1, w1) = raster_ink_and_width(&ts, f1, GpuiGlyphId(gids1[0]), 32.0)?;
    assert!(
        ink1 > ink0 && w1 > w0,
        "DMAP-overridden glyph 3 (wide) must rasterize wider than Face 0 glyph 1"
    );
    Ok(())
}

/// Builds a synthetic font covering ASCII (U+0020..=U+007E) and Hiragana/Kanji samples
/// to verify contiguous CJK run shaping (no 1-char splitting) and benchmark layout_line.
fn build_ascii_cjk_bench_font() -> Vec<u8> {
    let mut glyf_builder = GlyfLocaBuilder::new();
    glyf_builder.add_glyph(&rect_glyph(50, 0, 450, 700)).unwrap(); // GID 0
    // 95 ASCII glyphs (GID 1..=95 -> U+0020..=U+007E)
    for _ in 0x20u32..=0x7Eu32 {
        glyf_builder.add_glyph(&rect_glyph(40, 0, 520, 700)).unwrap();
    }
    // 96 Hiragana glyphs (GID 96..=191 -> U+3040..=U+309F)
    for _ in 0x3040u32..=0x309Fu32 {
        glyf_builder.add_glyph(&rect_glyph(50, -50, 950, 800)).unwrap();
    }
    let (glyf, loca, loca_fmt) = glyf_builder.build();
    let is_long = matches!(loca_fmt, write_fonts::tables::loca::LocaFormat::Long);

    let cmap = Cmap::new(vec![EncodingRecord::new(
        PlatformId::Windows,
        10,
        CmapSubtable::format_12(
            0,
            vec![
                SequentialMapGroup::new(0x0020, 0x007E, 1),
                SequentialMapGroup::new(0x3040, 0x309F, 96),
            ],
        ),
    )]);

    let mut builder = FontBuilder::new();
    make_standard_base_tables(
        &mut builder,
        192,
        is_long,
        40,
        "OFF2026 Bench",
        "OFF2026-Bench",
    );
    builder.add_table(&glyf).unwrap();
    builder.add_table(&loca).unwrap();
    builder.add_table(&cmap).unwrap();
    builder.build()
}

#[test]
fn cjk_contiguous_run_no_single_char_splitting_and_gate2_timing() -> Result<()> {
    let ts = UnifiedTextSystem::new_without_system_fonts("OFF2026 Bench");
    ts.add_fonts(vec![Cow::Owned(build_ascii_cjk_bench_font())])?;
    let fid = ts.font_id(&gpui::font("OFF2026 Bench"))?;

    // 40-char Japanese Hiragana sentence (all in Hiragana block U+3041..=U+3093)
    let jp_line = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらり";
    assert_eq!(jp_line.chars().count(), 40);

    let line = ts.layout_line(
        jp_line,
        px(16.0),
        &[FontRun {
            len: jp_line.len(),
            font_id: fid,
        }],
    );
    assert_eq!(
        line.runs.len(),
        1,
        "40-char contiguous Japanese text must shape as 1 ShapedRun (no 1-char splitting)"
    );
    assert_eq!(line.runs[0].glyphs.len(), 40);

    // Measure Gate 2 throughput (prints when run with -- --nocapture)
    let ascii_3800 = "fn layout_line(text: &str, size: Pixels) -> LineLayout { /* fast path */ } ".repeat(51);
    let ascii_runs = [FontRun {
        len: ascii_3800.len(),
        font_id: fid,
    }];
    let jp_runs = [FontRun {
        len: jp_line.len(),
        font_id: fid,
    }];

    let t0 = std::time::Instant::now();
    for _ in 0..200 {
        let _ = std::hint::black_box(ts.layout_line(&ascii_3800, px(14.0), &ascii_runs));
    }
    let ascii_us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;

    // Warm Japanese line (hits short-run cache if <= 96 bytes; 40 chars = 120 bytes -> uncached harfrust!)
    let t1 = std::time::Instant::now();
    for _ in 0..500 {
        let _ = std::hint::black_box(ts.layout_line(jp_line, px(16.0), &jp_runs));
    }
    let jp_120b_us = t1.elapsed().as_secs_f64() * 1e6 / 500.0;

    // Short 24-char Japanese line (72 bytes -> hits short-run cache)
    let jp_short = "あいうえおかきくけこさしすせそたちつてとなにぬね";
    let jp_short_runs = [FontRun {
        len: jp_short.len(),
        font_id: fid,
    }];
    let _ = ts.layout_line(jp_short, px(16.0), &jp_short_runs);
    let t2 = std::time::Instant::now();
    for _ in 0..2000 {
        let _ = std::hint::black_box(ts.layout_line(jp_short, px(16.0), &jp_short_runs));
    }
    let jp_cached_us = t2.elapsed().as_secs_f64() * 1e6 / 2000.0;

    // Rasterize 50 distinct glyphs
    let t3 = std::time::Instant::now();
    for g in 1..=50u32 {
        let _ = std::hint::black_box(raster_ink_and_width(&ts, fid, GpuiGlyphId(g), 24.0)?);
    }
    let raster_us = t3.elapsed().as_secs_f64() * 1e6 / 50.0;

    eprintln!(
        "[Gate 2 timing] ascii_3800={ascii_us:.1} us/line | jp_40ch_uncached={jp_120b_us:.1} us/line | jp_24ch_cached={jp_cached_us:.2} us/line | raster_24px={raster_us:.1} us/glyph"
    );
    Ok(())
}

#[test]
fn platform_extension_hooks_synthetic_styles_alias_and_emoji_callback() -> Result<()> {
    let ts = UnifiedTextSystem::new_without_system_fonts("OFF2026 Bench");
    ts.add_fonts(vec![Cow::Owned(build_ascii_cjk_bench_font())])?;
    ts.set_synthetic_styles_enabled(true);
    ts.register_family_alias(".SystemUIFont", "OFF2026 Bench");
    ts.set_rendering_mode(gpui::TextRenderingMode::Grayscale);

    // Family alias resolves to the target font
    let alias_id = ts.font_id(&gpui::font(".SystemUIFont"))?;
    let reg_id = ts.font_id(&gpui::font("OFF2026 Bench"))?;
    assert_eq!(ts.recommended_rendering_mode(reg_id, px(16.0)), gpui::TextRenderingMode::Grayscale);
    assert_eq!(ts.synthetic_style(alias_id), (false, false));

    // Synthetic bold & italic on a static Regular-only font
    let synth_bold = ts.font_id(&Font {
        weight: FontWeight::BOLD,
        ..gpui::font("OFF2026 Bench")
    })?;
    let synth_italic = ts.font_id(&Font {
        style: gpui::FontStyle::Italic,
        ..gpui::font("OFF2026 Bench")
    })?;
    assert_ne!(reg_id, synth_bold);
    assert_ne!(reg_id, synth_italic);
    assert_eq!(ts.synthetic_style(synth_bold), (true, false));
    assert_eq!(ts.synthetic_style(synth_italic), (false, true));

    let gid = ts.glyph_for_char(reg_id, 'A').expect("glyph for A");
    let (reg_ink, _) = raster_ink_and_width(&ts, reg_id, gid, 32.0)?;
    let (bold_ink, _) = raster_ink_and_width(&ts, synth_bold, gid, 32.0)?;
    let (italic_ink, italic_w) = raster_ink_and_width(&ts, synth_italic, gid, 32.0)?;
    assert!(
        bold_ink > reg_ink,
        "synthetic bold ink ({bold_ink}) must exceed regular ink ({reg_ink})"
    );
    assert!(italic_ink > 0 && italic_w > 0, "synthetic italic must rasterize");

    // Pluggable emoji rasterizer hook (e.g. macOS CoreText emjc)
    ts.set_emoji_rasterizer(Arc::new(|_ps, _gid, _ppem| {
        Some((0, 2, 2, 2, vec![10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255]))
    }));
    let emoji_params = RenderGlyphParams {
        font_id: reg_id,
        glyph_id: gid,
        font_size: px(16.0),
        subpixel_variant: Point { x: 0, y: 0 },
        scale_factor: 1.0,
        is_emoji: true,
        subpixel_rendering: false,
        dilation: 0,
    };
    let bounds = ts.glyph_raster_bounds(&emoji_params)?;
    let (sz, bgra) = ts.rasterize_glyph(&emoji_params, bounds)?;
    assert_eq!((sz.width.0, sz.height.0), (2, 2));
    // RGBA (10,20,30,255) -> BGRA (30,20,10,255)
    assert_eq!(&bgra[..4], &[30, 20, 10, 255]);
    Ok(())
}

