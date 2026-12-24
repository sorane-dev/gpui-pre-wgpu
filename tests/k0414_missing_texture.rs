// Added by ibis inc. for ibisOffice (2026-12-24, K0414): what the atlas says of a texture that is not there.
#![cfg(not(target_family = "wasm"))]
use gpui::{AtlasKey, DevicePixels, ImageId, PlatformAtlas, RenderImageParams, Size, block_on};
use gpui_wgpu::{WgpuAtlas, wgpu};
use std::{borrow::Cow, sync::Arc};

fn test_device_and_queue() -> anyhow::Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            backend_options: wgpu::BackendOptions::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display: None,
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .map_err(|error| anyhow::anyhow!("failed to request adapter: {error}"))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("wgpu_atlas_test_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits())
                    .using_alignment(adapter.limits()),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })
            .await
            .map_err(|error| anyhow::anyhow!("failed to request device: {error}"))?;
        Ok((Arc::new(device), Arc::new(queue)))
    })
}

/// The texture of a picture taken out of the atlas is not found, and noted: the renderer leaves its sprites out.
#[test]
fn a_texture_that_is_not_there_is_not_found() -> anyhow::Result<()> {
    let (device, queue) = test_device_and_queue()?;
    let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
    let key = AtlasKey::Image(RenderImageParams { image_id: ImageId(1), frame_index: 0 });
    let size = Size { width: DevicePixels(300), height: DevicePixels(200) };
    let tile = atlas.get_or_insert_with(key.clone(), &mut || Ok(Some((size, Cow::Owned(vec![0; 300 * 200 * 4])))))?.expect("tile should be created");
    assert!(atlas.get_texture_info(tile.texture_id).is_some());
    let before = gpui::gpu_memory::missing_textures();
    atlas.remove(&key);
    assert!(atlas.get_texture_info(tile.texture_id).is_none());
    assert_eq!(gpui::gpu_memory::missing_textures() - before, 1);
    Ok(())
}
