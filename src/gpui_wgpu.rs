// Modified by ibis inc. for ibisOffice (2026-10-14): exports `WgpuHeadlessRenderer`.
mod text_system;
#[cfg(feature = "renderer")]
mod wgpu_atlas;
#[cfg(feature = "renderer")]
mod wgpu_context;
#[cfg(feature = "renderer")]
mod wgpu_renderer;

pub use text_system::*;
#[cfg(feature = "renderer")]
pub use wgpu;
#[cfg(feature = "renderer")]
pub use wgpu_atlas::*;
#[cfg(feature = "renderer")]
pub use wgpu_context::*;
#[cfg(feature = "renderer")]
pub use wgpu_renderer::{GpuContext, WgpuRenderer, WgpuSurfaceConfig};
#[cfg(all(
    not(target_family = "wasm"),
    feature = "renderer",
    feature = "test-support"
))]
pub use wgpu_renderer::WgpuHeadlessRenderer;
