use crate::core_2d::{AlphaMask2d, Opaque2d, Transparent2d};
use bevy_ecs::prelude::*;
use bevy_log::error;
#[cfg(feature = "trace")]
use bevy_log::info_span;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_phase::{ViewBinnedRenderPhases, ViewSortedRenderPhases},
    render_resource::{RenderPassDescriptor, StoreOp},
    renderer::{RenderContext, ViewQuery},
    view::{ExtractedView, ViewDepthTexture, ViewTarget},
};

/// The 2D main pass: the opaque, alpha-mask and transparent phases in one
/// render pass. Upstream draws opaque and alpha-mask in a pass of their own
/// and keeps depth after each; on tiled GPUs every pass boundary writes the
/// whole colour and depth targets out and reads them back.
///
/// Depth is stored, although nothing reads it after this pass. The 2D depth
/// format has no stencil aspect, which wgpu treats as stored, so discarding
/// depth alone is a "divergent" depth/stencil discard: wgpu then appends a
/// hidden render pass after this one that clears and stores depth again. That
/// pass costs a full depth write-out on tiled GPUs, and with it some Android
/// drivers (Adreno 610, the emulator's gfxstream) lost the device seconds
/// after launch (Sentry GAMMAFRONT-CLIENT-26/27/28).
pub fn main_transparent_pass_2d(
    world: &World,
    view: ViewQuery<(
        &ExtractedCamera,
        &ExtractedView,
        &ViewTarget,
        &ViewDepthTexture,
    )>,
    transparent_phases: Res<ViewSortedRenderPhases<Transparent2d>>,
    opaque_phases: Res<ViewBinnedRenderPhases<Opaque2d>>,
    alpha_mask_phases: Res<ViewBinnedRenderPhases<AlphaMask2d>>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();
    let (camera, extracted_view, target, depth) = view.into_inner();

    let Some(transparent_phase) = transparent_phases.get(&extracted_view.retained_view_entity)
    else {
        return;
    };

    #[cfg(feature = "trace")]
    let _span = info_span!("main_transparent_pass_2d").entered();

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let color_attachments = [Some(target.get_color_attachment())];
    let depth_stencil_attachment = Some(depth.get_attachment(StoreOp::Store));

    {
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("main_transparent_pass_2d"),
            color_attachments: &color_attachments,
            depth_stencil_attachment,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pass_span = diagnostics.pass_span(&mut render_pass, "main_transparent_pass_2d");

        if let Some(viewport) = camera.viewport.as_ref() {
            render_pass.set_camera_viewport(viewport);
        }

        if let Some(phase) = opaque_phases.get(&extracted_view.retained_view_entity)
            && !phase.is_empty()
            && let Err(err) = phase.render(&mut render_pass, world, view_entity)
        {
            error!("Error encountered while rendering the 2d opaque phase {err:?}");
        }
        if let Some(phase) = alpha_mask_phases.get(&extracted_view.retained_view_entity)
            && !phase.is_empty()
            && let Err(err) = phase.render(&mut render_pass, world, view_entity)
        {
            error!("Error encountered while rendering the 2d alpha mask phase {err:?}");
        }

        if !transparent_phase.items.is_empty() {
            #[cfg(feature = "trace")]
            let _transparent_span = info_span!("transparent_main_pass_2d").entered();
            if let Err(err) = transparent_phase.render(&mut render_pass, world, view_entity) {
                error!("Error encountered while rendering the transparent 2D phase {err:?}");
            }
        }

        pass_span.end(&mut render_pass);
    }

    // WebGL2 quirk: if ending with a render pass with a custom viewport, the viewport isn't
    // reset for the next render pass so add an empty render pass without a custom viewport
    #[cfg(all(feature = "webgl", target_arch = "wasm32", not(feature = "webgpu")))]
    if camera.viewport.is_some() {
        #[cfg(feature = "trace")]
        let _reset_viewport_pass_2d = info_span!("reset_viewport_pass_2d").entered();

        let _reset_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("reset_viewport_pass_2d"),
            color_attachments: &[Some(target.get_color_attachment())],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
}
