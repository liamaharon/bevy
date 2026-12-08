use crate::core_2d::{AlphaMask2d, MainPassScissor, Opaque2d, Transparent2d};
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
/// whole colour and depth targets out and reads them back. Depth is used
/// only within this pass, so it is not kept.
pub fn main_transparent_pass_2d(
    world: &World,
    view: ViewQuery<(
        &ExtractedCamera,
        &ExtractedView,
        &ViewTarget,
        &ViewDepthTexture,
        Option<&MainPassScissor>,
    )>,
    transparent_phases: Res<ViewSortedRenderPhases<Transparent2d>>,
    opaque_phases: Res<ViewBinnedRenderPhases<Opaque2d>>,
    alpha_mask_phases: Res<ViewBinnedRenderPhases<AlphaMask2d>>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();
    let (camera, extracted_view, target, depth, scissor) = view.into_inner();

    let Some(transparent_phase) = transparent_phases.get(&extracted_view.retained_view_entity)
    else {
        return;
    };

    #[cfg(feature = "trace")]
    let _span = info_span!("main_transparent_pass_2d").entered();

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    // PROBE: the transparent phase in passes of at most PROBE_DRAWS draws, depth kept between them.
    const PROBE_DRAWS: usize = 12;
    let lens: Vec<usize> = transparent_phase
        .items
        .values()
        .map(|item| bevy_render::render_phase::PhaseItem::batch_range(item).len())
        .collect();
    let mut ranges = Vec::new();
    let (mut start, mut draws, mut index) = (0, 0, 0);
    while index < lens.len() {
        if lens[index] == 0 {
            index += 1;
            continue;
        }
        if draws == PROBE_DRAWS {
            ranges.push(start..index);
            start = index;
            draws = 0;
        }
        draws += 1;
        index = (index + lens[index]).min(lens.len());
    }
    ranges.push(start..lens.len());
    let last = ranges.len() - 1;

    for (pass, range) in ranges.into_iter().enumerate() {
        let color_attachments = [Some(target.get_color_attachment())];
        let store = if pass == last { StoreOp::Discard } else { StoreOp::Store };
        let depth_stencil_attachment = Some(depth.get_attachment(store));
        let label = if pass == 0 { "main_transparent_pass_2d" } else { "main_transparent_pass_2d_continued" };
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some(label),
            color_attachments: &color_attachments,
            depth_stencil_attachment,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pass_span = diagnostics.pass_span(&mut render_pass, label);

        if let Some(viewport) = camera.viewport.as_ref() {
            render_pass.set_camera_viewport(viewport);
        }
        if let Some((x, y, width, height)) = scissor
            .zip(camera.physical_target_size)
            .and_then(|(scissor, size)| scissor.clamped(size))
        {
            render_pass.set_scissor_rect(x, y, width, height);
        }

        if pass == 0 {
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
        }

        if !transparent_phase.items.is_empty()
            && let Err(err) = transparent_phase.render_range(&mut render_pass, world, view_entity, range)
        {
            error!("Error encountered while rendering the transparent 2D phase {err:?}");
        }

        pass_span.end(&mut render_pass);
    }

    // WebGL2 quirk: if ending with a render pass with a custom viewport, the viewport isn't
    // reset for the next render pass so add an empty render pass without a custom viewport
    #[cfg(all(feature = "webgl", target_arch = "wasm32", not(feature = "webgpu")))]
    if camera.viewport.is_some() || scissor.is_some() {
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
