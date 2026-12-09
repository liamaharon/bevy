use core::ops::Range;

use super::{ImageNodeBindGroups, UiBatch, UiMeta, UiViewTarget};

use crate::UiCameraView;
use bevy_ecs::{
    entity::EntityHash,
    prelude::*,
    system::{lifetimeless::*, SystemParamItem},
};
use bevy_math::FloatOrd;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_phase::*,
    render_resource::{CachedRenderPipelineId, RenderPassDescriptor},
    renderer::{RenderAdapterInfo, RenderContext, ViewQuery},
    sync_world::MainEntity,
    view::*,
};
use indexmap::IndexMap;
use tracing::error;

pub fn ui_pass(
    world: &World,
    view: ViewQuery<&UiCameraView>,
    ui_view_query: Query<(&ExtractedView, &UiViewTarget)>,
    ui_view_target_query: Query<(&ViewTarget, &ExtractedCamera)>,
    transparent_render_phases: Res<ViewSortedRenderPhases<TransparentUi>>,
    adapter: Res<RenderAdapterInfo>,
    mut ctx: RenderContext,
) {
    let ui_camera_view = view.into_inner();
    let ui_view_entity = ui_camera_view.0;

    let Ok((extracted_view, ui_view_target)) = ui_view_query.get(ui_view_entity) else {
        return;
    };

    let Ok((target, camera)) = ui_view_target_query.get(ui_view_target.0) else {
        return;
    };

    let Some(transparent_phase) =
        transparent_render_phases.get(&extracted_view.retained_view_entity)
    else {
        return;
    };

    if transparent_phase.items.is_empty() {
        return;
    }

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    // Adreno's driver renders a pass binned once it holds more than about 60 draws, and a
    // binned UI pass loads and stores the whole target bin by bin: on an Adreno 610 the HUD's
    // ~70 draws cost 4.9 ms binned and 1.9 ms direct. There, the phase is drawn in passes of
    // at most `ADRENO_UI_DRAWS_PER_PASS` draws, each of which the driver renders direct.
    // Tilers that always bin (Mali, Apple) would pay a load and a store per extra pass, so
    // they keep one pass.
    let ranges = if adapter.vendor == QUALCOMM_VENDOR_ID {
        let batch_lens: Vec<usize> = transparent_phase
            .items
            .values()
            .map(|item| item.batch_range().len())
            .collect();
        draw_ranges(&batch_lens, ADRENO_UI_DRAWS_PER_PASS)
    } else {
        vec![0..transparent_phase.items.len()]
    };

    for (pass, range) in ranges.into_iter().enumerate() {
        // Diagnostics key spans by name and add each span as a measurement, so each pass
        // gets its own name: two passes of one name would read as their mean, not their sum.
        let label = UI_PASS_LABELS[pass.min(UI_PASS_LABELS.len() - 1)];
        let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(target.get_unsampled_color_attachment())],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let pass_span = diagnostics.pass_span(&mut render_pass, label);

        if let Some(viewport) = camera.viewport.as_ref() {
            render_pass.set_camera_viewport(viewport);
        }

        if let Err(err) =
            transparent_phase.render_range(&mut render_pass, world, ui_view_entity, range)
        {
            error!("Error encountered while rendering the ui phase {err:?}");
        }

        pass_span.end(&mut render_pass);
    }
}

/// The UI passes' labels, in order. The last stands for any beyond it, more than any UI
/// draws in at `ADRENO_UI_DRAWS_PER_PASS` a pass.
const UI_PASS_LABELS: [&str; 8] = [
    "ui",
    "ui_continued",
    "ui_continued_2",
    "ui_continued_3",
    "ui_continued_4",
    "ui_continued_5",
    "ui_continued_6",
    "ui_continued_7",
];

/// PCI vendor id of Qualcomm, whose Adreno GPUs pick binned or direct rendering per pass.
const QUALCOMM_VENDOR_ID: u32 = 0x5143;

/// The most draws in one UI pass on Adreno: under the ~60 at which its driver switches the
/// pass to binned rendering, with room for the draws a batch boundary moves.
const ADRENO_UI_DRAWS_PER_PASS: usize = 40;

/// Splits sorted items, given by their batch ranges' lengths, into consecutive index ranges
/// of at most `max_draws` draws each, counting draws as `SortedRenderPhase::render_range`
/// issues them: an item with an empty batch range draws nothing, and one with a batch range
/// draws once for the items it covers.
fn draw_ranges(batch_lens: &[usize], max_draws: usize) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let (mut start, mut draws, mut index) = (0, 0, 0);
    while index < batch_lens.len() {
        let batch = batch_lens[index];
        if batch == 0 {
            index += 1;
            continue;
        }
        if draws == max_draws {
            ranges.push(start..index);
            start = index;
            draws = 0;
        }
        draws += 1;
        index = (index + batch).min(batch_lens.len());
    }
    ranges.push(start..batch_lens.len());
    ranges
}

pub struct TransparentUi {
    pub sort_key: FloatOrd,
    pub entity: (Entity, MainEntity),
    pub pipeline: CachedRenderPipelineId,
    pub draw_function: DrawFunctionId,
    pub batch_range: Range<u32>,
    pub extra_index: PhaseItemExtraIndex,
    pub index: usize,
    pub indexed: bool,
}

impl PhaseItem for TransparentUi {
    #[inline]
    fn entity(&self) -> Entity {
        self.entity.0
    }

    fn main_entity(&self) -> MainEntity {
        self.entity.1
    }

    #[inline]
    fn draw_function(&self) -> DrawFunctionId {
        self.draw_function
    }

    #[inline]
    fn batch_range(&self) -> &Range<u32> {
        &self.batch_range
    }

    #[inline]
    fn batch_range_mut(&mut self) -> &mut Range<u32> {
        &mut self.batch_range
    }

    #[inline]
    fn extra_index(&self) -> PhaseItemExtraIndex {
        self.extra_index.clone()
    }

    #[inline]
    fn batch_range_and_extra_index_mut(&mut self) -> (&mut Range<u32>, &mut PhaseItemExtraIndex) {
        (&mut self.batch_range, &mut self.extra_index)
    }
}

impl SortedPhaseItem for TransparentUi {
    type SortKey = FloatOrd;

    #[inline]
    fn sort_key(&self) -> Self::SortKey {
        self.sort_key
    }

    #[inline]
    fn sort(items: &mut IndexMap<(Entity, MainEntity), TransparentUi, EntityHash>) {
        items.sort_by_key(|_, value| value.sort_key());
    }

    fn recalculate_sort_keys(
        _: &mut IndexMap<(Entity, MainEntity), Self, EntityHash>,
        _: &ExtractedView,
    ) {
        // Sort keys are precalculated for UI phase items.
    }

    #[inline]
    fn indexed(&self) -> bool {
        self.indexed
    }
}

impl CachedRenderPipelinePhaseItem for TransparentUi {
    #[inline]
    fn cached_pipeline(&self) -> CachedRenderPipelineId {
        self.pipeline
    }
}

pub type DrawUi = (
    SetItemPipeline,
    SetUiViewBindGroup<0>,
    SetUiTextureBindGroup<1>,
    DrawUiNode,
);

pub struct SetUiViewBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetUiViewBindGroup<I> {
    type Param = SRes<UiMeta>;
    type ViewQuery = Read<ViewUniformOffset>;
    type ItemQuery = ();

    fn render<'w>(
        _item: &P,
        view_uniform: &'w ViewUniformOffset,
        _entity: Option<()>,
        ui_meta: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(view_bind_group) = ui_meta.into_inner().view_bind_group.as_ref() else {
            return RenderCommandResult::Failure("view_bind_group not available");
        };
        pass.set_bind_group(I, view_bind_group, &[view_uniform.offset]);
        RenderCommandResult::Success
    }
}
pub struct SetUiTextureBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetUiTextureBindGroup<I> {
    type Param = SRes<ImageNodeBindGroups>;
    type ViewQuery = ();
    type ItemQuery = Read<UiBatch>;

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w UiBatch>,
        image_bind_groups: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let image_bind_groups = image_bind_groups.into_inner();
        let Some(batch) = batch else {
            return RenderCommandResult::Skip;
        };

        pass.set_bind_group(I, image_bind_groups.values.get(&batch.image).unwrap(), &[]);
        RenderCommandResult::Success
    }
}

pub struct DrawUiNode;
impl<P: PhaseItem> RenderCommand<P> for DrawUiNode {
    type Param = SRes<UiMeta>;
    type ViewQuery = ();
    type ItemQuery = Read<UiBatch>;

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w UiBatch>,
        ui_meta: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(batch) = batch else {
            return RenderCommandResult::Skip;
        };
        let ui_meta = ui_meta.into_inner();
        let Some(vertices) = ui_meta.vertices.buffer() else {
            return RenderCommandResult::Failure("missing vertices to draw ui");
        };
        let Some(indices) = ui_meta.indices.buffer() else {
            return RenderCommandResult::Failure("missing indices to draw ui");
        };

        // Store the vertices
        pass.set_vertex_buffer(0, vertices.slice(..));
        // Define how to "connect" the vertices
        pass.set_index_buffer(
            indices.slice(..),
            bevy_render::render_resource::IndexFormat::Uint32,
        );
        // Draw the vertices
        pass.draw_indexed(batch.range.clone(), 0, 0..1);
        RenderCommandResult::Success
    }
}

#[cfg(test)]
mod tests {
    use super::draw_ranges;

    #[test]
    fn passes_hold_at_most_the_draw_limit_and_never_split_a_batch() {
        // Draws at 0 (covering 0..3), 3, 5 (covering 5..7), 7; item 4 draws nothing.
        let lens = [3, 0, 0, 1, 0, 2, 0, 1];
        assert_eq!(draw_ranges(&lens, 2), vec![0..5, 5..8]);
        assert_eq!(draw_ranges(&lens, 3), vec![0..7, 7..8]);
        assert_eq!(draw_ranges(&lens, 4), vec![0..8]);
        assert_eq!(draw_ranges(&lens, 1), vec![0..3, 3..5, 5..7, 7..8]);
        assert_eq!(draw_ranges(&[], 40), vec![0..0]);
    }
}
