//! Box shadows rendering

use core::{hash::Hash, ops::Range};

use bevy_app::prelude::*;
use bevy_asset::*;
use bevy_camera::visibility::InheritedVisibility;
use bevy_color::{Alpha, ColorToComponents, LinearRgba};
use bevy_ecs::prelude::*;
use bevy_ecs::{
    prelude::Component,
    system::{
        lifetimeless::{Read, SRes},
        *,
    },
};
use bevy_math::{vec2, Affine2, FloatOrd, Rect, Vec2};
use bevy_mesh::VertexBufferLayout;
use bevy_render::sync_world::{MainEntity, TemporaryRenderEntity};
use bevy_platform::collections::HashMap;
use bevy_render::{
    render_phase::*,
    render_resource::{
        binding_types::{sampler, texture_2d, uniform_buffer},
        *,
    },
    renderer::{RenderDevice, RenderQueue},
    view::*,
    Extract, ExtractSchedule, Render, RenderSystems,
};
use bevy_render::{GpuResourceAppExt, RenderApp, RenderStartup};
use bevy_shader::{Shader, ShaderDefVal};
use bevy_ui::{
    BoxShadow, CalculatedClip, ComputedNode, ComputedStackIndex, ComputedUiRenderTargetInfo,
    ComputedUiTargetCamera, ResolvedBorderRadius, UiGlobalTransform, Val,
};
use bevy_utils::default;
use bytemuck::{Pod, Zeroable};

use crate::{BoxShadowSamples, RenderUiSystems, TransparentUi, UiCameraMap};

use super::{stack_z_offsets, UiCameraView, QUAD_INDICES, QUAD_VERTEX_POSITIONS};

/// A plugin that enables the rendering of box shadows.
pub struct BoxShadowPlugin;

impl Plugin for BoxShadowPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "box_shadow.wgsl");
        embedded_asset!(app, "box_shadow_baked.wgsl");

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_render_command::<TransparentUi, DrawBoxShadows>()
                .add_render_command::<TransparentUi, DrawBakedBoxShadows>()
                .init_resource::<ExtractedBoxShadows>()
                .init_resource::<BakedBoxShadows>()
                .init_gpu_resource::<BoxShadowMeta>()
                .init_gpu_resource::<SpecializedRenderPipelines<BoxShadowPipeline>>()
                .add_systems(RenderStartup, init_box_shadow_pipeline)
                .add_systems(
                    ExtractSchedule,
                    extract_shadows.in_set(RenderUiSystems::ExtractBoxShadows),
                )
                .add_systems(
                    Render,
                    (
                        bake_shadows.in_set(RenderSystems::PrepareAssets),
                        queue_shadows.in_set(RenderSystems::Queue),
                        prepare_shadows.in_set(RenderSystems::PrepareBindGroups),
                    ),
                );
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BoxShadowVertex {
    position: [f32; 3],
    uvs: [f32; 2],
    vertex_color: [f32; 4],
    size: [f32; 2],
    radius: [f32; 4],
    blur: f32,
    bounds: [f32; 2],
}

#[derive(Component)]
pub struct UiShadowsBatch {
    pub range: Range<u32>,
    pub camera: Entity,
}

/// Contains the vertices and bind groups to be sent to the GPU
#[derive(Resource)]
pub struct BoxShadowMeta {
    vertices: RawBufferVec<BoxShadowVertex>,
    indices: RawBufferVec<u32>,
    view_bind_group: Option<BindGroup>,
}

impl Default for BoxShadowMeta {
    fn default() -> Self {
        Self {
            vertices: RawBufferVec::new(BufferUsages::VERTEX),
            indices: RawBufferVec::new(BufferUsages::INDEX),
            view_bind_group: None,
        }
    }
}

#[derive(Resource)]
pub struct BoxShadowPipeline {
    pub view_layout: BindGroupLayoutDescriptor,
    pub shader: Handle<Shader>,
    /// A baked shadow's coverage texture and its sampler.
    pub baked_layout: BindGroupLayoutDescriptor,
    pub baked_shader: Handle<Shader>,
}

pub fn init_box_shadow_pipeline(mut commands: Commands, asset_server: Res<AssetServer>) {
    let view_layout = BindGroupLayoutDescriptor::new(
        "box_shadow_view_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::VERTEX_FRAGMENT,
            uniform_buffer::<ViewUniform>(true),
        ),
    );

    let baked_layout = BindGroupLayoutDescriptor::new(
        "box_shadow_baked_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );

    commands.insert_resource(BoxShadowPipeline {
        view_layout,
        shader: load_embedded_asset!(asset_server.as_ref(), "box_shadow.wgsl"),
        baked_layout,
        baked_shader: load_embedded_asset!(asset_server.as_ref(), "box_shadow_baked.wgsl"),
    });
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub struct BoxShadowPipelineKey {
    pub target_format: TextureFormat,
    /// Number of samples, a higher value results in better quality shadows.
    pub samples: u32,
    /// Draw from a baked coverage texture instead of integrating per pixel.
    pub baked: bool,
}

impl SpecializedRenderPipeline for BoxShadowPipeline {
    type Key = BoxShadowPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let vertex_layout = VertexBufferLayout::from_vertex_formats(
            VertexStepMode::Vertex,
            vec![
                // position
                VertexFormat::Float32x3,
                // uv
                VertexFormat::Float32x2,
                // color
                VertexFormat::Float32x4,
                // target rect size
                VertexFormat::Float32x2,
                // corner radius values (top left, top right, bottom right, bottom left)
                VertexFormat::Float32x4,
                // blur radius
                VertexFormat::Float32,
                // outer size
                VertexFormat::Float32x2,
            ],
        );
        let shader_defs = vec![ShaderDefVal::UInt(
            "SHADOW_SAMPLES".to_string(),
            key.samples,
        )];

        let (shader, layout) = if key.baked {
            (
                self.baked_shader.clone(),
                vec![self.view_layout.clone(), self.baked_layout.clone()],
            )
        } else {
            (self.shader.clone(), vec![self.view_layout.clone()])
        };
        RenderPipelineDescriptor {
            vertex: VertexState {
                shader: shader.clone(),
                shader_defs: shader_defs.clone(),
                buffers: vec![vertex_layout],
                ..default()
            },
            fragment: Some(FragmentState {
                shader,
                shader_defs,
                targets: vec![Some(ColorTargetState {
                    format: key.target_format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            layout,
            label: Some(
                if key.baked {
                    "box_shadow_baked_pipeline"
                } else {
                    "box_shadow_pipeline"
                }
                .into(),
            ),
            ..default()
        }
    }
}

/// Description of a shadow to be sorted and queued for rendering
pub struct ExtractedBoxShadow {
    pub stack_index: u32,
    pub transform: Affine2,
    pub bounds: Vec2,
    pub clip: Option<Rect>,
    pub extracted_camera_entity: Entity,
    pub color: LinearRgba,
    pub radius: ResolvedBorderRadius,
    pub blur_radius: f32,
    pub size: Vec2,
    pub main_entity: MainEntity,
    pub render_entity: Entity,
    /// Set while queueing when this shadow draws from its baked coverage.
    pub baked: Option<BindGroup>,
}

/// List of extracted shadows to be sorted and queued for rendering
#[derive(Resource, Default)]
pub struct ExtractedBoxShadows {
    pub box_shadows: Vec<ExtractedBoxShadow>,
}

pub fn extract_shadows(
    mut commands: Commands,
    mut extracted_box_shadows: ResMut<ExtractedBoxShadows>,
    box_shadow_query: Extract<
        Query<(
            Entity,
            &ComputedNode,
            &ComputedStackIndex,
            &UiGlobalTransform,
            &InheritedVisibility,
            &BoxShadow,
            Option<&CalculatedClip>,
            &ComputedUiTargetCamera,
            &ComputedUiRenderTargetInfo,
        )>,
    >,
    camera_map: Extract<UiCameraMap>,
) {
    let mut mapping = camera_map.get_mapper();

    for (entity, uinode, stack_index, transform, visibility, box_shadow, clip, camera, target) in
        &box_shadow_query
    {
        // Skip if no visible shadows
        if !visibility.get() || box_shadow.is_empty() || uinode.is_empty() {
            continue;
        }

        let Some(extracted_camera_entity) = mapping.map(camera) else {
            continue;
        };

        let ui_physical_viewport_size = target.physical_size().as_vec2();
        let scale_factor = target.scale_factor();

        for drop_shadow in box_shadow.iter() {
            if drop_shadow.color.is_fully_transparent() {
                continue;
            }

            let resolve_val = |val, base, scale_factor| match val {
                Val::Auto => 0.,
                Val::Px(px) => px * scale_factor,
                Val::Percent(percent) => percent / 100. * base,
                Val::Vw(percent) => percent / 100. * ui_physical_viewport_size.x,
                Val::Vh(percent) => percent / 100. * ui_physical_viewport_size.y,
                Val::VMin(percent) => percent / 100. * ui_physical_viewport_size.min_element(),
                Val::VMax(percent) => percent / 100. * ui_physical_viewport_size.max_element(),
            };

            let spread_x = resolve_val(drop_shadow.spread_radius, uinode.size().x, scale_factor);
            let spread_ratio = (spread_x + uinode.size().x) / uinode.size().x;

            let spread = vec2(spread_x, uinode.size().y * spread_ratio - uinode.size().y);

            let blur_radius = resolve_val(drop_shadow.blur_radius, uinode.size().x, scale_factor);
            let offset = vec2(
                resolve_val(drop_shadow.x_offset, uinode.size().x, scale_factor),
                resolve_val(drop_shadow.y_offset, uinode.size().y, scale_factor),
            );

            let shadow_size = uinode.size() + spread;
            if shadow_size.cmple(Vec2::ZERO).any() {
                continue;
            }

            let radius = ResolvedBorderRadius {
                top_left: uinode.border_radius.top_left * spread_ratio,
                top_right: uinode.border_radius.top_right * spread_ratio,
                bottom_left: uinode.border_radius.bottom_left * spread_ratio,
                bottom_right: uinode.border_radius.bottom_right * spread_ratio,
            };

            extracted_box_shadows.box_shadows.push(ExtractedBoxShadow {
                render_entity: commands.spawn(TemporaryRenderEntity).id(),
                stack_index: stack_index.0,
                transform: Affine2::from(transform) * Affine2::from_translation(offset),
                color: drop_shadow.color.into(),
                bounds: shadow_size + 6. * blur_radius,
                clip: clip.map(|clip| clip.clip),
                extracted_camera_entity,
                radius,
                blur_radius,
                size: shadow_size,
                main_entity: entity.into(),
                baked: None,
            });
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "it's a system that needs a lot of them"
)]
pub fn queue_shadows(
    mut extracted_box_shadows: ResMut<ExtractedBoxShadows>,
    baked_shadows: Res<BakedBoxShadows>,
    box_shadow_pipeline: Res<BoxShadowPipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<BoxShadowPipeline>>,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    mut render_views: Query<(&UiCameraView, Option<&BoxShadowSamples>), With<ExtractedView>>,
    camera_views: Query<&ExtractedView>,
    pipeline_cache: Res<PipelineCache>,
    draw_functions: Res<DrawFunctions<TransparentUi>>,
) {
    let draw_function = draw_functions.read().id::<DrawBoxShadows>();
    let baked_draw_function = draw_functions.read().id::<DrawBakedBoxShadows>();
    for (index, extracted_shadow) in extracted_box_shadows.box_shadows.iter_mut().enumerate() {
        let entity = extracted_shadow.render_entity;
        let Ok((default_camera_view, shadow_samples)) =
            render_views.get_mut(extracted_shadow.extracted_camera_entity)
        else {
            continue;
        };

        let Ok(view) = camera_views.get(default_camera_view.0) else {
            continue;
        };

        let Some(transparent_phase) = transparent_render_phases.get_mut(&view.retained_view_entity)
        else {
            continue;
        };

        let samples = shadow_samples.copied().unwrap_or_default().0;
        extracted_shadow.baked = baked_shadows.bind_group(&BakeKey::new(extracted_shadow, samples));
        let baked = extracted_shadow.baked.is_some();
        let pipeline = pipelines.specialize(
            &pipeline_cache,
            &box_shadow_pipeline,
            BoxShadowPipelineKey {
                target_format: view.target_format,
                samples,
                baked,
            },
        );

        transparent_phase.add_transient(TransparentUi {
            draw_function: if baked {
                baked_draw_function
            } else {
                draw_function
            },
            pipeline,
            entity: (entity, extracted_shadow.main_entity),
            sort_key: FloatOrd(extracted_shadow.stack_index as f32 + stack_z_offsets::BOX_SHADOW),

            batch_range: 0..0,
            extra_index: PhaseItemExtraIndex::None,
            index,
            indexed: true,
        });
    }
}

pub fn prepare_shadows(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    mut ui_meta: ResMut<BoxShadowMeta>,
    mut extracted_shadows: ResMut<ExtractedBoxShadows>,
    view_uniforms: Res<ViewUniforms>,
    box_shadow_pipeline: Res<BoxShadowPipeline>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    mut previous_len: Local<usize>,
) {
    if let Some(view_binding) = view_uniforms.uniforms.binding() {
        let mut batches: Vec<(Entity, UiShadowsBatch)> = Vec::with_capacity(*previous_len);
        let mut baked_binds: Vec<(Entity, BakedShadowBindGroup)> = Vec::new();

        ui_meta.vertices.clear();
        ui_meta.indices.clear();
        ui_meta.view_bind_group = Some(render_device.create_bind_group(
            "box_shadow_view_bind_group",
            &pipeline_cache.get_bind_group_layout(&box_shadow_pipeline.view_layout),
            &BindGroupEntries::single(view_binding),
        ));

        // Buffer indexes
        let mut vertices_index = 0;
        let mut indices_index = 0;

        for ui_phase in phases.values_mut() {
            for item_index in 0..ui_phase.items.len() {
                let item = &mut ui_phase.items[item_index];
                let Some(box_shadow) = extracted_shadows
                    .box_shadows
                    .get(item.index)
                    .filter(|n| item.entity() == n.render_entity)
                else {
                    continue;
                };
                let rect_size = box_shadow.bounds;

                // Specify the corners of the node
                let positions = QUAD_VERTEX_POSITIONS.map(|pos| {
                    box_shadow
                        .transform
                        .transform_point2(pos * rect_size)
                        .extend(0.)
                });

                // Calculate the effect of clipping
                // Note: this won't work with rotation/scaling, but that's much more complex (may need more that 2 quads)
                let positions_diff = if let Some(clip) = box_shadow.clip {
                    [
                        Vec2::new(
                            f32::max(clip.min.x - positions[0].x, 0.),
                            f32::max(clip.min.y - positions[0].y, 0.),
                        ),
                        Vec2::new(
                            f32::min(clip.max.x - positions[1].x, 0.),
                            f32::max(clip.min.y - positions[1].y, 0.),
                        ),
                        Vec2::new(
                            f32::min(clip.max.x - positions[2].x, 0.),
                            f32::min(clip.max.y - positions[2].y, 0.),
                        ),
                        Vec2::new(
                            f32::max(clip.min.x - positions[3].x, 0.),
                            f32::min(clip.max.y - positions[3].y, 0.),
                        ),
                    ]
                } else {
                    [Vec2::ZERO; 4]
                };

                let positions_clipped = [
                    positions[0] + positions_diff[0].extend(0.),
                    positions[1] + positions_diff[1].extend(0.),
                    positions[2] + positions_diff[2].extend(0.),
                    positions[3] + positions_diff[3].extend(0.),
                ];

                let transformed_rect_size = box_shadow.transform.transform_vector2(rect_size).abs();

                // Don't try to cull nodes that have a rotation
                // In a rotation around the Z-axis, this value is 0.0 for an angle of 0.0 or π
                // In those two cases, the culling check can proceed normally as corners will be on
                // horizontal / vertical lines
                // For all other angles, bypass the culling check
                // This does not properly handles all rotations on all axis
                if box_shadow.transform.x_axis[1] == 0.0 {
                    // Cull nodes that are completely clipped
                    if positions_diff[0].x - positions_diff[1].x >= transformed_rect_size.x
                        || positions_diff[1].y - positions_diff[2].y >= transformed_rect_size.y
                    {
                        continue;
                    }
                }

                let uvs = [
                    Vec2::new(positions_diff[0].x, positions_diff[0].y),
                    Vec2::new(
                        box_shadow.bounds.x + positions_diff[1].x,
                        positions_diff[1].y,
                    ),
                    Vec2::new(
                        box_shadow.bounds.x + positions_diff[2].x,
                        box_shadow.bounds.y + positions_diff[2].y,
                    ),
                    Vec2::new(
                        positions_diff[3].x,
                        box_shadow.bounds.y + positions_diff[3].y,
                    ),
                ]
                .map(|pos| pos / box_shadow.bounds);

                for i in 0..4 {
                    ui_meta.vertices.push(BoxShadowVertex {
                        position: positions_clipped[i].into(),
                        uvs: uvs[i].into(),
                        vertex_color: box_shadow.color.to_f32_array(),
                        size: box_shadow.size.into(),
                        radius: box_shadow.radius.into(),
                        blur: box_shadow.blur_radius,
                        bounds: rect_size.into(),
                    });
                }

                for &i in &QUAD_INDICES {
                    ui_meta.indices.push(indices_index + i as u32);
                }

                if let Some(bind_group) = box_shadow.baked.clone() {
                    baked_binds.push((item.entity(), BakedShadowBindGroup(bind_group)));
                }
                batches.push((
                    item.entity(),
                    UiShadowsBatch {
                        range: vertices_index..vertices_index + 6,
                        camera: box_shadow.extracted_camera_entity,
                    },
                ));

                vertices_index += 6;
                indices_index += 4;

                // shadows are sent to the gpu non-batched
                *ui_phase.items[item_index].batch_range_mut() =
                    item_index as u32..item_index as u32 + 1;
            }
        }
        ui_meta.vertices.write_buffer(&render_device, &render_queue);
        ui_meta.indices.write_buffer(&render_device, &render_queue);
        *previous_len = batches.len();
        commands.try_insert_batch(batches);
        commands.try_insert_batch(baked_binds);
    }
    extracted_shadows.box_shadows.clear();
}

pub type DrawBoxShadows = (SetItemPipeline, SetBoxShadowViewBindGroup<0>, DrawBoxShadow);

pub struct SetBoxShadowViewBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetBoxShadowViewBindGroup<I> {
    type Param = SRes<BoxShadowMeta>;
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

pub struct DrawBoxShadow;
impl<P: PhaseItem> RenderCommand<P> for DrawBoxShadow {
    type Param = SRes<BoxShadowMeta>;
    type ViewQuery = ();
    type ItemQuery = Read<UiShadowsBatch>;

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w UiShadowsBatch>,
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
        pass.set_index_buffer(indices.slice(..), IndexFormat::Uint32);
        // Draw the vertices
        pass.draw_indexed(batch.range.clone(), 0, 0..1);
        RenderCommandResult::Success
    }
}

// A box shadow's coverage depends only on its node's size, corner radii, blur
// and `BoxShadowSamples`, never on its colour or position. A shape that stays
// the same for a few frames is baked once, off the render thread, with the
// same maths as `box_shadow.wgsl`, into a texture with one texel per physical
// pixel of its quad; drawing it is then one texture lookup. Shapes that keep
// changing (an animated blur or size) keep the per-pixel shader.

/// Frames a shape must be seen in a row before it is baked.
const BAKE_AFTER_FRAMES: u32 = 3;
/// Frames an unused bake is kept.
const EVICT_AFTER_FRAMES: u64 = 600;
/// The most texture memory bakes may hold; a shape that doesn't fit keeps the
/// per-pixel shader.
const MAX_BAKED_BYTES: u64 = 4 << 20;

/// What a shadow's coverage depends on, bit for bit.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct BakeKey {
    size: [u32; 2],
    radius: [u32; 4],
    blur: u32,
    bounds: [u32; 2],
    samples: u32,
}

impl BakeKey {
    fn new(shadow: &ExtractedBoxShadow, samples: u32) -> Self {
        let radius: [f32; 4] = shadow.radius.into();
        Self {
            size: shadow.size.to_array().map(f32::to_bits),
            radius: radius.map(f32::to_bits),
            blur: shadow.blur_radius.to_bits(),
            bounds: shadow.bounds.to_array().map(f32::to_bits),
            samples,
        }
    }
}

struct BakedCoverage {
    width: u32,
    height: u32,
    texels: Vec<u16>,
}

#[derive(Default)]
struct BakedEntry {
    seen: u32,
    last_frame: u64,
    task: Option<bevy_tasks::Task<BakedCoverage>>,
    /// Holds the baked texture alive through its view.
    bind_group: Option<BindGroup>,
    bytes: u64,
}

/// Baked shadow coverage by shape, in the render world.
#[derive(Resource, Default)]
pub struct BakedBoxShadows {
    entries: HashMap<BakeKey, BakedEntry>,
    frame: u64,
    sampler: Option<Sampler>,
}

impl BakedBoxShadows {
    fn bind_group(&self, key: &BakeKey) -> Option<BindGroup> {
        self.entries.get(key)?.bind_group.clone()
    }

    fn bytes(&self) -> u64 {
        self.entries.values().map(|entry| entry.bytes).sum()
    }
}

/// The bind group of a shadow drawn from its baked coverage.
#[derive(Component)]
pub struct BakedShadowBindGroup(BindGroup);

/// Starts a bake for each shape seen [`BAKE_AFTER_FRAMES`] frames in a row,
/// uploads finished bakes, and drops the ones unused for
/// [`EVICT_AFTER_FRAMES`].
pub fn bake_shadows(
    mut baked: ResMut<BakedBoxShadows>,
    extracted: Res<ExtractedBoxShadows>,
    samples: Query<Option<&BoxShadowSamples>, (With<UiCameraView>, With<ExtractedView>)>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    box_shadow_pipeline: Res<BoxShadowPipeline>,
) {
    let baked = &mut *baked;
    baked.frame += 1;
    let frame = baked.frame;
    let mut bytes = baked.bytes();
    for shadow in &extracted.box_shadows {
        let samples = samples
            .get(shadow.extracted_camera_entity)
            .ok()
            .flatten()
            .copied()
            .unwrap_or_default()
            .0;
        let entry = baked
            .entries
            .entry(BakeKey::new(shadow, samples))
            .or_default();
        if entry.last_frame != frame {
            entry.seen = if entry.last_frame + 1 == frame {
                entry.seen + 1
            } else {
                1
            };
            entry.last_frame = frame;
        }
        let (width, height) = bake_extent(shadow.bounds);
        let bake_bytes = u64::from(width) * u64::from(height) * 2;
        if entry.bytes > 0 || entry.seen < BAKE_AFTER_FRAMES || bytes + bake_bytes > MAX_BAKED_BYTES {
            continue;
        }
        // Reserved now, so bakes still running count against the cap.
        entry.bytes = bake_bytes;
        bytes += bake_bytes;
        let (size, radius, blur, bounds) = (
            shadow.size,
            shadow.radius.into(),
            shadow.blur_radius,
            shadow.bounds,
        );
        entry.task = Some(
            bevy_tasks::AsyncComputeTaskPool::get()
                .spawn(async move { bake_coverage(size, radius, blur, bounds, samples) }),
        );
    }

    for entry in baked.entries.values_mut() {
        let Some(task) = entry.task.take_if(|task| task.is_finished()) else {
            continue;
        };
        let coverage = bevy_tasks::block_on(task);
        let texture = render_device.create_texture_with_data(
            &render_queue,
            &TextureDescriptor {
                label: Some("box_shadow_baked_texture"),
                size: Extent3d {
                    width: coverage.width,
                    height: coverage.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::R16Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&coverage.texels),
        );
        let view = texture.create_view(&TextureViewDescriptor::default());
        let sampler = baked.sampler.get_or_insert_with(|| {
            render_device.create_sampler(&SamplerDescriptor {
                label: Some("box_shadow_baked_sampler"),
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                ..default()
            })
        });
        entry.bind_group = Some(render_device.create_bind_group(
            "box_shadow_baked_bind_group",
            &pipeline_cache.get_bind_group_layout(&box_shadow_pipeline.baked_layout),
            &BindGroupEntries::sequential((&view, &*sampler)),
        ));
    }

    baked
        .entries
        .retain(|_, entry| entry.last_frame + EVICT_AFTER_FRAMES >= frame);
}

/// The baked texture's size: one texel per physical pixel of the quad.
fn bake_extent(bounds: Vec2) -> (u32, u32) {
    (
        (bounds.x.ceil() as u32).max(1),
        (bounds.y.ceil() as u32).max(1),
    )
}

/// The shadow's coverage at each texel centre of a [`bake_extent`] grid laid
/// over its quad, computed as `box_shadow.wgsl` computes it per pixel.
fn bake_coverage(
    size: Vec2,
    radius: [f32; 4],
    blur: f32,
    bounds: Vec2,
    samples: u32,
) -> BakedCoverage {
    let (width, height) = bake_extent(bounds);
    let mut texels = vec![0u16; (width * height) as usize];
    let blur = blur.max(0.01);
    let half_size = 0.5 * size;
    // With equal corners the coverage is symmetric in x and y: bake a quadrant.
    let symmetric = radius.iter().all(|r| *r == radius[0]);
    let (columns, rows) = if symmetric {
        (width.div_ceil(2), height.div_ceil(2))
    } else {
        (width, height)
    };
    for j in 0..rows {
        let v = (j as f32 + 0.5) / height as f32;
        for i in 0..columns {
            let u = (i as f32 + 0.5) / width as f32;
            let point = (vec2(u, v) - 0.5) * bounds;
            let texel =
                half::f16::from_f32(rounded_box_shadow(half_size, point, blur, radius, samples))
                    .to_bits();
            texels[(j * width + i) as usize] = texel;
            if symmetric {
                let (mirror_i, mirror_j) = (width - 1 - i, height - 1 - j);
                texels[(j * width + mirror_i) as usize] = texel;
                texels[(mirror_j * width + i) as usize] = texel;
                texels[(mirror_j * width + mirror_i) as usize] = texel;
            }
        }
    }
    BakedCoverage {
        width,
        height,
        texels,
    }
}

/// WGSL's `sign`: 0 at 0.
fn wgsl_sign(v: f32) -> f32 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// `erf` in `box_shadow.wgsl`.
fn erf(v: f32) -> f32 {
    let s = wgsl_sign(v);
    let a = v.abs();
    let mut result = 1.0 + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
    result *= result;
    s - s / (result * result)
}

/// `gaussian` in `box_shadow.wgsl`.
fn gaussian(x: f32, sigma: f32) -> f32 {
    (-(x * x) / (2. * sigma * sigma)).exp() / ((2. * core::f32::consts::PI).sqrt() * sigma)
}

/// `selectCorner` in `box_shadow.wgsl`: top left, top right, bottom right,
/// bottom left.
fn select_corner(p: Vec2, corners: [f32; 4]) -> f32 {
    match (p.x >= 0.0, p.y >= 0.0) {
        (false, false) => corners[0],
        (true, false) => corners[1],
        (true, true) => corners[2],
        (false, true) => corners[3],
    }
}

/// `horizontalRoundedBoxShadow` in `box_shadow.wgsl`.
fn horizontal_rounded_box_shadow(x: f32, y: f32, blur: f32, corner: f32, half_size: Vec2) -> f32 {
    let d = (half_size.y - corner - y.abs()).min(0.);
    let c = half_size.x - corner + (corner * corner - d * d).max(0.).sqrt();
    let k = 0.5f32.sqrt() / blur;
    let low = 0.5 + 0.5 * erf((x - c) * k);
    let high = 0.5 + 0.5 * erf((x + c) * k);
    high - low
}

/// `roundedBoxShadow` in `box_shadow.wgsl`, for a box centred on the origin.
fn rounded_box_shadow(half_size: Vec2, p: Vec2, blur: f32, corners: [f32; 4], samples: u32) -> f32 {
    let low = p.y - half_size.y;
    let high = p.y + half_size.y;
    let start = (-3. * blur).max(low).min(high);
    let end = (3. * blur).max(low).min(high);
    let step = (end - start) / samples as f32;
    let mut y = start + step * 0.5;
    let mut value = 0.0;
    for _ in 0..samples {
        let corner = select_corner(p, corners);
        value += horizontal_rounded_box_shadow(p.x, p.y - y, blur, corner, half_size)
            * gaussian(y, blur)
            * step;
        y += step;
    }
    value
}

pub type DrawBakedBoxShadows = (
    SetItemPipeline,
    SetBoxShadowViewBindGroup<0>,
    SetBakedShadowBindGroup<1>,
    DrawBoxShadow,
);

pub struct SetBakedShadowBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetBakedShadowBindGroup<I> {
    type Param = ();
    type ViewQuery = ();
    type ItemQuery = Read<BakedShadowBindGroup>;

    fn render<'w>(
        _item: &P,
        _view: (),
        bind_group: Option<&'w BakedShadowBindGroup>,
        _param: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(bind_group) = bind_group else {
            return RenderCommandResult::Skip;
        };
        pass.set_bind_group(I, &bind_group.0, &[]);
        RenderCommandResult::Success
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_to_f32(h: u16) -> f32 {
        half::f16::from_bits(h).to_f32()
    }

    /// The HUD pill shadow at 2x: a 316x56 node, corners 6, blur 20.
    fn pill() -> (Vec2, [f32; 4], f32, Vec2) {
        let size = vec2(316., 56.);
        (size, [6.; 4], 20., size + 6. * 20.)
    }

    #[test]
    fn bake_matches_the_shader_maths_at_each_texel() {
        let (size, radius, blur, bounds) = pill();
        let baked = bake_coverage(size, radius, blur, bounds, 4);
        assert_eq!((baked.width, baked.height), (436, 176));
        for (i, j) in [(0, 0), (60, 88), (218, 88), (218, 30), (435, 175), (100, 20)] {
            let point = (vec2(
                (i as f32 + 0.5) / baked.width as f32,
                (j as f32 + 0.5) / baked.height as f32,
            ) - 0.5)
                * bounds;
            let expected = rounded_box_shadow(0.5 * size, point, blur, radius, 4);
            let texel = f16_to_f32(baked.texels[(j * baked.width + i) as usize]);
            assert!((texel - expected).abs() <= 1e-3, "({i}, {j}): {texel} vs {expected}");
        }
    }

    #[test]
    fn quadrant_bake_matches_a_full_bake() {
        let (size, radius, blur, bounds) = pill();
        let quadrant = bake_coverage(size, radius, blur, bounds, 4);
        // Unequal corners take the full path; a radius differing in the last
        // bit leaves the coverage the same to half precision.
        let nudged = f32::from_bits(radius[3].to_bits() + 1);
        let full = bake_coverage(size, [6., 6., 6., nudged], blur, bounds, 4);
        let differing = quadrant
            .texels
            .iter()
            .zip(&full.texels)
            .filter(|(a, b)| f16_to_f32(**a) - f16_to_f32(**b) > 1e-3)
            .count();
        assert_eq!(differing, 0);
    }

    #[test]
    fn coverage_is_full_inside_and_empty_far_outside() {
        let half_size = vec2(200., 100.);
        let inside = rounded_box_shadow(half_size, Vec2::ZERO, 10., [6.; 4], 4);
        let outside = rounded_box_shadow(half_size, vec2(260., 0.), 10., [6.; 4], 4);
        assert!(inside > 0.99, "{inside}");
        assert!(outside < 1e-3, "{outside}");
    }
}
