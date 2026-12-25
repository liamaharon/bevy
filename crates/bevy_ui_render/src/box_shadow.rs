//! Box shadows rendering

use core::{hash::Hash, ops::Range};

use bevy_app::prelude::*;
use bevy_asset::*;
use bevy_camera::visibility::InheritedVisibility;
use bevy_color::{Alpha, ColorToComponents, LinearRgba};
use bevy_ecs::entity::EntityIndexMap;
use bevy_ecs::prelude::*;
use bevy_ecs::{
    prelude::Component,
    system::{
        lifetimeless::{Read, SRes},
        *,
    },
};
use bevy_math::{vec2, Affine2, FloatOrd, Mat2, Vec2};
use bevy_mesh::VertexBufferLayout;
use bevy_platform::collections::HashMap;
use bevy_render::sync_world::{MainEntity, MainEntityHashMap, MainEntityHashSet};
use bevy_render::{
    render_phase::*,
    render_resource::{
        binding_types::{sampler, texture_2d, uniform_buffer},
        *,
    },
    renderer::{RenderAdapter, RenderDevice, RenderQueue},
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

use crate::{
    clipping::clip_polygon, BoxShadowSamples, RenderUiSystems, TransparentUi, UiCameraMap,
};

use super::{stack_z_offsets, UiCameraView, QUAD_VERTEX_POSITIONS};

/// A plugin that enables the rendering of box shadows.
pub struct BoxShadowPlugin;

impl Plugin for BoxShadowPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "box_shadow.wesl");
        embedded_asset!(app, "box_shadow_baked.wesl");

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_render_command::<TransparentUi, DrawBoxShadows>()
                .init_resource::<ExtractedBoxShadows>()
                .init_gpu_resource::<BoxShadowMeta>()
                .init_gpu_resource::<BakedBoxShadows>()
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
    radius: [[f32; 4]; 2],
    blur: f32,
    bounds: [f32; 2],
}

#[derive(Component)]
pub struct UiShadowsBatch {
    pub range: Range<u32>,
    pub camera: Entity,
    /// The bake this shadow is drawn from, if any.
    pub baked: Option<BakeKey>,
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
    pub baked_sampler: Sampler,
    /// Whether this device can render coverage into, and filter, [`BAKE_FORMAT`].
    pub can_bake: bool,
}

pub fn init_box_shadow_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    render_device: Res<RenderDevice>,
    render_adapter: Res<RenderAdapter>,
) {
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
    let features = render_adapter.get_texture_format_features(BAKE_FORMAT);

    commands.insert_resource(BoxShadowPipeline {
        view_layout,
        shader: load_embedded_asset!(asset_server.as_ref(), "box_shadow.wesl"),
        baked_layout,
        baked_shader: load_embedded_asset!(asset_server.as_ref(), "box_shadow_baked.wesl"),
        baked_sampler: render_device.create_sampler(&SamplerDescriptor {
            label: Some("box_shadow_baked_sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..default()
        }),
        can_bake: features
            .allowed_usages
            .contains(TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING)
            && features
                .flags
                .contains(TextureFormatFeatureFlags::FILTERABLE),
    });
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub struct BoxShadowPipelineKey {
    pub target_format: TextureFormat,
    /// Number of samples, a higher value results in better quality shadows.
    pub samples: u32,
    pub mode: BoxShadowMode,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
pub enum BoxShadowMode {
    /// Integrate the blur in every pixel of the shadow's quad.
    Integrate,
    /// Render the shadow's coverage into its bake texture.
    Bake,
    /// Draw the shadow from its bake texture.
    Baked,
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
                // corner radius x values (top left, top right, bottom right, bottom left)
                VertexFormat::Float32x4,
                // corner radius y values (top left, top right, bottom right, bottom left)
                VertexFormat::Float32x4,
                // blur radius
                VertexFormat::Float32,
                // outer size
                VertexFormat::Float32x2,
            ],
        );
        let mut shader_defs = vec![ShaderDefVal::UInt("SHADOW_SAMPLES".into(), key.samples)];
        let (shader, layout, blend, label) = match key.mode {
            BoxShadowMode::Integrate => (
                self.shader.clone(),
                vec![self.view_layout.clone()],
                Some(BlendState::ALPHA_BLENDING),
                "box_shadow_pipeline",
            ),
            BoxShadowMode::Bake => {
                shader_defs.push("SHADOW_BAKE".into());
                (
                    self.shader.clone(),
                    vec![],
                    None,
                    "box_shadow_bake_pipeline",
                )
            }
            BoxShadowMode::Baked => (
                self.baked_shader.clone(),
                vec![self.view_layout.clone(), self.baked_layout.clone()],
                Some(BlendState::ALPHA_BLENDING),
                "box_shadow_baked_pipeline",
            ),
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
                    blend,
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            layout,
            label: Some(label.into()),
            ..default()
        }
    }
}

/// Description of a shadow to be sorted and queued for rendering
pub struct ExtractedBoxShadow {
    pub stack_index: u32,
    pub transform: Affine2,
    pub bounds: Vec2,
    pub clip: Option<CalculatedClip>,
    pub color: LinearRgba,
    pub radius: ResolvedBorderRadius,
    pub blur_radius: f32,
    pub size: Vec2,
    /// Set while queueing when this shadow is drawn from its bake.
    pub baked: Option<BakeKey>,
}

/// List of extracted shadows to be sorted and queued for rendering
#[derive(Resource, Default)]
pub struct ExtractedBoxShadows {
    /// The list of box shadows grouped by their main-world entity, along with
    /// each group's target camera entity.
    ///
    /// This is a two-level data structure so that we can quickly remove all box
    /// shadows associated with a main-world entity when it changes.
    pub box_shadows: MainEntityHashMap<(Entity, EntityIndexMap<ExtractedBoxShadow>)>,
}

pub fn extract_shadows(
    mut commands: Commands,
    mut extracted_box_shadows: ResMut<ExtractedBoxShadows>,
    box_shadow_query: Extract<
        Query<
            (
                Entity,
                &ComputedNode,
                &ComputedStackIndex,
                &UiGlobalTransform,
                &InheritedVisibility,
                &BoxShadow,
                Option<&CalculatedClip>,
                &ComputedUiTargetCamera,
                &ComputedUiRenderTargetInfo,
            ),
            Or<(
                Changed<ComputedNode>,
                Changed<ComputedStackIndex>,
                Changed<UiGlobalTransform>,
                Changed<InheritedVisibility>,
                Changed<BoxShadow>,
                Changed<CalculatedClip>,
                Changed<ComputedUiTargetCamera>,
                Changed<ComputedUiRenderTargetInfo>,
            )>,
        >,
    >,
    unfiltered_box_shadow_query: Extract<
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
    (
        mut removed_computed_node_query,
        mut removed_computed_stack_index_query,
        mut removed_ui_global_transform_query,
        mut removed_inherited_visibility_query,
        mut removed_box_shadow_query,
        mut removed_calculated_clip_query,
        mut removed_computed_ui_target_camera_query,
        mut removed_computed_ui_render_target_info_query,
    ): (
        Extract<RemovedComponents<ComputedNode>>,
        Extract<RemovedComponents<ComputedStackIndex>>,
        Extract<RemovedComponents<UiGlobalTransform>>,
        Extract<RemovedComponents<InheritedVisibility>>,
        Extract<RemovedComponents<BoxShadow>>,
        Extract<RemovedComponents<CalculatedClip>>,
        Extract<RemovedComponents<ComputedUiTargetCamera>>,
        Extract<RemovedComponents<ComputedUiRenderTargetInfo>>,
    ),
    mut nodes_processed_this_frame: Local<MainEntityHashSet>,
) {
    nodes_processed_this_frame.clear();

    let mut mapping = camera_map.get_mapper();

    for (entity, uinode, stack_index, transform, visibility, box_shadow, clip, camera, target) in
        box_shadow_query.iter().chain(
            removed_calculated_clip_query
                .read()
                .filter_map(|entity| unfiltered_box_shadow_query.get(entity).ok()),
        )
    {
        let main_entity = MainEntity::from(entity);

        // If there were any previous box shadows for this entity, despawn them.
        for (render_entity, _) in extracted_box_shadows
            .box_shadows
            .get_mut(&main_entity)
            .iter_mut()
            .flat_map(|(_, shadows)| shadows.drain(..))
        {
            commands.entity(render_entity).despawn();
        }

        // Skip if no visible shadows
        if !visibility.get() || box_shadow.is_empty() || uinode.is_empty() {
            continue;
        }

        let Some(extracted_camera_entity) = mapping.map(camera) else {
            continue;
        };
        if let Some((camera_entity, _)) = extracted_box_shadows.box_shadows.get_mut(&main_entity) {
            *camera_entity = extracted_camera_entity;
        }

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
                Val::Em(em) => em * uinode.em_size.0 * scale_factor,
                Val::Rem(rem) => rem * uinode.rem_size.0 * scale_factor,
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

            nodes_processed_this_frame.insert(main_entity);

            let radius = ResolvedBorderRadius {
                top_left: uinode.border_radius.top_left * spread_ratio,
                top_right: uinode.border_radius.top_right * spread_ratio,
                bottom_left: uinode.border_radius.bottom_left * spread_ratio,
                bottom_right: uinode.border_radius.bottom_right * spread_ratio,
            };

            extracted_box_shadows
                .box_shadows
                .entry(main_entity)
                .or_insert_with(|| (extracted_camera_entity, Default::default()))
                .1
                .insert(
                    commands.spawn_empty().id(),
                    ExtractedBoxShadow {
                        stack_index: stack_index.0,
                        transform: Affine2::from(transform) * Affine2::from_translation(offset),
                        color: drop_shadow.color.into(),
                        bounds: shadow_size + 6. * blur_radius,
                        clip: clip.cloned(),
                        radius,
                        blur_radius,
                        size: shadow_size,
                        baked: None,
                    },
                );
        }
    }

    // Only remove the render-world data if we didn't handle the node above.
    // It's possible that a relevant component was removed and added in the same
    // frame.
    for main_entity in removed_computed_node_query
        .read()
        .chain(removed_computed_stack_index_query.read())
        .chain(removed_ui_global_transform_query.read())
        .chain(removed_inherited_visibility_query.read())
        .chain(removed_box_shadow_query.read())
        .chain(removed_computed_ui_target_camera_query.read())
        .chain(removed_computed_ui_render_target_info_query.read())
    {
        let main_entity = MainEntity::from(main_entity);
        if nodes_processed_this_frame.contains(&main_entity) {
            continue;
        }
        let Some((_, mut extracted_nodes)) = extracted_box_shadows.box_shadows.remove(&main_entity)
        else {
            continue;
        };
        for (render_entity, _) in extracted_nodes.drain(..) {
            commands.entity(render_entity).despawn();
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
    render_views: Query<(&UiCameraView, Option<&BoxShadowSamples>), With<ExtractedView>>,
    camera_views: Query<&ExtractedView>,
    pipeline_cache: Res<PipelineCache>,
    draw_functions: Res<DrawFunctions<TransparentUi>>,
) {
    let draw_function = draw_functions.read().id::<DrawBoxShadows>();
    let mut current_camera_entity = Entity::PLACEHOLDER;
    let mut current_phase = None;

    for (main_entity, (extracted_camera_entity, extracted_sub_shadows)) in
        extracted_box_shadows.box_shadows.iter_mut()
    {
        if current_camera_entity != *extracted_camera_entity {
            current_phase = render_views.get(*extracted_camera_entity).ok().and_then(
                |(default_camera_view, shadow_samples)| {
                    camera_views
                        .get(default_camera_view.0)
                        .ok()
                        .and_then(|view| {
                            transparent_render_phases
                                .get_mut(&view.retained_view_entity)
                                .map(|transparent_phase| {
                                    let samples = shadow_samples.copied().unwrap_or_default().0;
                                    let pipeline = pipelines.specialize(
                                        &pipeline_cache,
                                        &box_shadow_pipeline,
                                        BoxShadowPipelineKey {
                                            target_format: view.target_format,
                                            samples,
                                            mode: BoxShadowMode::Integrate,
                                        },
                                    );
                                    (pipeline, view.target_format, samples, transparent_phase)
                                })
                        })
                },
            );
            current_camera_entity = *extracted_camera_entity;
        }

        let Some((pipeline, target_format, samples, transparent_phase)) = current_phase.as_mut()
        else {
            continue;
        };
        for (entity, extracted_shadow) in extracted_sub_shadows.iter_mut() {
            // A shadow draws from its bake once the baked pipeline is ready, so it
            // never blinks while that compiles (`bakeable` has the other rules).
            let key = BakeKey::new(extracted_shadow, *samples);
            let baked = (bakeable(extracted_shadow)
                && baked_shadows
                    .entries
                    .get(&key)
                    .is_some_and(|entry| entry.bind_group.is_some()))
            .then(|| {
                pipelines.specialize(
                    &pipeline_cache,
                    &box_shadow_pipeline,
                    BoxShadowPipelineKey {
                        target_format: *target_format,
                        samples: 0,
                        mode: BoxShadowMode::Baked,
                    },
                )
            })
            .filter(|id| pipeline_cache.get_render_pipeline(*id).is_some());
            extracted_shadow.baked = baked.map(|_| key);

            transparent_phase.add_transient(TransparentUi {
                draw_function,
                pipeline: baked.unwrap_or(*pipeline),
                entity: (*entity, *main_entity),
                sort_key: FloatOrd(
                    extracted_shadow.stack_index as f32 + stack_z_offsets::BOX_SHADOW,
                ),

                batch_range: 0..0,
                extra_index: PhaseItemExtraIndex::None,
                indexed: true,
            });
        }
    }
}

pub fn prepare_shadows(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    mut ui_meta: ResMut<BoxShadowMeta>,
    extracted_shadows: Res<ExtractedBoxShadows>,
    view_uniforms: Res<ViewUniforms>,
    box_shadow_pipeline: Res<BoxShadowPipeline>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    mut previous_len: Local<usize>,
) {
    if let Some(view_binding) = view_uniforms.uniforms.binding() {
        let mut batches: Vec<(Entity, UiShadowsBatch)> = Vec::with_capacity(*previous_len);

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
                let Some((extracted_camera_entity, box_shadow)) = extracted_shadows
                    .box_shadows
                    .get(&item.main_entity())
                    .and_then(|(extracted_camera_entity, sub_shadows)| {
                        sub_shadows
                            .get(&item.entity())
                            .map(|box_shadow| (extracted_camera_entity, box_shadow))
                    })
                else {
                    continue;
                };

                // Initialize the batch range to be zero-length initially.
                // We'll extend it as we accumulate items into this batch.
                item.batch_range = (item_index as u32)..(item_index as u32);
                let rect_size = box_shadow.bounds;

                // Specify the corners of the node
                let positions = QUAD_VERTEX_POSITIONS
                    .map(|pos| box_shadow.transform.transform_point2(pos * rect_size));

                let uvs = [
                    Vec2::ZERO,
                    Vec2::new(box_shadow.bounds.x, 0.),
                    box_shadow.bounds,
                    Vec2::new(0., box_shadow.bounds.y),
                ]
                .map(|pos| pos / box_shadow.bounds);

                let vertices = clip_polygon(
                    box_shadow.clip.as_ref(),
                    &[
                        (positions[0], uvs[0]),
                        (positions[1], uvs[1]),
                        (positions[2], uvs[2]),
                        (positions[3], uvs[3]),
                    ],
                    Vec2::lerp,
                );
                if vertices.is_empty() {
                    continue;
                }

                for vertex in &vertices {
                    ui_meta.vertices.push(BoxShadowVertex {
                        position: vertex.0.extend(0.).into(),
                        uvs: vertex.1.into(),
                        vertex_color: box_shadow.color.to_f32_array(),
                        size: box_shadow.size.into(),
                        radius: box_shadow.radius.into(),
                        blur: box_shadow.blur_radius,
                        bounds: rect_size.into(),
                    });
                }

                for i in 1..vertices.len() as u32 - 1 {
                    ui_meta.indices.push(indices_index);
                    ui_meta.indices.push(indices_index + i);
                    ui_meta.indices.push(indices_index + i + 1);
                }

                let index_count = 3 * (vertices.len() as u32 - 2);

                batches.push((
                    item.entity(),
                    UiShadowsBatch {
                        range: vertices_index..vertices_index + index_count,
                        camera: *extracted_camera_entity,
                        baked: box_shadow.baked,
                    },
                ));

                vertices_index += index_count;
                indices_index += vertices.len() as u32;

                // shadows are sent to the gpu non-batched
                *ui_phase.items[item_index].batch_range_mut() =
                    item_index as u32..item_index as u32 + 1;
            }
        }
        ui_meta.vertices.write_buffer(&render_device, &render_queue);
        ui_meta.indices.write_buffer(&render_device, &render_queue);
        *previous_len = batches.len();
        commands.try_insert_batch(batches);
    }
}

pub type DrawBoxShadows = (
    SetItemPipeline,
    SetBoxShadowViewBindGroup<0>,
    SetBakedShadowBindGroup<1>,
    DrawBoxShadow,
);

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
// and `BoxShadowSamples`, never on its colour or position. Once a shape has
// stayed the same for a few frames, this shader renders its coverage once into
// a texture with one texel per physical pixel of its quad (`SHADOW_BAKE`), and
// the shadow is drawn from that texture after that (`box_shadow_baked.wesl`):
// one texture lookup a pixel instead of the blur integral. Shapes that keep
// changing, and shadows too sharp to bake, keep the per-pixel shader.

/// The format coverage is baked into: filterable, and fine enough that the bake
/// is indistinguishable from the per-pixel shader.
pub const BAKE_FORMAT: TextureFormat = TextureFormat::R16Float;
/// Frames a shape must be seen in a row before it is baked.
const BAKE_AFTER_FRAMES: u32 = 3;
/// The most texture memory bakes may hold.
const MAX_BAKED_BYTES: u64 = 4 << 20;
/// Physical pixels of blur under which a shadow is not baked.
const MIN_BAKE_BLUR: f32 = 4.0;

/// Whether a shadow may draw from a bake and look the same: the texture is
/// sampled between texels wherever the quad sits off the pixel grid, which
/// only stays within a level of the per-pixel shader on an unscaled,
/// unrotated node whose edge is soft (enough blur) and has no seam (equal
/// corners: the shader picks a corner by quadrant).
fn bakeable(shadow: &ExtractedBoxShadow) -> bool {
    let radius = circular_radius(shadow);
    shadow.transform.matrix2 == Mat2::IDENTITY
        && shadow.blur_radius >= MIN_BAKE_BLUR
        && radius.iter().all(|r| *r == radius[0])
}

/// The corner radii the shader reads: it draws circular corners, so only their horizontal
/// semi-axis counts.
fn circular_radius(shadow: &ExtractedBoxShadow) -> [f32; 4] {
    let [radius, _]: [[f32; 4]; 2] = shadow.radius.into();
    radius
}

/// What a shadow's coverage depends on, bit for bit.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BakeKey {
    size: [u32; 2],
    radius: [u32; 4],
    blur: u32,
    samples: u32,
}

impl BakeKey {
    fn new(shadow: &ExtractedBoxShadow, samples: u32) -> Self {
        let radius = circular_radius(shadow);
        Self {
            size: shadow.size.to_array().map(f32::to_bits),
            radius: radius.map(f32::to_bits),
            blur: shadow.blur_radius.to_bits(),
            samples,
        }
    }
}

#[derive(Default)]
struct BakedEntry {
    seen: u32,
    last_frame: u64,
    /// The bake's texture and sampler; it keeps the texture alive.
    bind_group: Option<BindGroup>,
    bytes: u64,
}

/// Baked shadow coverage by shape.
#[derive(Resource, Default)]
pub struct BakedBoxShadows {
    entries: HashMap<BakeKey, BakedEntry>,
    frame: u64,
}

impl BakedBoxShadows {
    fn bytes(&self) -> u64 {
        self.entries.values().map(|entry| entry.bytes).sum()
    }
}

/// Bakes each [`bakeable`] shape seen [`BAKE_AFTER_FRAMES`] frames in a row,
/// and drops every shape, baked or not, that wasn't drawn this frame.
#[expect(
    clippy::too_many_arguments,
    reason = "it's a system that needs a lot of them"
)]
pub fn bake_shadows(
    mut baked: ResMut<BakedBoxShadows>,
    extracted: Res<ExtractedBoxShadows>,
    samples: Query<Option<&BoxShadowSamples>, (With<UiCameraView>, With<ExtractedView>)>,
    box_shadow_pipeline: Res<BoxShadowPipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<BoxShadowPipeline>>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    if !box_shadow_pipeline.can_bake {
        return;
    }
    let baked = &mut *baked;
    baked.frame += 1;
    let frame = baked.frame;
    let mut stable = Vec::new();
    for (camera, shadow) in extracted
        .box_shadows
        .values()
        .flat_map(|(camera, shadows)| shadows.values().map(move |shadow| (*camera, shadow)))
    {
        let Ok(samples) = samples.get(camera) else {
            continue;
        };
        if !bakeable(shadow) {
            continue;
        }
        let key = BakeKey::new(shadow, samples.copied().unwrap_or_default().0);
        let entry = baked.entries.entry(key).or_default();
        if entry.last_frame == frame {
            continue;
        }
        entry.seen = if entry.last_frame + 1 == frame {
            entry.seen + 1
        } else {
            1
        };
        entry.last_frame = frame;
        if entry.bind_group.is_none() && entry.seen >= BAKE_AFTER_FRAMES {
            stable.push((key, shadow));
        }
    }
    baked.entries.retain(|_, entry| entry.last_frame == frame);
    if stable.is_empty() {
        return;
    }

    let max_dimension = render_device.limits().max_texture_dimension_2d;
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("box_shadow_bake"),
    });
    let mut baked_any = false;
    for (key, shadow) in stable {
        let pipeline_id = pipelines.specialize(
            &pipeline_cache,
            &box_shadow_pipeline,
            BoxShadowPipelineKey {
                target_format: BAKE_FORMAT,
                samples: key.samples,
                mode: BoxShadowMode::Bake,
            },
        );
        let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline_id) else {
            continue;
        };
        let size = Extent3d {
            width: (shadow.bounds.x.ceil() as u32).max(1),
            height: (shadow.bounds.y.ceil() as u32).max(1),
            depth_or_array_layers: 1,
        };
        if size.width > max_dimension || size.height > max_dimension {
            continue;
        }
        let bytes = u64::from(size.width) * u64::from(size.height) * 2;
        if baked.bytes() + bytes > MAX_BAKED_BYTES {
            continue;
        }

        let texture = render_device.create_texture(&TextureDescriptor {
            label: Some("box_shadow_baked_texture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: BAKE_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        // One quad over the whole texture; `SHADOW_BAKE` places it by its uvs.
        let vertices = [[0., 0.], [1., 0.], [1., 1.], [0., 0.], [1., 1.], [0., 1.]].map(|uvs| {
            BoxShadowVertex {
                position: [0.; 3],
                uvs,
                vertex_color: [1.; 4],
                size: shadow.size.into(),
                radius: shadow.radius.into(),
                blur: shadow.blur_radius,
                bounds: shadow.bounds.into(),
            }
        });
        let vertex_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("box_shadow_bake_vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: BufferUsages::VERTEX,
        });
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("box_shadow_bake_pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Default::default()),
                        store: StoreOp::Store,
                    },
                })],
                ..default()
            });
            pass.set_pipeline(pipeline);
            pass.set_vertex_buffer(0, *vertex_buffer.slice(..));
            pass.draw(0..6, 0..1);
        }
        let entry = baked.entries.entry(key).or_default();
        entry.bind_group = Some(render_device.create_bind_group(
            "box_shadow_baked_bind_group",
            &pipeline_cache.get_bind_group_layout(&box_shadow_pipeline.baked_layout),
            &BindGroupEntries::sequential((&view, &box_shadow_pipeline.baked_sampler)),
        ));
        entry.bytes = bytes;
        baked_any = true;
    }
    if baked_any {
        render_queue.submit([encoder.finish()]);
    }
}

pub struct SetBakedShadowBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetBakedShadowBindGroup<I> {
    type Param = SRes<BakedBoxShadows>;
    type ViewQuery = ();
    type ItemQuery = Read<UiShadowsBatch>;

    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w UiShadowsBatch>,
        baked: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(key) = batch.and_then(|batch| batch.baked) else {
            return RenderCommandResult::Success;
        };
        let Some(bind_group) = baked
            .into_inner()
            .entries
            .get(&key)
            .and_then(|entry| entry.bind_group.as_ref())
        else {
            return RenderCommandResult::Skip;
        };
        pass.set_bind_group(I, bind_group, &[]);
        RenderCommandResult::Success
    }
}
