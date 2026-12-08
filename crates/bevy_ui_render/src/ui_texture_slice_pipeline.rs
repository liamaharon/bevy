use core::{hash::Hash, ops::Range};

use crate::*;
use bevy_asset::*;
use bevy_color::{ColorToComponents, LinearRgba};
use bevy_ecs::{
    prelude::Component,
    system::{
        lifetimeless::{Read, SRes},
        *,
    },
};
use bevy_image::prelude::*;
use bevy_math::{Affine2, FloatOrd, Mat2, Rect, Vec2};
use bevy_mesh::VertexBufferLayout;
use bevy_platform::collections::HashMap;
use bevy_render::{
    render_asset::RenderAssets,
    render_phase::*,
    render_resource::{binding_types::uniform_buffer, *},
    renderer::{RenderDevice, RenderQueue},
    texture::GpuImage,
    view::*,
    Extract, ExtractSchedule, Render, RenderSystems,
};
use bevy_render::{sync_world::MainEntity, GpuResourceAppExt, RenderStartup};
use bevy_shader::Shader;
use bevy_sprite::{SliceScaleMode, SpriteImageMode, TextureSlicer};
use bevy_sprite_render::SpriteAssetEvents;
use bevy_ui::widget::NodeImageMode;
use bevy_ui::{ComputedStackIndex, VisualBox};
use bevy_utils::default;
use binding_types::{sampler, texture_2d};
use bytemuck::{Pod, Zeroable};

pub struct UiTextureSlicerPlugin;

impl Plugin for UiTextureSlicerPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "ui_texture_slice.wgsl");

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_render_command::<TransparentUi, DrawUiTextureSlices>()
                .init_resource::<ExtractedUiTextureSlices>()
                .init_gpu_resource::<UiTextureSliceMeta>()
                .init_gpu_resource::<UiTextureSliceImageBindGroups>()
                .init_gpu_resource::<SpecializedRenderPipelines<UiTextureSlicePipeline>>()
                .add_systems(RenderStartup, init_ui_texture_slice_pipeline)
                .add_systems(
                    ExtractSchedule,
                    extract_ui_texture_slices.in_set(RenderUiSystems::ExtractTextureSlice),
                )
                .add_systems(
                    Render,
                    (
                        queue_ui_slices.in_set(RenderSystems::Queue),
                        prepare_ui_slices.in_set(RenderSystems::PrepareBindGroups),
                    ),
                );
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct UiTextureSliceVertex {
    pub position: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub slices: [f32; 4],
    pub border: [f32; 4],
    pub repeat: [f32; 4],
    pub atlas: [f32; 4],
}

#[derive(Component)]
pub struct UiTextureSlicerBatch {
    pub range: Range<u32>,
    pub image: AssetId<Image>,
}

#[derive(Resource)]
pub struct UiTextureSliceMeta {
    vertices: RawBufferVec<UiTextureSliceVertex>,
    indices: RawBufferVec<u32>,
    view_bind_group: Option<BindGroup>,
}

impl Default for UiTextureSliceMeta {
    fn default() -> Self {
        Self {
            vertices: RawBufferVec::new(BufferUsages::VERTEX),
            indices: RawBufferVec::new(BufferUsages::INDEX),
            view_bind_group: None,
        }
    }
}

#[derive(Resource, Default)]
pub struct UiTextureSliceImageBindGroups {
    pub values: HashMap<AssetId<Image>, BindGroup>,
}

#[derive(Resource)]
pub struct UiTextureSlicePipeline {
    pub view_layout: BindGroupLayoutDescriptor,
    pub image_layout: BindGroupLayoutDescriptor,
    pub shader: Handle<Shader>,
}

pub fn init_ui_texture_slice_pipeline(mut commands: Commands, asset_server: Res<AssetServer>) {
    let view_layout = BindGroupLayoutDescriptor::new(
        "ui_texture_slice_view_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::VERTEX_FRAGMENT,
            uniform_buffer::<ViewUniform>(true),
        ),
    );

    let image_layout = BindGroupLayoutDescriptor::new(
        "ui_texture_slice_image_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );

    commands.insert_resource(UiTextureSlicePipeline {
        view_layout,
        image_layout,
        shader: load_embedded_asset!(asset_server.as_ref(), "ui_texture_slice.wgsl"),
    });
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub struct UiTextureSlicePipelineKey {
    pub target_format: TextureFormat,
}

impl SpecializedRenderPipeline for UiTextureSlicePipeline {
    type Key = UiTextureSlicePipelineKey;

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
                // normalized texture slicing lines (left, top, right, bottom)
                VertexFormat::Float32x4,
                // normalized target slicing lines (left, top, right, bottom)
                VertexFormat::Float32x4,
                // repeat values (horizontal side, vertical side, horizontal center, vertical center)
                VertexFormat::Float32x4,
                // normalized texture atlas rect (left, top, right, bottom)
                VertexFormat::Float32x4,
            ],
        );
        let shader_defs = Vec::new();

        RenderPipelineDescriptor {
            vertex: VertexState {
                shader: self.shader.clone(),
                shader_defs: shader_defs.clone(),
                buffers: vec![vertex_layout],
                ..default()
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs,
                targets: vec![Some(ColorTargetState {
                    format: key.target_format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            layout: vec![self.view_layout.clone(), self.image_layout.clone()],
            label: Some("ui_texture_slice_pipeline".into()),
            ..default()
        }
    }
}

pub struct ExtractedUiTextureSlice {
    pub stack_index: u32,
    pub transform: Affine2,
    pub rect: Rect,
    pub atlas_rect: Option<Rect>,
    pub image: AssetId<Image>,
    pub clip: Option<Rect>,
    pub extracted_camera_entity: Entity,
    pub color: LinearRgba,
    pub image_scale_mode: SpriteImageMode,
    pub flip_x: bool,
    pub flip_y: bool,
    pub inverse_scale_factor: f32,
    pub main_entity: MainEntity,
    pub render_entity: Entity,
}

#[derive(Resource, Default)]
pub struct ExtractedUiTextureSlices {
    pub slices: Vec<ExtractedUiTextureSlice>,
}

pub fn extract_ui_texture_slices(
    mut commands: Commands,
    mut extracted_ui_slicers: ResMut<ExtractedUiTextureSlices>,
    mut extracted_uinodes: ResMut<ExtractedUiNodes>,
    images: Extract<Res<Assets<Image>>>,
    texture_atlases: Extract<Res<Assets<TextureAtlasLayout>>>,
    slicers_query: Extract<
        Query<(
            Entity,
            &ComputedNode,
            &ComputedStackIndex,
            &UiGlobalTransform,
            &InheritedVisibility,
            Option<&CalculatedClip>,
            &ComputedUiTargetCamera,
            &ImageNode,
        )>,
    >,
    camera_map: Extract<UiCameraMap>,
) {
    let mut camera_mapper = camera_map.get_mapper();

    for (entity, uinode, stack_index, transform, inherited_visibility, clip, camera, image) in
        &slicers_query
    {
        let visual_box = match image.visual_box {
            VisualBox::ContentBox => uinode.content_box(),
            VisualBox::PaddingBox => uinode.padding_box(),
            VisualBox::BorderBox => uinode.border_box(),
        };

        // Skip invisible images
        if !inherited_visibility.get()
            || image.color.is_fully_transparent()
            || image.image.id() == TRANSPARENT_IMAGE_HANDLE.id()
            || visual_box.size().cmple(Vec2::ZERO).any()
        {
            continue;
        }

        let image_scale_mode = match image.image_mode.clone() {
            NodeImageMode::Sliced(texture_slicer) => SpriteImageMode::Sliced(texture_slicer),
            NodeImageMode::Tiled {
                tile_x,
                tile_y,
                stretch_value,
            } => SpriteImageMode::Tiled {
                tile_x,
                tile_y,
                stretch_value,
            },
            _ => continue,
        };

        let Some(extracted_camera_entity) = camera_mapper.map(camera) else {
            continue;
        };

        let atlas_rect = image
            .texture_atlas
            .as_ref()
            .and_then(|s| s.texture_rect(&texture_atlases))
            .map(|r| r.as_rect());

        let atlas_rect = match (atlas_rect, image.rect) {
            (None, None) => None,
            (None, Some(image_rect)) => Some(image_rect),
            (Some(atlas_rect), None) => Some(atlas_rect),
            (Some(atlas_rect), Some(mut image_rect)) => {
                image_rect.min += atlas_rect.min;
                image_rect.max += atlas_rect.min;
                Some(image_rect)
            }
        };

        let node_transform =
            Affine2::from(*transform) * Affine2::from_translation(visual_box.center());

        // Cut the node into one plain quad per slice and per tile, drawn by the main UI
        // pipeline: each quad's UVs span its slice, the mapping the slice shader works out per
        // pixel. Falls back to the slice shader when the image's size is unknown here or the
        // tiling would take too many quads.
        let region = atlas_rect.or_else(|| {
            images.get(image.image.id()).map(|source| Rect {
                min: Vec2::ZERO,
                max: source.size_f32(),
            })
        });
        if let Some(region) = region
            && let Some(mut quads) = slice_quads(
                region,
                visual_box.size(),
                uinode.inverse_scale_factor,
                &image_scale_mode,
            )
        {
            if node_transform.matrix2 == Mat2::IDENTITY {
                seal_seams(
                    &mut quads,
                    node_transform.translation - 0.5 * visual_box.size(),
                    visual_box.size(),
                );
            }
            let size = visual_box.size();
            for (target, texture) in quads {
                let quad_size = target.size() * size;
                let mut tex_min = region.min + texture.min * region.size();
                let mut tex_max = region.min + texture.max * region.size();
                // A flipped node samples the flipped region, as the slice shader does: the quad
                // stays put and its UVs mirror within the region.
                if image.flip_x {
                    (tex_min.x, tex_max.x) = (
                        region.max.x - texture.max.x * region.size().x,
                        region.max.x - texture.min.x * region.size().x,
                    );
                }
                if image.flip_y {
                    (tex_min.y, tex_max.y) = (
                        region.max.y - texture.max.y * region.size().y,
                        region.max.y - texture.min.y * region.size().y,
                    );
                }
                let atlas_scaling = quad_size / (tex_max - tex_min);
                extracted_uinodes.uinodes.push(ExtractedUiNode {
                    z_order: stack_index.0 as f32 + stack_z_offsets::IMAGE,
                    render_entity: commands.spawn(TemporaryRenderEntity).id(),
                    clip: clip.map(|clip| clip.clip),
                    image: image.image.id(),
                    extracted_camera_entity,
                    transform: node_transform
                        * Affine2::from_translation((target.center() - 0.5) * size),
                    item: ExtractedUiItem::Node {
                        color: image.color.into(),
                        rect: Rect {
                            min: tex_min * atlas_scaling,
                            max: tex_max * atlas_scaling,
                        },
                        atlas_scaling: Some(atlas_scaling),
                        flip_x: image.flip_x,
                        flip_y: image.flip_y,
                        border: BorderRect::ZERO,
                        border_radius: ResolvedBorderRadius::ZERO,
                        node_type: NodeType::Slice,
                    },
                    main_entity: entity.into(),
                });
            }
            continue;
        }

        extracted_ui_slicers.slices.push(ExtractedUiTextureSlice {
            render_entity: commands.spawn(TemporaryRenderEntity).id(),
            stack_index: stack_index.0,
            transform: node_transform,
            color: image.color.into(),
            rect: Rect {
                min: Vec2::ZERO,
                max: visual_box.size(),
            },
            clip: clip.map(|clip| clip.clip),
            image: image.image.id(),
            extracted_camera_entity,
            image_scale_mode,
            atlas_rect,
            flip_x: image.flip_x,
            flip_y: image.flip_y,
            inverse_scale_factor: uinode.inverse_scale_factor,
            main_entity: entity.into(),
        });
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "it's a system that needs a lot of them"
)]
pub fn queue_ui_slices(
    extracted_ui_slicers: ResMut<ExtractedUiTextureSlices>,
    ui_slicer_pipeline: Res<UiTextureSlicePipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<UiTextureSlicePipeline>>,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    mut render_views: Query<&UiCameraView, With<ExtractedView>>,
    camera_views: Query<&ExtractedView>,
    pipeline_cache: Res<PipelineCache>,
    draw_functions: Res<DrawFunctions<TransparentUi>>,
) {
    let draw_function = draw_functions.read().id::<DrawUiTextureSlices>();
    for (index, extracted_slicer) in extracted_ui_slicers.slices.iter().enumerate() {
        let Ok(default_camera_view) =
            render_views.get_mut(extracted_slicer.extracted_camera_entity)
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

        let pipeline = pipelines.specialize(
            &pipeline_cache,
            &ui_slicer_pipeline,
            UiTextureSlicePipelineKey {
                target_format: view.target_format,
            },
        );

        transparent_phase.add_transient(TransparentUi {
            draw_function,
            pipeline,
            entity: (extracted_slicer.render_entity, extracted_slicer.main_entity),
            sort_key: FloatOrd(extracted_slicer.stack_index as f32 + stack_z_offsets::IMAGE),
            batch_range: 0..0,
            extra_index: PhaseItemExtraIndex::None,
            index,
            indexed: true,
        });
    }
}

pub fn prepare_ui_slices(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    mut ui_meta: ResMut<UiTextureSliceMeta>,
    mut extracted_slices: ResMut<ExtractedUiTextureSlices>,
    view_uniforms: Res<ViewUniforms>,
    texture_slicer_pipeline: Res<UiTextureSlicePipeline>,
    mut image_bind_groups: ResMut<UiTextureSliceImageBindGroups>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    events: Res<SpriteAssetEvents>,
    mut previous_len: Local<usize>,
) {
    // If an image has changed, the GpuImage has (probably) changed
    for event in &events.images {
        match event {
            AssetEvent::Added { .. } |
            AssetEvent::Unused { .. } |
            // Images don't have dependencies
            AssetEvent::LoadedWithDependencies { .. } => {}
            AssetEvent::Modified { id } | AssetEvent::Removed { id } => {
                image_bind_groups.values.remove(id);
            }
        };
    }

    if let Some(view_binding) = view_uniforms.uniforms.binding() {
        let mut batches: Vec<(Entity, UiTextureSlicerBatch)> = Vec::with_capacity(*previous_len);

        ui_meta.vertices.clear();
        ui_meta.indices.clear();
        ui_meta.view_bind_group = Some(render_device.create_bind_group(
            "ui_texture_slice_view_bind_group",
            &pipeline_cache.get_bind_group_layout(&texture_slicer_pipeline.view_layout),
            &BindGroupEntries::single(view_binding),
        ));

        // Buffer indexes
        let mut vertices_index = 0;
        let mut indices_index = 0;

        for ui_phase in phases.values_mut() {
            let mut batch_item_index = 0;
            let mut batch_image_handle = None;
            let mut batch_image_size = Vec2::ZERO;

            for item_index in 0..ui_phase.items.len() {
                let item = &mut ui_phase.items[item_index];
                if let Some(texture_slices) = extracted_slices
                    .slices
                    .get(item.index)
                    .filter(|n| item.entity() == n.render_entity)
                {
                    let mut existing_batch = batches.last_mut();

                    if batch_image_handle.is_none()
                        || existing_batch.is_none()
                        || (batch_image_handle != Some(AssetId::default())
                            && texture_slices.image != AssetId::default()
                            && batch_image_handle != Some(texture_slices.image))
                    {
                        if let Some(gpu_image) = gpu_images.get(texture_slices.image) {
                            batch_item_index = item_index;
                            batch_image_handle = Some(texture_slices.image);
                            batch_image_size = gpu_image.size_2d().as_vec2();

                            let new_batch = UiTextureSlicerBatch {
                                range: vertices_index..vertices_index,
                                image: texture_slices.image,
                            };

                            batches.push((item.entity(), new_batch));

                            image_bind_groups
                                .values
                                .entry(texture_slices.image)
                                .or_insert_with(|| {
                                    render_device.create_bind_group(
                                        "ui_texture_slice_image_layout",
                                        &pipeline_cache.get_bind_group_layout(
                                            &texture_slicer_pipeline.image_layout,
                                        ),
                                        &BindGroupEntries::sequential((
                                            &gpu_image.texture_view,
                                            &gpu_image.sampler,
                                        )),
                                    )
                                });

                            existing_batch = batches.last_mut();
                        } else {
                            continue;
                        }
                    } else if let Some(ref mut existing_batch) = existing_batch
                        && batch_image_handle == Some(AssetId::default())
                        && texture_slices.image != AssetId::default()
                    {
                        if let Some(gpu_image) = gpu_images.get(texture_slices.image) {
                            batch_image_handle = Some(texture_slices.image);
                            batch_image_size = gpu_image.size_2d().as_vec2();
                            existing_batch.1.image = texture_slices.image;

                            image_bind_groups
                                .values
                                .entry(texture_slices.image)
                                .or_insert_with(|| {
                                    render_device.create_bind_group(
                                        "ui_texture_slice_image_layout",
                                        &pipeline_cache.get_bind_group_layout(
                                            &texture_slicer_pipeline.image_layout,
                                        ),
                                        &BindGroupEntries::sequential((
                                            &gpu_image.texture_view,
                                            &gpu_image.sampler,
                                        )),
                                    )
                                });
                        } else {
                            continue;
                        }
                    }

                    let uinode_rect = texture_slices.rect;

                    let rect_size = uinode_rect.size();

                    // Specify the corners of the node
                    let positions = QUAD_VERTEX_POSITIONS.map(|pos| {
                        (texture_slices.transform.transform_point2(pos * rect_size)).extend(0.)
                    });

                    // Calculate the effect of clipping
                    // Note: this won't work with rotation/scaling, but that's much more complex (may need more that 2 quads)
                    let positions_diff = if let Some(clip) = texture_slices.clip {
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

                    let transformed_rect_size =
                        texture_slices.transform.transform_vector2(rect_size).abs();

                    // Don't try to cull nodes that have a rotation
                    // In a rotation around the Z-axis, this value is 0.0 for an angle of 0.0 or π
                    // In those two cases, the culling check can proceed normally as corners will be on
                    // horizontal / vertical lines
                    // For all other angles, bypass the culling check
                    // This does not properly handles all rotations on all axis
                    if texture_slices.transform.x_axis[1] == 0.0 {
                        // Cull nodes that are completely clipped
                        if positions_diff[0].x - positions_diff[1].x >= transformed_rect_size.x
                            || positions_diff[1].y - positions_diff[2].y >= transformed_rect_size.y
                        {
                            continue;
                        }
                    }
                    let flags = if texture_slices.image != AssetId::default() {
                        shader_flags::TEXTURED
                    } else {
                        shader_flags::UNTEXTURED
                    };

                    let uvs = if flags == shader_flags::UNTEXTURED {
                        [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y]
                    } else {
                        let atlas_extent = uinode_rect.max;
                        [
                            Vec2::new(
                                uinode_rect.min.x + positions_diff[0].x,
                                uinode_rect.min.y + positions_diff[0].y,
                            ),
                            Vec2::new(
                                uinode_rect.max.x + positions_diff[1].x,
                                uinode_rect.min.y + positions_diff[1].y,
                            ),
                            Vec2::new(
                                uinode_rect.max.x + positions_diff[2].x,
                                uinode_rect.max.y + positions_diff[2].y,
                            ),
                            Vec2::new(
                                uinode_rect.min.x + positions_diff[3].x,
                                uinode_rect.max.y + positions_diff[3].y,
                            ),
                        ]
                        .map(|pos| pos / atlas_extent)
                    };

                    let color = texture_slices.color.to_f32_array();

                    let (image_size, mut atlas) = if let Some(atlas) = texture_slices.atlas_rect {
                        (
                            atlas.size(),
                            [
                                atlas.min.x / batch_image_size.x,
                                atlas.min.y / batch_image_size.y,
                                atlas.max.x / batch_image_size.x,
                                atlas.max.y / batch_image_size.y,
                            ],
                        )
                    } else {
                        (batch_image_size, [0., 0., 1., 1.])
                    };

                    if texture_slices.flip_x {
                        atlas.swap(0, 2);
                    }

                    if texture_slices.flip_y {
                        atlas.swap(1, 3);
                    }

                    let [slices, border, repeat] = compute_texture_slices(
                        image_size,
                        uinode_rect.size() * texture_slices.inverse_scale_factor,
                        &texture_slices.image_scale_mode,
                    );

                    for i in 0..4 {
                        ui_meta.vertices.push(UiTextureSliceVertex {
                            position: positions_clipped[i].into(),
                            uv: uvs[i].into(),
                            color,
                            slices,
                            border,
                            repeat,
                            atlas,
                        });
                    }

                    for &i in &QUAD_INDICES {
                        ui_meta.indices.push(indices_index + i as u32);
                    }

                    vertices_index += 6;
                    indices_index += 4;

                    existing_batch.unwrap().1.range.end = vertices_index;
                    ui_phase.items[batch_item_index].batch_range_mut().end += 1;
                } else {
                    batch_image_handle = None;
                }
            }
        }
        ui_meta.vertices.write_buffer(&render_device, &render_queue);
        ui_meta.indices.write_buffer(&render_device, &render_queue);
        *previous_len = batches.len();
        commands.try_insert_batch(batches);
    }
    extracted_slices.slices.clear();
}

pub type DrawUiTextureSlices = (
    SetItemPipeline,
    SetSlicerViewBindGroup<0>,
    SetSlicerTextureBindGroup<1>,
    DrawSlicer,
);

pub struct SetSlicerViewBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetSlicerViewBindGroup<I> {
    type Param = SRes<UiTextureSliceMeta>;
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
pub struct SetSlicerTextureBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetSlicerTextureBindGroup<I> {
    type Param = SRes<UiTextureSliceImageBindGroups>;
    type ViewQuery = ();
    type ItemQuery = Read<UiTextureSlicerBatch>;

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w UiTextureSlicerBatch>,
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
pub struct DrawSlicer;
impl<P: PhaseItem> RenderCommand<P> for DrawSlicer {
    type Param = SRes<UiTextureSliceMeta>;
    type ViewQuery = ();
    type ItemQuery = Read<UiTextureSlicerBatch>;

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w UiTextureSlicerBatch>,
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

/// The most quads one sliced or tiled node is cut into; past it the slice shader draws it.
const MAX_SLICE_QUADS: usize = 256;

/// One run of an axis: the node's span and the region's span it samples, both normalized.
type AxisSpan = (f32, f32, f32, f32);

/// Moves every seam between quads that lies on a pixel centre a fiftieth of a pixel back, on
/// both quads, each keeping its own UV mapping. Two quads work out a shared edge through
/// different float sums, so at a pixel centre one rounding can leave that pixel to neither
/// quad and another to both; moved off it, the pixel goes to the later quad, as the slice
/// shader gives a pixel centred on a dividing line to the band after it. `origin` and `size`
/// are the node's top left and size in the target's pixels.
fn seal_seams(quads: &mut [(Rect, Rect)], origin: Vec2, size: Vec2) {
    let moved = |t: f32, origin: f32, size: f32| -> f32 {
        if t <= 0.0 || t >= 1.0 {
            return t;
        }
        let x = origin + t * size;
        if (x - x.floor() - 0.5).abs() < 0.01 {
            t - 0.02 / size
        } else {
            t
        }
    };
    for (target, texture) in quads.iter_mut() {
        let slope = texture.size() / target.size();
        let min = Vec2::new(
            moved(target.min.x, origin.x, size.x),
            moved(target.min.y, origin.y, size.y),
        );
        let max = Vec2::new(
            moved(target.max.x, origin.x, size.x),
            moved(target.max.y, origin.y, size.y),
        );
        texture.min += (min - target.min) * slope;
        texture.max += (max - target.max) * slope;
        target.min = min;
        target.max = max;
    }
}

/// The spans one band of an axis cuts into: a single span, or one per repeat when the band
/// tiles, the last cut short where the node ends. `None` past [`MAX_SLICE_QUADS`] or when a
/// span would sample no texels.
fn band_spans(band: AxisSpan, repeat: f32, out: &mut Vec<AxisSpan>) -> Option<()> {
    let (start, end, tex_start, tex_end) = band;
    let length = end - start;
    if length <= 1.0e-6 {
        return Some(());
    }
    if tex_end - tex_start <= 0.0 || !repeat.is_finite() || repeat <= 0.0 {
        return None;
    }
    let tile = length / repeat;
    let count = repeat.ceil() as usize;
    if count > MAX_SLICE_QUADS {
        return None;
    }
    for k in 0..count {
        let tile_start = start + k as f32 * tile;
        let tile_end = (tile_start + tile).min(end);
        if tile_end - tile_start <= 1.0e-6 {
            continue;
        }
        let fraction = (tile_end - tile_start) / tile;
        out.push((
            tile_start,
            tile_end,
            tex_start,
            tex_start + fraction * (tex_end - tex_start),
        ));
    }
    Some(())
}

/// Cuts a sliced or tiled node into quads: for each, the node rect it covers and the region
/// rect it samples, both normalized to `[0, 1]`. Matches `ui_texture_slice.wgsl`: corners
/// stretch, sides and centre repeat with their own counts.
fn slice_quads(
    region: Rect,
    node_size: Vec2,
    inverse_scale_factor: f32,
    image_scale_mode: &SpriteImageMode,
) -> Option<Vec<(Rect, Rect)>> {
    let region_size = region.size();
    if region_size.cmple(Vec2::ZERO).any() {
        return None;
    }
    let [slices, border, repeat] =
        compute_texture_slices(region_size, node_size * inverse_scale_factor, image_scale_mode);
    let bands = |axis: usize| -> [AxisSpan; 3] {
        let (il, ih) = (border[axis], border[axis + 2]);
        let (tl, th) = (slices[axis], slices[axis + 2]);
        [(0.0, il, 0.0, tl), (il, ih, tl, th), (ih, 1.0, th, 1.0)]
    };
    let (x_bands, y_bands) = (bands(0), bands(1));
    let mut quads = Vec::new();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (column, &x_band) in x_bands.iter().enumerate() {
        for (row, &y_band) in y_bands.iter().enumerate() {
            let centre = column == 1 && row == 1;
            xs.clear();
            ys.clear();
            band_spans(
                x_band,
                if column != 1 { 1.0 } else if centre { repeat[2] } else { repeat[0] },
                &mut xs,
            )?;
            band_spans(
                y_band,
                if row != 1 { 1.0 } else if centre { repeat[3] } else { repeat[1] },
                &mut ys,
            )?;
            if quads.len() + xs.len() * ys.len() > MAX_SLICE_QUADS {
                return None;
            }
            for &(x0, x1, u0, u1) in &xs {
                for &(y0, y1, v0, v1) in &ys {
                    quads.push((
                        Rect::new(x0, y0, x1, y1),
                        Rect::new(u0, v0, u1, v1),
                    ));
                }
            }
        }
    }
    Some(quads)
}

fn compute_texture_slices(
    image_size: Vec2,
    target_size: Vec2,
    image_scale_mode: &SpriteImageMode,
) -> [[f32; 4]; 3] {
    match image_scale_mode {
        SpriteImageMode::Sliced(TextureSlicer {
            border: border_rect,
            center_scale_mode,
            sides_scale_mode,
            max_corner_scale,
        }) => {
            let min_coeff = (target_size / image_size)
                .min_element()
                .min(*max_corner_scale);

            // calculate the normalized extents of the nine-patched image slices
            let slices = [
                border_rect.min_inset.x / image_size.x,
                border_rect.min_inset.y / image_size.y,
                1. - border_rect.max_inset.x / image_size.x,
                1. - border_rect.max_inset.y / image_size.y,
            ];

            // calculate the normalized extents of the target slices
            let border = [
                (border_rect.min_inset.x / target_size.x) * min_coeff,
                (border_rect.min_inset.y / target_size.y) * min_coeff,
                1. - (border_rect.max_inset.x / target_size.x) * min_coeff,
                1. - (border_rect.max_inset.y / target_size.y) * min_coeff,
            ];

            let image_side_width = image_size.x * (slices[2] - slices[0]);
            let image_side_height = image_size.y * (slices[3] - slices[1]);
            let target_side_width = target_size.x * (border[2] - border[0]);
            let target_side_height = target_size.y * (border[3] - border[1]);

            // compute the number of times to repeat the side and center slices when tiling along each axis
            // if the returned value is `1.` the slice will be stretched to fill the axis.
            let repeat_side_x =
                compute_tiled_subaxis(image_side_width, target_side_width, sides_scale_mode);
            let repeat_side_y =
                compute_tiled_subaxis(image_side_height, target_side_height, sides_scale_mode);
            let repeat_center_x =
                compute_tiled_subaxis(image_side_width, target_side_width, center_scale_mode);
            let repeat_center_y =
                compute_tiled_subaxis(image_side_height, target_side_height, center_scale_mode);

            [
                slices,
                border,
                [
                    repeat_side_x,
                    repeat_side_y,
                    repeat_center_x,
                    repeat_center_y,
                ],
            ]
        }
        SpriteImageMode::Tiled {
            tile_x,
            tile_y,
            stretch_value,
        } => {
            let rx = compute_tiled_axis(*tile_x, image_size.x, target_size.x, *stretch_value);
            let ry = compute_tiled_axis(*tile_y, image_size.y, target_size.y, *stretch_value);
            [[0., 0., 1., 1.], [0., 0., 1., 1.], [1., 1., rx, ry]]
        }
        SpriteImageMode::Auto => {
            unreachable!("Slices can not be computed for SpriteImageMode::Stretch")
        }
        SpriteImageMode::Scale(_) => {
            unreachable!("Slices can not be computed for SpriteImageMode::Scale")
        }
    }
}

fn compute_tiled_axis(tile: bool, image_extent: f32, target_extent: f32, stretch: f32) -> f32 {
    if tile {
        let s = image_extent * stretch;
        target_extent / s
    } else {
        1.
    }
}

fn compute_tiled_subaxis(image_extent: f32, target_extent: f32, mode: &SliceScaleMode) -> f32 {
    match mode {
        SliceScaleMode::Stretch => 1.,
        SliceScaleMode::Tile { stretch_value } => {
            let s = image_extent * *stretch_value;
            target_extent / s
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `map_axis_with_repeat` from `ui_texture_slice.wgsl`.
    fn shader_axis(p: f32, il: f32, ih: f32, tl: f32, th: f32, r: f32) -> f32 {
        if p < il {
            (p / il) * tl
        } else if ih < p {
            th + ((p - ih) / (1. - ih)) * (1. - th)
        } else {
            tl + ((r * (p - il)) / (ih - il)).fract() * (th - tl)
        }
    }

    /// `map_uvs_to_slice` from `ui_texture_slice.wgsl`.
    fn shader_uv(uv: Vec2, s: [[f32; 4]; 3]) -> Vec2 {
        let [slices, border, repeat] = s;
        let centre = border[0] <= uv.x && uv.x <= border[2] && border[1] <= uv.y && uv.y <= border[3];
        let r = if centre {
            Vec2::new(repeat[2], repeat[3])
        } else {
            Vec2::new(repeat[0], repeat[1])
        };
        Vec2::new(
            shader_axis(uv.x, border[0], border[2], slices[0], slices[2], r.x),
            shader_axis(uv.y, border[1], border[3], slices[1], slices[3], r.y),
        )
    }

    fn check(region: Rect, node: Vec2, mode: SpriteImageMode) {
        let quads = slice_quads(region, node, 1., &mode).unwrap();
        let s = compute_texture_slices(region.size(), node, &mode);
        // Every pixel centre falls in exactly one quad and samples where the shader does,
        // away from tile seams where `fract` wraps.
        let mut covered = 0;
        for py in 0..node.y as u32 {
            for px in 0..node.x as u32 {
                let uv = (Vec2::new(px as f32, py as f32) + 0.5) / node;
                let hits: Vec<_> = quads
                    .iter()
                    .filter(|(t, _)| t.min.x <= uv.x && uv.x < t.max.x && t.min.y <= uv.y && uv.y < t.max.y)
                    .collect();
                assert_eq!(hits.len(), 1, "pixel {px},{py}");
                let (t, x) = hits[0];
                let local = (uv - t.min) / t.size();
                let ours = x.min + local * x.size();
                let theirs = shader_uv(uv, s);
                if (ours - theirs).abs().max_element() > 1.0e-3 {
                    assert!(
                        local.min_element() < 1.0e-3 || local.max_element() > 1. - 1.0e-3,
                        "pixel {px},{py}: {ours} vs {theirs}"
                    );
                }
                covered += 1;
            }
        }
        assert_eq!(covered, (node.x * node.y) as usize);
    }

    #[test]
    fn quads_sample_where_the_slice_shader_does() {
        let region = Rect::new(0., 0., 48., 32.);
        check(
            region,
            Vec2::new(203., 37.),
            SpriteImageMode::Tiled {
                tile_x: true,
                tile_y: false,
                stretch_value: 1.,
            },
        );
        check(
            region,
            Vec2::new(150., 90.),
            SpriteImageMode::Tiled {
                tile_x: true,
                tile_y: true,
                stretch_value: 0.7,
            },
        );
        for (sides, center) in [
            (SliceScaleMode::Stretch, SliceScaleMode::Stretch),
            (
                SliceScaleMode::Tile { stretch_value: 1. },
                SliceScaleMode::Tile { stretch_value: 0.5 },
            ),
        ] {
            check(
                region,
                Vec2::new(177., 61.),
                SpriteImageMode::Sliced(TextureSlicer {
                    border: BorderRect {
                        min_inset: Vec2::new(10., 6.),
                        max_inset: Vec2::new(14., 9.),
                    },
                    center_scale_mode: center,
                    sides_scale_mode: sides,
                    max_corner_scale: 1.,
                }),
            );
        }
    }

    #[test]
    fn a_seam_on_a_pixel_centre_moves_off_it_on_both_sides() {
        let mode = SpriteImageMode::Sliced(TextureSlicer {
            border: BorderRect {
                min_inset: Vec2::new(10.5, 4.),
                max_inset: Vec2::new(10., 4.),
            },
            center_scale_mode: SliceScaleMode::Stretch,
            sides_scale_mode: SliceScaleMode::Stretch,
            max_corner_scale: 1.,
        });
        let region = Rect::new(0., 0., 48., 32.);
        let size = Vec2::new(100., 40.);
        let mut quads = slice_quads(region, size, 1., &mode).unwrap();
        let before = quads.clone();
        seal_seams(&mut quads, Vec2::new(20., 30.), size);
        // The seam at 30.5 px moves back on both sides; the rest stay.
        let edges = |q: &[(Rect, Rect)]| {
            let mut e: Vec<f32> = q
                .iter()
                .flat_map(|(t, _)| [t.min.x, t.max.x])
                .map(|t| 20. + t * size.x)
                .collect();
            e.sort_by(f32::total_cmp);
            e.dedup();
            e
        };
        assert_eq!(edges(&before), vec![20., 30.5, 110., 120.]);
        let after = edges(&quads);
        assert!((after[1] - 30.48).abs() < 1.0e-3, "{after:?}");
        assert_eq!((after[0], after[2], after[3]), (20., 110., 120.));
        // Each quad keeps its mapping: the left corner's UV per pixel is unchanged.
        for ((t0, x0), (t1, x1)) in before.iter().zip(&quads) {
            let a = x0.size() / t0.size();
            let b = x1.size() / t1.size();
            assert!((a - b).abs().max_element() < 1.0e-4);
        }
    }

    #[test]
    fn too_many_tiles_fall_back_to_the_shader() {
        let mode = SpriteImageMode::Tiled {
            tile_x: true,
            tile_y: true,
            stretch_value: 0.01,
        };
        assert!(slice_quads(Rect::new(0., 0., 8., 8.), Vec2::splat(400.), 1., &mode).is_none());
    }
}
