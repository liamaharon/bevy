import bevy_render::view::View;

// A box shadow drawn from its coverage, baked once per shape by box_shadow.wesl
// (`SHADOW_BAKE`); see `bake_shadows` in box_shadow.rs.

@group(0) @binding(0) var<uniform> view: View;
@group(1) @binding(0) var shadow_texture: texture_2d<f32>;
@group(1) @binding(1) var shadow_sampler: sampler;

struct BakedShadowVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
}

@vertex
fn vertex(
    @location(0) vertex_position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) vertex_color: vec4<f32>,
    @location(3) size: vec2<f32>,
    @location(4) radius_x: vec4<f32>,
    @location(5) radius_y: vec4<f32>,
    @location(6) blur: f32,
    @location(7) bounds: vec2<f32>,
) -> BakedShadowVertexOutput {
    var out: BakedShadowVertexOutput;
    out.position = view.clip_from_world * vec4(vertex_position, 1.0);
    out.uv = uv;
    out.color = vertex_color;
    return out;
}

@fragment
fn fragment(in: BakedShadowVertexOutput) -> @location(0) vec4<f32> {
    let g = textureSample(shadow_texture, shadow_sampler, in.uv).r;
    return vec4(in.color.rgb, in.color.a * g);
}
