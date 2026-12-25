use crate::{
    experimental::{UiChildren, UiRootNodes},
    ui_transform::UiGlobalTransform,
    CalculatedClip, ComputedNode, Display, FixedNode, Node, OverrideClip,
};
use bevy_ecs::{
    change_detection::DetectChanges,
    entity::Entity,
    hierarchy::{ChildOf, Children},
    lifecycle::RemovedComponents,
    query::{Added, Changed, Has, Or, With},
    system::{Commands, Local, Query, ResMut},
    world::Ref,
};

use super::ui_surface::UiSurface;

/// Updates clipping for all nodes
///
/// Skipped on frames where no node's size, style, clip override, fixed state or
/// place in the hierarchy changed, no layout ran and no clipping node moved: every
/// clip would come out the same. A clip only reads the position of the node
/// that clips, so a node moved by its transform alone (an animated one, say)
/// is a clipping input only if it, or a node it holds, clips; moving the
/// others clips nothing differently.
pub fn update_clipping_system(
    mut commands: Commands,
    root_nodes: UiRootNodes,
    mut node_query: Query<(
        &Node,
        &ComputedNode,
        &UiGlobalTransform,
        Option<&mut CalculatedClip>,
        Has<OverrideClip>,
        Has<FixedNode>,
    )>,
    ui_children: UiChildren,
    mut ui_surface: ResMut<UiSurface>,
    clip_inputs_changed: Query<
        (),
        (
            With<Node>,
            Or<(
                Changed<Node>,
                Changed<ComputedNode>,
                Changed<Children>,
                Changed<ChildOf>,
                Added<OverrideClip>,
                Added<FixedNode>,
            )>,
        ),
    >,
    transforms: Query<Ref<UiGlobalTransform>>,
    mut clipping_nodes: Local<Vec<Entity>>,
    mut removed_nodes: RemovedComponents<Node>,
    mut removed_children: RemovedComponents<Children>,
    mut removed_override_clips: RemovedComponents<OverrideClip>,
    mut removed_fixed_nodes: RemovedComponents<FixedNode>,
    mut removed_child_ofs: RemovedComponents<ChildOf>,
) {
    let laid_out = core::mem::take(&mut ui_surface.clip_inputs_changed);
    // A removal from an entity that is not (or no longer) a node is no
    // clipping input; a despawned node's `Node` removal is.
    let removed = removed_nodes.read().count()
        + removed_children
            .read()
            .chain(removed_override_clips.read())
            .chain(removed_fixed_nodes.read())
            .chain(removed_child_ofs.read())
            .filter(|entity| node_query.contains(*entity))
            .count();
    // Whoever moved it: layout, its transform-only pass, or a widget that
    // places nodes after layout (a popover, a scrollbar thumb).
    let clipping_node_moved = || {
        clipping_nodes.iter().any(|&entity| {
            transforms
                .get(entity)
                .is_ok_and(|transform| transform.is_changed())
        })
    };
    if !laid_out && removed == 0 && !clipping_node_moved() && clip_inputs_changed.is_empty() {
        return;
    }
    clipping_nodes.clear();
    for root_node in root_nodes.iter() {
        update_clipping(
            &mut commands,
            &ui_children,
            &mut node_query,
            &mut clipping_nodes,
            root_node,
            None,
        );
    }
}

fn update_clipping(
    commands: &mut Commands,
    ui_children: &UiChildren,
    node_query: &mut Query<(
        &Node,
        &ComputedNode,
        &UiGlobalTransform,
        Option<&mut CalculatedClip>,
        Has<OverrideClip>,
        Has<FixedNode>,
    )>,
    clipping_nodes: &mut Vec<Entity>,
    entity: Entity,
    mut maybe_inherited_clip: Option<CalculatedClip>,
) {
    let Ok((
        node,
        computed_node,
        transform,
        maybe_calculated_clip,
        has_override_clip,
        has_fixed_node,
    )) = node_query.get_mut(entity)
    else {
        return;
    };

    // If the UI node entity has an `OverrideClip` or `FixedNode` component, discard any inherited clip rect
    if has_override_clip || has_fixed_node {
        maybe_inherited_clip = None;
    }

    // If `display` is None, clip the entire node and all its descendants.
    if node.display == Display::None {
        maybe_inherited_clip = Some(CalculatedClip::FullyClipped);
    }

    // Update this node's CalculatedClip component
    if let Some(mut calculated_clip) = maybe_calculated_clip {
        if let Some(inherited_clip) = maybe_inherited_clip.as_ref() {
            // Replace the previous calculated clip with the inherited clipping rect
            if *calculated_clip != *inherited_clip {
                *calculated_clip = inherited_clip.clone();
            }
        } else {
            // No inherited clipping rect, remove the component
            commands.entity(entity).remove::<CalculatedClip>();
        }
    } else if let Some(inherited_clip) = maybe_inherited_clip.as_ref() {
        // No previous calculated clip, add a new CalculatedClip component with the inherited clipping rect
        commands.entity(entity).try_insert(inherited_clip.clone());
    }

    // Calculate new clip rectangle for children nodes
    let children_clip = if maybe_inherited_clip
        .as_ref()
        .is_some_and(CalculatedClip::is_fully_clipped)
        || node.overflow.is_visible()
    {
        // The current node doesn't clip, propagate the optional inherited clipping rect to any children
        maybe_inherited_clip
    } else {
        // Its children's clips read its transform: moving it is a clipping input.
        clipping_nodes.push(entity);
        if let Some(clip_from_world) = transform.try_inverse() {
            let mut clip = maybe_inherited_clip.unwrap_or_default();
            clip.push_rect(
                computed_node.resolve_clip_rect(node.overflow, node.overflow_clip_margin),
                clip_from_world,
            );
            Some(clip)
        } else {
            Some(CalculatedClip::FullyClipped)
        }
    };

    for child in ui_children.iter_ui_children(entity) {
        update_clipping(
            commands,
            ui_children,
            node_query,
            clipping_nodes,
            child,
            children_clip.clone(),
        );
    }
}
