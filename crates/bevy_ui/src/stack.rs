//! This module contains the systems that update the stored UI nodes stack

use crate::{
    experimental::{UiChildren, UiRootNodes},
    GlobalZIndex, ZIndex,
};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{entity::EntityHashSet, prelude::*};
use bevy_reflect::std_traits::ReflectDefault;
use bevy_reflect::Reflect;
use core::ops::Range;

/// Notes that a node arrived or a node's parent changed since
/// [`ui_stack_system`] last ran, so it need not read every node's `Node` and
/// `ChildOf` change ticks each frame: with hundreds of nodes over hundreds of
/// archetype tables those two columns cost a low-end phone a few hundred
/// microseconds a frame while nothing changed. Both events are exact: `Add`
/// fires whenever `Node` is newly added (a late `Node` on an entity that
/// already had a `ZIndex` brings no new `ZIndex`), and `ChildOf` is immutable,
/// so being inserted is its only change (a root parented to a non-UI entity
/// changes no UI parent's `Children`).
#[derive(Resource, Default, Debug)]
pub struct UiStackStructureChanged(pub(crate) bool);

/// [`UiStackStructureChanged`]: a node arrived.
pub(crate) fn note_node_added(
    _: On<Add, crate::Node>,
    mut changed: ResMut<UiStackStructureChanged>,
) {
    changed.0 = true;
}

/// [`UiStackStructureChanged`]: a node's parent changed. Other entities'
/// parents (a map piece's, say) are no stack input.
pub(crate) fn note_child_of_inserted(
    insert: On<Insert, ChildOf>,
    nodes: Query<(), With<crate::Node>>,
    mut changed: ResMut<UiStackStructureChanged>,
) {
    if nodes.contains(insert.entity) {
        changed.0 = true;
    }
}

/// The order of the node in the UI layout.
/// Nodes with a higher stack index are drawn on top of and receive interactions before nodes with lower stack indices.
///
/// Automatically calculated in [`UiSystems::Stack`](`super::UiSystems::Stack`).
#[derive(Component, Default, PartialEq, Eq, Deref, DerefMut, Reflect)]
#[reflect(Component, Default)]
pub struct ComputedStackIndex(pub u32);

/// The current UI stack, which contains all UI nodes ordered by their depth (back-to-front).
///
/// The first entry is the furthest node from the camera and is the first one to get rendered
/// while the last entry is the first node to receive interactions.
#[derive(Debug, Resource, Default, Reflect)]
#[reflect(Resource, Default)]
pub struct UiStack {
    /// Partition of the `uinodes` list into disjoint slices of nodes that all share the same camera target.
    pub partition: Vec<Range<usize>>,
    /// List of UI nodes ordered from back-to-front
    pub uinodes: Vec<Entity>,
}

#[derive(Default)]
pub(crate) struct ChildBufferCache {
    pub inner: Vec<Vec<(Entity, i32)>>,
}

impl ChildBufferCache {
    fn pop(&mut self) -> Vec<(Entity, i32)> {
        self.inner.pop().unwrap_or_default()
    }

    fn push(&mut self, vec: Vec<(Entity, i32)>) {
        self.inner.push(vec);
    }
}

/// Generates the render stack for UI nodes.
///
/// Create a list of root nodes from parentless entities and entities with a `GlobalZIndex` component.
/// Then build the `UiStack` from a walk of the existing layout trees starting from each root node,
/// filtering branches by `Without<GlobalZIndex>`so that we don't revisit nodes.
pub fn ui_stack_system(
    mut cache: Local<ChildBufferCache>,
    mut root_nodes: Local<Vec<(Entity, (i32, i32))>>,
    mut visited_root_nodes: Local<EntityHashSet>,
    mut ui_stack: ResMut<UiStack>,
    ui_root_nodes: UiRootNodes,
    root_node_query: Query<(Entity, Option<&GlobalZIndex>, Option<&ZIndex>)>,
    zindex_global_node_query: Query<
        (Entity, &GlobalZIndex, Option<&ZIndex>),
        With<ComputedStackIndex>,
    >,
    ui_children: UiChildren,
    zindex_query: Query<Option<&ZIndex>, (With<ComputedStackIndex>, Without<GlobalZIndex>)>,
    mut update_query: Query<&mut ComputedStackIndex>,
    stack_inputs_changed: Query<
        (),
        (
            With<ComputedStackIndex>,
            Or<(Changed<ZIndex>, Changed<GlobalZIndex>, Changed<Children>)>,
        ),
    >,
    // A node's arrival and a node's new parent: from
    // [`UiStackStructureChanged`] where its observers are registered (the UI
    // plugin), else scanned.
    structure_noted: Option<ResMut<UiStackStructureChanged>>,
    structure_changed: Query<
        (),
        (
            With<ComputedStackIndex>,
            Or<(Added<crate::Node>, Changed<ChildOf>)>,
        ),
    >,
    mut removed: (
        RemovedComponents<ComputedStackIndex>,
        RemovedComponents<ZIndex>,
        RemovedComponents<GlobalZIndex>,
        RemovedComponents<ChildOf>,
        RemovedComponents<Children>,
        RemovedComponents<crate::Node>,
    ),
    nodes: Query<(), With<crate::Node>>,
) {
    // Nothing that orders the stack changed: it would come out the same. A
    // removal from an entity that is not (or no longer) a node is no stack
    // input (a despawned map piece's `ChildOf`, say); a despawned node's
    // `Node` and stack index removals are.
    let removed_any = removed.0.read().count()
        + removed.5.read().count()
        + removed
            .1
            .read()
            .chain(removed.2.read())
            .chain(removed.3.read())
            .chain(removed.4.read())
            .filter(|entity| nodes.contains(*entity))
            .count()
        > 0;
    let structure_changed = match structure_noted {
        Some(mut noted) => core::mem::take(&mut noted.0),
        None => !structure_changed.is_empty(),
    };
    if !removed_any
        && !structure_changed
        && stack_inputs_changed.is_empty()
        && !ui_stack.uinodes.is_empty()
    {
        return;
    }
    ui_stack.partition.clear();
    ui_stack.uinodes.clear();
    visited_root_nodes.clear();

    for (id, maybe_global_zindex, maybe_zindex) in root_node_query.iter_many(ui_root_nodes.iter()) {
        root_nodes.push((
            id,
            (
                maybe_global_zindex.map(|zindex| zindex.0).unwrap_or(0),
                maybe_zindex.map(|zindex| zindex.0).unwrap_or(0),
            ),
        ));
        visited_root_nodes.insert(id);
    }

    for (id, global_zindex, maybe_zindex) in zindex_global_node_query.iter() {
        if visited_root_nodes.contains(&id) {
            continue;
        }

        root_nodes.push((
            id,
            (
                global_zindex.0,
                maybe_zindex.map(|zindex| zindex.0).unwrap_or(0),
            ),
        ));
    }

    root_nodes.sort_by_key(|(_, z)| *z);

    for (root_entity, _) in root_nodes.drain(..) {
        let start = ui_stack.uinodes.len();
        update_uistack_recursive(
            &mut cache,
            root_entity,
            &ui_children,
            &zindex_query,
            &mut ui_stack.uinodes,
        );
        let end = ui_stack.uinodes.len();
        ui_stack.partition.push(start..end);
    }

    for (i, entity) in ui_stack.uinodes.iter().enumerate() {
        if let Ok(mut stack_index) = update_query.get_mut(*entity) {
            stack_index.set_if_neq(ComputedStackIndex(i as u32));
        }
    }
}

fn update_uistack_recursive(
    cache: &mut ChildBufferCache,
    node_entity: Entity,
    ui_children: &UiChildren,
    zindex_query: &Query<Option<&ZIndex>, (With<ComputedStackIndex>, Without<GlobalZIndex>)>,
    ui_stack: &mut Vec<Entity>,
) {
    ui_stack.push(node_entity);

    let mut child_buffer = cache.pop();
    child_buffer.extend(
        ui_children
            .iter_ui_children(node_entity)
            .filter_map(|child_entity| {
                zindex_query
                    .get(child_entity)
                    .ok()
                    .map(|zindex| (child_entity, zindex.map(|zindex| zindex.0).unwrap_or(0)))
            }),
    );
    child_buffer.sort_by_key(|k| k.1);
    for (child_entity, _) in child_buffer.drain(..) {
        update_uistack_recursive(cache, child_entity, ui_children, zindex_query, ui_stack);
    }
    cache.push(child_buffer);
}

#[cfg(test)]
mod tests {
    use bevy_ecs::{
        component::Component,
        schedule::Schedule,
        system::Commands,
        world::{CommandQueue, World},
    };

    use bevy_math::Vec2;

    use crate::{
        ComputedNode, GlobalZIndex, Node, UiGlobalTransform, UiStack, UiTransform, Val, Val2,
        ZIndex,
    };

    use super::ui_stack_system;

    #[derive(Component, PartialEq, Debug, Clone)]
    struct Label(&'static str);

    fn node_with_global_and_local_zindex(
        name: &'static str,
        global_zindex: i32,
        local_zindex: i32,
    ) -> (Label, Node, GlobalZIndex, ZIndex) {
        (
            Label(name),
            Node::default(),
            GlobalZIndex(global_zindex),
            ZIndex(local_zindex),
        )
    }

    fn node_with_global_zindex(
        name: &'static str,
        global_zindex: i32,
    ) -> (Label, Node, GlobalZIndex) {
        (Label(name), Node::default(), GlobalZIndex(global_zindex))
    }

    fn node_with_zindex(name: &'static str, zindex: i32) -> (Label, Node, ZIndex) {
        (Label(name), Node::default(), ZIndex(zindex))
    }

    fn node_without_zindex(name: &'static str) -> (Label, Node) {
        (Label(name), Node::default())
    }

    /// Tests the UI Stack system.
    ///
    /// This tests for siblings default ordering according to their insertion order, but it
    /// can't test the same thing for UI roots. UI roots having no parents, they do not have
    /// a stable ordering that we can test against. If we test it, it may pass now and start
    /// failing randomly in the future because of some unrelated `bevy_ecs` change.
    #[test]
    fn test_ui_stack_system() {
        let mut world = World::default();
        world.init_resource::<UiStack>();

        let mut queue = CommandQueue::default();
        let mut commands = Commands::new(&mut queue, &world);
        commands.spawn(node_with_global_zindex("0", 2));

        commands
            .spawn(node_with_zindex("1", 1))
            .with_children(|parent| {
                parent
                    .spawn(node_without_zindex("1-0"))
                    .with_children(|parent| {
                        parent.spawn(node_without_zindex("1-0-0"));
                        parent.spawn(node_without_zindex("1-0-1"));
                        parent.spawn(node_with_zindex("1-0-2", -1));
                    });
                parent.spawn(node_without_zindex("1-1"));
                parent
                    .spawn(node_with_global_zindex("1-2", -1))
                    .with_children(|parent| {
                        parent.spawn(node_without_zindex("1-2-0"));
                        parent.spawn(node_with_global_zindex("1-2-1", -3));
                        parent
                            .spawn(node_without_zindex("1-2-2"))
                            .with_children(|_| ());
                        parent.spawn(node_without_zindex("1-2-3"));
                    });
                parent.spawn(node_without_zindex("1-3"));
            });

        commands
            .spawn(node_without_zindex("2"))
            .with_children(|parent| {
                parent
                    .spawn(node_without_zindex("2-0"))
                    .with_children(|_parent| ());
                parent
                    .spawn(node_without_zindex("2-1"))
                    .with_children(|parent| {
                        parent.spawn(node_without_zindex("2-1-0"));
                    });
            });

        commands.spawn(node_with_global_zindex("3", -2));

        queue.apply(&mut world);

        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);

        let mut query = world.query::<&Label>();
        let ui_stack = world.resource::<UiStack>();
        let actual_result = ui_stack
            .uinodes
            .iter()
            .map(|entity| query.get(&world, *entity).unwrap().clone())
            .collect::<Vec<_>>();
        let expected_result = vec![
            (Label("1-2-1")), // GlobalZIndex(-3)
            (Label("3")),     // GlobalZIndex(-2)
            (Label("1-2")),   // GlobalZIndex(-1)
            (Label("1-2-0")),
            (Label("1-2-2")),
            (Label("1-2-3")),
            (Label("2")),
            (Label("2-0")),
            (Label("2-1")),
            (Label("2-1-0")),
            (Label("1")), // ZIndex(1)
            (Label("1-0")),
            (Label("1-0-2")), // ZIndex(-1)
            (Label("1-0-0")),
            (Label("1-0-1")),
            (Label("1-1")),
            (Label("1-3")),
            (Label("0")), // GlobalZIndex(2)
        ];
        assert_eq!(actual_result, expected_result);

        // Test partitioning
        let last_part = ui_stack.partition.last().unwrap();
        assert_eq!(last_part.len(), 1);
        let last_entity = ui_stack.uinodes[last_part.start];
        assert_eq!(*query.get(&world, last_entity).unwrap(), Label("0"));

        let actual_result = ui_stack.uinodes[ui_stack.partition[4].clone()]
            .iter()
            .map(|entity| query.get(&world, *entity).unwrap().clone())
            .collect::<Vec<_>>();
        let expected_result = vec![
            (Label("1")), // ZIndex(1)
            (Label("1-0")),
            (Label("1-0-2")), // ZIndex(-1)
            (Label("1-0-0")),
            (Label("1-0-1")),
            (Label("1-1")),
            (Label("1-3")),
        ];
        assert_eq!(actual_result, expected_result);
    }

    #[test]
    fn test_with_equal_global_zindex_zindex_decides_order() {
        let mut world = World::default();
        world.init_resource::<UiStack>();

        let mut queue = CommandQueue::default();
        let mut commands = Commands::new(&mut queue, &world);
        commands.spawn(node_with_global_and_local_zindex("0", -1, 1));
        commands.spawn(node_with_global_and_local_zindex("1", -1, 2));
        commands.spawn(node_with_global_and_local_zindex("2", 1, 3));
        commands.spawn(node_with_global_and_local_zindex("3", 1, -3));
        commands
            .spawn(node_without_zindex("4"))
            .with_children(|builder| {
                builder.spawn(node_with_global_and_local_zindex("5", 0, -1));
                builder.spawn(node_with_global_and_local_zindex("6", 0, 1));
                builder.spawn(node_with_global_and_local_zindex("7", -1, -1));
                builder.spawn(node_with_global_zindex("8", 1));
            });

        queue.apply(&mut world);

        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);

        let mut query = world.query::<&Label>();
        let ui_stack = world.resource::<UiStack>();
        let actual_result = ui_stack
            .uinodes
            .iter()
            .map(|entity| query.get(&world, *entity).unwrap().clone())
            .collect::<Vec<_>>();

        let expected_result = vec![
            (Label("7")),
            (Label("0")),
            (Label("1")),
            (Label("5")),
            (Label("4")),
            (Label("6")),
            (Label("3")),
            (Label("8")),
            (Label("2")),
        ];

        assert_eq!(actual_result, expected_result);

        assert_eq!(ui_stack.partition.len(), expected_result.len());
        for (i, part) in ui_stack.partition.iter().enumerate() {
            assert_eq!(*part, i..i + 1);
        }
    }

    /// A frame on which nothing that orders the stack changed (only a node's
    /// transform, its global transform or its size) leaves the stack as it
    /// is; a changed `ZIndex` orders it again.
    #[test]
    fn a_frame_without_stack_inputs_skips_the_stack() {
        let mut world = World::default();
        world.init_resource::<UiStack>();
        let a = world.spawn(node_without_zindex("a")).id();
        let b = world.spawn(node_without_zindex("b")).id();
        let root = world
            .spawn(node_without_zindex("root"))
            .add_children(&[a, b])
            .id();

        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, vec![root, a, b]);

        // A sentinel order: any run would put it back.
        world.resource_mut::<UiStack>().uinodes.reverse();
        schedule.run(&mut world);
        assert_eq!(
            world.resource::<UiStack>().uinodes,
            vec![b, a, root],
            "clean frame"
        );

        world.get_mut::<UiTransform>(a).unwrap().translation = Val2::px(5., 0.);
        *world.get_mut::<UiGlobalTransform>(a).unwrap() = UiGlobalTransform::from_xy(5., 0.);
        world.get_mut::<ComputedNode>(a).unwrap().size = Vec2::splat(3.);
        world.get_mut::<Node>(a).unwrap().width = Val::Px(3.);
        schedule.run(&mut world);
        assert_eq!(
            world.resource::<UiStack>().uinodes,
            vec![b, a, root],
            "moved and resized"
        );

        world.entity_mut(b).insert(ZIndex(-1));
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, vec![root, b, a]);
    }

    /// The stack rebuilds for each hierarchy change and skips a parent
    /// change outside the UI, with the plugin's observers and without them.
    #[test]
    fn hierarchy_changes_reach_the_stack() {
        for observed in [true, false] {
            hierarchy_changes_reach_the_stack_with(observed);
        }
    }

    fn hierarchy_changes_reach_the_stack_with(observed: bool) {
        let mut world = World::default();
        world.init_resource::<UiStack>();
        if observed {
            world.init_resource::<super::UiStackStructureChanged>();
            world.add_observer(super::note_node_added);
            world.add_observer(super::note_child_of_inserted);
        }
        let a = world.spawn(node_without_zindex("a")).id();
        let b = world.spawn(node_without_zindex("b")).id();
        let root = world
            .spawn(node_without_zindex("root"))
            .add_children(&[a, b])
            .id();
        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);
        assert_eq!(world.resource::<UiStack>().uinodes, vec![root, a, b]);

        // Adds a sentinel entry only a rebuild drops, runs a frame and reports
        // whether it rebuilt.
        let mut rebuilt = |world: &mut World| {
            world
                .resource_mut::<UiStack>()
                .uinodes
                .push(bevy_ecs::entity::Entity::PLACEHOLDER);
            schedule.run(world);
            let uinodes = &mut world.resource_mut::<UiStack>().uinodes;
            let kept = uinodes.last() == Some(&bevy_ecs::entity::Entity::PLACEHOLDER);
            if kept {
                uinodes.pop();
            }
            !kept
        };
        assert!(!rebuilt(&mut world), "clean frame");

        // Reparented: b under a.
        world.entity_mut(a).add_children(&[b]);
        assert!(rebuilt(&mut world), "reparented");
        assert_eq!(world.resource::<UiStack>().uinodes, vec![root, a, b]);
        assert!(!rebuilt(&mut world), "clean after reparent");
        // Back under root, then reordered in place: no `ChildOf` event, the
        // `Children` scan sees it.
        world.entity_mut(root).add_children(&[b]);
        assert!(rebuilt(&mut world), "reparented back");
        world.entity_mut(root).insert_children(0, &[b]);
        assert!(rebuilt(&mut world), "reordered in place");
        assert_eq!(world.resource::<UiStack>().uinodes, vec![root, b, a]);
        // A new child.
        let c = world.spawn(node_without_zindex("c")).id();
        world.entity_mut(root).add_children(&[c]);
        assert!(rebuilt(&mut world), "spawned");
        assert_eq!(world.resource::<UiStack>().uinodes, vec![root, b, a, c]);
        // A new root: no parent's children change, only the node arrives.
        let d = world.spawn(node_without_zindex("d")).id();
        assert!(rebuilt(&mut world), "a new root");
        assert!(world.resource::<UiStack>().uinodes.contains(&d));
        // A late `Node` on an entity that already had a `ZIndex`: no new
        // `ZIndex`, only the node.
        let late = world.spawn(ZIndex(2)).id();
        assert!(!rebuilt(&mut world), "a ZIndex alone");
        world.entity_mut(late).insert(Node::default());
        assert!(rebuilt(&mut world), "a late Node");
        assert!(world.resource::<UiStack>().uinodes.contains(&late));
        // Removed and added again: its `ZIndex` and stack index stay.
        world.entity_mut(late).remove::<Node>();
        assert!(rebuilt(&mut world), "a removed Node");
        assert!(!world.resource::<UiStack>().uinodes.contains(&late));
        world.entity_mut(late).insert(Node::default());
        assert!(rebuilt(&mut world), "a Node added again");
        assert!(world.resource::<UiStack>().uinodes.contains(&late));
        // A root parented to a non-UI entity stops being a root: only that
        // entity's children change.
        let scope = world.spawn_empty().id();
        world.entity_mut(scope).add_children(&[late]);
        assert!(rebuilt(&mut world), "a root under a non-UI parent");
        assert!(!world.resource::<UiStack>().uinodes.contains(&late));
        // A parent change outside the UI is no stack input.
        let parent = world.spawn_empty().id();
        let piece = world.spawn_empty().id();
        world.entity_mut(parent).add_children(&[piece]);
        assert!(!rebuilt(&mut world), "a non-UI reparent");
    }
}
