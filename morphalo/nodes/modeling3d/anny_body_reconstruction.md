# Anny body reconstruction — regional fitting and modifier schedule

`fit_body` refines the pose and body shape estimated by `fit_skeleton` against an aligned 3D pointmap. This specification defines which parameters each pass can change, which visible surfaces provide evidence for those changes and how the solver protects previously fitted regions.

## Skeletal initialization and surface contact

The first skeletal fit constrains projected COCO joints against MediaPipe pixels and hip-relative 3D landmarks. `align_surfaces` then establishes the observation scale and camera placement. Only after this conversion can `refine_skeleton_depth` compare absolute camera depths. It runs before sampling the cloud or building a visibility grid.

A landmark identifies an image ray. Its measured depth usually describes skin or clothing in front of the joint centre. Use two complementary residuals. The projected Anny joint approaches the observed landmark in XY. The anterior mesh surface along the current Anny joint ray approaches the measured surface depth at the MediaPipe landmark. Keeping these rays distinct until reprojection converges allows a displaced arm to receive a depth signal even when the observed ray misses it.

| Stage | Additional anchors | Additional controls | Updates |
|---|---|---|---|
| D0 | Shoulders and hips | Placement, root, pelvis, spine, clavicles, shoulder girdle, shoulder and hip widths, torso length | 16 |
| D1 | Elbows and knees | Upper arm and thigh rotations and lengths | 24 |
| D2 | Wrists and ankles | Forearm and lower leg rotations and lengths | 24 |
| D3 | Eyes, ears, nose, heels, toes and hand directions | Neck, head, wrists and feet | 24 |

The landmark pass (S0–S2) and the depth pass (D0–D3) both activate the left and right shoulder girdles at stage zero. The rig chain runs from `spine01` through `clavicle` and `shoulder01` to `upperarm01`. The two parents reposition the shoulder pivot. The humerus rotates around that pivot from S1 or D1 onwards. The surface fit assigns both parents to the trunk in G0 and the humerus to G1. P1 allows all three to adjust together.

D3 retains the twelve body contacts. Face and foot landmarks supply pixel constraints only. Reliable wrist-to-finger directions constrain hand orientation without changing finger articulation. Compare `distal_before_px` and `distal_after_px` across the depth pass. Each progress bar remains visible with elapsed time, counting the incoming evaluation as well as updates.

Each stage carries forward the lowest loss from the preceding stage. Body composition and camera intrinsics remain fixed. Convert pixels to approximate mesh units using the median observed anchor depth and geometric mean focal length. Apply a robust penalty to each error and regularize cumulative corrections around the incoming skeleton. Cap joint corrections at 0.4 radians and skeletal modifier increments at 0.1.

Use the median of at least five valid depths in a 5 by 5 crop neighborhood. Require visibility of at least 0.65 and presence of at least 0.5. Reject a local 20th to 80th percentile span of 0.08 mesh units or more. An excluded depth may still supply a valid 2D landmark. With no reliable depth, preserve the aligned body. These heuristics cannot identify clothing or all occlusions.

Filter triangles by adjacent skinning regions and anatomical side. Use the closest 256 eligible triangle centres to each 3D joint. Interpolate the front intersection with perspective correction. If the ray misses, use the closest projected corner from that neighborhood. Recompute the selected surface point at every evaluation and hold its interpolation weights fixed during backpropagation.

Both skeletal fits display stage progress in interactive terminals. In `debug.source_views`, inspect `skeleton.depth_refinement` for target depths and per-anchor errors before and after the second fit. Positive `dz` means the mesh surface lies behind the observation. The registration polygon refers to the first fit. Initial pose and alignment overlays use the refined body passed to the surface optimizer.

## Why fit the body in three passes?

A narrow thigh in the fitted mesh can result from a small circumference, a misplaced hip or an error in the depth of the pointmap. Changing global weight before correcting the hip can spread a local alignment error across the body. Conversely, fitting each limb in isolation can leave a collection of local corrections that a single change in body composition would explain.

| Pass | Question | Surface used for fitting | Pointmap depth | Voxel resolutions |
|---|---|---|---|---|
| P0 · Structure | Where are the joints and how large are the segments? | Cumulative regions | Fixed | 16, 32, 64, 128 |
| P1 · Constitution | Which global proportions and body composition explain the assembled shape? | Whole visible body | Fixed | 32, 64, 128 |
| P2 · Detail | Which local differences remain after the global fit? | Cumulative regions | Fixed | 64, 128, 256 |

Start from the depth-refined skeleton and aligned pointmap. Use the same global voxel pyramid throughout. At each resolution in P0 and P2, expand the anatomical surface in four stages. Each stage inherits the best body from its predecessor. Frozen parameters keep their accepted values until their group becomes eligible again.

| Stage | Newly active regions | G0 rate | G1 rate | G2 rate | G3 rate |
|---|---|---:|---:|---:|---:|
| G0 | Trunk | 1 | — | — | — |
| G1 | Head, upper arms and thighs | 0.5 | 1 | — | — |
| G2 | Forearms and lower legs | 0.25 | 0.5 | 1 | — |
| G3 | Hands and feet | 0.125 | 0.25 | 0.5 | 1 |

Multiply the eligible rates in the modifier schedule by these factors. Earlier joints remain adjustable because an elbow residual can indicate a shoulder error. Reducing the rate limits drift without imposing a separate constraint on completed surfaces. Restart at G0 at each finer resolution. P1 uses one global stage with no anatomical decay.

### P0 · Fit from the trunk outwards

Fit the pelvis and thorax together. Moving either changes the reference frame for several limbs. Work down each chain so that changes in segment length occur before fitting the distal endpoint. Fit both sides together with independent rotations and shared bilateral shape coefficients. The same increment is applied to both sides, preserving any asymmetry in the input. This lets the better observed side inform the other side.

Hold global phenotypes at their incoming values (normally 0.5). Allow `cupsize` to change in the trunk fit. A stage with no usable pairs retains its incoming state.

### P1 · Fit the whole visible body

Remove regional restrictions. Optimize `gender`, `weight`, `muscle` and `proportions` together with `cupsize` and `firmness`. Allow smaller corrections to pose, segment lengths and regional volumes. For example, increasing global weight may require reducing the local thigh fat added in P0.

Anny scales the contribution of the breast blendshapes with `gender`. At the male endpoint, changing `cupsize` or `firmness` alone has no effect. Keep these controls available together in P1. Treat the fitted values as geometric coefficients. A single observed surface cannot uniquely identify fat and muscle composition.

### P2 · Refine against a fixed target

Keep `weight`, `muscle`, `proportions` and skeletal lengths at their accepted P1 values. Refine local contours, breast shape, muscle definition, knee alignment and digits as their regions enter the fit. The existing schedules for `cupsize` and `firmness` still apply.

### How gender changes during refinement

Anny uses `gender` as a continuous shape coefficient. P0 preserves its incoming value. P1 optimizes it on the whole body at the same rate as the other three constitution controls. In P2, repeat the following sequence at resolutions 64, 128 and 256.

| Stage | Surface contributing to the objective | Initial Adam rate for `body.gender` |
|---|---|---:|
| G0 | Trunk | Frozen at the last accepted value |
| G1 | Add head, upper arms and thighs | 0.003 |
| G2 | Add forearms and lower legs | 0.0015 |
| G3 | Add hands and feet | 0.00075 |

G1 is the first stage where both the torso and thighs contribute evidence. Waiting until then reduces the risk that the chest alone drives this whole-body coefficient. Anny still deforms the entire mesh. A change that improves the active surface can worsen an area outside the current mask. G3 evaluates the complete surface again.

The table assumes the default `learning_rate=0.01`. Multiply the rates by `learning_rate / 0.01` for other settings. A plateau restart can halve the rate within a stage. The decay changes Adam's step size. It adds no preference for a particular coefficient value. Returning to G0 freezes the latest value without undoing previous updates.

### Reading a checkpoint

For each entry in `debug.source_views[].surface_levels`, inspect these fields together.

- `learning_rates["body.gender"]` gives the starting rate when the coefficient is trainable. An absent key means it is frozen.
- `phenotype_values["gender"]` gives the absolute value after restoring the best checkpoint.
- `phenotype_delta["gender"]` gives the change from the beginning of this stage. A zero delta can also mean the incoming checkpoint won.
- `initial_loss` and `best_loss` show the objective components within this stage. Compare them within the same stage because the surface mask, candidate set and sampling resolution can change.

For example, if G3 accepts 0.56 at resolution 64, G0 at 128 reports 0.56 with zero delta. If G1 then accepts 0.58, its delta is +0.02. The solver uses the geometric objective to choose between these values. The difference from the original phenotype carries no penalty.

## From skinning weights to observation regions

| Order | Region | Bone families contributing vertices | Main pose controls |
|---|---|---|---|
| 1 | `trunk` | root, pelvis, spine, clavicle, shoulder | Root orientation, XYZ translation, spine, shoulder girdle |
| 2 | `head` | neck, head, eye | Neck and head |
| 3 | `upperlegs` | upperleg | Hips |
| 4 | `lowerlegs` | lowerleg | Knees |
| 5 | `feet` | foot, toe | Ankles, then toes |
| 6 | `upperarms` | upperarm | Humerus rotations |
| 7 | `lowerarms` | lowerarm | Elbows and forearm rotation |
| 8 | `hands` | wrist, metacarpal, finger | Wrists, then fingers |

For each vertex, sum `vertex_bone_weights` by region using `vertex_bone_indices` and `bone_labels`. Assign the vertex to the largest regional sum, breaking ties in table order. Include numbered segments and both side suffixes. Report unmapped bones carrying positive weights. Verify that masks are disjoint and their union covers the mesh. Cache masks with the model, since changing the rig or topology can change the assignment.

The inspected Anny rig has 13,718 vertices, of which 8,589 have multiple bone influences. All have positive total weight. These counts are a reference for this rig only. The masks define where to measure error. A modifier can still move vertices outside its observation region, especially when it changes the length of a limb.

## Surface selection and objective

1. At entry to each nonempty pass (P0, P1, P2), compute one full-body z-buffer from the accepted incoming mesh. Inactive limbs can occlude the trunk. Expand the front layer once with vertices sharing a voxel with a supported front vertex, using the finest available grid in this pass. A coarse selection grid could keep hidden surfaces in the fit across all finer levels. Record this grid as `selection_resolution`.
2. Keep both sets of vertex IDs through all resolutions, stages and retries of the pass. Intersect each set with the cumulative anatomical mask. Recompute positions and projections with gradients at every step. The fixed front layer stabilizes reverse fallback during small updates. It can become stale after a large pose change. Newly exposed vertices outside both sets must wait for the next pass to participate in Chamfer. Containment still sees every active vertex.
3. For each selected vertex, choose the closest observation among its own voxel and 26 neighbors. Partial stages omit unsupported vertices. G3 and P1 search the entire observation for unmatched vertices. Recompute indices without gradients and differentiate through the selected coordinates.
4. Compute separate directional means over supported rows. The reverse direction uses the same local pairs. For whole-body fallback only front vertices can attract unmatched observations.

`align_surfaces` calibrates the pointmap once. All stages at a resolution use the same samples and voxel grid. The optimizer adjusts the mannequin root in XYZ. Motion along Z changes both depth and apparent size under perspective projection. Intrinsics remain fixed. Diagnostic records store the accepted camera-space position as `root_translation`. Both sets of overlays use the same aligned observations and rotation pivot.

### Loss and containment

Combine mean squared forward and reverse distances F and R as `2 * (F + w * R) / (1 + w)` and divide by squared cloud extent. `REVERSE_CHAMFER_WEIGHT` sets w. Zero skips the reverse search and one gives the symmetric sum. Weight the raw diagnostic terms using XY_CONTAINMENT_WEIGHT and Z_CONTAINMENT_WEIGHT. With the current defaults and orientation disabled:

```text
total = chamfer + 5.0 * xy + 2.5 * z
```

The skeletal fit supplies an initial configuration. Surface fitting assigns no cost to the magnitude of the cumulative anthropometric or rotation increments. This allows measurements such as hip width to depart from inaccurate skeletal estimates. Anny coefficient bounds and the 0.6 radian bound on each non-root rotation correction still apply. The earlier landmark and depth fits retain their own regularization.

The optional projected orientation penalty is disabled by default. With `orientation_weight=0`, the solver skips its regressor and records zero for `orientation`. An explicit positive weight adds this term to the total.

Both penalties average over **all** vertices in the active union, including occluded vertices. Subtract the crop origin from projected pixels before sampling the dense images. Neither penalty attracts an interior vertex toward a boundary.

- XY containment samples the exterior distance to the original silhouette. Allow one pixel, convert the remaining distance to mesh units using detached vertex depth divided by the geometric mean focal length, normalize by cloud extent and square. Extend the penalty beyond the crop so distant vertices retain an inward gradient.
- Z containment samples aligned foreground depth before downsampling. Penalize vertices closer to the camera than the observation by more than 0.003 times cloud extent. Square the excess normalized by extent. Ignore invalid interpolation neighborhoods and pixels outside the crop. This term requires fixed observations.

Inspect the separate `xy` and `z` components in the initial and best losses.

Voxel proximity can confuse a hand with a nearby hip. Neither a low Chamfer nor high coverage proves anatomical correspondence or rules out self-intersection. Inspect contact areas from multiple angles.

## Acceptance, rollback and early stopping

**Retain the lowest total loss within each stage.** Coverage never ranks checkpoints, vetoes an update or triggers a restart. Partial stages use current-grid coverage for diagnostics and stop on the first plateau after the minimum updates. Their default patience is five updates.

For whole-body stages (G3 and P1), use the following procedure.

1. Evaluate the incoming state as step zero. Save all active parameters
   whenever total loss decreases.
2. Count phase-front vertices whose current cells contain observations on the next
   grid. After the minimum update count, advance early if the retained
   checkpoint reaches 90% coverage. At the final resolution, current-grid
   coverage is diagnostic only.
3. On a loss plateau, restore the minimum-loss state and halve learning
   rates, up to three retries within the same budget. Small improvements
   accumulate towards the relative threshold for resetting patience.
4. Restore the best state on exit. Each level starts a fresh comparison
   because samples and search neighborhoods can change even with fixed vertex IDs.

### Progress display

In a terminal, each pass displays a tqdm bar counting completed
stage-resolution pairs. The default pyramid gives 16 for P0, 3 for P1
and 12 for P2. The suffix shows the stage, resolution, current update
against its budget and best loss. A skipped level still counts as processed.
Use `fit_body(show_progress=False)` to disable the display or pass `True`
to force it when output is redirected.

## Modifier schedule

Read the diagnostic group names as anatomical effects in the reference pose. A raised arm or a rotated torso can project these axes in any direction. The names refer to the model, not to the image.

- Shoulder span, hip span and torso width start in G0 at a base rate of 0.005. P1 retains that rate to reconcile both limb chains. P2 uses a quarter rate. Torso and hip depth and the mixed-axis circumferences keep their quarter rates in both P1 and P2.
- Limb width starts at 0.005 when the segment first enters the surface objective (G1 or G2). Depth and axial scale start at resolution 64 at one quarter of 0.003. P2 freezes axial scale. The separate length measurements keep their existing thresholds.
- On the reference mesh, increasing horizontal arm scale by 0.1 lengthened the upper arm by about 7 mm and the forearm by about 6 mm. Vertical arm scale primarily changed thickness. For legs, horizontal scale controls width and vertical scale controls length. Both sides still share one increment per modifier.

The table specifies the activation resolution for each group of modifiers. A number enables a group from that resolution through the end of the pass. An explicit factor after the resolution scales the base rate. A bare resolution uses 1.0. A dash holds the incoming value. Learning rates and stopping thresholds require empirical calibration. The region column applies to P0 and P2. All enabled P1 controls use the whole visible body.

Each `ShapeGroup` names its anatomical owner, base learning rate and Anny labels. Its `phases` dictionary maps phase names to rules. An omitted phase keeps the accepted coefficients frozen. The order of execution comes from `_PASSES`, independently of dictionary order.

`ShapeGroup.rate()` looks up the current phase by name. Each entry holds an immutable `PhaseRate(min_resolution, multiplier=1.0)` or `None`. For example, `PhaseRate(64, multiplier=0.25)` enables the group at 64 and above. Changing only the multiplier to 0.1 leaves the activation threshold unchanged. The factor does not accumulate across resolutions.

The initial Adam rate for an eligible stage is the group base rate multiplied by the global scale, the anatomical decay and the phase multiplier. Plateau handling can subsequently reduce that rate. A frozen phase keeps the previous checkpoint.

The eleven phenotype inputs comprise the four body controls, `cupsize`, `firmness` and the five fixed phenotypes below. All other inventory entries are local changes. Each left/right pair shares a shape value. Joint rotations remain independent.

| Region | P0 | P1 | P2 | Controls |
|---|---|---|---|---|
| body | — | 32 | 64 from G1 | `gender` |
| body | — | 32 | — | `muscle`, `proportions`, `weight` |
| trunk | 16 | 32 | 64 × 0.25 | `measure-shoulder-dist-incr` |
| trunk | 16 | 32 | 64 × 0.25 | `hip-scale-horiz-incr` |
| trunk | 16 | 32 | 64 × 0.25 | `torso-scale-horiz-incr` |
| trunk | 16 | 32 × 0.25 | 64 × 0.25 | `torso-scale-depth-incr` |
| trunk | 16 | 32 × 0.25 | 64 × 0.25 | `hip-scale-depth-incr` |
| trunk | 16 | 32 × 0.25 | 64 × 0.25 | `measure-bust-circ-incr`, `measure-underbust-circ-incr`, `measure-waist-circ-incr`, `measure-hips-circ-incr` |
| trunk | 32 × 0.25 | 32 × 0.25 | — | `torso-scale-vert-incr` |
| trunk | 64 × 0.25 | 64 × 0.25 | — | `hip-scale-vert-incr`, `hip-waist-up`, `measure-napetowaist-dist-incr`, `measure-waisttohip-dist-incr` |
| trunk | 32 | 32 × 0.25 | 64 | `measure-frontchest-dist-incr`, `torso-vshape-incr` |
| trunk | 32 | 32 × 0.25 | 64 | `buttocks-volume-incr`, `pelvis-tone-incr` |
| trunk | 32 | 32 × 0.25 | 64 | `stomach-tone-incr` |
| trunk | 32 | 32 | 64 | `cupsize` |
| trunk | — | — | 128 | `breast-dist-incr`, `breast-point-incr`, `breast-trans-up`, `breast-volume-vert-up` |
| trunk | — | — | 128 | `torso-muscle-dorsi-incr`, `torso-muscle-pectoral-incr` |
| trunk | — | 64 | 64 | `firmness` |
| trunk | — | — | 256 | `stomach-navel-out`, `stomach-navel-up` |
| trunk | — | — | 128 × 0.25 | `hip-trans-up`, `torso-trans-forward` |
| head | 64 × 0.25 | 64 × 0.25 | — | `measure-neck-height-incr`, `neck-scale-vert-incr` |
| head | 32 | 32 × 0.25 | 64 | `measure-neck-circ-incr` |
| head | 64 × 0.25 | 64 × 0.25 | 64 × 0.25 | `neck-back-scale-depth-incr`, `neck-scale-depth-incr`, `neck-scale-horiz-incr` |
| head | — | — | 128 × 0.25 | `neck-trans-forward`, `neck-trans-up` |
| upperlegs | 16 | 32 × 0.25 | 64 × 0.25 | `measure-thigh-circ-incr` |
| upperlegs | 32 × 0.25 | 32 × 0.25 | — | `measure-upperleg-height-incr` |
| upperlegs | 32 | 32 × 0.25 | 64 | `l-upperleg-fat-incr`, `l-upperleg-muscle-incr`, `r-upperleg-fat-incr`, `r-upperleg-muscle-incr` |
| upperlegs | 16 | 32 | 64 | `l-upperleg-scale-horiz-incr`, `r-upperleg-scale-horiz-incr` |
| upperlegs | 64 × 0.25 | 64 × 0.25 | 64 × 0.25 | `l-upperleg-scale-depth-incr`, `r-upperleg-scale-depth-incr` |
| upperlegs | 64 × 0.25 | 64 × 0.25 | — | `l-upperleg-scale-vert-incr`, `r-upperleg-scale-vert-incr` |
| upperlegs | — | — | 128 | `l-leg-valgus-incr`, `r-leg-valgus-incr` |
| lowerlegs | 16 | 32 × 0.25 | 64 × 0.25 | `measure-calf-circ-incr` |
| lowerlegs | 32 × 0.25 | 32 × 0.25 | — | `measure-lowerleg-height-incr` |
| lowerlegs | 32 | 32 × 0.25 | 64 | `l-lowerleg-fat-incr`, `l-lowerleg-muscle-incr`, `measure-knee-circ-incr`, `r-lowerleg-fat-incr`, `r-lowerleg-muscle-incr` |
| lowerlegs | 16 | 32 | 64 | `l-lowerleg-scale-horiz-incr`, `r-lowerleg-scale-horiz-incr` |
| lowerlegs | 64 × 0.25 | 64 × 0.25 | 64 × 0.25 | `l-lowerleg-scale-depth-incr`, `r-lowerleg-scale-depth-incr` |
| lowerlegs | 64 × 0.25 | 64 × 0.25 | — | `l-lowerleg-scale-vert-incr`, `r-lowerleg-scale-vert-incr` |
| feet | 64 × 0.25 | 64 × 0.25 | 64 × 0.25 | `measure-ankle-circ-incr` |
| feet | 64 | 64 × 0.25 | 64 × 0.25 | `l-foot-scale-incr`, `r-foot-scale-incr` |
| feet | — | — | 128 | `l-foot-scale-depth-incr`, `l-foot-scale-horiz-incr`, `l-foot-scale-vert-incr`, `r-foot-scale-depth-incr`, `r-foot-scale-horiz-incr` |
| feet | — | — | 128 | `r-foot-scale-vert-incr` |
| feet | — | — | 128 × 0.25 | `l-foot-trans-forward`, `l-foot-trans-out`, `r-foot-trans-forward`, `r-foot-trans-out` |
| upperarms | 16 | 32 × 0.25 | 64 × 0.25 | `measure-upperarm-circ-incr` |
| upperarms | 32 × 0.25 | 32 × 0.25 | — | `measure-upperarm-length-incr` |
| upperarms | 32 | 32 × 0.25 | 64 | `l-upperarm-fat-incr`, `l-upperarm-muscle-incr`, `r-upperarm-fat-incr`, `r-upperarm-muscle-incr` |
| upperarms | 16 | 32 | 64 | `l-upperarm-scale-vert-incr`, `r-upperarm-scale-vert-incr` |
| upperarms | 64 × 0.25 | 64 × 0.25 | 64 × 0.25 | `l-upperarm-scale-depth-incr`, `r-upperarm-scale-depth-incr` |
| upperarms | 64 × 0.25 | 64 × 0.25 | — | `l-upperarm-scale-horiz-incr`, `r-upperarm-scale-horiz-incr` |
| upperarms | — | — | 128 | `l-upperarm-shoulder-muscle-incr`, `r-upperarm-shoulder-muscle-incr` |
| lowerarms | 32 × 0.25 | 32 × 0.25 | — | `measure-lowerarm-length-incr` |
| lowerarms | 32 | 32 × 0.25 | 64 | `l-lowerarm-fat-incr`, `l-lowerarm-muscle-incr`, `r-lowerarm-fat-incr`, `r-lowerarm-muscle-incr` |
| lowerarms | 16 | 32 | 64 | `l-lowerarm-scale-vert-incr`, `r-lowerarm-scale-vert-incr` |
| lowerarms | 64 × 0.25 | 64 × 0.25 | 64 × 0.25 | `l-lowerarm-scale-depth-incr`, `r-lowerarm-scale-depth-incr` |
| lowerarms | 64 × 0.25 | 64 × 0.25 | — | `l-lowerarm-scale-horiz-incr`, `r-lowerarm-scale-horiz-incr` |
| hands | 64 × 0.25 | 64 × 0.25 | 64 × 0.25 | `measure-wrist-circ-incr` |
| hands | 64 | 64 × 0.25 | 64 × 0.25 | `l-hand-scale-incr`, `r-hand-scale-incr` |

### Pose and depth controls

Start trunk rotation and XYZ translation at P0 level 16. Activate the main joint rotations for each region at its first level. Allow reduced corrections in P1 and P2. Start finger and toe rotations at P2 level 128. The local translation modifiers in the inventory are shape controls, separate from joint rotations and camera translation.

### Controls held at their incoming values

Fixed phenotypes. Height overlaps with scale and segment lengths. Age and ancestry controls are outside this fit.

`african`, `age`, `asian`, `caucasian`, `height`

Excluded local controls. Finger articulation remains available separately.

`hip-trans-out`, `l-hand-fingers-diameter-incr`, `l-hand-fingers-distance-incr`, `l-hand-fingers-length-incr`, `neck-trans-out`, `r-hand-fingers-diameter-incr`, `r-hand-fingers-distance-incr`, `r-hand-fingers-length-incr`

Redundant controls. The table below records the alternatives selected for fitting.

`head-trans-up`, `l-foot-trans-up`, `l-hand-trans-out`, `lowerlegs-height-incr`, `r-foot-trans-up`, `r-hand-trans-out`, `torso-trans-up`, `upperlegs-height-incr`

The table reports cosine similarity between vertex displacement fields on the neutral mesh at modifier values of −1 and +1. Bilateral controls combine both sides. A magnitude near one indicates nearly parallel or opposite fields, so optimizing both controls can make their individual contributions difficult to distinguish.

| Frozen control | Scheduled alternative | At −1 | At +1 |
|---|---|---:|---:|
| `torso-trans-up` | `torso-scale-vert-incr` | 0.945 | 0.998 |
| `{l,r}-foot-trans-up` | `measure-lowerleg-height-incr` | −0.985 | −0.989 |
| `{l,r}-hand-trans-out` | `measure-lowerarm-length-incr` | 0.995 | 0.989 |
| `head-trans-up` | `measure-neck-height-incr` | 0.997 | 1.000 |
| `upperlegs-height-incr` | `measure-upperleg-height-incr` | ≈1 | 1 |
| `lowerlegs-height-incr` | `measure-lowerleg-height-incr` | 1 | 1 |

### Disabled controls and criteria for activation

| Control | Evidence needed before activation |
|---|---|
| `hip-trans-forward` | Check shoulder and knee displacement after reposing. |
| `torso-trans-out` | Separate persistent asymmetry from compensation for trunk tilt. |
| `neck-double-incr` | Distinguish the under-chin profile from neck flexion. |
| `bulge-incr` | Establish whether the observed surface provides a reliable local signal. |
| `stomach-pregnant-incr` | Evaluate explicit opt-in for a prominent abdomen. |

### Head and face controls reserved for separate reconstruction

<details>
<summary>128 frozen local modifiers</summary>

- `chin-bones-incr`, `chin-cleft-incr`, `chin-height-incr`, `chin-jaw-drop-incr`, `chin-prognathism-incr`, `chin-prominent-incr`
- `chin-width-incr`, `eyebrows-angle-up`, `eyebrows-trans-forward`, `eyebrows-trans-up`, `forehead-nubian-incr`, `forehead-scale-vert-incr`
- `forehead-temple-incr`, `forehead-trans-forward`, `head-age-incr`, `head-angle-out`, `head-back-scale-depth-incr`, `head-fat-incr`
- `head-scale-depth-incr`, `head-scale-horiz-incr`, `head-scale-vert-incr`, `head-trans-forward`, `head-trans-out`, `l-cheek-bones-incr`
- `l-cheek-inner-incr`, `l-cheek-trans-up`, `l-cheek-volume-incr`, `l-ear-flap-incr`, `l-ear-lobe-incr`, `l-ear-rot-forward`
- `l-ear-scale-depth-incr`, `l-ear-scale-incr`, `l-ear-scale-vert-incr`, `l-ear-shape-round`, `l-ear-shape-triangle`, `l-ear-trans-forward`
- `l-ear-trans-up`, `l-ear-wing-incr`, `l-eye-bag-height-incr`, `l-eye-bag-incr`, `l-eye-bag-out`, `l-eye-corner1-up`
- `l-eye-corner2-up`, `l-eye-epicanthus-out`, `l-eye-eyefold-angle-up`, `l-eye-eyefold-up`, `l-eye-height1-incr`, `l-eye-height2-incr`
- `l-eye-height3-incr`, `l-eye-push1-out`, `l-eye-push2-out`, `l-eye-scale-incr`, `l-eye-trans-out`, `l-eye-trans-up`
- `mouth-angles-up`, `mouth-cupidsbow-incr`, `mouth-cupidsbow-width-incr`, `mouth-dimples-out`, `mouth-laugh-lines-out`, `mouth-lowerlip-ext-up`
- `mouth-lowerlip-height-incr`, `mouth-lowerlip-middle-up`, `mouth-lowerlip-volume-incr`, `mouth-lowerlip-width-incr`, `mouth-philtrum-volume-incr`, `mouth-scale-depth-incr`
- `mouth-scale-horiz-incr`, `mouth-scale-vert-incr`, `mouth-trans-forward`, `mouth-trans-out`, `mouth-trans-up`, `mouth-upperlip-ext-up`
- `mouth-upperlip-height-incr`, `mouth-upperlip-middle-up`, `mouth-upperlip-volume-incr`, `mouth-upperlip-width-incr`, `nose-base-up`, `nose-compression-uncompress`
- `nose-curve-convex`, `nose-flaring-incr`, `nose-greek-incr`, `nose-hump-incr`, `nose-nostrils-angle-up`, `nose-nostrils-width-incr`
- `nose-point-up`, `nose-point-width-incr`, `nose-scale-depth-incr`, `nose-scale-horiz-incr`, `nose-scale-vert-incr`, `nose-septumangle-incr`
- `nose-trans-forward`, `nose-trans-out`, `nose-trans-up`, `nose-volume-incr`, `nose-width1-incr`, `nose-width2-incr`
- `nose-width3-incr`, `r-cheek-bones-incr`, `r-cheek-inner-incr`, `r-cheek-trans-up`, `r-cheek-volume-incr`, `r-ear-flap-incr`
- `r-ear-lobe-incr`, `r-ear-rot-forward`, `r-ear-scale-depth-incr`, `r-ear-scale-incr`, `r-ear-scale-vert-incr`, `r-ear-shape-round`
- `r-ear-shape-triangle`, `r-ear-trans-forward`, `r-ear-trans-up`, `r-ear-wing-incr`, `r-eye-bag-height-incr`, `r-eye-bag-incr`
- `r-eye-bag-out`, `r-eye-corner1-up`, `r-eye-corner2-up`, `r-eye-epicanthus-out`, `r-eye-eyefold-angle-up`, `r-eye-eyefold-up`
- `r-eye-height1-incr`, `r-eye-height2-incr`, `r-eye-height3-incr`, `r-eye-push1-out`, `r-eye-push2-out`, `r-eye-scale-incr`
- `r-eye-trans-out`, `r-eye-trans-up`

</details>

## Validation and performance measurement

The full schedule has **31 stages** (4 × 4 in P0, 3 in P1 and 4 × 3 in P2). Runtime depends on the number of updates per level and the cost of each update. Regional searches reduce the candidate set, while mesh generation and visibility calculations still cover the whole body.

- For reproducible benchmarks, keep input images, hardware, precision and debug settings fixed. Warm up the model, measure end-to-end time and fitting time separately, and synchronize GPU work at timing boundaries.
- Record elapsed time, attempted updates, best step, stop reason, visible and matched counts, loss components, coverage and root position per pass, region and resolution.
- Compare frontal, 45° and lateral overlays at entry and after each pass. Check thigh width and depth, pelvis alignment, elbow direction and hand–hip contact. Inspect left and right sides separately even when they share shape controls.
- Verify that all three passes preserve the aligned pointmap and that rollback restores root placement. Compare runtime and geometry before reducing levels or changing sampling density.
