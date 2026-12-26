# Anny body reconstruction — regional fitting and modifier schedule

`fit_body` refines the pose and body shape estimated by `fit_skeleton` against an aligned 3D pointmap. This specification defines which parameters each pass can change, which visible surfaces provide evidence for those changes and how the solver protects previously fitted regions.

## Why fit the body in three passes?

A narrow thigh in the fitted mesh can result from a small circumference, a misplaced hip or an error in the depth of the pointmap. Changing global weight before correcting the hip can spread a local alignment error across the body. Conversely, fitting each limb in isolation can leave a collection of local corrections that a single change in body composition would explain.

| Pass | Question | Surface used for fitting | Pointmap depth | Voxel resolutions |
|---|---|---|---|---|
| P0 · Structure | Where are the joints and how large are the segments? | Cumulative regions | Fixed | 16, 32, 64, 128 |
| P1 · Constitution | Which global proportions and body composition explain the assembled shape? | Whole visible body | Fixed | 32, 64, 128 |
| P2 · Detail | Which local differences remain after the global fit? | Cumulative regions | Fixed | 64, 128, 256 |

Start from the pose, segment lengths and camera estimated by `fit_skeleton`, with the pointmap aligned to the mannequin. Use the same global voxel pyramid throughout. At each resolution in P0 and P2, expand the anatomical surface in four stages. Each stage inherits the best body from its predecessor. Frozen parameters keep their accepted values until their group becomes eligible again.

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

Remove regional restrictions. Optimize `gender`, `weight`, `muscle` and `proportions` together with `cupsize` and `firmness`. Allow smaller corrections to pose, segment lengths and regional volumes. For example, increasing global weight may require reducing the local thigh fat added in P0. A weak penalty on deviations of local modifiers from neutral can encourage this redistribution. Its strength needs validation.

Anny scales the contribution of the breast blendshapes with `gender`. At the male endpoint, changing `cupsize` or `firmness` alone has no effect. Keep these controls available together in P1. Treat the fitted values as geometric coefficients. A single observed surface cannot uniquely identify fat and muscle composition.

### P2 · Refine against a fixed target

Freeze the global constitution and skeletal lengths from P1. Repeat the P0 order with smaller pose and circumference updates. Fit local contours, breast shape, muscle definition, knee alignment and digits where the observations support them. Check for distal drift after each region because local changes can move endpoints. The final accepted state of P2 determines the fitted pose and shape.

## From skinning weights to observation regions

| Order | Region | Bone families contributing vertices | Main pose controls |
|---|---|---|---|
| 1 | `trunk` | root, pelvis, spine, clavicle, shoulder | Root orientation, XYZ translation, spine |
| 2 | `head` | neck, head, eye | Neck and head |
| 3 | `upperlegs` | upperleg | Hips |
| 4 | `lowerlegs` | lowerleg | Knees |
| 5 | `feet` | foot, toe | Ankles, then toes |
| 6 | `upperarms` | upperarm | Shoulders |
| 7 | `lowerarms` | lowerarm | Elbows and forearm rotation |
| 8 | `hands` | wrist, metacarpal, finger | Wrists, then fingers |

For each vertex, sum `vertex_bone_weights` by region using `vertex_bone_indices` and `bone_labels`. Assign the vertex to the largest regional sum, breaking ties in table order. Include numbered segments and both side suffixes. Report unmapped bones carrying positive weights. Verify that masks are disjoint and their union covers the mesh. Cache masks with the model, since changing the rig or topology can change the assignment.

The inspected Anny rig has 13,718 vertices, of which 8,589 have multiple bone influences. All have positive total weight. These counts are a reference for this rig only. The masks define where to measure error. A modifier can still move vertices outside its observation region, especially when it changes the length of a limb.

## Surface selection and objective

1. Evaluate the complete posed mesh and recompute global visibility at every step. A hand behind the torso must remain occluded even during the hand fit.
2. Restrict front vertices to the active union. Add vertices from the same union sharing a voxel with a locally supported front vertex. Adjacent voxels supply candidates for matching.
3. For each selected vertex, choose the closest observation among its own voxel and 26 neighbors. Partial stages omit unsupported vertices. G3 and P1 search the entire observation for unmatched vertices. Recompute indices without gradients and differentiate through the selected coordinates.
4. Compute one mean over supported vertices. Each contributes equally regardless of its stage. Unused observations exert no reverse attraction. This reduces pressure to fill loose clothing but can leave narrow limbs underconstrained.

By default `fit_body` holds the pointmap fixed after `align_surfaces`.
The same observation and voxel grid serve every region at a given resolution.
The root can move in XYZ during the trunk and whole-body fits. Moving it
along Z changes both depth and apparent size under perspective projection.
The returned `camera.translation` stores the accepted root position in
camera coordinates. The intrinsics remain fixed. Diagnostic records store
`root_translation`, `pointmap_scale` (1) and `pointmap_translation` (0).

For comparison, `fit_body(deform_pointmap=True)` fixes root Z at its input
value and enables one depth scale and one depth offset for the whole pointmap
during P0 and P1. P2 retains the accepted P1 transform. For aligned depth z and a fixed reference depth z₀, evaluate `z′ = z₀ + scale × (z − z₀) + offset`. Keep X and Y unchanged. Apply the correction to the original aligned samples each time to avoid accumulating it. Use the same transformed geometry for correspondence search, distances, coverage and debug views. Keep root depth fixed to avoid a second free depth offset.

### Loss and optional containment

Use twice the mean squared vertex-to-observation distance divided by squared cloud extent. The factor two approximates the scale of a symmetric sum when directional means are comparable. Add the pose, orientation, shape and observation priors and both enabled containment terms with unit coefficients.

The switches in `utils/anny_body_fitting.py` default to false. Both penalties average over **all** vertices in the active union, including occluded vertices. Subtract the crop origin from projected pixels before sampling the dense images. Neither penalty attracts an interior vertex toward a boundary.

- `XY_CONTAINMENT` samples the exterior distance to the original silhouette. Allow one pixel, convert the remaining distance to mesh units using detached vertex depth divided by the geometric mean focal length, normalize by cloud extent and square. Extend the penalty beyond the crop so distant vertices retain an inward gradient.
- `Z_CONTAINMENT` samples aligned foreground depth before downsampling. Penalize vertices closer to the camera than the observation by more than 0.003 times cloud extent. Square the excess normalized by extent. Ignore invalid interpolation neighborhoods and pixels outside the crop. This term requires fixed observations.

These tolerances are experimental. Compare both switches off, XY alone, Z alone and both on with the same input. Inspect the separate `xy` and `z` components in the initial and best losses.

Voxel proximity can confuse a hand with a nearby hip. Neither a low Chamfer nor high coverage proves anatomical correspondence or rules out self-intersection. Inspect contact areas from multiple angles.

## Acceptance, rollback and early stopping

**Retain the lowest total loss within each stage.** Coverage never ranks checkpoints, vetoes an update or triggers a restart. Partial stages use current-grid coverage for diagnostics and stop on the first plateau after the minimum updates. Their default patience is five updates.

For whole-body stages (G3 and P1), use the following procedure.

1. Evaluate the incoming state as step zero. Save all active parameters,
   including any depth correction, whenever total loss decreases.
2. Count visible vertices whose cells contain observations on the next
   grid. After the minimum update count, advance early if the retained
   checkpoint reaches 90% coverage. At the final resolution, current-grid
   coverage is diagnostic only.
3. On a loss plateau, restore the minimum-loss state and halve learning
   rates, up to three retries within the same budget. Small improvements
   accumulate towards the relative threshold for resetting patience.
4. Restore the best state on exit. Each level starts a fresh comparison
   because samples, visibility and search neighborhoods can change.

### Progress display

In a terminal, each pass displays a tqdm bar counting completed
stage-resolution pairs. The default pyramid gives 16 for P0, 3 for P1
and 12 for P2. The suffix shows the stage, resolution, current update
against its budget and best loss. A skipped level still counts as processed.
Use `fit_body(show_progress=False)` to disable the display or pass `True`
to force it when output is redirected.

## Modifier schedule

The table specifies the activation resolution for each group of modifiers. A number enables a group from that resolution through the end of the pass. A down arrow applies one quarter of the group learning rate. A dash holds the incoming value. Learning rates and stopping thresholds require empirical calibration. The region column applies to P0 and P2. All enabled P1 controls use the whole visible body.

The eleven phenotype inputs comprise the four body controls, `cupsize`, `firmness` and the five fixed phenotypes below. All other inventory entries are local changes. Each left/right pair shares a shape value. Joint rotations remain independent.

| Region | P0 | P1 | P2 | Controls |
|---|---|---|---|---|
| body | — | 32 | — | `gender`, `muscle`, `proportions`, `weight` |
| trunk | 16 | 32↓ | 64↓ | `hip-scale-depth-incr`, `measure-bust-circ-incr`, `measure-hips-circ-incr`, `measure-underbust-circ-incr`, `measure-waist-circ-incr` |
| trunk | 16 | 32↓ | 64↓ | `torso-scale-depth-incr`, `torso-scale-horiz-incr` |
| trunk | 32↓ | 32↓ | — | `hip-scale-horiz-incr`, `measure-shoulder-dist-incr`, `torso-scale-vert-incr` |
| trunk | 64↓ | 64↓ | — | `hip-scale-vert-incr`, `hip-waist-up`, `measure-napetowaist-dist-incr`, `measure-waisttohip-dist-incr` |
| trunk | 32 | 32↓ | 64 | `buttocks-volume-incr`, `measure-frontchest-dist-incr`, `pelvis-tone-incr`, `stomach-tone-incr`, `torso-vshape-incr` |
| trunk | 32 | 32 | 64 | `cupsize` |
| trunk | — | — | 128 | `breast-dist-incr`, `breast-point-incr`, `breast-trans-up`, `breast-volume-vert-up`, `torso-muscle-dorsi-incr` |
| trunk | — | — | 128 | `torso-muscle-pectoral-incr` |
| trunk | — | 64 | 64 | `firmness` |
| trunk | — | — | 256 | `stomach-navel-out`, `stomach-navel-up` |
| trunk | — | — | 128↓ | `hip-trans-up`, `torso-trans-forward` |
| head | 64↓ | 64↓ | — | `measure-neck-height-incr`, `neck-scale-vert-incr` |
| head | 32 | 32↓ | 64 | `measure-neck-circ-incr` |
| head | 64↓ | 64↓ | 64↓ | `neck-back-scale-depth-incr`, `neck-scale-depth-incr`, `neck-scale-horiz-incr` |
| head | — | — | 128↓ | `neck-trans-forward`, `neck-trans-up` |
| upperlegs | 16 | 32↓ | 64↓ | `measure-thigh-circ-incr` |
| upperlegs | 32↓ | 32↓ | — | `measure-upperleg-height-incr` |
| upperlegs | 32 | 32↓ | 64 | `l-upperleg-fat-incr`, `l-upperleg-muscle-incr`, `r-upperleg-fat-incr`, `r-upperleg-muscle-incr` |
| upperlegs | 64↓ | 64↓ | 64↓ | `l-upperleg-scale-depth-incr`, `l-upperleg-scale-horiz-incr`, `r-upperleg-scale-depth-incr`, `r-upperleg-scale-horiz-incr` |
| upperlegs | 64↓ | 64↓ | — | `l-upperleg-scale-vert-incr`, `r-upperleg-scale-vert-incr` |
| upperlegs | — | — | 128 | `l-leg-valgus-incr`, `r-leg-valgus-incr` |
| lowerlegs | 16 | 32↓ | 64↓ | `measure-calf-circ-incr` |
| lowerlegs | 32↓ | 32↓ | — | `measure-lowerleg-height-incr` |
| lowerlegs | 32 | 32↓ | 64 | `l-lowerleg-fat-incr`, `l-lowerleg-muscle-incr`, `measure-knee-circ-incr`, `r-lowerleg-fat-incr`, `r-lowerleg-muscle-incr` |
| lowerlegs | 64↓ | 64↓ | 64↓ | `l-lowerleg-scale-depth-incr`, `l-lowerleg-scale-horiz-incr`, `r-lowerleg-scale-depth-incr`, `r-lowerleg-scale-horiz-incr` |
| lowerlegs | 64↓ | 64↓ | — | `l-lowerleg-scale-vert-incr`, `r-lowerleg-scale-vert-incr` |
| feet | 64↓ | 64↓ | 64↓ | `measure-ankle-circ-incr` |
| feet | 64 | 64↓ | 64↓ | `l-foot-scale-incr`, `r-foot-scale-incr` |
| feet | — | — | 128 | `l-foot-scale-depth-incr`, `l-foot-scale-horiz-incr`, `l-foot-scale-vert-incr`, `r-foot-scale-depth-incr`, `r-foot-scale-horiz-incr` |
| feet | — | — | 128 | `r-foot-scale-vert-incr` |
| feet | — | — | 128↓ | `l-foot-trans-forward`, `l-foot-trans-out`, `r-foot-trans-forward`, `r-foot-trans-out` |
| upperarms | 16 | 32↓ | 64↓ | `measure-upperarm-circ-incr` |
| upperarms | 32↓ | 32↓ | — | `measure-upperarm-length-incr` |
| upperarms | 32 | 32↓ | 64 | `l-upperarm-fat-incr`, `l-upperarm-muscle-incr`, `r-upperarm-fat-incr`, `r-upperarm-muscle-incr` |
| upperarms | 64↓ | 64↓ | 64↓ | `l-upperarm-scale-depth-incr`, `l-upperarm-scale-horiz-incr`, `r-upperarm-scale-depth-incr`, `r-upperarm-scale-horiz-incr` |
| upperarms | 64↓ | 64↓ | — | `l-upperarm-scale-vert-incr`, `r-upperarm-scale-vert-incr` |
| upperarms | — | — | 128 | `l-upperarm-shoulder-muscle-incr`, `r-upperarm-shoulder-muscle-incr` |
| lowerarms | 32↓ | 32↓ | — | `measure-lowerarm-length-incr` |
| lowerarms | 32 | 32↓ | 64 | `l-lowerarm-fat-incr`, `l-lowerarm-muscle-incr`, `r-lowerarm-fat-incr`, `r-lowerarm-muscle-incr` |
| lowerarms | 64↓ | 64↓ | 64↓ | `l-lowerarm-scale-depth-incr`, `l-lowerarm-scale-horiz-incr`, `r-lowerarm-scale-depth-incr`, `r-lowerarm-scale-horiz-incr` |
| lowerarms | 64↓ | 64↓ | — | `l-lowerarm-scale-vert-incr`, `r-lowerarm-scale-vert-incr` |
| hands | 64↓ | 64↓ | 64↓ | `measure-wrist-circ-incr` |
| hands | 64 | 64↓ | 64↓ | `l-hand-scale-incr`, `r-hand-scale-incr` |

### Pose and depth controls

Start trunk rotation and XYZ translation at P0 level 16. Activate the main joint rotations for each region at its first level. Allow reduced corrections in P1 and P2. Start finger and toe rotations at P2 level 128. Only the optional deformable mode trains depth scale and offset. The local translation modifiers in the inventory are shape controls, separate from joint rotations and camera translation.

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
- Record elapsed time, attempted updates, best step, stop reason, visible and matched counts, loss components, coverage and depth parameters per pass, region and resolution.
- Compare frontal, 45° and lateral overlays at entry and after each pass. Check thigh width and depth, pelvis alignment, elbow direction and hand–hip contact. Inspect left and right sides separately even when they share shape controls.
- Verify that all three passes preserve the aligned pointmap by default and that rollback restores root placement. Compare runtime and geometry before reducing levels or changing sampling density.
