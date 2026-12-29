# F4 velocity · ARIS experiment-plan · 2026-12-29

Does extrapolating live positions help preserve an identity assignment when the nearest disk is the wrong one? The previous curved paths left the simpler nearest update equally successful. Test the motion assumption by reversing the direction abruptly on matched approaches. This is a deterministic simulation, with no fitting, biological inference or independent sampling claim.

## V0 · Geometry before tracking
Read design.json. Center both radius-2 disks on integer coordinates relative to (40,40). Place disk A at (longitudinal position, half gap), disk B at its negative. Swap axes for vertical motion. Use the shared approach followed by either listed outgoing sequence. Give the disks distinct codes 2 and 3 on the first two frames, exchanging initial codes across polarities. Frame 3 is neutral. On frame 4 show a valid, swapped or absent flash. Use neutral code 1 otherwise. Verify two disconnected patches throughout and identical foreground across cues. Only grids reach trackers.

## V1 · Primary contrast
Use fresh CueMemory binding and nearest instances. For binding_no_live change only motion.predict_live to False. Keep all other defaults including joint assignment. Score initial label pairs with the existing 2 px evaluator. Record correct, exchanged and unresolved on every frame from the flash onward. Primary endpoint is the first outgoing frame. Report the last separately. Keep failures in every denominator. Save track positions and births for diagnosis.

At gap 6 during continuation, moving forward costs 8 px from the previous position while switching disks costs 6. Extrapolation predicts the true center exactly. At gap 10 nearest should agree with extrapolation. Require a valid-cue advantage over both simpler rules at gap 6 on both axes and polarities, and agreement at gap 10. No advantage falsifies the proposed benefit in this geometry. Inspect swaps and absent flashes separately. Absence leaves the original tags in memory. A swapped tag and a tracking error can cancel, so also report changes relative to the flash assignment.

## V2 · Reversal and gate control
At reversal the correct extrapolation residual is 16 px, outside the default 11 px gate. Repeat binding and binding_no_live with a 17 px live gate on both paths to separate distance ranking from rejection. Report reversal costs separately. A reversal penalty limits any conclusion to smooth motion. If widening the gate removes an effect, identify it as gate-dependent. Never select a gate from the outcomes.

Run V0 first, then V1 and V2 on local CPU, no GPU or random seeds. Use all design combinations, with nearest only once per scene. Expected 48 scenes and 240 tracker runs. Store raw outcomes in experiments/otc_f4_velocity.csv. Queue one fresh cross-family ARIS experiment-audit outside the scheduled loop before accepting results.
