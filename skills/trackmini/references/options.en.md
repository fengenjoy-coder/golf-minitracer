# Drawing options and simulation

**English** · [简体中文](options.md)

## Flagstick and ground projection

Omit `--ball-only` and remove `lock_marks` from the [marks file](marks.json) to draw the pink flight path, PIN label and estimated ground projection. Set `pin` where the flagstick meets the ground. Use `--hand L` or `--hand R` to set the player's handedness for shot shape classification.

Add the following `club` object only when the user requests a clubhead trail. Mark at least two visible clubhead centers in chronological order. Use the original screen coordinates for each frame. The `duration` value sets trail length in seconds and `color` is a hexadecimal RGB value. Add more points around impact and check that the trail fades during the follow-through. The `--ball-only` flag ignores `club`.

```json
{"club":{"duration":0.21,"color":"#FFAD27","frames":[[80,608,1390],[81,604,1389],[82,596,1386]]}}
```

## Missing flight or landing footage

Use simulation only when the user explicitly requests it. Identify every simulated segment in the delivery notes. Check older marks files for settings that may enable simulation.

- **First contact is visible, but the ball then disappears.** Setting `"bounce":{"simulate":true}` simulates two bounces and a roll. The report records `simulation`. A positive legacy `bounce.seconds` value also enables simulation. If the user has not authorized simulation, remove both settings. Observed bounce marks take precedence.
- **First contact is hidden.** For example, set `"completion":{"landing_frame":290,"landing":[510,842],"apex_height":750}`. Express `landing` in the launch reference frame. The `apex_height` value is the rise in pixels above the line joining launch and landing. Include only visible flight points in `anchors`. The estimated landing frame must come after them and fall within the clip. Omit `bounce` when using `completion`. The video displays `SIMULATED BALL FLIGHT`.
- **Reading the report.** The `xy` positions in `.track.json` use stabilized reference coordinates. Use the original per-frame positions when preparing new input marks.
