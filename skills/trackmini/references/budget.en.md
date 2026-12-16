# Targeting one tenth of the model tokens per clip

**English** · [简体中文](budget.md)

Measure the whole job for one source clip, including the first render, revisions and final review. Count a shared tracking pass once across multiple exports. Record development, setup and publishing costs separately.

## Process frames locally

1. Start a short chat for each new clip. Look for saved `marks.json` data from that exact recording. If you have it, render locally and read the one-line summary. Running the Python scripts directly in a terminal makes no model calls.
2. For an unmarked clip, run [inspect_clip.py](../../../README.md#trace-a-shot-from-the-terminal) to check the frame count, color metadata and audio peak. Review one contact sheet of up to 12 numbered frames. Speech or the club hitting turf can produce the loudest sound. Check adjacent frames to find when the ball first moves.
3. Mark launch, apex, descent, ground contact and bounces at full resolution. Use thumbnails to locate the time range. For an uncertain point, share only 2–4 relevant crops at original resolution. Keep camera alignment, interpolation, rendering and full color verification on the local machine.
4. Send the model the necessary parameters, uncertain frame numbers and a short summary. Avoid repeatedly sending source code, footage, per-frame coordinates, logs or previous conversations. Revise the uncertain interval and reuse the rest of the marks. If you reach the budget, finish marking locally and keep the same verification criteria.

## Track tokens and cost separately

Let `N` be uncached input tokens, `C` cached input tokens and `O` output tokens. If total input includes cached tokens, subtract `C` to obtain `N`. Count reasoning tokens only once when the output total already includes them. Sum all calls for the clip.

- **Tokens** equal `N + C + O`. For a tenfold reduction, set a ceiling of `floor(baseline tokens / 10)`.
- **Model cost** equals `(N × input rate + C × cached rate + O × output rate) / 1,000,000` when prices are quoted per million tokens. Record labor and other service charges separately. Check a tenfold cost target independently.
- Allocate input, cached input and output budgets before the run. Compare actual usage with both targets afterward. Cached input usually costs less, so the two totals can fall at different rates. Report the reduction as a target until measured.
- Track first attempts and revisions separately. Group comparable shots by camera position and occlusion. Record batch totals, median and maximum usage per clip, missed bounces, tracking errors, color differences and revision counts.
