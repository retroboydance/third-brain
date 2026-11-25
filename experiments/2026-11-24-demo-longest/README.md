# Longest solved maze

12 held-out tasks with shortest routes 16–32 steps; replanning every 4 steps. Shown (`longest.gif`):

- P0: looks 16 ahead: maze 6 (shortest route 20): reached in 24 steps
- P0: looks 32 ahead: maze 6 (shortest route 20): reached in 27 steps
- P3: looks 16 ahead: maze 6 (shortest route 20): reached in 25 steps
- P3: looks 32 ahead: maze 6 (shortest route 20): reached in 37 steps

| entry | 1 (17) | 2 (16) | 3 (27) | 4 (20) | 5 (32) | 6 (20) | 7 (21) | 8 (32) | 9 (22) | 10 (21) | 11 (16) | 12 (20) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0: looks 16 ahead | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ 24 | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| P0: looks 32 ahead | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ 27 | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| P3: looks 16 ahead | ✗ | ✗ | ✗ | ✓ 29 | ✗ | ✓ 25 | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| P3: looks 32 ahead | ✗ | ✗ | ✗ | ✓ 27 | ✗ | ✓ 37 | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |

**Note.** These 12 tasks have goals 16–32 steps away, where learned success is ≈ 16–18% (see `2026-11-25-grid-planning`): maze 6 is the one all four solved, so the GIF shows a success, not a typical episode. The red dashes are decoded agent positions in imagination and can cut through walls between replans; only the executed (blue) path is constrained by the real maze.
