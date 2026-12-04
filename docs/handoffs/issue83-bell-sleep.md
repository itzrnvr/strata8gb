# Issue 83 — the host Bell thread sleeps when no doorbell comes (agent-minmax)

## Decisions
- Sleep 0.5 ms between polls after about 4 million idle iterations (a quiet second); spin and yield as before under that. A decode rings the bell every visit, so the new branch is never taken inside one.
- No timing call in the loop: the counter keeps the hot path as it was.

## Measured vs inferred
- Manager-measured on the card (4 Dec 2026): 512-token decode on the 2K fixture 31.06 tok/s, drafts 390/608, swaps 1,293, rings 5,533 and jobs 62,403, all as on master `37d91ab` (29.4 to 31.0 tok/s over the day). Self-tests pass, prose gate PASS, acceptance 40/94.
- The 16K prefill: text identical to master's, 17.44 against 17.62 s, **peak CPU 75 C before and 75 C after**. The spinning thread was not what heats a prefill. That heat is the prefill's own host work: streaming the picked experts from RAM to the card, 1.4 of 2.3 s on the 2K prompt.
- Read from the code, not measured: until this change one core ran at full speed while the engine sits loaded and idle (a serving process, the model load), since `yield_now()` returns at once when no other thread is ready.

## Untested risks
- The first doorbell after a quiet period waits for one sleep (up to one timer tick if the toolchain's sleep is not high-resolution), once a generation. Not visible in the numbers above.
- Nothing else changes; the loop is the only edit.

## Next step
- A prefill's CPU temperature is set by its staging work: 75 C at 16K, 82 C at 64K in 85 s, 87 C in 71 s for BasinKV. Prefills of 128K and more need the owner's decision on the CPU limit, not another fix here.
