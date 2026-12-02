"""Rough build-time estimate: how long the pins and the stringing will take.

These are assumptions, not measurements. Tune the pace once you've strung a few hundred
lines yourself:
  * stringing pace: lines per minute while reading the sequence (about 8 for a beginner
    following a printed list; faster with someone or something reading numbers aloud)
  * pin time: seconds per pin (pressing a pin into a printed hole is quick; hammering
    nails through a paper template is slower)
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_PACE = 8.0        # lines per minute
DEFAULT_PIN_SECONDS = 15  # per pin
SPOOL_M = 500             # a typical spool of sewing thread

LEVELS = (  # (upper bound in hours, label)
    (3, "Quick: one evening"),
    (8, "An afternoon or two"),
    (16, "A weekend project"),
    (30, "Several weekends"),
    (float("inf"), "Marathon"),
)


@dataclass
class Effort:
    pin_hours: float
    string_hours: float
    thread_m: float

    @property
    def hours(self) -> float:
        return self.pin_hours + self.string_hours

    @property
    def level(self) -> str:
        return next(label for bound, label in LEVELS if self.hours < bound)

    @property
    def spools(self) -> int:
        return max(1, -(-int(self.thread_m) // SPOOL_M))  # ceil

    def short(self) -> str:
        return f"~{fmt_hours(self.hours)}"

    def summary(self) -> str:
        return (f"<b>{self.level}</b>: about <b>{fmt_hours(self.hours)}</b> "
                f"({fmt_hours(self.pin_hours)} pins + {fmt_hours(self.string_hours)} stringing), "
                f"{self.thread_m:,.0f} m of thread ≈ {self.spools} × {SPOOL_M} m spool"
                f"{'s' if self.spools > 1 else ''}")


def fmt_hours(h: float) -> str:
    if h < 1:
        return f"{max(1, round(h * 60))} min"
    return f"{h:.1f} h" if h < 10 else f"{h:.0f} h"


def estimate(lines: int, pegs: int, thread_m: float, *, pace: float = DEFAULT_PACE,
             pin_seconds: float = DEFAULT_PIN_SECONDS) -> Effort:
    return Effort(pin_hours=pegs * pin_seconds / 3600,
                  string_hours=lines / max(pace, 0.1) / 60,
                  thread_m=thread_m)
