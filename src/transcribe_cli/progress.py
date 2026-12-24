# src/transcribe_cli/progress.py
"""Dedicated CLI progress bar helpers built on tqdm."""

from types import TracebackType
from typing import Self
from tqdm import tqdm


class PipelineProgress:
    """Manage a single-line progress bar across pipeline stages and sub-progress."""

    def __init__(self, total_steps: int = 3, description: str = "Iniciando") -> None:
        self._bar: tqdm | None = tqdm(
            total=total_steps,
            desc=description,
            unit="etapa",
            dynamic_ncols=True,
        )
        self._stage_base: float = 0.0
        self._stage_span: float = 1.0

    def step(self, description: str, advance: int = 1) -> None:
        """Update stage label and advance progress counter to an integer boundary."""
        if self._bar is None:
            return
        if advance > 0:
            target = min(float(self._bar.total or 0), float(self._bar.n) + advance)
            self._bar.n = target
        self._stage_base = float(self._bar.n)
        self._stage_span = 1.0
        self._bar.set_description_str(description)
        self._bar.refresh()

    def set_subprogress(self, fraction: float, suffix: str | None = None) -> None:
        """Update fractional progress (0.0 to 1.0) within the current stage."""
        if self._bar is None:
            return
        clamped = max(0.0, min(1.0, fraction))
        total = float(self._bar.total or 0)
        self._bar.n = min(total, self._stage_base + (clamped * self._stage_span))
        if suffix:
            self._bar.set_postfix_str(suffix, refresh=False)
        self._bar.refresh()

    def clear_subprogress(self) -> None:
        """Clear postfix details after a sub-progress stage completes."""
        if self._bar is None:
            return
        self._bar.set_postfix_str("", refresh=False)

    def finish(self, description: str = "Concluído") -> None:
        """Set final description and close the progress bar."""
        if self._bar is None:
            return
        self._bar.set_postfix_str("", refresh=False)
        self._bar.set_description_str(description)
        self._bar.refresh()
        self._bar.close()
        self._bar = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.finish("Concluído" if exc_type is None else "Interrompido")