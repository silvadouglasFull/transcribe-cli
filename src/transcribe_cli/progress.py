# src/transcribe_cli/progress.py
"""Dedicated CLI progress bar helpers built on tqdm."""

from types import TracebackType
from typing import Self
from tqdm import tqdm


class PipelineProgress:
    """Manage a single-line progress bar across pipeline stages."""

    def __init__(self, total_steps: int = 3, description: str = "Iniciando") -> None:
        self._bar: tqdm | None = tqdm(
            total=total_steps,
            desc=description,
            unit="etapa",
            dynamic_ncols=True,
        )

    def step(self, description: str, advance: int = 1) -> None:
        """Update stage label and advance progress counter."""
        if self._bar is None:
            return
        self._bar.set_description_str(description)
        if advance > 0:
            self._bar.update(advance)

    def finish(self, description: str = "Concluído") -> None:
        """Set final description and close the progress bar."""
        if self._bar is None:
            return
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